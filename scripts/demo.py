"""Show the agent rating one scan, step by step: replay a logged run (free) or run it live.

Replay reads the agent's logged answer and recomputes the images and every tool result from
the scan's data. Both are deterministic, so they are exactly what the model received. Live
runs the agent for real (about $0.03 per scan) and logs to outputs/demo/, never to the
results logs, so a demo can't change any reported number.

Examples:
  uv run scripts/demo.py --list                              (which dev scans are logged; overrides first)
  uv run scripts/demo.py --scan sub-012322_acq-headmotion2_T1w
  uv run scripts/demo.py --scan sub-012322_acq-headmotion2_T1w --open
  uv run scripts/demo.py --scan sub-012322_acq-headmotion2_T1w --live
  uv run scripts/demo.py --split test --list
"""
import argparse
import json
import subprocess
import textwrap

import pandas as pd

from mri_motion_agent.agent import AGENT_PROMPT_VERSION, ScanTools, build_reference, run_agent
from mri_motion_agent.metrics_model import load_labeled_scans
from mri_motion_agent.results import load_agent_ratings
from mri_motion_agent.vision import (
    MAX_PROJECT_SPEND_USD, OUTPUTS_DIR, append_record, make_client, project_spend, render_images, scan_path,
)

DEFAULT_MODEL = "google/gemini-4-argon"
DEMO_DIR = OUTPUTS_DIR / "demo"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev",
                        help="Which split's agent log to read (replay) or scan to rate (live).")
    parser.add_argument("--scan", help="BIDS scan name, e.g. sub-012322_acq-headmotion2_T1w.")
    parser.add_argument("--list", action="store_true",
                        help="List the logged scans with expert, metrics-model and agent scores.")
    parser.add_argument("--live", action="store_true",
                        help="Run the agent for real on --scan (costs about $0.03) instead of replaying.")
    parser.add_argument("--allow-test", action="store_true",
                        help="Required for --live on the test split.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model ID of the agent.")
    parser.add_argument("--max-spend", type=float, default=MAX_PROJECT_SPEND_USD,
                        help="Project-wide spend cap in USD; --live refuses to start above it.")
    parser.add_argument("--open", action="store_true",
                        help="Open the two images in the default viewer (macOS 'open').")
    return parser.parse_args()


def results_log(split: str, model: str):
    return OUTPUTS_DIR / "agent" / f"{split}_{model.split('/')[-1]}_{AGENT_PROMPT_VERSION}.jsonl"


def list_scans(log: pd.DataFrame) -> None:
    """Print every logged scan, with the scans where the agent overrode the metrics model first."""
    table = log[["bids_name", "expert_score", "metrics_model_score", "score"]].copy()
    table.columns = ["scan", "expert", "metrics_model", "agent"]
    table["agent"] = table["agent"].astype(int)
    table["override"] = table["agent"] != table["metrics_model"]
    table["agent_right"] = table["agent"] == table["expert"]
    table = table.sort_values(["override", "scan"], ascending=[False, True])
    print(table.to_string(index=False))
    print(f"\n{len(table)} scans; the agent overrode the metrics model on {table['override'].sum()} "
          f"and was right on {table.loc[table['override'], 'agent_right'].sum()} of those.")


def show_tool(name: str, tools: ScanTools) -> str:
    """One data tool's answer, laid out for reading on screen."""
    result = json.loads(tools.call(name))
    if name == "compare_to_reference":
        rows = {metric: {"this scan": r["this_scan"],
                         **{f"% of {k.replace('rated_', '')}s below": r[k]["percent_below"]
                            for k in ("rated_1", "rated_2", "rated_3")}}
                for metric, r in result.items()}
        return pd.DataFrame(rows).T.to_string()
    return "\n".join(f"{key:>12}  {value}" for key, value in result.items())


def show_run(record: dict, tools: ScanTools, image_paths: list, live: bool) -> None:
    """Print one agent run in the order it happened: images, tool calls, answer, verdict."""
    wrap = lambda text: textwrap.fill(text or "", width=96, initial_indent="    ", subsequent_indent="    ")
    print(f"\n=== {record['bids_name']} | {'live run' if live else 'replay of the logged run'} | "
          f"{record['model']} | {record['prompt_version']} ===")
    print("\nStep 1. The model receives the system prompt and both display images:")
    for path in image_paths:
        print(f"    {path}")

    data_tools = [t for t in record["tool_sequence"] if t != "submit_rating"]
    print(f"\nStep 2. It calls {len(data_tools)} data tools. The answers below are recomputed from this "
          "scan's data,\n        so they are exactly what the model received:")
    for name in data_tools:
        print(f"\n  -> {name}()")
        print(textwrap.indent(show_tool(name, tools), "    "))

    print("\nStep 3. It submits its rating (submit_rating):")
    print("  Image findings:")
    print(wrap(record["image_findings"]))
    print("  Metric findings:")
    print(wrap(record["metric_findings"]))
    print("  Cited metrics, checked against the scan's real values by the verifier:")
    for cited in record["cited_metrics"] or []:
        actual = tools.values.get(cited["name"])
        print(f"    {cited['name']:>10} = {round(cited['value'], 4)}  (scan value {actual})")
    problems = record["verifier_problems"]
    print(f"  Verifier: {'no problems' if not problems else '; '.join(problems)}")

    expert, metrics, agent = record["expert_score"], record["metrics_model_score"], record["score"]
    print(f"\nResult: agent {agent} | metrics model {metrics} | expert {expert}")
    if agent != metrics:
        verdict = "the agent was right" if agent == expert else (
            "the metrics model was right" if metrics == expert else "neither matched the expert")
        print(f"  The agent overrode the metrics model's estimate; {verdict}.")
    print(f"  {record['turns']} turns | {record['prompt_tokens']:,} prompt tokens | "
          f"{record['reasoning_tokens']:,} reasoning tokens | ${record['cost']:.4f}")


def main() -> None:
    args = parse_args()
    log = load_agent_ratings(results_log(args.split, args.model))

    if args.list:
        if log.empty:
            raise SystemExit(f"No logged agent ratings for the {args.split} split yet.")
        list_scans(log)
        return
    if not args.scan:
        raise SystemExit("Give --scan NAME (see --list), or --list.")
    if args.live and args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing a live run on the test split without --allow-test.")

    df, _ = load_labeled_scans()
    match = df[(df["bids_name"] == args.scan) & (df["split"] == args.split)]
    if match.empty:
        raise SystemExit(f"{args.scan} is not a {args.split} scan with metrics.")
    scan = match.iloc[0]
    reference = build_reference()  # train split only, as in every real run
    tools = ScanTools(scan, reference)

    images = render_images(scan_path(scan["subject"], scan["bids_name"]))
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    image_paths = []
    for window, png in images.items():
        path = DEMO_DIR / f"{args.scan}_{window}.png"
        path.write_bytes(png)
        image_paths.append(path)
    if args.open:
        try:
            subprocess.run(["open", *map(str, image_paths)], check=False)
        except FileNotFoundError:
            print("--open uses macOS 'open'; open the image files listed below yourself.")

    if args.live:
        spent = project_spend()
        if spent >= args.max_spend:
            raise SystemExit(f"Project spend ${spent:.2f} has reached the ${args.max_spend:.2f} cap.")
        print(f"Running the agent live on {args.scan} (project spend so far ${spent:.3f})...")
        record = run_agent(make_client(), args.model, scan, reference, images)
        append_record(DEMO_DIR / f"{args.split}_{args.model.split('/')[-1]}_{AGENT_PROMPT_VERSION}.jsonl", record)
        if record["error"] is not None:
            raise SystemExit(f"The live run failed: {record['error']}. Re-run, or replay the logged run instead.")
    else:
        logged = log[log["bids_name"] == args.scan]
        if logged.empty:
            raise SystemExit(f"{args.scan} has no logged {args.split} agent rating; see --list.")
        record = logged.iloc[0].to_dict()
        # Failed runs in the log leave empty cells, which makes pandas read these columns as floats.
        for key in ("score", "expert_score", "metrics_model_score", "turns", "prompt_tokens", "reasoning_tokens"):
            record[key] = int(record[key])
        # Replay relies on the tools giving the same answers as during the run; check one of them.
        if record["metrics_model_score"] != tools.metrics_model_score:
            raise SystemExit("The recomputed metrics-model estimate differs from the logged run.")
    show_run(record, tools, image_paths, live=args.live)


if __name__ == "__main__":
    main()
