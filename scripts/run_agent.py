"""Run the motion-rating agent on a split and check it against the success criteria.

One log per run in outputs/agent/, named after the split, model and agent prompt version.
Re-running resumes (scans already rated are skipped) and every run stops at the
project-wide spend cap. Success criteria (NOTES.md, written before any agent run): on the
same scans, agent kappa >= the metrics model's kappa, and no more 1<->3 swaps.

Examples:
  uv run scripts/run_agent.py --dry-run
  uv run scripts/run_agent.py --limit 1
  uv run scripts/run_agent.py --limit 5
  uv run scripts/run_agent.py
  uv run scripts/run_agent.py --split test --allow-test   (once, at the very end)
"""
import argparse
import json

import pandas as pd

from mri_motion_agent.agent import AGENT_PROMPT_VERSION, ScanTools, build_reference, first_message, run_agent
from mri_motion_agent.evaluate import agreement_metrics, agreement_report
from mri_motion_agent.metrics_model import load_labeled_scans
from mri_motion_agent.vision import (
    MAX_PROJECT_SPEND_USD, OUTPUTS_DIR, append_record, make_client, project_spend, render_images, scan_path,
)

DEFAULT_MODEL = "google/gemini-4-argon"  # passed the step-up rule in the Nov 4 model screen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow-test", action="store_true",
                        help="Required with --split test, so the one test run can't happen by accident.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model ID.")
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many scans.")
    parser.add_argument("--max-spend", type=float, default=MAX_PROJECT_SPEND_USD,
                        help="Project-wide spend cap in USD, summed over every log in outputs/.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show the first message and every tool's output for one scan; no API call.")
    return parser.parse_args()


def load_done(log_path) -> set[str]:
    """Scans already rated successfully in this log."""
    if not log_path.exists():
        return set()
    return {r["bids_name"] for r in map(json.loads, log_path.read_text().splitlines()) if r["error"] is None}


def summarize(log_path) -> None:
    """Agreement with the experts, the success-criteria check, and how the agent behaved."""
    log = pd.read_json(log_path, lines=True)
    ok = log[log["error"].isna()].copy()
    if ok.empty:
        print("\nNo successful agent ratings yet.")
        return
    ok["score"] = ok["score"].astype(int)
    # Kappa is undefined until the rated scans cover at least two expert scores.
    if ok["expert_score"].nunique() < 2:
        print(f"\n{len(ok)} scans rated so far; too few for agreement numbers.")
        return
    agreement_report("Agent", ok["expert_score"], ok["score"])
    agreement_report("Metrics model on the same scans", ok["expert_score"], ok["metrics_model_score"])

    agent = agreement_metrics(ok["expert_score"], ok["score"])
    metrics = agreement_metrics(ok["expert_score"], ok["metrics_model_score"])
    kappa_ok = agent["kappa"] >= metrics["kappa"]
    swaps_ok = agent["one_three_swaps"] <= metrics["one_three_swaps"]
    print(f"\nSuccess criteria on {len(ok)} scans:")
    print(f"  kappa {agent['kappa']:.2f} vs metrics {metrics['kappa']:.2f} -> {'met' if kappa_ok else 'NOT met'}")
    print(f"  1<->3 swaps {agent['one_three_swaps']} vs metrics {metrics['one_three_swaps']} -> "
          f"{'met' if swaps_ok else 'NOT met'}")

    print("\nHow the agent worked:")
    print(f"  agrees with the metrics model on {(ok['score'] == ok['metrics_model_score']).mean():.0%} of scans")
    print(f"  mean turns {ok['turns'].mean():.1f} | cost per scan ${ok['cost'].mean():.4f} | "
          f"mean reasoning tokens {ok['reasoning_tokens'].mean():.0f}")
    print(f"  verifier found problems on {ok['verifier_problems'].map(len).gt(0).sum()} scans; "
          f"final answer still failed on {ok['verifier_passed'].eq(False).sum()}")
    tool_use = pd.Series([t for seq in ok["tool_sequence"] for t in seq]).value_counts()
    print("  tool calls:", tool_use.to_dict())
    n_failed = log["error"].notna().sum()
    if n_failed:
        print(f"  {n_failed} logged runs failed; see their 'error' field")


def main() -> None:
    args = parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to run on the test split without --allow-test.")

    reference = build_reference()  # train split only
    df, _ = load_labeled_scans()
    scans = df[df["split"] == args.split].sort_values("bids_name")

    model_name = args.model.split("/")[-1]
    log_path = OUTPUTS_DIR / "agent" / f"{args.split}_{model_name}_{AGENT_PROMPT_VERSION}.jsonl"
    done = load_done(log_path)
    todo = [scan for _, scan in scans.iterrows() if scan["bids_name"] not in done]
    spent = project_spend()
    print(f"{len(scans)} {args.split} scans; {len(todo)} still to rate | {args.model} | {AGENT_PROMPT_VERSION}")
    print(f"Log: {log_path}")
    print(f"Project spend so far: ${spent:.3f} of ${args.max_spend:.2f} cap")

    if args.dry_run:
        scan = todo[0] if todo else scans.iloc[0]
        tools = ScanTools(scan, reference)
        messages = first_message(render_images(scan_path(scan["subject"], scan["bids_name"])))
        print(f"\n--- Dry run for {scan['bids_name']} (no API call) ---")
        print("System prompt:\n" + messages[0]["content"])
        print("\nUser message:", [part["text"] if part["type"] == "text" else "<image>" for part in messages[1]["content"]])
        for name in ("get_iqms", "compare_to_reference", "get_metrics_model_estimate"):
            print(f"\n{name} ->\n{json.dumps(json.loads(tools.call(name)), indent=1)}")
        return

    client = None  # created only when a run is actually about to start
    for count, scan in enumerate(todo):
        if args.limit is not None and count >= args.limit:
            break
        if spent >= args.max_spend:
            print(f"Stopping: project spend ${spent:.2f} reached the ${args.max_spend:.2f} cap.")
            break
        if client is None:
            client = make_client()
        images = render_images(scan_path(scan["subject"], scan["bids_name"]))
        record = run_agent(client, args.model, scan, reference, images)
        append_record(log_path, record)
        spent += record["cost"]
        outcome = record["score"] if record["error"] is None else record["error"]
        print(f"{scan['bids_name']} -> {outcome} (expert {record['expert_score']}, metrics model "
              f"{record['metrics_model_score']}) [{record['turns']} turns, "
              f"{','.join(record['tool_sequence'])}, ${record['cost']:.4f}, project ${spent:.3f}]")

    if log_path.exists():
        summarize(log_path)


if __name__ == "__main__":
    main()
