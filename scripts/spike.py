"""Feasibility spike: can vision models rate MRI motion severity from slice montages?

Rates the 30 spike scans with several models in two display conditions, logs every
call to JSONL, and prints each model's agreement with the expert scores. The prompt,
image building and API call live in mri_motion_agent.vision, shared with rate_scans.py.

Run with: uv run scripts/spike.py            (all calls; already complete for v2)
          uv run scripts/spike.py --limit 2  (a cheap test run)
"""
import argparse

from mri_motion_agent.data import SPIKE_SUBJECTS, load_dataset
from mri_motion_agent.vision import (
    CONDITIONS, MAX_PROJECT_SPEND_USD, OUTPUTS_DIR, append_record, load_done, make_client,
    project_spend, rate_scan, render_images, scan_path, summarize_log,
)

MODELS = [
    "openai/gpt-6-luna",             # $0.10 / $0.50
    "anthropic/claude-haiku-5.5",    # $0.10 / $0.50
    "google/gemini-3.5-flash-lite",  # $0.30 / $2.50 (Google's cheapest current vision model)
]
RESULTS_PATH = OUTPUTS_DIR / "spike" / "results_v2.jsonl"


def run_calls(scans, limit: int | None) -> None:
    """Make every API call not already logged, appending one JSON line per call."""
    client = make_client()
    done = load_done(RESULTS_PATH)
    spent = project_spend()
    images = {}  # bids_name -> {"plain": png, "boosted": png}; rendered once, reused
    calls_made = 0

    for scan in scans.itertuples():
        for model in MODELS:
            for condition in CONDITIONS:
                if (scan.bids_name, model, condition) in done:
                    continue
                if limit is not None and calls_made >= limit:
                    return
                if spent >= MAX_PROJECT_SPEND_USD:
                    print(f"Stopping: project spend ${spent:.2f} reached the "
                          f"${MAX_PROJECT_SPEND_USD:.2f} cap.")
                    return

                if scan.bids_name not in images:
                    images[scan.bids_name] = render_images(scan_path(scan.subject, scan.bids_name))

                record = rate_scan(client, scan, model, condition, images[scan.bids_name])
                append_record(RESULTS_PATH, record)
                calls_made += 1
                if record["cost"] is not None:
                    spent += record["cost"]

                outcome = record["score"] if record["error"] is None else record["error"]
                cost_text = f"${record['cost']:.4f}" if record["cost"] is not None else "cost n/a"
                print(f"{scan.bids_name} | {model} | {condition} -> {outcome} "
                      f"(expert {record['expert_score']}) [{cost_text}, project total ${spent:.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many new API calls (for a cheap test run).")
    args = parser.parse_args()

    df = load_dataset()
    scans = df[df["subject"].isin(SPIKE_SUBJECTS)].sort_values("bids_name")
    if len(scans) != 30:
        raise RuntimeError(f"Expected 30 spike scans, found {len(scans)}.")

    # Skip creating an API client when every call is already logged.
    done = load_done(RESULTS_PATH)
    remaining = len(scans) * len(MODELS) * len(CONDITIONS) - len(done)
    if remaining > 0:
        run_calls(scans, args.limit)
    summarize_log(RESULTS_PATH)


if __name__ == "__main__":
    main()
