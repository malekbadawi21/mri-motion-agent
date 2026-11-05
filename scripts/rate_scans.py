"""Rate a set of scans single-shot with one vision model and one display condition.

Each run writes its own JSONL log in outputs/ratings/, named after the scans, model,
condition and prompt version, so results from different runs never mix. Re-running the
same command resumes: calls already logged without error are skipped. Every run stops at
the project-wide spend cap (vision.MAX_PROJECT_SPEND_USD, adjustable with --max-spend).

Examples:
  uv run scripts/rate_scans.py --exclude-spike --dry-run --limit 1
  uv run scripts/rate_scans.py --exclude-spike --limit 2
  uv run scripts/rate_scans.py --exclude-spike
  uv run scripts/rate_scans.py --split test --allow-test   (once, at the very end)
"""
import argparse

from mri_motion_agent.data import SPIKE_SUBJECTS, load_dataset_with_splits
from mri_motion_agent.vision import (
    CONDITIONS, MAX_PROJECT_SPEND_USD, OUTPUTS_DIR, PROMPT_VERSION, append_record,
    build_messages, load_done, make_client, project_spend, rate_scan, render_images,
    scan_path, summarize_log,
)

DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_CONDITION = "plain+boosted"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev",
                        help="Which split to rate. Train is never rated (its labels are learned from).")
    parser.add_argument("--exclude-spike", action="store_true",
                        help="Leave out the 10 spike participants (dev only).")
    parser.add_argument("--allow-test", action="store_true",
                        help="Required with --split test, so the one test run can't happen by accident.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model ID.")
    parser.add_argument("--condition", choices=CONDITIONS, default=DEFAULT_CONDITION)
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many new calls (or images, with --dry-run).")
    parser.add_argument("--max-spend", type=float, default=MAX_PROJECT_SPEND_USD,
                        help="Project-wide spend cap in USD, summed over every log in outputs/.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Render images and build messages, but make no API call.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to rate the test split without --allow-test.")
    if args.exclude_spike and args.split != "dev":
        raise SystemExit("--exclude-spike only applies to the dev split.")

    df = load_dataset_with_splits()
    scans = df[df["split"] == args.split]
    if args.exclude_spike:
        scans = scans[~scans["subject"].isin(SPIKE_SUBJECTS)]
    scans = scans.sort_values("bids_name")

    # One log per scan set + model + condition + prompt version, e.g.
    # outputs/ratings/dev-untouched_claude-haiku-5.5_plain-boosted_v2.jsonl
    scan_set = f"{args.split}-untouched" if args.exclude_spike else args.split
    model_name = args.model.split("/")[-1]
    condition_name = args.condition.replace("+", "-")
    log_path = OUTPUTS_DIR / "ratings" / f"{scan_set}_{model_name}_{condition_name}_{PROMPT_VERSION}.jsonl"

    done = load_done(log_path)
    todo = [scan for scan in scans.itertuples()
            if (scan.bids_name, args.model, args.condition) not in done]
    spent = project_spend()
    print(f"{len(scans)} scans from {scans['subject'].nunique()} participants ({scan_set}); "
          f"{len(todo)} still to rate | {args.model} / {args.condition}")
    print(f"Log: {log_path}")
    print(f"Project spend so far: ${spent:.3f} of ${args.max_spend:.2f} cap")

    if args.dry_run:
        # Save exactly what the model would be shown, so it can be checked by eye.
        out_dir = OUTPUTS_DIR / "dry_run"
        out_dir.mkdir(parents=True, exist_ok=True)
        for scan in todo[: args.limit or 1]:
            images = render_images(scan_path(scan.subject, scan.bids_name))
            messages = build_messages(images, args.condition)
            for window, png in images.items():
                (out_dir / f"{scan.bids_name}_{window}.png").write_bytes(png)
            n_images = sum(part["type"] == "image_url" for part in messages[1]["content"])
            print(f"{scan.bids_name}: {n_images} image(s) in the message, "
                  f"PNGs saved to {out_dir} (no API call made)")
        return

    client = None  # created only when a call is actually about to be made
    calls_made = 0
    for scan in todo:
        if args.limit is not None and calls_made >= args.limit:
            break
        if spent >= args.max_spend:
            print(f"Stopping: project spend ${spent:.2f} reached the ${args.max_spend:.2f} cap.")
            break

        if client is None:
            client = make_client()
        images = render_images(scan_path(scan.subject, scan.bids_name))
        record = rate_scan(client, scan, args.model, args.condition, images)
        append_record(log_path, record)
        calls_made += 1
        if record["cost"] is not None:
            spent += record["cost"]

        outcome = record["score"] if record["error"] is None else record["error"]
        cost_text = f"${record['cost']:.4f}" if record["cost"] is not None else "cost n/a"
        print(f"{scan.bids_name} -> {outcome} (expert {record['expert_score']}) "
              f"[{cost_text}, project total ${spent:.3f}]")

    if log_path.exists():
        summarize_log(log_path)


if __name__ == "__main__":
    main()
