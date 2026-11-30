"""Compare vision models single-shot on the same scans, from their rating logs.

Reads the spike log and every log in outputs/ratings/, keeps successful ratings for one
display condition and prompt version, limits every model to the scans that all chosen
models rated, and prints one row per model. It also checks the step-up rule written in
NOTES.md before the stronger-model runs: a model replaces the baseline only if its kappa
is at least STEP_UP_MARGIN above the baseline's. No API calls.

Run with: uv run scripts/compare_models.py
          uv run scripts/compare_models.py --models anthropic/claude-haiku-5.5 openai/gpt-6.1-sol
"""
import argparse

import pandas as pd

from mri_motion_agent.evaluate import agreement_metrics
from mri_motion_agent.results import load_vision_ratings, with_dataset_labels
from mri_motion_agent.vision import OUTPUTS_DIR, PROMPT_VERSION

DEFAULT_MODELS = [
    "anthropic/claude-haiku-5.5",   # $0.10 / $0.50 per 1M tokens (current default)
    "anthropic/claude-sonnet-5.5",  # $2 / $10
    "openai/gpt-6.1-sol",           # $2 / $10
    "google/gemini-4-argon",        # $2 / $10
]
BASELINE_MODEL = "anthropic/claude-haiku-5.5"
STEP_UP_MARGIN = 0.10  # from the rule in NOTES.md (2026-11-04), written before any run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model IDs to compare.")
    parser.add_argument("--baseline", default=BASELINE_MODEL, help="Model the step-up rule compares against.")
    parser.add_argument("--condition", default="plain+boosted")
    parser.add_argument("--prompt-version", default=PROMPT_VERSION)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    ratings = load_vision_ratings(args.condition, args.prompt_version)
    ratings = ratings[ratings["model"].isin(args.models)]

    # Two successful ratings of one scan by one model would make its score ambiguous.
    dupes = ratings.duplicated(["model", "bids_name"])
    if dupes.any():
        raise RuntimeError(f"{dupes.sum()} scans were rated twice by the same model; check the logs.")

    # Take the split from the dataset itself, and check the logged labels against it.
    ratings = with_dataset_labels(ratings)
    ratings = ratings[ratings["split"] == args.split]

    present = [m for m in args.models if m in set(ratings["model"])]
    for missing in sorted(set(args.models) - set(present)):
        print(f"No {args.split} ratings yet for {missing}; left out.")

    # Score every model on exactly the same scans: the ones all of them rated.
    rated_by = {m: set(ratings.loc[ratings["model"] == m, "bids_name"]) for m in present}
    common = set.intersection(*rated_by.values())
    print(f"\nComparing on {len(common)} {args.split} scans rated by all {len(present)} models "
          f"({args.condition}, prompt {args.prompt_version}).")
    for model, rated in rated_by.items():
        if len(rated) > len(common):
            print(f"  {model}: {len(rated) - len(common)} extra scans left out to keep the comparison fair")

    rows = []
    for model in present:
        r = ratings[(ratings["model"] == model) & ratings["bids_name"].isin(common)]
        m = agreement_metrics(r["expert_score"], r["score"].astype(int))
        rows.append({
            "model": model,
            **m,
            "cost_per_scan": r["cost"].mean(),
            "mean_reasoning_tokens": r["reasoning_tokens"].mean(),
        })
    table = pd.DataFrame(rows).set_index("model")

    # The step-up rule: only meaningful when the baseline is part of the comparison.
    if args.baseline in table.index:
        bar = table.loc[args.baseline, "kappa"] + STEP_UP_MARGIN
        table["meets_step_up_rule"] = [
            "baseline" if model == args.baseline else ("yes" if table.loc[model, "kappa"] >= bar else "no")
            for model in table.index
        ]
        print(f"Step-up rule: kappa >= {table.loc[args.baseline, 'kappa']:.2f} + {STEP_UP_MARGIN:.2f} "
              f"= {bar:.2f}")

    shown = table.copy()
    shown["threes_found"] = shown["threes_found"].astype(str) + " / " + shown["expert_threes"].astype(str)
    shown = shown.drop(columns=["expert_threes", "scans"])
    print()
    print(shown.round({"kappa": 2, "accuracy": 2, "good_vs_not": 2,
                       "cost_per_scan": 4, "mean_reasoning_tokens": 0}).to_string())

    out_path = OUTPUTS_DIR / "comparison" / f"models_{args.split}_{args.condition.replace('+', '-')}_{args.prompt_version}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
