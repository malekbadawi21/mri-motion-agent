"""Fixed-rule fusion baseline: vision decides 1 vs. not-1, metrics decide 2 vs. 3.

The rule, written before any fusion results, from the Oct 15 finding that the vision
models separate 1 from not-1 well and the MRIQC metrics separate 2 from 3 well:
  - if the vision model scored the scan 1, the fused score is 1;
  - otherwise the fused score is whichever of 2 or 3 the metrics model finds more probable.

No API calls: it reads vision ratings already logged by an earlier run, so it can be
re-run on any split (dev now, test at the end) once that split has been rated.

Run with: uv run scripts/fusion_baseline.py
          uv run scripts/fusion_baseline.py --log outputs/spike/results_v2.jsonl \
              --model anthropic/claude-haiku-5.5 --condition plain+boosted
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mri_motion_agent.data import REPO_ROOT
from mri_motion_agent.evaluate import agreement_report
from mri_motion_agent.metrics_model import fit_metrics_model, load_labeled_scans

DEFAULT_LOG = REPO_ROOT / "outputs" / "spike" / "results_v2.jsonl"
DEFAULT_MODEL = "anthropic/claude-haiku-5.5"  # best spike result (kappa 0.55 with the boosted view)
DEFAULT_CONDITION = "plain+boosted"           # the default display chosen after the spike
OUT_DIR = REPO_ROOT / "outputs" / "fusion"


def load_vision_scores(log_path: Path, model: str, condition: str) -> pd.DataFrame:
    """Return one vision score per scan for one model and display condition."""
    log = pd.read_json(log_path, lines=True)
    rows = log[(log["model"] == model) & (log["condition"] == condition) & log["error"].isna()]
    if rows.empty:
        raise RuntimeError(f"No successful ratings for {model} / {condition} in {log_path}.")
    # Two ratings for the same scan would make "the vision score" ambiguous, so stop.
    if rows["bids_name"].duplicated().any():
        raise RuntimeError(f"{log_path} has more than one rating per scan for {model} / {condition}.")
    rows = rows.rename(columns={"score": "vision_score"})
    # Failed calls leave an empty score, which makes pandas store the column as float (2.0);
    # those rows are filtered out above, so convert the rest back to whole numbers.
    return rows[["bids_name", "expert_score", "vision_score"]].astype({"vision_score": int})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG,
                        help="JSONL log of vision ratings (one line per API call).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Which model's ratings to use.")
    parser.add_argument("--condition", default=DEFAULT_CONDITION,
                        help="Which display condition's ratings to use.")
    args = parser.parse_args()

    # The metrics model is fitted on the train split only, exactly as in the metrics baseline.
    df, feature_cols = load_labeled_scans()
    model = fit_metrics_model(df[df["split"] == "train"], feature_cols)

    # Keep only scans that were rated by the vision model; inner join drops the rest.
    vision = load_vision_scores(args.log, args.model, args.condition)
    scans = df.merge(vision, on="bids_name", how="inner", validate="one_to_one")
    if len(scans) < len(vision):
        print(f"{len(vision) - len(scans)} rated scans have no metrics and were skipped.")

    # Guard: the metrics model saw the labels of train scans, so scoring them would be cheating.
    if (scans["split"] == "train").any():
        raise RuntimeError("The log includes train-split scans; fusion must be scored on dev or test.")
    # Consistency check: the label stored in the log must match the dataset's label.
    if (scans["expert_score"] != scans["score"]).any():
        raise RuntimeError("Expert scores in the log disagree with scores.tsv.")

    # predict_proba returns one column per class, in the order given by model.classes_.
    proba = model.predict_proba(scans[feature_cols])
    classes = list(model.classes_)
    scans["p2"] = proba[:, classes.index(2)]
    scans["p3"] = proba[:, classes.index(3)]
    scans["metrics_score"] = model.predict(scans[feature_cols])
    # The metrics model's choice when only 2 and 3 are allowed (a tie goes to 2). Dropping
    # P(1) and rescaling the other two never changes which of them is larger, so comparing
    # P(3) with P(2) directly gives the same answer.
    scans["metrics_2v3"] = np.where(scans["p3"] > scans["p2"], 3, 2)

    # The fusion rule itself.
    scans["fused_score"] = np.where(scans["vision_score"] == 1, 1, scans["metrics_2v3"])

    splits_present = ", ".join(sorted(scans["split"].unique()))
    print(f"\nScans: {len(scans)} from {scans['subject'].nunique()} participants "
          f"(split: {splits_present}) | vision: {args.model} / {args.condition}")

    # All three systems on the same scans, so the numbers are directly comparable.
    agreement_report("Vision alone", scans["score"], scans["vision_score"])
    agreement_report("Metrics alone", scans["score"], scans["metrics_score"])
    agreement_report("Fusion (vision 1 vs. not-1, metrics 2 vs. 3)", scans["score"], scans["fused_score"])

    # File name records which ratings were used, so different runs never overwrite each other.
    tag = f"{args.log.stem}_{args.model.replace('/', '_')}_{args.condition.replace('+', '-')}"
    out_path = OUT_DIR / f"fusion_{tag}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["bids_name", "subject", "acquisition", "split", "score",
               "vision_score", "metrics_score", "p2", "p3", "fused_score"]
    scans[columns].to_csv(out_path, index=False)
    print(f"\nSaved per-scan predictions to {out_path}")


if __name__ == "__main__":
    main()
