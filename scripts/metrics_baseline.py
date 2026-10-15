"""Metrics-only baseline: predict expert motion scores from MRIQC image quality metrics.

Trains a logistic regression on the train split and evaluates it on the dev split,
plus the 10 spike participants for a direct comparison with the vision models.
No API calls. Run with: uv run scripts/metrics_baseline.py
"""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mri_motion_agent.data import load_dataset

SPLITS_PATH = Path("splits.csv")
OUT_PATH = Path("outputs/baseline/metrics_baseline_predictions.csv")
SPIKE_SUBJECTS = [
    "sub-010769", "sub-012322", "sub-261051", "sub-407309", "sub-567742",
    "sub-581638", "sub-584264", "sub-754183", "sub-914102", "sub-988653",
]
# MRIQC metrics designed to respond to motion, used for a per-metric look.
MOTION_IQMS = ["qi_1", "efc", "cjv", "fwhm_avg", "cnr", "snr_total"]


def report(name: str, expert: pd.Series, predicted: pd.Series) -> None:
    """Print the same agreement numbers as the spike summary, plus good-vs-not agreement."""
    print(f"\n=== {name} | {len(expert)} scans ===")
    print(pd.crosstab(expert, predicted, rownames=["expert"], colnames=["predicted"]))
    accuracy = (expert == predicted).mean()
    kappa = cohen_kappa_score(expert, predicted, weights="quadratic")
    good_vs_not = ((expert == 1) == (predicted == 1)).mean()
    mean_by_expert = predicted.groupby(expert).mean().round(2).to_dict()
    print(f"accuracy {accuracy:.2f} | quadratic-weighted kappa {kappa:.2f} | "
          f"good-vs-not agreement {good_vs_not:.2f}")
    print(f"mean predicted score by expert score: {mean_by_expert}")


def main() -> None:
    df = load_dataset()
    splits = pd.read_csv(SPLITS_PATH)
    df = df.merge(splits, on="subject", validate="many_to_one")

    # Every numeric column except the label is an MRIQC metric.
    feature_cols = df.select_dtypes("number").columns.drop("score")
    print(f"{len(feature_cols)} metric columns used as features:")
    print(", ".join(feature_cols))

    missing = df[feature_cols].isna().any(axis=1)
    if missing.any():
        print(f"\nDropping {missing.sum()} scans with missing metrics.")
        df = df[~missing]

    train = df[df["split"] == "train"]
    dev = df[df["split"] == "dev"].copy()
    print(f"\nTrain: {len(train)} scans | Dev: {len(dev)} scans")

    present = [col for col in MOTION_IQMS if col in df.columns]
    print("\nMedian of motion-related metrics by expert score (train split only):")
    print(train.groupby("score")[present].median().round(3))

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=5000),
    )
    model.fit(train[feature_cols], train["score"])

    dev["predicted"] = model.predict(dev[feature_cols])
    report("Metrics baseline | full dev split", dev["score"], dev["predicted"])

    spike = dev[dev["subject"].isin(SPIKE_SUBJECTS)]
    report("Metrics baseline | spike scans only", spike["score"], spike["predicted"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dev[["bids_name", "subject", "acquisition", "score", "predicted"]].to_csv(OUT_PATH, index=False)
    print(f"\nSaved dev predictions to {OUT_PATH}")


if __name__ == "__main__":
    main()