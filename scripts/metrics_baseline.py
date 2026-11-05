"""Metrics-only baseline: predict expert motion scores from MRIQC image quality metrics.

Trains a logistic regression on the train split and evaluates it on the dev split,
plus the 10 spike participants for a direct comparison with the vision models.
No API calls. Run with: uv run scripts/metrics_baseline.py
"""
from mri_motion_agent.data import REPO_ROOT
from mri_motion_agent.evaluate import agreement_report
from mri_motion_agent.metrics_model import fit_metrics_model, load_labeled_scans

OUT_PATH = REPO_ROOT / "outputs" / "baseline" / "metrics_baseline_predictions.csv"
SPIKE_SUBJECTS = [
    "sub-010769", "sub-012322", "sub-261051", "sub-407309", "sub-567742",
    "sub-581638", "sub-584264", "sub-754183", "sub-914102", "sub-988653",
]
# MRIQC metrics designed to respond to motion, used for a per-metric look.
MOTION_IQMS = ["qi_1", "efc", "cjv", "fwhm_avg", "cnr", "snr_total"]


def main() -> None:
    df, feature_cols = load_labeled_scans()
    print(f"{len(feature_cols)} metric columns used as features:")
    print(", ".join(feature_cols))

    train = df[df["split"] == "train"]
    dev = df[df["split"] == "dev"].copy()
    print(f"\nTrain: {len(train)} scans | Dev: {len(dev)} scans")

    present = [col for col in MOTION_IQMS if col in df.columns]
    print("\nMedian of motion-related metrics by expert score (train split only):")
    print(train.groupby("score")[present].median().round(3))

    model = fit_metrics_model(train, feature_cols)

    dev["predicted"] = model.predict(dev[feature_cols])
    agreement_report("Metrics baseline | full dev split", dev["score"], dev["predicted"])

    spike = dev[dev["subject"].isin(SPIKE_SUBJECTS)]
    agreement_report("Metrics baseline | spike scans only", spike["score"], spike["predicted"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dev[["bids_name", "subject", "acquisition", "score", "predicted"]].to_csv(OUT_PATH, index=False)
    print(f"\nSaved dev predictions to {OUT_PATH}")


if __name__ == "__main__":
    main()
