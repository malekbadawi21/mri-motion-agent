"""The metrics-only model: logistic regression on MRIQC metrics, trained on the train split.

Shared by the metrics baseline, the fusion baseline and (later) the agent's tools, so
every place that says "the metrics model" means exactly the same data and the same model.
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from mri_motion_agent.data import REPO_ROOT, load_dataset

# Built from the repo root (not the current folder), so scripts work from any directory.
SPLITS_PATH = REPO_ROOT / "splits.csv"


def load_labeled_scans() -> tuple[pd.DataFrame, list[str]]:
    """Return every scored scan with its split, plus the names of the metric columns.

    Scans with any missing metric are dropped, because the model can't score them.
    """
    df = load_dataset()
    splits = pd.read_csv(SPLITS_PATH)
    # many_to_one: each participant has several scans but exactly one split row.
    df = df.merge(splits, on="subject", validate="many_to_one")

    # Every numeric column except the label is an MRIQC metric.
    feature_cols = list(df.select_dtypes("number").columns.drop("score"))

    missing = df[feature_cols].isna().any(axis=1)
    if missing.any():
        print(f"Dropping {missing.sum()} scans with missing metrics.")
        df = df[~missing]
    return df, feature_cols


def fit_metrics_model(train: pd.DataFrame, feature_cols: list[str]) -> Pipeline:
    """Fit the metrics model on training scans only.

    StandardScaler puts every metric on the same scale (mean 0, standard deviation 1),
    so metrics measured in large units don't dominate the regression.
    class_weight="balanced" weights each score level by how rare it is, so the model
    isn't pushed toward predicting the most common score (3).
    max_iter=5000 gives the solver enough steps to converge on 68 features.
    """
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=5000),
    )
    model.fit(train[feature_cols], train["score"])
    return model
