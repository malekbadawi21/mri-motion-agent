"""Reading logged ratings back in, and the fusion rule, shared by every script that reports results.

compare_models.py, fusion_baseline.py and final_report.py all read the same logs and apply the
same fusion rule, so they live here once instead of being copied between scripts.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from mri_motion_agent.data import load_dataset_with_splits
from mri_motion_agent.vision import OUTPUTS_DIR


def load_vision_ratings(condition: str, prompt_version: str) -> pd.DataFrame:
    """Return every successful single-shot rating for one condition and prompt version, across all logs."""
    paths = [OUTPUTS_DIR / "spike" / "results_v2.jsonl", *sorted((OUTPUTS_DIR / "ratings").glob("*.jsonl"))]
    logs = [pd.read_json(path, lines=True) for path in paths if path.exists()]
    ratings = pd.concat(logs, ignore_index=True)
    keep = (ratings["error"].isna()
            & (ratings["condition"] == condition)
            & (ratings["prompt_version"] == prompt_version))
    return ratings[keep]


def load_agent_ratings(log_path: Path) -> pd.DataFrame:
    """Return the successful ratings in one agent log; an empty table if the log doesn't exist yet."""
    if not log_path.exists():
        return pd.DataFrame(columns=["bids_name", "expert_score", "score", "cost", "model",
                                     "metrics_model_score", "timestamp", "error"])
    log = pd.read_json(log_path, lines=True)
    return log[log["error"].isna()]


def with_dataset_labels(ratings: pd.DataFrame) -> pd.DataFrame:
    """Attach each rated scan's split and check its logged expert score against scores.tsv.

    In the logs "score" is the model's answer, so the dataset's label comes in as "dataset_score".
    """
    scans = load_dataset_with_splits()[["bids_name", "split", "score"]].rename(
        columns={"score": "dataset_score"})
    # Older logs (the Oct 15 spike) have no "split" field, so the logs' own copy is dropped.
    ratings = ratings.drop(columns=["split"], errors="ignore")
    ratings = ratings.merge(scans, on="bids_name", how="inner", validate="many_to_one")
    if (ratings["expert_score"] != ratings["dataset_score"]).any():
        raise RuntimeError("Expert scores in the logs disagree with scores.tsv.")
    return ratings


def fuse(vision_score, p2, p3) -> np.ndarray:
    """The pre-registered fusion rule (NOTES.md, 2026-11-04): vision decides 1 vs. not-1,
    and the metrics model decides 2 vs. 3.

    For "2 vs. 3" the metrics model's P(3) is compared with its P(2), and a tie goes to 2.
    Dropping P(1) and rescaling the other two never changes which of them is larger, so
    comparing them directly gives the same answer as a 2-class model would.
    """
    metrics_2v3 = np.where(np.asarray(p3) > np.asarray(p2), 3, 2)
    return np.where(np.asarray(vision_score) == 1, 1, metrics_2v3)
