"""Load MR-ART expert motion scores and MRIQC image quality metrics (IQMs)
into a single table, and assign participants to train/dev/test splits."""
from pathlib import Path

import numpy as np
import pandas as pd

# This file lives at <repo>/src/mri_motion_agent/data.py, so going up three
# levels from it reaches the repo root. Building paths from the file's own
# location means they work no matter which folder you run a script from.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "ds004173"
SCORES_PATH = DATA_ROOT / "derivatives" / "scores.tsv"
IQMS_PATH = DATA_ROOT / "derivatives" / "mriqc-0.16.1" / "group_T1w.tsv"


def parse_bids_name(bids_name: str) -> tuple[str, str]:
    """Split a BIDS scan name into participant and acquisition.

    Example: "sub-000103_acq-headmotion1_T1w" -> ("sub-000103", "headmotion1")
    """
    parts = bids_name.split("_")  # ["sub-000103", "acq-headmotion1", "T1w"]
    subject = parts[0]
    acquisition = parts[1].removeprefix("acq-")
    return subject, acquisition


def load_dataset() -> pd.DataFrame:
    """Return one row per scored scan: expert score, IQMs, subject, acquisition."""
    # Both files are tab-separated, the BIDS standard for tables.
    scores = pd.read_csv(SCORES_PATH, sep="\t")
    iqms = pd.read_csv(IQMS_PATH, sep="\t")

    # Join on the shared scan name. how="left" keeps every scored scan, even
    # if its IQMs are missing (those cells become NaN, which we report later).
    # validate="one_to_one" raises an error if either table lists a scan twice,
    # which would otherwise silently duplicate rows.
    df = scores.merge(iqms, on="bids_name", how="left", validate="one_to_one")

    parsed = df["bids_name"].apply(parse_bids_name)
    df["subject"] = [subject for subject, _ in parsed]
    df["acquisition"] = [acquisition for _, acquisition in parsed]
    return df


def make_subject_split(
    subjects, seed: int = 42, fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
) -> dict[str, str]:
    """Randomly assign each participant to "train", "dev", or "test".

    Splitting by participant (not scan) keeps all three of a person's scans
    in the same group, so no brain appears in more than one split.
    """
    # Sorting first makes the result depend only on the seed, not on the
    # order subjects happened to appear in the input.
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(sorted(subjects))

    n_train = round(len(shuffled) * fractions[0])
    n_dev = round(len(shuffled) * fractions[1])

    assignment = {}
    for i, subject in enumerate(shuffled):
        if i < n_train:
            assignment[subject] = "train"
        elif i < n_train + n_dev:
            assignment[subject] = "dev"
        else:
            assignment[subject] = "test"
    return assignment