"""Inspect MR-ART labels and IQMs, create the frozen participant split,
and choose dev-set participants for the vision feasibility spike.

Run with: uv run scripts/inspect_labels.py
"""
import pandas as pd

from mri_motion_agent.data import REPO_ROOT, load_dataset, make_subject_split

SPLIT_PATH = REPO_ROOT / "splits.csv"
N_SPIKE = 10       # participants for the spike (x3 runs = 30 scans)
SPIKE_SEED = 7     # fixed so the spike sample is reproducible

df = load_dataset()

# --- What's in the data -----------------------------------------------------
print(f"Scored scans: {len(df)}")
print(f"Participants: {df['subject'].nunique()}")

print("\nExpert score distribution:")
print(df["score"].value_counts().sort_index())

# Rows = recording condition, columns = expert score. Off-diagonal counts show
# how often the condition and the experts' judgment disagree.
print("\nRecording condition vs. expert score:")
print(pd.crosstab(df["acquisition"], df["score"]))

# cjv is one IQM column; if it's empty, that scan's IQMs were missing.
print(f"\nScored scans with no IQMs: {df['cjv'].isna().sum()}")

runs_per_subject = df.groupby("subject")["acquisition"].nunique()
incomplete = runs_per_subject[runs_per_subject < 3]
print(f"Participants missing a scored run: {len(incomplete)}")
for subject in incomplete.index:
    present = sorted(df.loc[df["subject"] == subject, "acquisition"])
    print(f"  {subject}: has {present}")

# --- Frozen split -----------------------------------------------------------
# Created once, then always loaded from disk, so it can never silently change.
if SPLIT_PATH.exists():
    split = pd.read_csv(SPLIT_PATH)
    print(f"\nLoaded existing split from {SPLIT_PATH.name}")
else:
    assignment = make_subject_split(df["subject"].unique())
    split = pd.DataFrame(sorted(assignment.items()), columns=["subject", "split"])
    split.to_csv(SPLIT_PATH, index=False)
    print(f"\nCreated new split and saved it to {SPLIT_PATH.name}")

print(split["split"].value_counts())
df = df.merge(split, on="subject")

# --- Spike participants -----------------------------------------------------
# Only dev participants with all three runs, so each one shows the full range.
dev_complete = sorted(
    s for s in df.loc[df["split"] == "dev", "subject"].unique()
    if s not in incomplete.index
)
spike = pd.Series(dev_complete).sample(n=N_SPIKE, random_state=SPIKE_SEED).sort_values()

print(f"\nSpike participants ({N_SPIKE}), expert scores per run:")
spike_rows = df[df["subject"].isin(spike)]
print(spike_rows.pivot(index="subject", columns="acquisition", values="score"))

print("\nSpike score distribution:")
print(spike_rows["score"].value_counts().sort_index())

# Ready-to-paste command that downloads only these participants' scans.
includes = " ".join(f"--include={s}" for s in spike)
print("\nDownload command:")
print(f"uv run openneuro-py download --dataset=ds004173 --target-dir=data/ds004173 {includes}")