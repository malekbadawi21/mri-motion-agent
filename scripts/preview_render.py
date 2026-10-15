"""Write plain and boosted montages for one participant so we can tune the rendering by eye."""
from pathlib import Path

from mri_motion_agent.render import render_montage

SUBJECT = "sub-010769"
RUNS = ["standard", "headmotion1", "headmotion2"]
DATA_DIR = Path("data/ds004173")
OUT_DIR = Path("outputs/montages")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        path = DATA_DIR / SUBJECT / "anat" / f"{SUBJECT}_acq-{run}_T1w.nii.gz"
        for window in ["plain", "boosted"]:
            out_path = OUT_DIR / f"{SUBJECT}_{run}_{window}.png"
            out_path.write_bytes(render_montage(path, window))
            print(f"Saved {out_path}")


if __name__ == "__main__":
    main()