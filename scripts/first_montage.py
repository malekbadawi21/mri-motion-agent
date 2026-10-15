"""First look: render one participant's three runs side by side."""
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

SUBJECT = "sub-010769"
RUNS = ["standard", "headmotion1", "headmotion2"]
DATA_DIR = Path("data/ds004173")
OUT_DIR = Path("outputs/montages")


def load_canonical(path: Path) -> np.ndarray:
    """Load a NIfTI scan, reoriented so the array axes run left-right, back-front, bottom-top."""
    img = nib.as_closest_canonical(nib.load(path))
    return img.get_fdata(dtype=np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, len(RUNS), figsize=(12, 12))

    for col, run in enumerate(RUNS):
        path = DATA_DIR / SUBJECT / "anat" / f"{SUBJECT}_acq-{run}_T1w.nii.gz"
        vol = load_canonical(path)
        print(f"{run}: shape {vol.shape}, intensity range {vol.min():.0f} to {vol.max():.0f}")

        # Middle slice along each axis.
        mid_x, _, mid_z = (size // 2 for size in vol.shape)
        axial = vol[:, :, mid_z].T
        sagittal = vol[mid_x, :, :].T

        # Display windows: "plain" shows tissue normally,
        # "boosted" saturates the head so faint background artifacts show up.
        plain_max = np.percentile(vol, 99)
        boosted_max = np.percentile(vol, 75)

        panels = [
            (axial, plain_max, "axial"),
            (sagittal, plain_max, "sagittal"),
            (axial, boosted_max, "axial, boosted"),
        ]
        for row, (image, vmax, label) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", origin="lower", vmin=0, vmax=vmax)
            ax.set_title(f"{run}: {label}", fontsize=10)
            ax.axis("off")

    fig.suptitle(SUBJECT)
    fig.tight_layout()
    out_path = OUT_DIR / f"{SUBJECT}_first_look.png"
    fig.savefig(out_path, dpi=120)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
