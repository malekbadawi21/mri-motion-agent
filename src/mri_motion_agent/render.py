"""Render slice montages of a single T1w scan, for the vision model and for human review."""
import io
from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.figure import Figure

# Slice positions as fractions of each axis. The mid-axial slice (0.50) in our first look
# sat at eye level, so the axial rows go upward from there to cover more brain.
AXIAL_FRACTIONS = (0.50, 0.60, 0.70)
SAGITTAL_FRACTIONS = (0.35, 0.50, 0.65)

# In "boosted" mode, anything brighter than this fraction of the plain ceiling is white,
# so faint background signal (ghosting, ringing) becomes visible.
BOOST_FRACTION = 0.10

def load_canonical(path: Path) -> np.ndarray:
    """Load a NIfTI scan, reoriented so the array axes run left-right, back-front, bottom-top."""
    img = nib.as_closest_canonical(nib.load(path))
    return img.get_fdata(dtype=np.float32)


def display_max(vol: np.ndarray, window: str) -> float:
    """Return the intensity shown as pure white for the chosen display window."""
    plain = float(np.percentile(vol, 99))
    if window == "plain":
        return plain
    if window == "boosted":
        return plain * BOOST_FRACTION
    raise ValueError(f"Unknown window: {window!r}")


def render_montage(path: Path, window: str = "plain") -> bytes:
    """Render 3 axial + 3 sagittal slices of one scan and return the image as PNG bytes."""
    vol = load_canonical(path)
    vmax = display_max(vol, window)
    nx, _, nz = vol.shape

    fig = Figure(figsize=(9, 6))
    axes = fig.subplots(2, 3)

    for col, frac in enumerate(AXIAL_FRACTIONS):
        axes[0, col].imshow(vol[:, :, int(frac * nz)].T,
                            cmap="gray", origin="lower", vmin=0, vmax=vmax)
    for col, frac in enumerate(SAGITTAL_FRACTIONS):
        axes[1, col].imshow(vol[int(frac * nx), :, :].T,
                            cmap="gray", origin="lower", vmin=0, vmax=vmax)

    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    return buffer.getvalue()