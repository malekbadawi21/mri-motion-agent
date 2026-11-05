"""Single-shot vision rating: the prompt, the answer schema, and one logged API call per scan.

Moved out of scripts/spike.py so the spike, the batch rater (scripts/rate_scans.py) and,
later, the agent all send identical images and prompt text. The prompt is unchanged from
the spike, so it keeps the label "v2".
"""
import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from mri_motion_agent.data import DATA_ROOT, REPO_ROOT
from mri_motion_agent.evaluate import agreement_report
from mri_motion_agent.render import render_montage

PROMPT_VERSION = "v2"      # v2: MR-ART's clinical scale + high reasoning
REASONING_EFFORT = "high"  # every model reasons; cost is negligible at these prices
MAX_TOKENS = 16000         # high enough that long reasoning can't crowd out the JSON answer
CONDITIONS = ("plain", "plain+boosted")

OUTPUTS_DIR = REPO_ROOT / "outputs"
# Ceiling on total spend across every API log in outputs/ (all runs, all scripts),
# so the class key can't be overspent no matter how many separate runs are made.
MAX_PROJECT_SPEND_USD = 20.00

SYSTEM_PROMPT = """You are assisting with quality control of research brain MRI.

You will see display images of ONE T1-weighted structural MRI scan of an adult. \
Rate the scan's quality with respect to motion artifacts, using the same scale the \
dataset's expert neuroradiologists used:
1 = clinically good quality
2 = medium quality
3 = bad quality: unusable for clinical diagnosis

Motion artifacts in T1-weighted images include blurring that softens the boundary \
between gray and white matter, ringing (repeated parallel ripples, often running \
along the edge of the head), and ghosting (faint copies of the head outline in the \
background).

The face has been removed from these images for privacy ("defacing"). The resulting \
sharp, straight cut-off near the face is not an artifact.

Examine both the brain and the background carefully, describe what you observe, \
then give your score."""

PLAIN_DESCRIPTION = (
    "Image 1: six slices in a standard grayscale display. Top row: three axial "
    "(horizontal) slices, from lower to higher in the head. Bottom row: three sagittal "
    "(side-view) slices through the left hemisphere, the midline, and the right hemisphere."
)
BOOSTED_DESCRIPTION = (
    "Image 2: the same six slices with the brightness ceiling lowered, so the head "
    "appears solid white and faint signal in the background around the head becomes "
    "visible. In a scan without motion, the background contains only fine, random noise."
)


class MotionRating(BaseModel):
    """The structured answer every model must return."""
    observations: str = Field(description="What you see in the brain and background that bears on motion, and where.")
    score: Literal[1, 2, 3] = Field(description="1 = clinically good, 2 = medium, 3 = bad (unusable for clinical diagnosis).")


def scan_path(subject: str, bids_name: str) -> Path:
    """Where a scan's image file lives in the BIDS folder layout."""
    return DATA_ROOT / subject / "anat" / f"{bids_name}.nii.gz"


def to_data_url(png_bytes: bytes) -> str:
    """Encode PNG bytes as a data URL, the format the API accepts for inline images."""
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def render_images(path: Path) -> dict[str, bytes]:
    """Render both display windows of one scan as PNG bytes."""
    return {window: render_montage(path, window) for window in ("plain", "boosted")}


def build_messages(images: dict[str, bytes], condition: str) -> list[dict]:
    """Build the chat messages for one scan in one display condition."""
    content = [
        {"type": "text", "text": PLAIN_DESCRIPTION},
        {"type": "image_url", "image_url": {"url": to_data_url(images["plain"])}},
    ]
    if condition == "plain+boosted":
        content += [
            {"type": "text", "text": BOOSTED_DESCRIPTION},
            {"type": "image_url", "image_url": {"url": to_data_url(images["boosted"])}},
        ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def make_client() -> OpenAI:
    """Create an OpenAI SDK client pointed at OpenRouter, with the key read from .env."""
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key is None:
        raise RuntimeError("OPENROUTER_API_KEY not found. Is .env in the repo root?")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def load_done(log_path: Path) -> set[tuple[str, str, str]]:
    """Return the (scan, model, condition) combinations already logged without error."""
    done = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            record = json.loads(line)
            if record["error"] is None:
                done.add((record["bids_name"], record["model"], record["condition"]))
    return done


def logged_spend(log_path: Path) -> float:
    """Total cost of every call in one log, including failed calls that were still billed."""
    total = 0.0
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            cost = json.loads(line).get("cost")
            if cost is not None:
                total += cost
    return total


def project_spend() -> float:
    """Total cost across every JSONL log anywhere under outputs/."""
    return sum(logged_spend(path) for path in OUTPUTS_DIR.rglob("*.jsonl"))


def rate_scan(client: OpenAI, scan, model: str, condition: str,
              images: dict[str, bytes]) -> dict:
    """Make one rating call and return the log record. Errors are recorded, not raised.

    `scan` is one row of the dataset table (from DataFrame.itertuples()).
    """
    record = {
        "bids_name": scan.bids_name,
        "subject": scan.subject,
        "acquisition": scan.acquisition,
        "split": getattr(scan, "split", None),
        "expert_score": int(scan.score),
        "model": model,
        "condition": condition,
        "reasoning_effort": REASONING_EFFORT,
        "prompt_version": PROMPT_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "score": None,
        "observations": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "cost": None,
        "error": None,
    }
    try:
        # .parse() sends the pydantic schema as a structured-output format and turns the
        # reply back into a MotionRating object (Lecture 6, Structured Outputs).
        response = client.chat.completions.parse(
            model=model,
            messages=build_messages(images, condition),
            response_format=MotionRating,
            reasoning_effort=REASONING_EFFORT,
            max_tokens=MAX_TOKENS,
        )
        # Record usage first: a reply that fails to parse was still billed.
        usage = response.usage
        record["prompt_tokens"] = usage.prompt_tokens
        record["completion_tokens"] = usage.completion_tokens
        details = getattr(usage, "completion_tokens_details", None)
        record["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
        record["cost"] = getattr(usage, "cost", None)  # OpenRouter reports cost in USD

        rating = response.choices[0].message.parsed
        if rating is None:
            raise ValueError("Model returned no parsable rating (possible refusal).")
        record["score"] = rating.score
        record["observations"] = rating.observations
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def append_record(log_path: Path, record: dict) -> None:
    """Append one record to a JSONL log (one JSON object per line)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def summarize_log(log_path: Path) -> None:
    """Print agreement numbers for each model and condition in a log, then cost by model."""
    results = pd.read_json(log_path, lines=True)
    ok = results[results["error"].isna()].copy()
    ok["score"] = ok["score"].astype(int)

    n_failed = len(results) - len(ok)
    if n_failed:
        print(f"\n{n_failed} logged calls failed; see their 'error' field in {log_path}")

    for (model, condition), group in ok.groupby(["model", "condition"]):
        agreement_report(f"{model} | {condition}", group["expert_score"], group["score"])

    print("\nCost and reasoning by model and condition:")
    by_model = results.groupby(["model", "condition"]).agg(
        calls=("bids_name", "size"),
        cost_usd=("cost", "sum"),
        mean_reasoning_tokens=("reasoning_tokens", "mean"),
    )
    print(by_model.round(4))
