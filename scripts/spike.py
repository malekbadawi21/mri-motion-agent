"""Feasibility spike: can vision models rate MRI motion severity from slice montages?

Rates the 30 spike scans with several models in two display conditions, logs every
call to JSONL, and prints each model's agreement with the expert scores.

Run with: uv run scripts/spike.py            (all calls)
          uv run scripts/spike.py --limit 2  (a cheap test run)
"""
import argparse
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
from sklearn.metrics import cohen_kappa_score

from mri_motion_agent.data import load_dataset
from mri_motion_agent.render import render_montage

# The 10 dev-set participants chosen by inspect_labels.py (seed 7). Listed explicitly
# so the spike can't silently change if inspect_labels.py is ever edited.
SPIKE_SUBJECTS = [
    "sub-010769", "sub-012322", "sub-261051", "sub-407309", "sub-567742",
    "sub-581638", "sub-584264", "sub-754183", "sub-914102", "sub-988653",
]
MODELS = [
    "openai/gpt-6-luna",             # $0.10 / $0.50
    "anthropic/claude-haiku-5.5",    # $0.10 / $0.50
    "google/gemini-3.5-flash-lite",  # $0.30 / $2.50 (Google's cheapest current vision model)
]
MAX_SPEND_USD = 2.00  # hard cap across every run of this script, read back from the log

CONDITIONS = ["plain", "plain+boosted"]
REASONING_EFFORT = "high"  # every model reasons; cost is negligible at these prices
MAX_TOKENS = 16000         # raised so long reasoning can't crowd out the JSON answer
PROMPT_VERSION = "v2"      # v2: MR-ART's clinical scale + high reasoning
DATA_DIR = Path("data/ds004173")
RESULTS_PATH = Path("outputs/spike/results_v2.jsonl")

SYSTEM_PROMPT = SYSTEM_PROMPT = """You are assisting with quality control of research brain MRI.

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


def to_data_url(png_bytes: bytes) -> str:
    """Encode PNG bytes as a data URL, the format the API accepts for inline images."""
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def build_messages(images: dict[str, str], condition: str) -> list[dict]:
    """Build the chat messages for one scan in one display condition."""
    content = [
        {"type": "text", "text": PLAIN_DESCRIPTION},
        {"type": "image_url", "image_url": {"url": images["plain"]}},
    ]
    if condition == "plain+boosted":
        content += [
            {"type": "text", "text": BOOSTED_DESCRIPTION},
            {"type": "image_url", "image_url": {"url": images["boosted"]}},
        ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def load_done(path: Path) -> set[tuple[str, str, str]]:
    """Return the (scan, model, condition) combinations already logged without error."""
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record["error"] is None:
                done.add((record["bids_name"], record["model"], record["condition"]))
    return done

def logged_spend(path: Path) -> float:
    """Total cost of every logged call, including failed calls that were still billed."""
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        cost = json.loads(line).get("cost")
        if cost is not None:
            total += cost
    return total

def run_calls(client: OpenAI, scans: pd.DataFrame, limit: int | None) -> None:
    """Make every API call not already logged, appending one JSON line per call."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(RESULTS_PATH)
    spent = logged_spend(RESULTS_PATH)
    images = {}  # bids_name -> {"plain": url, "boosted": url}; rendered once, reused
    calls_made = 0

    for scan in scans.itertuples():
        for model in MODELS:
            for condition in CONDITIONS:
                if (scan.bids_name, model, condition) in done:
                    continue
                if limit is not None and calls_made >= limit:
                    return
                if spent >= MAX_SPEND_USD:
                    print(f"Stopping: logged spend ${spent:.2f} reached the ${MAX_SPEND_USD:.2f} cap.")
                    return

                if scan.bids_name not in images:
                    path = DATA_DIR / scan.subject / "anat" / f"{scan.bids_name}.nii.gz"
                    images[scan.bids_name] = {
                        window: to_data_url(render_montage(path, window))
                        for window in ("plain", "boosted")
                    }

                record = {
                    "bids_name": scan.bids_name,
                    "subject": scan.subject,
                    "acquisition": scan.acquisition,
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
                    response = client.chat.completions.parse(
                        model=model,
                        messages=build_messages(images[scan.bids_name], condition),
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
                    record["cost"] = getattr(usage, "cost", None)

                    rating = response.choices[0].message.parsed
                    if rating is None:
                        raise ValueError("Model returned no parsable rating (possible refusal).")
                    record["score"] = rating.score
                    record["observations"] = rating.observations
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"

                with RESULTS_PATH.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                calls_made += 1
                if record["cost"] is not None:
                    spent += record["cost"]

                outcome = record["score"] if record["error"] is None else record["error"]
                cost_text = f"${record['cost']:.4f}" if record["cost"] is not None else "cost n/a"
                print(f"{scan.bids_name} | {model} | {condition} -> {outcome} "
                      f"(expert {record['expert_score']}) [{cost_text}, total ${spent:.3f}]")


def summarize(path: Path) -> None:
    """Print a confusion table, accuracy, and kappa for each model and condition."""
    results = pd.read_json(path, lines=True)
    ok = results[results["error"].isna()].copy()
    ok["score"] = ok["score"].astype(int)

    n_failed = len(results) - len(ok)
    if n_failed:
        print(f"\n{n_failed} logged calls failed; see their 'error' field in {path}")

    for (model, condition), group in ok.groupby(["model", "condition"]):
        print(f"\n=== {model} | {condition} | {len(group)} scans ===")
        print(pd.crosstab(group["expert_score"], group["score"],
                          rownames=["expert"], colnames=["model"]))
        accuracy = (group["expert_score"] == group["score"]).mean()
        kappa = cohen_kappa_score(group["expert_score"], group["score"], weights="quadratic")
        mean_by_expert = group.groupby("expert_score")["score"].mean().round(2).to_dict()
        print(f"accuracy {accuracy:.2f} | quadratic-weighted kappa {kappa:.2f}")
        print(f"mean model score by expert score: {mean_by_expert}")

    if ok["cost"].notna().any():
        print("\nCost and reasoning by model:")
        by_model = results.groupby("model").agg(
            calls=("bids_name", "size"),
            cost_usd=("cost", "sum"),
            mean_reasoning_tokens=("reasoning_tokens", "mean"),
        )
    print(by_model.round(4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many new API calls (for a cheap test run).")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key is None:
        raise RuntimeError("OPENROUTER_API_KEY not found. Is .env in the repo root?")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    df = load_dataset()
    scans = df[df["subject"].isin(SPIKE_SUBJECTS)].sort_values("bids_name")
    if len(scans) != 30:
        raise RuntimeError(f"Expected 30 spike scans, found {len(scans)}.")

    run_calls(client, scans, args.limit)
    summarize(RESULTS_PATH)


if __name__ == "__main__":
    main()