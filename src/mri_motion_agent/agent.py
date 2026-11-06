"""The motion-rating agent: a vision model that sees one scan and can call metric tools.

Each scan gets its own set of tools, built from that scan's data only, so the model can
never look up another scan (including other runs of the same person). The model sees both
display images up front, calls whichever metric tools it wants, and must finish by calling
submit_rating. A verifier then checks that every metric value it cites is real.

Metric definitions in the prompt come from the MRIQC documentation, "IQMs for structural
images" (https://mriqc.readthedocs.io/en/latest/iqms/t1w.html).
"""
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError
from sklearn.pipeline import Pipeline

from mri_motion_agent.metrics_model import fit_metrics_model, load_labeled_scans
from mri_motion_agent.vision import (
    BOOSTED_DESCRIPTION, MAX_TOKENS, PLAIN_DESCRIPTION, REASONING_EFFORT, to_data_url,
)

AGENT_PROMPT_VERSION = "agent-v1"
MAX_TURNS = 6  # model calls per scan; the last one tells the model it must submit now

# MRIQC metrics the tools report, with the documentation's definitions.
METRIC_DEFINITIONS = {
    "cjv": "coefficient of joint variation of gray and white matter; lower is better; "
           "higher values are associated with heavy head motion",
    "cnr": "contrast-to-noise ratio between gray and white matter; higher is better",
    "efc": "entropy focus criterion, a measure of ghosting and blurring caused by head "
           "motion; lower is better",
    "fber": "energy inside the head relative to the background; higher is better",
    "snr_total": "signal-to-noise ratio within the tissue mask",
    "qi_1": "proportion of background voxels corrupted by artifacts; lower is better",
    "qi_2": "how well the background noise fits the expected distribution after "
            "artifact removal; lower is better",
    "fwhm_avg": "spatial blur of the image in voxels; lower is better",
}
METRICS = list(METRIC_DEFINITIONS)

AGENT_SYSTEM_PROMPT = """You are assisting with quality control of research brain MRI.

You will see display images of ONE T1-weighted structural MRI scan of an adult, and you can \
call tools that report image quality metrics computed from that same scan by MRIQC. Rate the \
scan's quality with respect to motion artifacts, using the same scale the dataset's expert \
neuroradiologists used:
1 = clinically good quality
2 = medium quality
3 = bad quality: unusable for clinical diagnosis

Motion artifacts in T1-weighted images include blurring that softens the boundary \
between gray and white matter, ringing (repeated parallel ripples, often running \
along the edge of the head), and ghosting (faint copies of the head outline in the \
background).

The face has been removed from these images for privacy ("defacing"). The resulting \
sharp, straight cut-off near the face is not an artifact.

Tools (all of them describe this scan only):
- get_iqms: this scan's quality metrics.
- compare_to_reference: where each of this scan's metrics falls among reference scans \
that the experts rated 1, 2 and 3.
- get_metrics_model_estimate: the probability of each score from a statistical model \
trained on the metrics of those reference scans.
- submit_rating: your final answer. Call it exactly once, when you are done.

Metric definitions (from the MRIQC documentation):
""" + "\n".join(f"- {name}: {text}" for name, text in METRIC_DEFINITIONS.items()) + """

Examine the images, gather whatever metric evidence you need, then call submit_rating. \
Cite metric values exactly as the tools reported them."""


class CitedMetric(BaseModel):
    """One metric value the agent relied on."""
    name: str
    value: float


class AgentRating(BaseModel):
    """The arguments submit_rating must carry; pydantic checks them before they are accepted."""
    image_findings: str = Field(description="What you see in the images that bears on motion.")
    metric_findings: str = Field(description="What the metrics and reference comparisons show.")
    cited_metrics: list[CitedMetric] = Field(description="Metric values you relied on, as reported.")
    score: Literal[1, 2, 3]


def _no_argument_tool(name: str, description: str) -> dict:
    """Chat Completions definition of a tool that takes no arguments."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }}


# Written out by hand (not generated from AgentRating) so the schema has no $ref links,
# which some providers do not accept in tool definitions.
TOOL_DEFINITIONS = [
    _no_argument_tool("get_iqms", "Return this scan's MRIQC quality metrics."),
    _no_argument_tool("compare_to_reference",
                      "For each metric, return where this scan falls among reference scans "
                      "rated 1, 2 and 3 by the experts."),
    _no_argument_tool("get_metrics_model_estimate",
                      "Return the probability of each score from a model trained on the "
                      "reference scans' metrics."),
    {"type": "function", "function": {
        "name": "submit_rating",
        "description": "Submit the final motion rating for this scan. Call exactly once.",
        "parameters": {
            "type": "object",
            "properties": {
                "image_findings": {"type": "string"},
                "metric_findings": {"type": "string"},
                "cited_metrics": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string", "enum": METRICS},
                                       "value": {"type": "number"}},
                        "required": ["name", "value"],
                    },
                },
                "score": {"type": "integer", "enum": [1, 2, 3]},
            },
            "required": ["image_findings", "metric_findings", "cited_metrics", "score"],
        },
    }},
]


@dataclass
class Reference:
    """Everything learned from the train split: the scans the tools compare against, and the model."""
    train: pd.DataFrame
    model: Pipeline
    feature_cols: list[str]


def build_reference() -> Reference:
    """Fit the metrics model and keep the train scans' metrics. Uses the train split only."""
    df, feature_cols = load_labeled_scans()
    train = df[df["split"] == "train"]
    return Reference(train=train[["score", *feature_cols]], model=fit_metrics_model(train, feature_cols),
                     feature_cols=feature_cols)


class ScanTools:
    """The tools for ONE scan. Only this scan's numbers are stored here, so a tool call
    cannot return anything about another scan. The reference is the train split, which
    never contains a dev or test participant."""

    def __init__(self, scan: pd.Series, reference: Reference):
        self.values = {m: round(float(scan[m]), 4) for m in METRICS}
        self.reference = reference
        features = pd.DataFrame([scan[reference.feature_cols].astype(float)])
        proba = reference.model.predict_proba(features)[0]
        self.probabilities = {int(c): round(float(p), 3) for c, p in zip(reference.model.classes_, proba)}
        self.metrics_model_score = max(self.probabilities, key=self.probabilities.get)

    def get_iqms(self) -> dict:
        return self.values

    def compare_to_reference(self) -> dict:
        result = {}
        for metric, value in self.values.items():
            per_score = {}
            for score, group in self.reference.train.groupby("score")[metric]:
                per_score[f"rated_{int(score)}"] = {
                    # Share of that group's reference scans with a lower value than this scan.
                    "percent_below": round(float((group < value).mean() * 100), 1),
                    "median": round(float(group.median()), 4),
                }
            result[metric] = {"this_scan": value, **per_score}
        return result

    def get_metrics_model_estimate(self) -> dict:
        return {f"P(score={s})": p for s, p in self.probabilities.items()}

    def call(self, name: str) -> str:
        """Run a data tool by name and return its result as JSON text for the tool message."""
        tools = {"get_iqms": self.get_iqms, "compare_to_reference": self.compare_to_reference,
                 "get_metrics_model_estimate": self.get_metrics_model_estimate}
        if name not in tools:
            return json.dumps({"error": f"Unknown tool {name!r}."})
        return json.dumps(tools[name]())


def verify(rating: AgentRating, tools: ScanTools) -> list[str]:
    """Return the problems with a submitted rating (an empty list means it passes)."""
    problems = []
    for cited in rating.cited_metrics:
        actual = tools.values.get(cited.name)
        if actual is None:
            problems.append(f"{cited.name} is not one of this scan's metrics.")
        # Allow small rounding differences: 0.1% of the value, or 0.0005 for values near zero.
        elif abs(cited.value - actual) > max(abs(actual) * 0.001, 0.0005):
            problems.append(f"{cited.name} was cited as {cited.value}, but this scan's value is {actual}.")
    if rating.score in (2, 3) and not rating.cited_metrics:
        problems.append("A score of 2 or 3 must cite at least one metric value as evidence.")
    return problems


def first_message(images: dict[str, bytes]) -> list[dict]:
    """System prompt plus the user message carrying both display images."""
    content = [
        {"type": "text", "text": PLAIN_DESCRIPTION},
        {"type": "image_url", "image_url": {"url": to_data_url(images["plain"])}},
        {"type": "text", "text": BOOSTED_DESCRIPTION},
        {"type": "image_url", "image_url": {"url": to_data_url(images["boosted"])}},
        {"type": "text", "text": "Rate this scan. Use the tools as needed, then call submit_rating."},
    ]
    return [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": content}]


def run_agent(client: OpenAI, model: str, scan: pd.Series, reference: Reference,
              images: dict[str, bytes]) -> dict:
    """Run the agent on one scan and return its log record. Errors are recorded, not raised."""
    tools = ScanTools(scan, reference)
    record = {
        "bids_name": scan["bids_name"], "subject": scan["subject"],
        "acquisition": scan["acquisition"], "split": scan["split"],
        "expert_score": int(scan["score"]), "model": model, "condition": "agent",
        "reasoning_effort": REASONING_EFFORT, "prompt_version": AGENT_PROMPT_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics_model_score": tools.metrics_model_score,
        "score": None, "first_score": None, "image_findings": None, "metric_findings": None,
        "cited_metrics": None, "verifier_problems": [], "verifier_passed": None,
        "tool_sequence": [], "turns": 0,
        "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost": 0.0,
        "error": None,
    }
    messages = first_message(images)
    retried = False
    try:
        for turn in range(MAX_TURNS):
            # On the last allowed turn, ask for the answer in plain words rather than forcing
            # the tool through tool_choice, which some providers reject while reasoning is on.
            last_turn = turn == MAX_TURNS - 1
            if last_turn:
                messages.append({"role": "user", "content": "This is your final turn: call submit_rating now."})
            response = client.chat.completions.create(
                model=model, messages=messages, tools=TOOL_DEFINITIONS,
                reasoning_effort=REASONING_EFFORT, max_tokens=MAX_TOKENS,
            )
            record["turns"] += 1
            usage = response.usage
            record["prompt_tokens"] += usage.prompt_tokens
            record["completion_tokens"] += usage.completion_tokens
            details = getattr(usage, "completion_tokens_details", None)
            record["reasoning_tokens"] += getattr(details, "reasoning_tokens", None) or 0
            record["cost"] += getattr(usage, "cost", None) or 0.0

            message = response.choices[0].message
            # Send the model's turn back on the next call: its text, its tool calls, and its
            # reasoning details when the provider returns them (some reasoning models need
            # those to continue a tool-calling conversation).
            assistant_turn = {"role": "assistant", "content": message.content or ""}
            if message.tool_calls:
                assistant_turn["tool_calls"] = [call.model_dump() for call in message.tool_calls]
            reasoning_details = (message.model_extra or {}).get("reasoning_details")
            if reasoning_details:
                assistant_turn["reasoning_details"] = reasoning_details
            messages.append(assistant_turn)
            if not message.tool_calls:
                messages.append({"role": "user", "content": "Please call submit_rating with your final answer."})
                continue

            for call in message.tool_calls:
                name = call.function.name
                record["tool_sequence"].append(name)
                if name != "submit_rating":
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": tools.call(name)})
                    continue
                try:
                    rating = AgentRating.model_validate(json.loads(call.function.arguments or "{}"))
                except (json.JSONDecodeError, ValidationError) as exc:
                    feedback = f"Rejected: the arguments did not match the schema ({exc.__class__.__name__})."
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": feedback})
                    continue
                problems = verify(rating, tools)
                if record["first_score"] is None:
                    record["first_score"] = rating.score
                record["verifier_problems"].extend(problems)
                if problems and not retried and not last_turn:
                    # One chance to correct; the rejection says exactly what was wrong.
                    retried = True
                    feedback = "Rejected. Fix these and call submit_rating again: " + " ".join(problems)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": feedback})
                    continue
                record.update(score=rating.score, image_findings=rating.image_findings,
                              metric_findings=rating.metric_findings,
                              cited_metrics=[c.model_dump() for c in rating.cited_metrics],
                              verifier_passed=not problems)
                return record
        record["error"] = f"No accepted rating within {MAX_TURNS} turns."
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record
