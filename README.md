# mri-motion-agent

An agentic LLM harness that rates **motion-artifact severity** on T1-weighted structural brain MRI,
using the same 1–3 scale as the expert neuroradiologists who labeled the public
[MR-ART dataset](https://openneuro.org/datasets/ds004173) (1 = clinically good, 2 = medium,
3 = bad / unusable for clinical diagnosis).

A vision model (`google/gemini-4-argon` via OpenRouter) sees two renderings of one scan and can call
tools that report that scan's MRIQC image-quality metrics, where they fall among expert-rated
training scans, and a trained metrics model's estimate. It must submit a structured rating that
cites real metric values; a verifier checks every cited value. The agent is compared against a
metrics-only model, single-shot vision models, and a fixed-rule fusion of the two.

CSC 4700 individual project (Agentic Systems category), Malek Badawi, LSU.

## How it works

```
one scan (.nii.gz) ──► render.py ──► plain + boosted slice montages (PNG)
                                            │
                                            ▼
               agent.py: Argon sees both images, then calls tools locked to this scan
                 get_iqms ─────────────── 8 MRIQC metrics for this scan
                 compare_to_reference ─── where each metric falls among train scans rated 1 / 2 / 3
                 get_metrics_model_estimate ─ P(1), P(2), P(3) from the train-fitted metrics model
                 submit_rating ────────── image findings, metric findings, cited values, score
                                            │
                                            ▼
               verify(): cited values must match the scan; a 2 or 3 must cite a metric
                         (one retry with the exact problems; at most 6 model turns)
                                            │
                                            ▼
                       one JSON line per scan in outputs/agent/  ──►  final_report.py
```

Module-by-module detail, the agent loop and notes on library idioms are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Every decision and result, dated, is in
[`NOTES.md`](NOTES.md).

## Results

Dev split (86 scans, 30 participants). Every dev participant has informed some design choice,
so these numbers are not a clean estimate; the single test run is.

| System (85 dev scans rated by all) | Quadratic κ | Accuracy | Expert 3s found | 1↔3 swaps | Cost / scan |
|---|---|---|---|---|---|
| Metrics model (logistic regression, 68 MRIQC metrics) | 0.76 | 0.66 | 31 / 42 | 0 | $0 |
| Haiku single-shot | 0.53 | 0.41 | 2 / 42 | 2 | $0.0005 |
| Fusion (Haiku 1 vs. not-1, metrics 2 vs. 3) | 0.79 | 0.73 | 31 / 42 | 2 | $0.0005 |
| Argon single-shot | 0.71 | 0.62 | 20 / 42 | 1 | $0.0145 |
| **Agent v1 (Argon + tools)** | **0.81** | **0.73** | **33 / 42** | **0** | $0.0286 |

**Test split** (86 scans, 29 participants), the single run of every system on Nov 30 – Dec 1, 2026,
with the success criteria and analysis written before it (`NOTES.md`, 2026-11-04 and 2026-11-30):

| System (all 86 test scans) | Quadratic κ | Accuracy | Expert 3s found | 1↔3 swaps | Cost / scan |
|---|---|---|---|---|---|
| Metrics model | 0.77 | 0.72 | 29 / 35 | 1 | $0 |
| Haiku single-shot | 0.52 | 0.43 | 1 / 35 | 1 | $0.0005 |
| Fusion (Haiku + metrics) | 0.79 | 0.72 | 28 / 35 | 1 | $0.0005 |
| Argon single-shot | 0.72 | 0.70 | 20 / 35 | 2 | $0.0146 |
| **Agent v1 (Argon + tools)** | **0.82** | **0.79** | **31 / 35** | **1** | $0.0310 |

- Both pre-registered criteria were met on test (κ ≥ metrics model, swaps ≤ metrics model).
- Agent minus metrics κ: +0.044, 95% participant-bootstrap interval [−0.020, +0.121], agent ahead in
  91% of resamples. The direction matches dev, but with 29 participants the gap is not conclusive.
- Giving Argon the tools raised κ from 0.72 to 0.82, the same +0.10 as on dev.
- The agent agreed with the metrics model on 81% of scans; on the 16 scans where it overrode the
  model's estimate, it matched the expert 11 times and the model 5.

Reproduce either table with `uv run scripts/final_report.py --split dev` (or `--split test`).

## Setup

Requirements: macOS or Linux, [uv](https://docs.astral.sh/uv/), Python 3.12 (uv installs it from
`.python-version` if needed), and an OpenRouter API key for anything that calls a model.

```
git clone https://github.com/malekbadawi21/mri-motion-agent ~/mri-motion-agent
cd ~/mri-motion-agent
uv sync
```

`uv sync` creates `.venv/` and installs the exact versions in `uv.lock`. Without uv:
`pip install -r requirements.txt` (exported from the lock file).

Put the key in a `.env` file in the repo root (gitignored; read with `os.getenv`):

```
OPENROUTER_API_KEY=your-key-here
```

### Data

MR-ART is public on OpenNeuro (`ds004173`). The expert scores and pre-computed MRIQC metrics are
in its `derivatives/` folder. Scripts expect the dataset at `data/ds004173/` (gitignored).

Whole dataset:
```
uv run openneuro-py download --dataset=ds004173 --target-dir=data/ds004173
```
Or only some participants (repeat `--include` once per participant; the split is in `splits.csv`):
```
uv run openneuro-py download --dataset=ds004173 --target-dir=data/ds004173 --include sub-000148 --include sub-010769
```
Train-split scans are never opened as images (only their metrics are used), so only dev and test
participants need their `.nii.gz` files.

## Run order

Every command runs from the repo root. Scripts that call a model resume where they stopped,
stop at the project-wide spend cap ($20, summed over every log in `outputs/`), and refuse the
test split without `--allow-test`. Paid runs were always done as `--dry-run`, then `--limit 2`,
then the full run.

| # | Command | API cost | What it produces |
|---|---|---|---|
| 1 | `uv run scripts/smoke_test.py` | ~$0 | Confirms the key loads and a model answers |
| 2 | `uv run scripts/inspect_labels.py` | none | Label counts; creates or loads `splits.csv`; lists the spike participants |
| 3 | `uv run scripts/preview_render.py` | none | Example montages in `outputs/montages/` |
| 4 | `uv run scripts/spike.py` | ~$0.17 | Oct 15 feasibility spike: 3 cheap models × 2 displays × 30 dev scans |
| 5 | `uv run scripts/metrics_baseline.py` | none | Metrics model on dev |
| 6 | `uv run scripts/rate_scans.py --exclude-spike` | ~$0.03 | Haiku on the 20 untouched dev participants |
| 7 | `uv run scripts/fusion_baseline.py --log outputs/ratings/dev-untouched_claude-haiku-5.5_plain-boosted_v2.jsonl` | none | Fusion confirmation on untouched dev |
| 8 | `uv run scripts/rate_scans.py --model <id>` for Sonnet 5.5, GPT-6.1 Sol, Gemini 4 Argon | ~$2.6 | Stronger-model screen on dev |
| 9 | `uv run scripts/compare_models.py` | none | Model screen table and step-up rule check |
| 10 | `uv run scripts/run_agent.py` | ~$2.50 | Agent v1 on all dev scans, with the success-criteria check |
| 11 | `uv run scripts/rate_scans.py --split test --allow-test` | ~$0.05 | Haiku on test (the vision half of fusion) |
| 12 | `uv run scripts/run_agent.py --split test --allow-test` | ~$2.70 | Agent v1 on test |
| 13 | `uv run scripts/rate_scans.py --split test --allow-test --model google/gemini-4-argon` | ~$1.25 | Argon single-shot on test |
| 14 | `uv run scripts/final_report.py --split test` | none | Final table, criteria check, bootstrap, figures in `outputs/final/` |

Steps 11–14 are the single test run. Argon single-shot and the agent use the same model, so they
were run one after the other, never at the same time.

## Command-line options

`--help` on any script prints its description and options.

**`rate_scans.py`**: rate one split single-shot with one model and one display.
- `--split dev|test` (default `dev`): which split to rate. Train is never rated.
- `--exclude-spike`: leave out the 10 spike participants (dev only); the log is named `dev-untouched_...`.
- `--allow-test`: required with `--split test`, so the test run can't happen by accident.
- `--model ID` (default `anthropic/claude-haiku-5.5`): OpenRouter model ID.
- `--condition plain|plain+boosted` (default `plain+boosted`): which images the model sees.
- `--limit N`: stop after N new calls (or N scans' images with `--dry-run`).
- `--max-spend USD` (default 20): project-wide spend cap.
- `--dry-run`: render the images and build the messages, save the images to `outputs/dry_run/`, make no API call.

**`run_agent.py`**: run the agent on a split.
- `--split`, `--allow-test`, `--limit`, `--max-spend`: as above (`--limit` counts scans).
- `--model ID` (default `google/gemini-4-argon`): the agent's model.
- `--dry-run`: print the system prompt, the first message and every tool's real output for one scan; no API call.

**`final_report.py`**: every system scored the same way on one split, from the logs. No API calls.
- `--split dev|test` (default `dev`).
- `--resamples N` (default 2000): participant bootstrap resamples.
- `--seed N` (default 42): bootstrap seed, so the interval is reproducible.

**`demo.py`**: show the agent rating one scan, step by step.
- `--list`: every logged scan with expert, metrics-model and agent scores, overrides first.
- `--scan NAME`: the scan to show, e.g. `sub-012322_acq-headmotion2_T1w`.
- `--split dev|test` (default `dev`): which log to replay from, or which split the live scan is in.
- `--live`: run the agent for real (about $0.03) instead of replaying; logs to `outputs/demo/`, never to the results logs.
- `--allow-test`: required for `--live` on a test scan.
- `--open`: open the two images in the default viewer (macOS).
- `--model`, `--max-spend`: as above.

**`compare_models.py`**: single-shot models side by side on the scans all of them rated.
- `--models ID [ID ...]`: which models (default: Haiku, Sonnet 5.5, GPT-6.1 Sol, Gemini 4 Argon).
- `--baseline ID` (default Haiku): the model the step-up rule compares against.
- `--condition`, `--prompt-version` (defaults `plain+boosted`, `v2`): which ratings to read.
- `--split dev|test` (default `dev`).

**`fusion_baseline.py`**: combine one vision model's logged ratings with the metrics model.
- `--log PATH` (default the spike log): the vision ratings to use.
- `--model ID`, `--condition`: which ratings in that log.

**`spike.py`**: `--limit N` stops after N new calls. The other scripts take no options.

## Demo

```
uv run scripts/demo.py --list
uv run scripts/demo.py --scan sub-012322_acq-headmotion2_T1w --open
uv run scripts/demo.py --scan sub-012322_acq-headmotion2_T1w --live
```

Replay needs no key or network: the images and every tool answer are recomputed from the data
(they are deterministic, so they are exactly what the model received) and shown with the agent's
logged findings, cited values, verifier result and score. `--live` makes the same run for real.

## Outputs (`outputs/`, gitignored)

| Folder | Contents |
|---|---|
| `spike/` | Oct 15 spike logs (`results_v2.jsonl`) |
| `ratings/` | Single-shot logs, one per split × model × display × prompt version |
| `agent/` | Agent logs, one per split × model × prompt version |
| `baseline/`, `fusion/`, `comparison/` | Per-scan predictions and tables from the baseline scripts |
| `final/` | `final_report.py`: per-scan table, system table, subsets, JSON summary, two figures |
| `demo/` | Demo images and the live-demo log |

Each log line is one scan: model, prompt version, timestamp, score, findings, tokens and cost.

## Models and run dates

| Model (OpenRouter ID) | Price per 1M tokens (in / out) | Used for | Runs |
|---|---|---|---|
| `anthropic/claude-haiku-5.5` | $0.10 / $0.50 | Spike; fusion's vision half; cheap reference | Oct 15, Nov 4, Nov 30 (test) |
| `openai/gpt-6-luna` | $0.10 / $0.50 | Spike | Oct 15 |
| `google/gemini-3.5-flash-lite` | $0.30 / $2.50 | Spike | Oct 15 |
| `anthropic/claude-sonnet-5.5` | $2 / $10 | Stronger-model screen | Nov 4 |
| `openai/gpt-6.1-sol` | $2 / $10 | Stronger-model screen | Nov 4 |
| `google/gemini-4-argon` | $2 / $10 | Screen winner; single-shot and the agent | Nov 4–6 (dev), Nov 30 (test) |

Prices are from OpenRouter's model list (most recently checked Nov 30, unchanged since Nov 4). Hosted models can
change behind the same ID, so results are tied to these dates.

## Methodology

- **Participant-level split** (seed 42, frozen in `splits.csv`): 89 train / 30 dev / 29 test
  participants (264 / 86 / 86 scans). A person's three scans stay in one split.
- **Train** is for anything learned from labels (the metrics model, the reference percentiles).
  **Dev** is for design choices. **Test** was used once, for the final run of every system.
- **Success criteria and decision rules were written in `NOTES.md` before each run.** Prompt changes
  came only from cited sources (MR-ART's scale, the MRIQC documentation), never from fixing observed
  dev errors.
- The agent's tools take no arguments and hold only the rated scan's numbers, so it cannot look up
  any other scan, including another run of the same person.

## Repository layout

```
src/mri_motion_agent/   data.py, render.py, metrics_model.py, evaluate.py, vision.py, agent.py, results.py
scripts/                one entry point per step (table above)
docs/ARCHITECTURE.md    how the code fits together
NOTES.md                dated decision and results log
splits.csv              frozen participant split
```
