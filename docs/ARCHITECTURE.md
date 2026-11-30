# Architecture

How the code is organized, how data moves through it, and notes on library idioms that the
inline comments leave out. `NOTES.md` is the dated log of decisions and results; this file
describes the code as it stands now and is updated with each change.

## Data flow

```
MR-ART (data/ds004173, gitignored)
  scores.tsv ───────────────┐
  group_T1w.tsv (MRIQC) ────┤
                            ▼
                  data.load_dataset()  ──►  one row per scored scan (label + 68 metrics)
                            │
           splits.csv ──────┤  (participant-level: train / dev / test, frozen)
                            ▼
              data.load_dataset_with_splits()
                            │
          metrics_model.load_labeled_scans()
                 │                           │
                 ▼                           ▼
   fit_metrics_model(train)          *.nii.gz ──► render.render_montage() ──► PNG
                 │                                                             │
                 ▼                                                             ▼
        metrics predictions                            vision.rate_scan() (OpenRouter call)
                 │                                                             │
                 │                                                             ▼
                 │                                                   vision model ratings
                 │                                                   (JSONL log per run)
                 └──────────────► fusion_baseline.py ◄─────────────────────────┘
                                         │
                                         ▼
                           evaluate.agreement_report()
```

## Package: `src/mri_motion_agent/`

| Module | What it does |
|---|---|
| `data.py` | Loads `scores.tsv` and the MRIQC table, joins them on the scan name, and splits names like `sub-000103_acq-headmotion1_T1w` into participant and acquisition. `load_dataset_with_splits()` adds each scan's split from the frozen `splits.csv` (created once by `make_subject_split()`). Also holds `SPIKE_SUBJECTS`, the 10 spike participants. |
| `render.py` | Turns one scan into a 3 axial + 3 sagittal montage (PNG bytes). `plain` maps the 99th intensity percentile to white; `boosted` maps 10% of that to white, so faint background artifacts show up. |
| `metrics_model.py` | The single definition of "the metrics model": loads scans with their split and metric columns, and fits a scaled, class-balanced logistic regression on train only. |
| `vision.py` | Everything for one single-shot vision rating: the v2 prompt, the `MotionRating` answer schema, image and message building, the OpenRouter client, the API call with its log record, spend tracking across all logs, and a per-log summary. Shared by `spike.py`, `rate_scans.py` and the agent. |
| `agent.py` | The motion-rating agent: the `agent-v1` prompt (metric definitions from the MRIQC documentation), the tool definitions, `ScanTools` (the tools for one scan, holding only that scan's numbers), `build_reference()` (train-split scans and the metrics model), the tool-calling loop `run_agent()`, and `verify()`, which checks cited metric values. |
| `results.py` | Reads logged ratings back in for reporting: `load_vision_ratings()` (every single-shot log), `load_agent_ratings()` (one agent log), `with_dataset_labels()` (attaches each scan's split and checks the logged expert score against `scores.tsv`), and `fuse()`, the pre-registered fusion rule. Used by `compare_models.py`, `fusion_baseline.py` and `final_report.py`, so all three read logs and fuse the same way. |
| `evaluate.py` | The single definition of the agreement numbers: `agreement_metrics()` returns kappa (quadratic-weighted), accuracy, good-vs-not agreement, expert 3s found, and 1↔3 swaps; `agreement_report()` prints them with a confusion table. Every system is scored with it. |

## Scripts: `scripts/`

Run from the repo root with `uv run scripts/<name>.py`.

| Script | API cost | What it does |
|---|---|---|
| `smoke_test.py` | ~$0 | Confirms the OpenRouter key loads and a model answers. |
| `inspect_labels.py` | none | Prints label facts, creates or loads `splits.csv`, lists the spike participants. |
| `preview_render.py` | none | Writes plain and boosted montages for one participant, for tuning the display by eye. |
| `spike.py` | ~$0.17 (done) | The Oct 15 feasibility spike: 30 dev scans, 3 cheap models, 2 display conditions. When every call is already logged it only prints the summary. |
| `rate_scans.py` | ~$0.0005 per Haiku call | Rates one split (optionally without the spike participants) with one model and one display condition. Resumes, stops at the spend cap, `--dry-run` saves the images without calling the API, and the test split needs `--allow-test`. |
| `compare_models.py` | none | Puts several models' single-shot ratings side by side on exactly the scans all of them rated, with cost and reasoning tokens per scan, and checks the step-up rule from NOTES.md. Saves the table to `outputs/comparison/`. |
| `run_agent.py` | ~$0.03 per scan (dev mean $0.0286) | Runs the agent on a split (default model `google/gemini-4-argon`) with resume, the project spend cap, `--dry-run` (prints the prompt and every tool's real output for one scan) and the `--allow-test` guard; prints the agreement report and the success-criteria check. |
| `metrics_baseline.py` | none | Trains the metrics model on train and reports it on dev. |
| `fusion_baseline.py` | none | Combines logged vision ratings with the metrics model: vision decides 1 vs. not-1, metrics decide 2 vs. 3. |
| `final_report.py` | none | The final comparison for one split: all five systems on the same scans, the success-criteria check, the participant bootstrap, overrides, kappa by subset, and two figures. Saves everything to `outputs/final/`. |
| `demo.py` | none (replay) / ~$0.03 (`--live`) | Shows one agent run step by step: the images, each tool's answer, the submitted findings and cited values, the verifier result and the score. Replay reads the log; `--live` runs the agent and logs to `outputs/demo/`. |

## The agent loop (`agent.py`)

```
first message: system prompt (agent-v1) + plain image + boosted image
        │
        ▼
  model turn ──► tool calls? ── no ──► "please call submit_rating" ──┐
        │ yes                                                        │
        ▼                                                            │
  get_iqms / compare_to_reference / get_metrics_model_estimate       │
  (answered from ScanTools: this scan's numbers + train reference)   │
        │                                                            │
        ▼                                                            │
  submit_rating ──► schema check (pydantic) ──► verify() ──┐         │
        ▲                                                  │         │
        └──── one retry with the exact problems ◄── fails ─┤         │
                                                           ▼         │
                                         accepted: log the record ◄──┘ (max 6 turns)
```

- **Locked to one scan:** `ScanTools` is built from one scan's row; its tools take no arguments, so the model cannot name another scan. The reference it compares against is the train split, which never contains a dev or test participant.
- **Verifier:** every cited metric value must match the scan's value (to 0.1%), and a score of 2 or 3 must cite at least one metric. One retry with the exact problems; on the final turn the answer is kept and the problems are logged.
- **Each turn re-sends the whole conversation,** including both images, so cost grows with the number of turns.

## The final report (`final_report.py`)

```
splits.csv + MRIQC table ──► metrics model fitted on train ──► metrics score, P(2), P(3) per scan
outputs/spike, outputs/ratings ──► load_vision_ratings() ──► Haiku and Argon single-shot scores
outputs/agent/<split>_...jsonl ──► load_agent_ratings()  ──► agent score
                                                                 │
                       fuse(Haiku score, P(2), P(3)) ──► fusion score
                                                                 ▼
                        one row per scan, one column per system (empty if not rated)
                                                                 │
     ┌───────────────────────────┬───────────────────────────────┼──────────────────────────┐
     ▼                           ▼                               ▼                          ▼
 table: every system on     criteria: agent vs. metrics    bootstrap: resample         overrides and
 the scans all rated        on every scan the agent rated  participants, kappa diff    kappa by subset
```

- **Same scans for every row.** A system that skipped a scan would otherwise be scored on an easier
  or harder set. Table 1 uses only scans every system rated and says how many were left out.
- **Same metrics model as the agent saw.** The agent's log records the metrics model's score for
  that scan (the most probable score among the probabilities its `get_metrics_model_estimate` tool
  returned). The report refits the model on train and stops if any
  scan's score differs, so "metrics model" means the same thing in every row.
- **Participant bootstrap.** Kappa from 30 participants is noisy, so the report redraws 30
  participants with replacement 2,000 times (all of a person's scans together, because they are not
  independent), recomputes agent kappa minus metrics kappa each time, and reports the middle 95% of
  those differences and how often the agent comes out ahead. An interval that includes 0 means the
  difference could be noise.
- **Overrides** are scans where the agent's score differs from the metrics model's estimate, which it
  was shown. They are where the agent made its own call, so the report lists each one and who was right.

## The demo (`demo.py`)

Replay rebuilds a logged run without calling the API. The images come from `render_images()` and the
tool answers from a fresh `ScanTools` for the same scan, built against the same train reference. Both
are deterministic, so they are exactly what the model received. The model's own output (findings,
cited values, score, tokens, cost) comes from the log. As a check, replay stops if the recomputed
metrics-model score differs from the logged one. `--live` calls `run_agent()` exactly as
`run_agent.py` does, but appends to `outputs/demo/`, so a demo can never change a reported result.

## Conventions

- **Splits.** Train is for anything learned from labels. Dev is for design choices. Test is used once, at the end. Scripts that fit on train refuse to score train scans.
- **Spend cap.** Every script that calls the API first adds up the cost recorded in every log under `outputs/` and stops at the project-wide cap ($20 by default).
- **Logs.** Every API call is one JSON line: scan, model, condition, `prompt_version`, score, observations, tokens and cost. A new prompt version gets a new log file, so results from different setups never mix.
- **Paths** are built from `REPO_ROOT` (in `data.py`), so scripts work from any folder.
- **Secrets.** The API key lives only in `.env` and is read with `os.getenv`.

## Notes on idioms used in the code

These are standard library behaviors, explained here rather than in comments.

- **`df.merge(..., validate="one_to_one")`** (also `"many_to_one"`): pandas raises an error if the join keys repeat where they shouldn't, instead of silently duplicating rows.
- **`df.merge(..., how="inner")`** keeps only rows whose key appears in both tables. `how="left"` keeps every row of the left table and fills gaps with NaN.
- **`dev = df[df["split"] == "dev"].copy()`**: filtering can return a view of the original table. `.copy()` makes `dev` independent, so adding a column to it doesn't trigger pandas' "setting on a copy" warning or touch `df`.
- **`np.where(condition, a, b)`** is an element-wise if/else over a whole column.
- **`model.predict_proba(X)`** returns one probability column per class, ordered as `model.classes_`. The code looks columns up with `classes.index(2)` rather than assuming the order.
- **`argparse.RawDescriptionHelpFormatter`** keeps the line breaks of the script's docstring when you run `--help`; the default formatter rewraps it into one paragraph.
- **`[col for col in MOTION_IQMS if col in df.columns]`** keeps only the motion metrics this MRIQC version actually produced, so the per-metric table can't fail on a missing column.
- **`pd.read_json(path, lines=True)`** reads a JSONL file (one JSON object per line) into a table.
- **`df.groupby("subject").indices`** returns a dict from each participant to the row positions of their scans. The bootstrap uses it to pull all of a resampled participant's rows at once.
- **`np.random.default_rng(seed)`** creates a seeded random generator, so the same seed gives the same resamples. **`rng.choice(subjects, size=n, replace=True)`** draws n participants with replacement, so some appear twice and some not at all; that is what a bootstrap resample is.
- **`np.nanpercentile(diffs, [2.5, 97.5])`** gives the 2.5th and 97.5th percentiles while ignoring NaN, the bounds of a 95% percentile interval.
- **`dropna(subset=[...])`** keeps only rows where every listed column has a value, here the scans every system rated.
- **`np.where(has_haiku, fuse(...), np.nan)`** applies the fusion rule only where a Haiku score exists. `fillna(1)` just gives `fuse()` a placeholder for the rows that are then discarded.
- **`matplotlib.figure.Figure`** (instead of `pyplot`) draws a figure without opening a window or choosing a GUI backend, so the scripts behave the same in a terminal, over SSH or in a sandbox. `fig.savefig(path)` writes the PNG.
- **`pd.to_datetime(..., format="ISO8601")`** parses the logs' timestamps (`2026-11-30T19:52:01.123+00:00`); `.dt.date` keeps the date.
- **`json.dumps(summary, default=float)`** writes NumPy numbers, which `json` can't serialize by itself, as plain floats.
- **`textwrap.fill(text, width=96, initial_indent=..., subsequent_indent=...)`** wraps long findings into indented lines for the terminal.
- **`subprocess.run(["open", ...], check=False)`** runs macOS's `open` to show the images. `check=False` means a non-zero exit code (for example, no default viewer) doesn't stop the demo; where `open` doesn't exist at all (Linux), Python raises `FileNotFoundError`, which the demo catches and prints a note instead.
