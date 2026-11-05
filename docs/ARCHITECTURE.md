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
| `vision.py` | Everything for one single-shot vision rating: the v2 prompt, the `MotionRating` answer schema, image and message building, the OpenRouter client, the API call with its log record, spend tracking across all logs, and a per-log summary. Shared by `spike.py`, `rate_scans.py` and later the agent. |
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
| `metrics_baseline.py` | none | Trains the metrics model on train and reports it on dev. |
| `fusion_baseline.py` | none | Combines logged vision ratings with the metrics model: vision decides 1 vs. not-1, metrics decide 2 vs. 3. |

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
