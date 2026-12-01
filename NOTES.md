# Project notes: MRI motion-rating agent (CSC 4700)

A running log of what was done, what was decided, and why. Newest entries go at the bottom of the decision log.

---

## Data and splits

- Dataset: MR-ART (OpenNeuro ds004173), T1-weighted 3D structural scans.
- Labels: `scores.tsv` holds one consensus expert score per scan (1 = clinically good, 2 = medium, 3 = bad / unusable for clinical diagnosis). There are no separate per-rater scores, so no inter-rater comparison is possible.
- 436 scored scans from 148 participants. Score counts: 129 / 109 / 198 (scores 1 / 2 / 3).
- The recording condition (standard / headmotion1 / headmotion2) does not reliably predict the expert score, so the condition is not used as a label.
- MRIQC image quality metrics come pre-computed in `group_T1w.tsv`. MRIQC does not need to be run.
- Participant-level split (all of a person's scans stay in one split), seed 42: 89 train / 30 dev / 29 test participants. Frozen in `splits.csv`.
  - Train: anything that learns from labels (metrics baseline, reference percentiles, any few-shot examples).
  - Dev: design decisions (model choice, prompt, display settings).
  - Test: used once at the end for reported results. Never used for tuning.

## Spike sample

- 10 dev participants (30 scans), chosen with seed 7 from dev participants that have all three runs:
  sub-010769, sub-012322, sub-261051, sub-407309, sub-567742, sub-581638, sub-584264, sub-754183, sub-914102, sub-988653
- Score counts in the spike: 10 / 6 / 14 (scores 1 / 2 / 3).
- The sample was not re-drawn to get a "nicer" distribution, to avoid cherry-picking.
- The other 20 dev participants are untouched by the spike and are reserved for checking any change made because of spike results.

## Rendering decisions (`render.py`)

- Scans reoriented to RAS with `nib.as_closest_canonical`. This reorders axes only; no resampling.
- Six slices per montage: axial at 50 / 60 / 70% of the inferior-superior axis, sagittal at 35 / 50 / 65% of the left-right axis. Chosen by eye on one dev participant.
- Justification for a few slices: MPRAGE is a 3D acquisition, so motion corrupts the whole volume rather than individual slices.
- Plain window: white = 99th intensity percentile of the scan (per-scan normalization).
- Boosted window: white = BOOST_FRACTION x the plain ceiling, so faint background artifacts become visible. Value used: 0.10 (the value in `render.py` when the v2 spike ran).
- PNG (lossless) rather than JPEG, so compression artifacts can't mimic or hide motion ringing.
- About 990 x 660 px per montage, roughly native resolution per panel.
- No titles or labels in images, so nothing reveals the answer.
- Voxel size check (`get_zooms()`): all 172 dev and test scans are 1 mm isotropic, 192 x 256 x 256 (checked 2026-11-30).

## Model selection

- The OpenRouter key is provided by the class; usage should be efficient.
- Strategy: start with the cheapest current vision model from each provider and move to a stronger model only if the cheap ones do poorly.
  - openai/gpt-6-luna ($0.10 / $0.50 per 1M tokens)
  - anthropic/claude-haiku-5.5 ($0.10 / $0.50)
  - google/gemini-3.5-flash-lite ($0.30 / $2.50; Google has no model at the $0.10 tier, so this is not an exact price match)
- Escalation rule, fixed before seeing spike results:
  - Pass = quadratic-weighted kappa >= 0.40 in at least one display condition (confirmed 2026-11-30).
  - Step 1: the three cheap models. If any passes, stop.
  - Step 2 (only if none pass): add google/gemini-3.8-flash.
  - Step 3 (only if Step 2 fails): add google/gemini-4-argon.
  - If Argon also fails, treat it as a task limitation, not a model-size problem, and move to the metrics-led design.
- Hard spending cap in `spike.py` (MAX_SPEND_USD = 2.00), counted across all runs from the log.

## Go / no-go criteria (written before results)

- Green: vision models separate scores 1 and 3 well above chance. Proceed with the full design.
- Yellow: vision is weak but the MRIQC metrics separate the levels. Metrics carry the decision; images are supporting context.
- Red: neither works. Rescope early and talk to the professor.

---

## Decision log

### 2026-10-15: v1 test run (6 calls, 1 scan)
- Scan: sub-010769 headmotion1 (expert score 3).
- Plain image: all three models scored 1. Plain + boosted: Luna and Haiku scored 2, Flash-Lite scored 1.
- Observations: with the boosted image, all three models described background banding or ghosting, but scored low because the anatomy still looked sharp. They saw the artifact but underrated it.
- Reasoning at "low": only Luna reasoned (~97 tokens); Haiku and Flash-Lite logged 0, so the comparison was uneven.
- Cost: $0.003 for 6 calls.

### 2026-10-15: v2 changes, made before the full spike
- Score definitions changed to MR-ART's clinical-usability scale (Narai et al. 2022): 1 = clinically good, 2 = medium, 3 = bad / unusable for clinical diagnosis. Source: dataset documentation, not the spike results.
- Reasoning effort raised from "low" to "high" for all models, so every model reasons and the comparison is even. Cost impact is negligible at these prices.
- MAX_TOKENS raised from 8000 to 16000 so reasoning can't crowd out the answer.
- Prompt ending changed to "Examine both the brain and the background carefully". This is borderline: partly motivated by the v1 observations, but it doesn't change how scores are assigned.
- Deliberately NOT added: any scoring rule written from the v1 errors (for example, "strong background artifacts mean a higher score"). If the full run shows consistent underrating, consider it for v3, tested on the 20 untouched dev participants.
- v2 results are logged separately in `outputs/spike/results_v2.jsonl`.

### 2026-10-15: v2 test run (6 calls, 1 scan)
- All three models now reason (mean reasoning tokens: Haiku 274, Flash-Lite 624, Luna ~293).
- Cost: $0.006 for 6 calls. Flash-Lite costs about 5x the others per call.

### 2026-10-15: v2 full spike results (30 scans, 180 calls, $0.17)
- Kappa (plain / plain+boosted): Haiku 0.05 / 0.55, Luna 0.26 / 0.47, Flash-Lite 0.42 / 0.37.
- All three pass the kappa >= 0.40 rule, so escalation stops at step 1. Go/no-go: GREEN.
- Haiku plain+boosted: all 14 expert-3 scans rated 2; 9/10 expert-1 scans rated 1. Correct ordering, compressed scale.
- Pattern across models: correct ranking, almost never uses score 3 (underrates). Problem is calibration, not perception.
- Boosted view raised kappa for Haiku (+0.50) and Luna (+0.21); Flash-Lite slightly lower (-0.05, noise).
- Flash-Lite cost ~5x the others with no gain.
- Decisions: default to plain+boosted; carry Haiku and Luna forward; address calibration via agent metrics
  and/or train-split reference examples, validated on the 20 untouched dev participants.
- Observed during the run: plain view almost always gave 1; boosted occasionally pushed expert-3 scans to 2.

### 2026-10-15: Metrics-only baseline (no API cost)
- Logistic regression (scaled, class_weight=balanced) on all 68 MRIQC metrics; trained on train, scored on dev.
- Full dev (86 scans): kappa 0.77, accuracy 0.66, good-vs-not 0.83. Never confused 1 with 3.
- Spike scans (30): kappa 0.66, accuracy 0.53, good-vs-not 0.73, 9/14 exact 3s.
- Train-split medians: CJV, CNR, SNR, EFC change mostly between scores 2 and 3; FWHM shows no signal;
  QI1 median is 0 for all scores.
- Finding: metrics separate severe (3) well but blur 1 vs 2 (consistent with Pennington experience).
  Haiku (boosted) is the mirror image: 27/30 on good-vs-not, but no exact 3s.
  The two signals are complementary, which supports the combined agent design.
- Caveat: baseline trained on 264 labeled scans; vision models were zero-shot.

### 2026-11-04: Status check, housekeeping, fixed-rule fusion baseline
- No project work between Oct 16 and Nov 3 (checked GitHub and the local repo).
- Working mode from here: goal-based sessions instead of a dated schedule. The goals for Nov 23 are a working end-to-end agent, a single test-set comparison against the metrics and fusion baselines, commented code, a README with run order, and slides.
- BOOST_FRACTION recorded as 0.10 (the committed value the v2 spike used).
- Refactor: the metrics model (`metrics_model.py`) and the agreement report (`evaluate.py`) moved into the package, so the metrics baseline, the fusion baseline and the agent all use the same model and the same metric definitions. Re-running `metrics_baseline.py` reproduced the Oct 15 dev predictions exactly.
- Fusion rule (fixed before any fusion results, from the Oct 15 complementarity finding): if the vision model says 1, keep 1; otherwise take whichever of 2 or 3 the metrics model finds more probable.
  - 2 vs. 3 comes from the existing three-class metrics model restricted to classes 2 and 3, so the fusion adds no new learned parameters.
  - Rejected: training a separate binary 2-vs-3 classifier on train. It would be a second model to explain and defend for a small expected difference.
- Fusion results on the 30 spike scans (dev; the rule was designed from these scans, so this is in-sample for the design and a small sample):
  - Haiku plain+boosted: vision alone kappa 0.55, metrics alone 0.66, fusion 0.80 (accuracy 0.70, good-vs-not 0.90).
  - Luna plain+boosted: vision alone 0.47, metrics alone 0.66, fusion 0.66.
  - Fusion with Haiku is the number the agent should beat. It still needs confirming on the 20 untouched dev participants and is reported for real only on test.

### 2026-11-04: Reusable vision rater (before any new API calls)
- The v2 prompt, answer schema, image/message building and the API call moved from `spike.py` into `src/mri_motion_agent/vision.py`, word for word. The prompt text is unchanged, so `prompt_version` stays "v2". `spike.py` and the new `scripts/rate_scans.py` both use it.
- Spend cap: the spike's $2 cap on its own log is replaced by a project-wide cap of $20 summed over every log in `outputs/` (Malek's acceptable range for the whole project is $20 to $50).
- `rate_scans.py` options: `--split`, `--exclude-spike`, `--model`, `--condition`, `--limit`, `--max-spend`, `--dry-run` (renders and saves the images, no API call). The test split requires `--allow-test`.
- Fixed: `spike.py`'s summary printed the cost table outside its `if`, which raised NameError when no costs were logged.
- Fusion confirmation plan: Haiku only, plain+boosted, on the 20 dev participants not used in the spike (56 scans, about $0.03). Luna or a stronger model is a separate, labeled comparison later.
- Success criterion, written before the run: fusion is confirmed if its quadratic-weighted kappa on those 56 scans is higher than the metrics model's kappa on the same scans. Both numbers get reported either way, with the small-sample caveat (20 participants).

### 2026-11-04: Fusion confirmation on the 20 untouched dev participants
- Run: Haiku, plain+boosted, prompt v2, 56 scans from 20 dev participants not used in the spike (expert counts 17 / 11 / 28).
- Vision alone: kappa 0.53, accuracy 0.41, good-vs-not 0.84. All 17 expert-1 scans rated 1, but 9 of 39 motion scans also rated 1 (7 expert-2, 2 expert-3).
- Metrics alone: kappa 0.82, accuracy 0.73, good-vs-not 0.88.
- Fusion: kappa 0.79, accuracy 0.75, good-vs-not 0.84.
- Pre-written criterion (fusion kappa > metrics kappa): NOT met. Fusion is not confirmed. The gap (0.03) is within noise at this sample size.
- The spike-scan advantage (0.80 vs. 0.66) came largely from metrics doing poorly on those 30 scans; it was in-sample for the rule's design.
- Decision: keep the fusion rule as pre-registered (no changes designed from these results) and report it in the final comparison. The metrics baseline is now the bar the agent must beat.
- Design lesson for the agent: the vision model is reliable for "clean" scans but misses some motion; it should not override metrics that clearly indicate motion.

---

### 2026-11-04: Stronger-model screen (rule set before the runs)
- Rule, set in chat before the first Sonnet call: on the dev scans, a stronger model replaces Haiku as the agent's default only if its kappa is at least Haiku + 0.10 (0.63); if several pass, highest kappa, and within 0.05 take the cheaper per scan.
- Models (verified live on OpenRouter Nov 4, all $2 / $10 per 1M tokens, 20x Haiku): anthropic/claude-sonnet-5.5, openai/gpt-6.1-sol, google/gemini-4-argon. Single-shot, prompt v2, plain+boosted, reasoning_effort high.
- Results on the 85 dev scans all four rated (compare_models.py; Argon has one scan with no successful call):
  - Haiku 5.5: kappa 0.53, acc 0.41, good-vs-not 0.86, 2/42 expert-3s rated 3, 2 one-three swaps, $0.0005/scan, ~318 reasoning tokens.
  - Sonnet 5.5: kappa 0.52, acc 0.47, good-vs-not 0.76, 10/42, 7 swaps, $0.0078/scan, 0 reasoning tokens (none with either reasoning_effort or OpenRouter's reasoning object; diagnostic in outputs/diagnostics).
  - GPT-6.1 Sol: kappa 0.38, acc 0.41, good-vs-not 0.68, 6/42, 13 swaps, $0.0081/scan, ~244 reasoning tokens.
  - Gemini 4 Argon: kappa 0.71, acc 0.62, good-vs-not 0.87, 20/42, 1 swap, $0.0145/scan, ~777 reasoning tokens. Consistent across subsets (spike 30: 0.66; untouched 55: 0.73).
- Only Argon passes. Decision: google/gemini-4-argon is the agent's default vision model; Haiku stays as the cheap reference.
- Same list price did not mean same quality: Sonnet and Sol did not beat Haiku.
- Exploratory only (rule not pre-registered with Argon; dev already used for design): fusion with Argon kappa 0.79 vs metrics 0.76 on 85 scans.
- Spend after the screen: about $2.80 of the $20 cap.

### 2026-11-04: Agent v1 design and success criteria (before any agent run)
- Model: google/gemini-4-argon. Prompt version agent-v1: the v2 scale wording, a description of each tool, and metric definitions from the MRIQC documentation ("IQMs for structural images"). No rules derived from dev errors.
- Inputs: both display images in the first message. Tools: get_iqms (8 MRIQC metrics), compare_to_reference (percent of train scans rated 1, 2 and 3 below this scan's value, plus their medians), get_metrics_model_estimate (train-fitted metrics model probabilities), submit_rating (structured final answer). Tools are built per scan and hold only that scan's numbers; the reference is the train split.
- Verifier: cited metric values must match the scan's values; a 2 or 3 must cite at least one metric. One retry; on the final (6th) turn the answer is kept and its problems logged.
- Rejected: images behind a tool (more turns, and images inside tool results are handled inconsistently across providers); forcing submit_rating through tool_choice (some providers reject it while reasoning is on).
- Success criteria (approved by Malek): on all dev scans, agent kappa >= the metrics model's kappa on the same scans (0.77 on full dev), and no more 1<->3 swaps than the metrics model (0). Reported either way: accuracy, good-vs-not, cost per scan, mean turns, verifier problems, agreement with the metrics model.
- Caveat: all dev participants have informed earlier design choices; the single test run is the only clean check.
- Run plan: --dry-run, --limit 1, --limit 5, then all dev. Expected about $0.03-0.05 per scan.

### 2026-11-05: Agent v1 dev results (Argon, agent-v1, all 86 dev scans)
- Success criteria (written 2026-11-04): agent kappa >= metrics kappa on the same scans, and no more 1<->3 swaps. BOTH MET: kappa 0.81 vs 0.77; swaps 0 vs 0.
- Agent: accuracy 0.73, good-vs-not 0.85, 33/42 expert-3s rated 3. Metrics model: 0.66, 0.83, 31/42.
- Paired participant bootstrap (2,000): agent - metrics kappa +0.05, 95% interval [-0.004, 0.117], agent ahead in 96% of resamples. Small sample (30 participants).
- By subset: spike 30 agent 0.79 vs metrics 0.66; untouched 56 agent 0.83 vs metrics 0.82. Most of the edge is on the spike scans, where metrics were weak.
- Agrees with metrics model on 88% of scans; on the 10 disagreements the agent was right 8 times, the metrics model 2.
- Same 85 scans: agent 0.81 vs Argon single-shot 0.71 vs metrics 0.76.
- Always 2 turns and all three data tools; verifier never triggered. $0.0286/scan, $2.46 total. 44 connection errors (no cost), all retried successfully.
- Decision: agent v1 is frozen for the test run.
- Caveat: dev has informed every design choice; the single test run is the only clean check.

### 2026-11-30: Test-run plan (written before any test call)
- Agent v1 is frozen (gemini-4-argon, agent-v1). No changes after this entry.
- Rate all 86 test scans once with: metrics model, Haiku single-shot (plain+boosted, v2), fusion (pre-registered rule), Argon single-shot, agent v1.
- Primary claim: agent kappa >= metrics kappa and 1<->3 swaps <= metrics, on test. Reported either way.
- Also report accuracy, good-vs-not, expert-3s rated 3, cost/scan, and a paired participant bootstrap (2,000) for agent - metrics.
- Expected cost ~$3.8 (project ~$9 of $20). Model IDs and run dates recorded with results.

### 2026-11-30: Final report, demo and README (patch 06; before looking at any test result)
- `scripts/final_report.py`: all five systems scored with `agreement_metrics()` on the scans every one rated; the success-criteria check on every scan the agent rated; paired participant bootstrap (2,000, seed 42); overrides; kappa by acquisition (and spike vs. untouched on dev); figures in `outputs/final/`. Checks that the metrics model it fits gives the same score the agent's tool reported on every scan.
- Built and checked on dev only. It reproduces the Nov 5 numbers: agent 0.81 vs metrics 0.77 (86 scans), swaps 0 vs 0, same 10 overrides (agent right 8); 0.81 / 0.71 / 0.76 for agent / Argon single-shot / metrics on the 85 scans all systems rated; spike subset 0.79 vs 0.66.
- Bootstrap with seed 42: +0.049, 95% interval [-0.006, +0.109], agent ahead in 95% of resamples. Nov 5 gave [-0.004, +0.117] and 96% with an unrecorded seed; same conclusion. The test bootstrap uses seed 42.
- The untouched subset in the report has 55 scans, not 56: one dev scan has no Argon single-shot rating, and the subset table uses the scans every system rated.
- `scripts/demo.py`: replays a logged agent run (images and tool answers recomputed from the data, so no API call) or runs one scan live into `outputs/demo/`, never into the results logs.
- Shared `results.py` (log reading, label check, fusion rule) now used by `compare_models.py` and `fusion_baseline.py`; both reproduce their earlier output byte for byte.
- Spike pass bar: kappa >= 0.40 confirmed as the bar that was set before the spike and applied to it.
- Voxel size: all 172 dev and test scans are 1.0 x 1.0 x 1.0 mm, 192 x 256 x 256 voxels.
- README rewritten: setup, data download, run order, every command-line option, demo, outputs, model IDs, prices and run dates.

### 2026-12-01: Test results (the single run of all five systems, per the 2026-11-30 plan)
- Runs: Haiku single-shot Nov 30; agent v1 Nov 30 to Dec 1; Argon single-shot Dec 1. Every system rated all 86 test scans (29 participants); no errors, no duplicates. The agent run was stopped and resumed twice (leaving class; one API call hung) and Argon single-shot once (the Mac slept); resuming retried only unlogged scans. Models anthropic/claude-haiku-5.5 and google/gemini-4-argon, prices unchanged since Nov 4.
- Results (86 scans; kappa, accuracy, good-vs-not, expert-3s rated 3, 1<->3 swaps, cost/scan):
  - Metrics model: 0.77, 0.72, 0.84, 29/35, 1, $0
  - Haiku single-shot: 0.52, 0.43, 0.81, 1/35, 1, $0.0005
  - Fusion (Haiku + metrics): 0.79, 0.72, 0.81, 28/35, 1, $0.0005
  - Argon single-shot: 0.72, 0.70, 0.86, 20/35, 2, $0.0146
  - Agent v1: 0.82, 0.79, 0.90, 31/35, 1, $0.0310
- Pre-registered claim (2026-11-04): BOTH MET on test. Kappa 0.82 vs metrics 0.77; swaps 1 vs 1. Same direction and size as dev (0.81 vs 0.77).
- Paired participant bootstrap (2,000, seed 42): agent - metrics kappa +0.044, 95% interval [-0.020, +0.121], agent ahead in 91% of resamples. The interval includes 0: consistent with dev, not conclusive at 29 participants.
- The tools add over the same model: agent 0.82 vs Argon single-shot 0.72 (dev: 0.81 vs 0.71).
- Overrides: the agent agreed with the metrics model on 81% of scans; on the 16 overrides it was right 11 times, the metrics model 5. Of the agent's 5 wrong overrides, 4 rated a scan more severe than the expert.
- Most of the gain is in the middle score: expert-2 scans rated 2, agent 18/26 vs metrics 14/26.
- Kappa by acquisition (about 29 scans each, so noisy, and kappa is low inside a condition because the scores vary less): standard agent 0.31 vs metrics -0.01; headmotion2 0.42 vs 0.09; headmotion1 0.56 vs 0.66.
- Fusion 0.79 vs metrics 0.77 on test, after failing its dev confirmation (0.79 vs 0.82): a small difference that does not point one way.
- Agent behavior matched dev: always 2 turns and all three data tools; the verifier never triggered; mean 1,304 reasoning tokens.
- Cost: test run $3.98 (agent $2.67, Argon single-shot $1.26, Haiku $0.05). Project total $9.24 of the $20 cap.
- Infrastructure issue: the OpenAI client has no request timeout, so the SDK default (10 minutes, 2 retries) let one hung call stall a run for ~30 minutes. Logging each scan as it finishes made every stop free to resume. Future fix: set a timeout on the client.

## Open items

Not done, cut for time on 2026-11-30 (future work):
- Agent without the metrics-model estimate tool, to test how much it relies on that number.
- Agent with Haiku, to test whether the harness helps a weak model.
- Reasoning effort as an ablation on Argon; run-to-run consistency on a subset.
- An open-weight model for a local lab version (Qwen3 VL, Gemma 4), so scans need not leave the lab.

Answered: plain vs. plain + boosted (the boosted view helped 2 of 3 models in the Oct 15 spike; Haiku 0.05 -> 0.55).
