"""Final results: every system scored the same way on one split, from the logs. No API calls.

The five systems in the test-run plan (NOTES.md, 2026-11-30):
  metrics   logistic regression on 68 MRIQC metrics, fitted on the train split
  haiku     Haiku single-shot (plain+boosted images, prompt v2)
  fusion    the pre-registered rule: Haiku decides 1 vs. not-1, the metrics model decides 2 vs. 3
  argon     Argon single-shot (plain+boosted images, prompt v2)
  agent     agent v1 (Argon with the metric tools and the verifier)

Prints, in order:
  1. one comparison table on the scans every system rated, so all rows are directly comparable
  2. the pre-registered success criteria: agent vs. metrics model on the scans both rated
  3. a paired participant bootstrap of agent kappa minus metrics kappa
  4. every scan where the agent overrode the metrics model, and who was right
  5. kappa by recording condition (and spike vs. untouched participants on dev)
and saves the tables, a JSON summary and two slide figures to outputs/final/.

Run with: uv run scripts/final_report.py --split dev
          uv run scripts/final_report.py --split test
"""
import argparse
import json
from datetime import date

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import cohen_kappa_score

from mri_motion_agent.agent import AGENT_PROMPT_VERSION
from mri_motion_agent.data import SPIKE_SUBJECTS
from mri_motion_agent.evaluate import agreement_metrics, agreement_report
from mri_motion_agent.metrics_model import fit_metrics_model, load_labeled_scans
from mri_motion_agent.results import fuse, load_agent_ratings, load_vision_ratings, with_dataset_labels
from mri_motion_agent.vision import OUTPUTS_DIR, PROMPT_VERSION

VISION_BASELINE = "anthropic/claude-haiku-5.5"  # the vision half of the pre-registered fusion
AGENT_MODEL = "google/gemini-4-argon"           # the agent's model, also rated single-shot
CONDITION = "plain+boosted"
SYSTEMS = {
    "metrics": "Metrics model",
    "haiku": "Haiku single-shot",
    "fusion": "Fusion (Haiku + metrics)",
    "argon": "Argon single-shot",
    "agent": "Agent v1 (Argon + tools)",
}
OUT_DIR = OUTPUTS_DIR / "final"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev",
                        help="Which split's logs to report.")
    parser.add_argument("--resamples", type=int, default=2000,
                        help="Bootstrap resamples (2,000 in the test-run plan).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the bootstrap, so the interval is reproducible.")
    return parser.parse_args()


def one_per_scan(ratings: pd.DataFrame, name: str) -> pd.DataFrame:
    """Stop if a system rated any scan twice: its score for that scan would be ambiguous."""
    if ratings["bids_name"].duplicated().any():
        raise RuntimeError(f"{name} has more than one successful rating for some scans; check the logs.")
    return ratings


def build_scan_table(split: str) -> tuple[pd.DataFrame, dict]:
    """One row per scan in the split: the expert score and each system's score and cost.

    A system that has not rated a scan gets an empty cell (NaN) there. Also returns, per
    logged system, the model ID and the dates its ratings were made.
    """
    df, feature_cols = load_labeled_scans()
    metrics_model = fit_metrics_model(df[df["split"] == "train"], feature_cols)
    scans = df[df["split"] == split].copy()

    proba = metrics_model.predict_proba(scans[feature_cols])
    classes = list(metrics_model.classes_)
    scans["p2"] = proba[:, classes.index(2)]
    scans["p3"] = proba[:, classes.index(3)]
    scans["metrics"] = metrics_model.predict(scans[feature_cols])
    table = scans[["bids_name", "subject", "acquisition", "score", "metrics", "p2", "p3"]].rename(
        columns={"score": "expert"})
    table["metrics_cost"] = 0.0

    runs = {}
    vision = with_dataset_labels(load_vision_ratings(CONDITION, PROMPT_VERSION))
    vision = vision[vision["split"] == split]
    agent_log = OUTPUTS_DIR / "agent" / f"{split}_{AGENT_MODEL.split('/')[-1]}_{AGENT_PROMPT_VERSION}.jsonl"
    agent = load_agent_ratings(agent_log)
    if not agent.empty:
        agent = with_dataset_labels(agent)

    for key, ratings in (("haiku", vision[vision["model"] == VISION_BASELINE]),
                         ("argon", vision[vision["model"] == AGENT_MODEL]),
                         ("agent", agent)):
        one_per_scan(ratings, SYSTEMS[key])
        if not ratings.empty:
            dates = pd.to_datetime(ratings["timestamp"], format="ISO8601").dt.date
            runs[key] = {"model": ratings["model"].iloc[0], "first": str(dates.min()), "last": str(dates.max())}
        columns = {"score": key, "cost": f"{key}_cost"}
        if key == "agent":
            columns["metrics_model_score"] = "agent_saw_metrics"
        table = table.merge(ratings[["bids_name", *columns]].rename(columns=columns),
                            on="bids_name", how="left", validate="one_to_one")

    # The agent's tool reported the metrics model's estimate. If it disagrees with the model
    # fitted here, the two are not the same model and the comparison would be meaningless.
    checked = table.dropna(subset=["agent_saw_metrics"])
    if (checked["agent_saw_metrics"] != checked["metrics"]).any():
        raise RuntimeError("The metrics model here differs from the one the agent's tool used.")

    has_haiku = table["haiku"].notna()
    table["fusion"] = np.where(has_haiku, fuse(table["haiku"].fillna(1), table["p2"], table["p3"]), np.nan)
    table["fusion_cost"] = table["haiku_cost"]  # fusion's only API cost is the Haiku call
    return table.drop(columns=["agent_saw_metrics"]), runs


def safe_kappa(expert, predicted) -> float:
    """Quadratic-weighted kappa, or NaN when the experts used only one score (kappa is undefined)."""
    if pd.Series(expert).nunique() < 2:
        return np.nan
    return cohen_kappa_score(expert, predicted, weights="quadratic")


def compare_systems(table: pd.DataFrame, present: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agreement numbers and cost for every present system, on the scans all of them rated."""
    common = table.dropna(subset=present)
    rows = []
    for key in present:
        m = agreement_metrics(common["expert"], common[key].astype(int))
        rows.append({"system": SYSTEMS[key], **m,
                     "cost_per_scan": common[f"{key}_cost"].mean(),
                     "total_cost": common[f"{key}_cost"].sum()})
    return pd.DataFrame(rows).set_index("system"), common


def participant_bootstrap(scans: pd.DataFrame, a: str, b: str, resamples: int, seed: int) -> np.ndarray:
    """Kappa of system a minus kappa of system b, recomputed on resampled participants.

    Whole participants are drawn with replacement, all of their scans together, because one
    person's three scans are not independent of each other.
    """
    rng = np.random.default_rng(seed)
    rows_of = scans.groupby("subject").indices  # participant -> row positions of their scans
    subjects = np.array(list(rows_of))
    expert = scans["expert"].to_numpy()
    pred_a = scans[a].astype(int).to_numpy()
    pred_b = scans[b].astype(int).to_numpy()
    diffs = np.empty(resamples)
    for i in range(resamples):
        picked = rng.choice(subjects, size=len(subjects), replace=True)
        idx = np.concatenate([rows_of[s] for s in picked])
        diffs[i] = safe_kappa(expert[idx], pred_a[idx]) - safe_kappa(expert[idx], pred_b[idx])
    return diffs


def subset_kappas(common: pd.DataFrame, present: list[str], split: str) -> pd.DataFrame:
    """Kappa of every system within each recording condition (and, on dev, spike vs. untouched)."""
    groups = {f"acquisition: {acq}": g for acq, g in common.groupby("acquisition")}
    if split == "dev":
        in_spike = common["subject"].isin(SPIKE_SUBJECTS)
        groups["spike participants"] = common[in_spike]
        groups["untouched participants"] = common[~in_spike]
    rows = []
    for name, g in groups.items():
        rows.append({"subset": name, "scans": len(g),
                     **{SYSTEMS[k]: safe_kappa(g["expert"], g[k].astype(int)) for k in present}})
    return pd.DataFrame(rows).set_index("subset")


def kappa_figure(systems: pd.DataFrame, split: str, path) -> None:
    """Horizontal bars of kappa per system, the agent in color and the comparisons in gray."""
    fig = Figure(figsize=(8, 3.6), dpi=200)
    ax = fig.subplots()
    names = list(systems.index)[::-1]  # matplotlib draws the first bar at the bottom
    values = systems["kappa"].to_numpy()[::-1]
    colors = ["#257de0" if n == SYSTEMS["agent"] else "#b8b8b8" for n in names]
    ax.barh(names, values, color=colors, height=0.6)
    for y, v in enumerate(values):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=10, color="#191919")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Quadratic-weighted kappa vs. expert ratings", color="#666666")
    ax.set_title(f"{split.capitalize()} split, {int(systems['scans'].iloc[0])} scans rated by every system",
                 loc="left", fontsize=11, color="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    fig.tight_layout()
    fig.savefig(path)


def confusion_figure(pair: pd.DataFrame, split: str, path) -> None:
    """Expert-vs-predicted count tables for the metrics model and the agent, side by side."""
    fig = Figure(figsize=(8, 3.8), dpi=200)
    axes = fig.subplots(1, 2)
    tables = {key: pd.crosstab(pair["expert"], pair[key].astype(int)).reindex(
        index=[1, 2, 3], columns=[1, 2, 3], fill_value=0) for key in ("metrics", "agent")}
    top = max(t.to_numpy().max() for t in tables.values())  # one color scale for both panels
    for ax, (key, counts) in zip(axes, tables.items()):
        ax.imshow(counts.to_numpy(), cmap="Blues", vmin=0, vmax=top)
        for i in range(3):
            for j in range(3):
                n = counts.iat[i, j]
                ax.text(j, i, str(n), ha="center", va="center", fontsize=11,
                        color="white" if n > top * 0.65 else "#191919")
        ax.set_xticks(range(3), ["1", "2", "3"])
        ax.set_yticks(range(3), ["1", "2", "3"])
        ax.set_xlabel("Predicted score", color="#666666")
        ax.set_ylabel("Expert score", color="#666666")
        ax.set_title(SYSTEMS[key], fontsize=11, color="#191919")
    fig.suptitle(f"{split.capitalize()} split, {len(pair)} scans", fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    args = parse_args()
    table, runs = build_scan_table(args.split)

    present = [key for key in SYSTEMS if table[key].notna().any()]
    for key in SYSTEMS:
        if key not in present:
            print(f"No {args.split} ratings yet for {SYSTEMS[key]}; left out.")
    print(f"\n{len(table)} {args.split} scans from {table['subject'].nunique()} participants.")
    for key, run in runs.items():
        print(f"  {SYSTEMS[key]}: {run['model']}, rated {run['first']} to {run['last']}, "
              f"{table[key].notna().sum()} scans")

    # 1. Every system on exactly the same scans.
    systems, common = compare_systems(table, present)
    left_out = len(table) - len(common)
    print(f"\n1. All systems on the {len(common)} scans every one of them rated"
          + (f" ({left_out} left out because some system has no rating for them)." if left_out else "."))
    shown = systems.copy()
    shown["threes_found"] = shown["threes_found"].astype(str) + " / " + shown["expert_threes"].astype(str)
    print(shown.drop(columns=["scans", "expert_threes"]).round(
        {"kappa": 2, "accuracy": 2, "good_vs_not": 2, "cost_per_scan": 4, "total_cost": 2}).to_string())

    summary = {"split": args.split, "made": str(date.today()), "runs": runs,
               "scans_in_split": len(table), "scans_all_systems": len(common)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kappa_figure(systems, args.split, OUT_DIR / f"{args.split}_kappa.png")

    if "agent" in present:
        # 2. The pre-registered claim, on every scan the agent rated (the metrics model rates all).
        pair = table.dropna(subset=["agent"])
        agreement_report("Agent v1", pair["expert"], pair["agent"].astype(int))
        agreement_report("Metrics model on the same scans", pair["expert"], pair["metrics"].astype(int))
        agent = agreement_metrics(pair["expert"], pair["agent"].astype(int))
        metrics = agreement_metrics(pair["expert"], pair["metrics"].astype(int))
        kappa_met = agent["kappa"] >= metrics["kappa"]
        swaps_met = agent["one_three_swaps"] <= metrics["one_three_swaps"]
        print(f"\n2. Success criteria (written 2026-11-04) on {len(pair)} scans:")
        print(f"  kappa {agent['kappa']:.2f} vs metrics {metrics['kappa']:.2f} -> {'met' if kappa_met else 'NOT met'}")
        print(f"  1<->3 swaps {agent['one_three_swaps']} vs metrics {metrics['one_three_swaps']} -> "
              f"{'met' if swaps_met else 'NOT met'}")

        # 3. How sure can we be about the kappa difference, given only ~30 participants?
        diffs = participant_bootstrap(pair, "agent", "metrics", args.resamples, args.seed)
        low, high = np.nanpercentile(diffs, [2.5, 97.5])
        ahead = float(np.mean(diffs[~np.isnan(diffs)] > 0))
        print(f"\n3. Paired participant bootstrap ({args.resamples:,} resamples, seed {args.seed}, "
              f"{pair['subject'].nunique()} participants):")
        print(f"  agent - metrics kappa {agent['kappa'] - metrics['kappa']:+.3f}, "
              f"95% interval [{low:+.3f}, {high:+.3f}], agent ahead in {ahead:.0%} of resamples")

        # 4. The agent's own decisions: where it did not simply repeat the metrics model.
        overrides = pair[pair["agent"] != pair["metrics"]]
        agent_right = int((overrides["agent"] == overrides["expert"]).sum())
        metrics_right = int((overrides["metrics"] == overrides["expert"]).sum())
        print(f"\n4. Agent agrees with the metrics model on {1 - len(overrides) / len(pair):.0%} of scans. "
              f"On the {len(overrides)} overrides: agent right {agent_right}, metrics model right "
              f"{metrics_right}, neither {len(overrides) - agent_right - metrics_right}.")
        if len(overrides):
            print(overrides[["bids_name", "expert", "metrics", "agent"]].astype(
                {"metrics": int, "agent": int}).to_string(index=False))

        summary["criteria"] = {"scans": len(pair), "agent": agent, "metrics": metrics,
                               "kappa_met": bool(kappa_met), "swaps_met": bool(swaps_met)}
        summary["bootstrap"] = {"resamples": args.resamples, "seed": args.seed,
                                "difference": agent["kappa"] - metrics["kappa"],
                                "interval_95": [low, high], "share_agent_ahead": ahead}
        summary["overrides"] = {"count": len(overrides), "agent_right": agent_right,
                                "metrics_right": metrics_right}
        confusion_figure(pair, args.split, OUT_DIR / f"{args.split}_confusion.png")

    # 5. Where the differences come from.
    subsets = subset_kappas(common, present, args.split)
    print("\n5. Kappa by subset (same scans as table 1; n/a = the experts used only one score there):")
    print(subsets.round(2).fillna("n/a").to_string())

    table.to_csv(OUT_DIR / f"{args.split}_per_scan.csv", index=False)
    systems.to_csv(OUT_DIR / f"{args.split}_systems.csv")
    subsets.to_csv(OUT_DIR / f"{args.split}_subsets.csv")
    (OUT_DIR / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nSaved tables, summary and figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
