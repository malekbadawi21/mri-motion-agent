"""Agreement numbers used for every system compared in this project.

Keeping one definition of each number means the metrics baseline, the fusion baseline,
the model comparison and the agent are all scored exactly the same way.
"""
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def agreement_metrics(expert: pd.Series, predicted: pd.Series) -> dict:
    """Return the agreement numbers between expert and predicted scores as a dict."""
    return {
        "scans": len(expert),
        # Quadratic weighting penalizes a 1-vs-3 miss four times as much as a 1-vs-2 miss,
        # which suits an ordered scale like this one.
        "kappa": cohen_kappa_score(expert, predicted, weights="quadratic"),
        "accuracy": (expert == predicted).mean(),
        # Do both agree on "clinically good (1)" vs. "not good (2 or 3)"?
        "good_vs_not": ((expert == 1) == (predicted == 1)).mean(),
        # How many of the expert's 3s the system also called 3.
        "threes_found": int(((expert == 3) & (predicted == 3)).sum()),
        "expert_threes": int((expert == 3).sum()),
        # Two-level misses (1 called 3, or 3 called 1), the errors quadratic kappa punishes most.
        "one_three_swaps": int(((expert - predicted).abs() == 2).sum()),
    }


def agreement_report(name: str, expert: pd.Series, predicted: pd.Series) -> None:
    """Print a confusion table and agreement numbers between expert and predicted scores."""
    print(f"\n=== {name} | {len(expert)} scans ===")
    # Rows are the expert's score, columns the prediction; the diagonal is exact agreement.
    print(pd.crosstab(expert, predicted, rownames=["expert"], colnames=["predicted"]))

    m = agreement_metrics(expert, predicted)
    mean_by_expert = predicted.groupby(expert).mean().round(2).to_dict()
    print(f"accuracy {m['accuracy']:.2f} | quadratic-weighted kappa {m['kappa']:.2f} | "
          f"good-vs-not agreement {m['good_vs_not']:.2f}")
    print(f"mean predicted score by expert score: {mean_by_expert}")
