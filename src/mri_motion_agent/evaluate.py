"""Agreement numbers used for every system compared in this project.

Keeping one report function means the metrics baseline, the fusion baseline and the
agent are all scored with exactly the same definitions.
"""
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def agreement_report(name: str, expert: pd.Series, predicted: pd.Series) -> None:
    """Print a confusion table and agreement numbers between expert and predicted scores."""
    print(f"\n=== {name} | {len(expert)} scans ===")
    # Rows are the expert's score, columns the prediction; the diagonal is exact agreement.
    print(pd.crosstab(expert, predicted, rownames=["expert"], colnames=["predicted"]))

    accuracy = (expert == predicted).mean()
    # Quadratic weighting penalizes a 1-vs-3 miss four times as much as a 1-vs-2 miss,
    # which suits an ordered scale like this one.
    kappa = cohen_kappa_score(expert, predicted, weights="quadratic")
    # Do both agree on "clinically good (1)" vs. "not good (2 or 3)"?
    good_vs_not = ((expert == 1) == (predicted == 1)).mean()
    mean_by_expert = predicted.groupby(expert).mean().round(2).to_dict()

    print(f"accuracy {accuracy:.2f} | quadratic-weighted kappa {kappa:.2f} | "
          f"good-vs-not agreement {good_vs_not:.2f}")
    print(f"mean predicted score by expert score: {mean_by_expert}")
