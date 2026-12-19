"""
A "confusion matrix" for a regression model, using fire-size classes.

Why this module exists
----------------------
A confusion matrix counts, for each TRUE class, how often each class was
PREDICTED. It belongs to classification; PYRA predicts a number. To get the
same kind of picture we group burned areas into size classes and compare the
class of the prediction with the class of the real fire.

The class limits are the dataset's own area thresholds (the ones the
`severity` rule uses): 1,000 / 10,000 / 50,000 ha.

What to look for: a good model puts most counts on the diagonal. A model that
only knows "typical size" puts almost everything in one or two columns.
"""

import numpy as np
import pandas as pd

SIZE_LIMITS_HA = [1_000, 10_000, 50_000]
SIZE_CLASSES = ["Small (< 1,000 ha)", "Medium (1,000–10,000 ha)", "Large (10,000–50,000 ha)",
                "Very large (> 50,000 ha)"]


def size_class(area_ha) -> np.ndarray:
    """Class index 0–3 for each area."""
    return np.digitize(np.asarray(area_ha, dtype=float), SIZE_LIMITS_HA)


def size_confusion(y_true_ha, y_pred_ha) -> pd.DataFrame:
    """Counts: rows = actual class, columns = predicted class."""
    actual, predicted = size_class(y_true_ha), size_class(y_pred_ha)
    counts = np.zeros((len(SIZE_CLASSES), len(SIZE_CLASSES)), dtype=int)
    np.add.at(counts, (actual, predicted), 1)
    return pd.DataFrame(counts, index=pd.Index(SIZE_CLASSES, name="actual"),
                        columns=pd.Index(SIZE_CLASSES, name="predicted"))


def class_summary(confusion: pd.DataFrame) -> dict[str, float]:
    """Share of fires whose size class was predicted exactly, or within one class."""
    counts = confusion.to_numpy()
    total = counts.sum()
    distance = np.abs(np.subtract.outer(np.arange(len(counts)), np.arange(len(counts))))
    return {
        "exact_class_rate": float(np.trace(counts) / total),
        "within_one_class_rate": float(counts[distance <= 1].sum() / total),
        "classes_ever_predicted": int((counts.sum(axis=0) > 0).sum()),
    }


def confusion_markdown(confusion: pd.DataFrame) -> str:
    """Counts with row percentages, as a Markdown table."""
    short = ["Small", "Medium", "Large", "Very large"]
    shares = confusion.div(confusion.sum(axis=1).replace(0, 1), axis=0)
    lines = ["| actual ↓ / predicted → | " + " | ".join(short) + " | total |",
             "|---|" + "---:|" * (len(short) + 1)]
    for i, label in enumerate(confusion.index):
        cells = [f"{confusion.iat[i, j]:,} ({shares.iat[i, j]:.0%})" for j in range(len(short))]
        lines.append(f"| **{label}** | " + " | ".join(cells) + f" | {confusion.iloc[i].sum():,} |")
    return "\n".join(lines)
