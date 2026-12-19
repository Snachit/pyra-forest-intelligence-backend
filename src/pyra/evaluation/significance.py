"""
Is a model REALLY better than another, or just lucky on these particular events?

Why this module exists
----------------------
On the validation years, Ridge scored rmse_log 2.038 and the best baseline
2.039. A difference of 0.001 could easily be noise: with slightly different
events, the order could flip. A bootstrap measures that uncertainty.

How it works (cluster bootstrap)
--------------------------------
1. Compute each event's squared log error for both models.
2. Many times (2,000): draw region-years WITH replacement and recompute the
   difference  rmse_log(model) − rmse_log(reference)  on the drawn ones.
   We resample whole region-years, not single events, because fires in the
   same region and year share conditions: they are not independent, and
   treating them as independent would make the interval too narrow.
3. The 2.5 % and 97.5 % percentiles of those differences form a 95 %
   confidence interval.

Reading it: difference < 0 means the model is better. The model is only
"significantly better" if the WHOLE interval is below 0.
"""

import numpy as np
import pandas as pd

from pyra import config


def bootstrap_rmse_log_difference(
    y_true_ha, pred_model_ha, pred_reference_ha, groups,
    n_resamples: int = 2000, seed: int = config.RANDOM_SEED,
) -> dict[str, float]:
    """
    Cluster-bootstrap 95 % interval of rmse_log(model) − rmse_log(reference).

    Args:
        groups: one label per event (e.g. "region|year"); clusters are resampled whole.
    """
    log_true = np.log1p(np.asarray(y_true_ha, dtype=float))
    errors = pd.DataFrame({
        "group": np.asarray(groups),
        "se_model": (np.log1p(np.asarray(pred_model_ha, dtype=float)) - log_true) ** 2,
        "se_reference": (np.log1p(np.asarray(pred_reference_ha, dtype=float)) - log_true) ** 2,
    })
    # Per-cluster totals: resampling clusters then only needs sums.
    per_group = errors.groupby("group").agg(se_model=("se_model", "sum"),
                                            se_reference=("se_reference", "sum"),
                                            n=("se_model", "size"))
    se_model, se_reference, counts = (per_group[c].to_numpy() for c in ("se_model", "se_reference", "n"))

    def difference(index) -> np.ndarray:
        n = counts[index].sum(axis=-1)
        return np.sqrt(se_model[index].sum(axis=-1) / n) - np.sqrt(se_reference[index].sum(axis=-1) / n)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(per_group), size=(n_resamples, len(per_group)))
    resampled = difference(draws)
    observed = float(difference(np.arange(len(per_group))))

    return {
        "difference": observed,
        "ci_low": float(np.percentile(resampled, 2.5)),
        "ci_high": float(np.percentile(resampled, 97.5)),
        "share_model_better": float(np.mean(resampled < 0)),
        "clusters": int(len(per_group)),
    }


def region_year_groups(df: pd.DataFrame) -> pd.Series:
    """Cluster label for each event: its region and year."""
    return df["region_id"].astype(str) + "|" + df["year"].astype(str)
