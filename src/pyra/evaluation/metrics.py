"""
Regression metrics for burned area (decision D10).

Why several metrics?
--------------------
Burned area is extremely skewed: the median fire burns about 7,800 ha, the
largest 39 million ha. One metric cannot describe that.

Primary (model selection), on the log scale, i.e. on relative errors:
    rmse_log, mae_log, r2_log
    An error of 0.69 in log units means "off by a factor of 2", whether the
    fire is 100 ha or 100,000 ha.

Easy to explain to a non-specialist:
    within_factor_2    share of predictions between half and double the truth
    within_factor_10   share between a tenth and ten times the truth

In hectares (reported, but dominated by a handful of giant fires):
    median_ae_ha, mae_ha, rmse_ha, r2_ha

All functions take burned areas in HECTARES; logs are computed here.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score


def regression_metrics(y_true_ha, y_pred_ha) -> dict[str, float]:
    """Compute every PYRA metric from true and predicted burned areas (hectares)."""
    y_true = np.asarray(y_true_ha, dtype=float)
    y_pred = np.asarray(y_pred_ha, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shapes differ: {y_true.shape} vs {y_pred.shape}")
    if (y_pred < 0).any() or (y_true < 0).any():
        raise ValueError("Burned areas cannot be negative")

    log_true, log_pred = np.log1p(y_true), np.log1p(y_pred)
    log_ratio = np.abs(log_pred - log_true)  # |log((1 + pred) / (1 + true))|

    return {
        "rmse_log": float(np.sqrt(mean_squared_error(log_true, log_pred))),
        "mae_log": float(mean_absolute_error(log_true, log_pred)),
        "r2_log": float(r2_score(log_true, log_pred)),
        "within_factor_2": float(np.mean(log_ratio <= np.log(2))),
        "within_factor_10": float(np.mean(log_ratio <= np.log(10))),
        "median_ae_ha": float(median_absolute_error(y_true, y_pred)),
        "mae_ha": float(mean_absolute_error(y_true, y_pred)),
        "rmse_ha": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2_ha": float(r2_score(y_true, y_pred)),
    }
