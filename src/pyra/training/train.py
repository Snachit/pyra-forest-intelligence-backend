"""
Step 5 use case: tune, compare and select a model, then save it with its model card.

    .venv/bin/python -m pyra.training.train

1. TUNE   each candidate with grid search on the 5 expanding-window folds
          inside the training years (2001-2020). Score = rmse on the log scale.
2. COMPARE the tuned candidates and the baselines on the validation years
          (2021-2022), which no candidate has seen.
3. SELECT the candidate with the lowest validation rmse_log, and record
          honestly whether it beats the best baseline.
4. REFIT  the selected configuration on 2001-2022 (more and more recent data)
          and save it with its model card.

The test years (2023-2026) are NOT used here; step 6 evaluates the saved model on them once.
Outputs: models/pyra_v1.joblib, models/pyra_v1.model_card.json, reports/model_selection.md
"""

import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV

from pyra import __version__, config
from pyra.domain import feature_policy
from pyra.evaluation.metrics import regression_metrics
from pyra.evaluation.report import markdown_table
from pyra.evaluation.significance import bootstrap_rmse_log_difference, region_year_groups
from pyra.features.preprocessing import CATEGORICAL_INPUTS
from pyra.persistence.model_store import DEFAULT_VERSION, save_model
from pyra.training.dataset import load_modelling_dataset
from pyra.training.models import Candidate, build_model, candidate_models
from pyra.training.run_baselines import baseline_models
from pyra.training.split import DataSplit, chronological_split, expanding_window_folds

REPORT_PATH = config.REPORTS_DIR / "model_selection.md"


def rmse_log(y_true_ha, y_pred_ha) -> float:
    """Root mean squared error on the log1p scale (the selection metric)."""
    return float(np.sqrt(np.mean((np.log1p(y_true_ha) - np.log1p(y_pred_ha)) ** 2)))


RMSE_LOG_SCORER = make_scorer(rmse_log, greater_is_better=False)


# --------------------------------------------------------------------------- #
# 1. Tune
# --------------------------------------------------------------------------- #
def tune(candidate: Candidate, train: pd.DataFrame, inputs: list[str]) -> GridSearchCV:
    """Grid search on expanding-window folds; refits the best configuration on all training years."""
    search = GridSearchCV(
        estimator=build_model(candidate, inputs),
        param_grid=candidate.search_grid(),
        scoring=RMSE_LOG_SCORER,
        cv=expanding_window_folds(train["year"]),
        n_jobs=-1,
        refit=True,
        return_train_score=True,   # training error too, to diagnose over/underfitting
    )
    return search.fit(train[inputs], train[config.TARGET_COLUMN])


# --------------------------------------------------------------------------- #
# 2. Compare
# --------------------------------------------------------------------------- #
def compare(searches: dict[str, GridSearchCV], split: DataSplit, inputs: list[str]) -> pd.DataFrame:
    """
    Validation metrics of every tuned candidate and every baseline, best first.

    Each candidate is also compared with the BEST baseline using a cluster
    bootstrap (difference in rmse_log with a 95 % interval; negative = better).
    """
    target = config.TARGET_COLUMN
    y_validation = split.validation[target]
    groups = region_year_groups(split.validation)

    baseline_predictions = {
        name: model.fit(split.train, split.train[target]).predict(split.validation)
        for name, model in baseline_models().items()
    }
    rows = [{"model": name, "kind": "baseline", **regression_metrics(y_validation, prediction)}
            for name, prediction in baseline_predictions.items()]
    best_baseline = min(rows, key=lambda row: row["rmse_log"])["model"]

    for name, search in searches.items():
        prediction = search.predict(split.validation[inputs])
        test = bootstrap_rmse_log_difference(y_validation, prediction,
                                             baseline_predictions[best_baseline], groups)
        rows.append({
            "model": name,
            "kind": "candidate",
            "cv_rmse_log": -search.cv_results_["mean_test_score"][search.best_index_],
            "cv_rmse_log_std": search.cv_results_["std_test_score"][search.best_index_],
            **regression_metrics(y_validation, prediction),
            "diff_vs_best_baseline": test["difference"],
            "diff_ci_low": test["ci_low"],
            "diff_ci_high": test["ci_high"],
        })
    return pd.DataFrame(rows).sort_values("rmse_log").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. Select
# --------------------------------------------------------------------------- #
def select(comparison: pd.DataFrame) -> dict:
    """
    Pick the candidate with the lowest validation rmse_log.

    It only "beats the best baseline" if the whole 95 % bootstrap interval of
    the difference is below zero (a better score by chance does not count).
    """
    candidates = comparison[comparison["kind"] == "candidate"]
    baselines = comparison[comparison["kind"] == "baseline"]
    best = candidates.iloc[candidates["rmse_log"].argmin()]
    best_baseline = baselines.iloc[baselines["rmse_log"].argmin()]
    return {
        "selected_model": best["model"],
        "validation_rmse_log": float(best["rmse_log"]),
        "best_baseline": best_baseline["model"],
        "best_baseline_rmse_log": float(best_baseline["rmse_log"]),
        "difference_rmse_log": float(best["diff_vs_best_baseline"]),
        "difference_95ci": [float(best["diff_ci_low"]), float(best["diff_ci_high"])],
        "beats_best_baseline": bool(best["diff_ci_high"] < 0),
    }


# --------------------------------------------------------------------------- #
# 4. Refit, describe, save
# --------------------------------------------------------------------------- #
def input_schema(data: pd.DataFrame, inputs: list[str]) -> dict:
    """What the model accepts, learned from its training data (used by the API in step 7)."""
    schema = {}
    for column in inputs:
        if column in CATEGORICAL_INPUTS:
            schema[column] = {"type": "category", "allowed": sorted(data[column].unique().tolist())}
        else:
            schema[column] = {"type": "number", "seen_min": float(data[column].min()),
                              "seen_max": float(data[column].max())}
    return schema


def build_model_card(selection: dict, search: GridSearchCV, comparison: pd.DataFrame,
                     fit_data: pd.DataFrame, inputs: list[str], seconds: dict) -> dict:
    years = (int(fit_data["year"].min()), int(fit_data["year"].max()))
    return {
        "model_version": DEFAULT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pyra_version": __version__,
        "task": "Regression of burned area (ha) CONDITIONAL on a wildfire occurring.",
        "intended_use": "Methodological demonstration of a leakage-free, time-validated pipeline.",
        "limitations": [
            "Does not predict whether a fire will start: the data contains only fires.",
            "Trained on a dataset of unverified provenance, very likely synthetic.",
            "Only valid for the 42 regions and fire-season months present in the data.",
            "Predictions are a median estimate with very large uncertainty.",
        ],
        "selected_model": selection["selected_model"],
        "hyperparameters": {k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()},
        "target": {"column": config.TARGET_COLUMN, "transform": "log1p",
                   "inverse": "expm1 (clipped at 0); back-transformed value is a median estimate"},
        "inputs": {column: feature_policy.CORE_INPUTS.get(column, feature_policy.ABLATION_INPUTS.get(column))
                   for column in inputs},
        "input_schema": input_schema(fit_data, inputs),
        "excluded_columns": feature_policy.EXCLUDED,
        "training_data": {
            "file_sha256": config.EXPECTED_DATA_SHA256,
            "years": list(years),
            "rows": len(fit_data),
            "event_date_cutoff": config.EVENT_DATE_CUTOFF.isoformat(),
            "note": "Selected on 2001-2020 (CV) + 2021-2022 (validation), then refit on 2001-2022. "
                    "Test years 2023-2026 not used.",
        },
        "selection": selection,
        "validation_comparison": comparison.round(4).replace({np.nan: None}).to_dict(orient="records"),
        "tuning_seconds": seconds,
        "random_seed": config.RANDOM_SEED,
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "xgboost": xgboost.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }


def build_report(comparison: pd.DataFrame, selection: dict, searches: dict, card: dict) -> str:
    shown = comparison[["model", "kind", "cv_rmse_log", "rmse_log", "r2_log", "within_factor_2",
                        "within_factor_10", "median_ae_ha", "diff_vs_best_baseline",
                        "diff_ci_low", "diff_ci_high"]].copy()
    shown["median_ae_ha"] = shown["median_ae_ha"].round(0)
    shown = shown.round(3).astype(object).where(shown.notna(), "–")

    params = "\n".join(f"| {name} | `{ {k.replace('regressor__model__', ''): v for k, v in s.best_params_.items()} }` "
                       f"| {len(s.cv_results_['params'])} |" for name, s in searches.items())
    verdict = ("beats" if selection["beats_best_baseline"] else "does NOT beat")
    return f"""# PYRA: Model Selection (step 5)

*Generated by `python -m pyra.training.train`. Do not edit by hand.*

## Tuned hyperparameters (grid search, 5 expanding-window folds in 2001–2020)

| Candidate | Best hyperparameters | Configurations tried |
|---|---|---:|
{params}

## Comparison on the validation years 2021–2022 (best first)

{markdown_table(shown)}

`cv_rmse_log` = mean error over the 5 tuning folds (2016–2020); the other columns are on 2021–2022.
`diff_*` = rmse_log(candidate) − rmse_log(best baseline) with its 95 % cluster-bootstrap interval.

## Selection

- **Selected:** `{selection['selected_model']}`, validation `rmse_log` = {selection['validation_rmse_log']:.3f}
- **Best baseline:** {selection['best_baseline']}, `rmse_log` = {selection['best_baseline_rmse_log']:.3f}
- Difference in `rmse_log` (selected − best baseline): **{selection['difference_rmse_log']:+.3f}**,
  95 % cluster-bootstrap interval [{selection['difference_95ci'][0]:+.3f}, {selection['difference_95ci'][1]:+.3f}]
  (region-years resampled; negative = model better).
- Verdict: the selected model **{verdict}** the best baseline. It only counts as better if the
  whole interval is below zero.
- Saved after refitting on {card['training_data']['years'][0]}–{card['training_data']['years'][1]}
  ({card['training_data']['rows']:,} events) as `models/{card['model_version']}.joblib`
  with `models/{card['model_version']}.model_card.json`.
- The test years (2023–2026) have not been used. They are evaluated once in step 6.
"""


def main() -> None:
    df = load_modelling_dataset()
    split = chronological_split(df)
    inputs = feature_policy.model_inputs()
    candidates = candidate_models()

    searches, seconds = {}, {}
    for candidate in candidates:
        start = time.perf_counter()
        searches[candidate.name] = tune(candidate, split.train, inputs)
        seconds[candidate.name] = round(time.perf_counter() - start, 1)
        print(f"tuned {candidate.name:14s} in {seconds[candidate.name]:5.1f}s  "
              f"best CV rmse_log {-searches[candidate.name].best_score_:.3f}")

    comparison = compare(searches, split, inputs)
    selection = select(comparison)

    # Refit the selected configuration on train + validation.
    chosen = searches[selection["selected_model"]]
    fit_data = pd.concat([split.train, split.validation])
    final_model = clone(chosen.best_estimator_).fit(fit_data[inputs], fit_data[config.TARGET_COLUMN])

    card = build_model_card(selection, chosen, comparison, fit_data, inputs, seconds)
    model_path, card_path = save_model(final_model, card)
    REPORT_PATH.write_text(build_report(comparison, selection, searches, card), encoding="utf-8")

    print()
    print(comparison[["model", "kind", "rmse_log", "r2_log", "within_factor_2", "within_factor_10",
                      "diff_vs_best_baseline", "diff_ci_low", "diff_ci_high"]].round(3).to_string(index=False))
    low, high = selection["difference_95ci"]
    print(f"\nSelected: {selection['selected_model']} | difference vs {selection['best_baseline']}: "
          f"{selection['difference_rmse_log']:+.3f} rmse_log, 95% CI [{low:+.3f}, {high:+.3f}] "
          f"| significantly better: {selection['beats_best_baseline']}")
    print(f"Saved: {model_path.name}, {card_path.name}; report: {REPORT_PATH.name}")

    from pyra.tracking.run_log import log_run
    cv_tables = {f"cv_results_{name}": pd.DataFrame(search.cv_results_).drop(columns="params")
                 for name, search in searches.items()}
    run_id = log_run("train", params={"grids": {c.name: c.param_grid for c in candidate_models()},
                                      "inputs": inputs, "fit_years": card["training_data"]["years"]},
                     metrics={**selection, "tuning_seconds": seconds},
                     tables={"validation_comparison": comparison, **cv_tables})
    print(f"Run logged as runs/{run_id}")

    # The API also needs region presets and the uncertainty interval (built from 2001–2022 only).
    from pyra.training import serving_metadata
    serving_metadata.main()


if __name__ == "__main__":
    main()
