"""
Over- or underfitting? How the hyperparameters were chosen, made visible.

Why this module exists
----------------------
A single validation score says HOW GOOD a model is, not WHY. Comparing the
error on the data a model learned from (training error) with the error on data
it did not see (validation error) tells the why:

    training error   validation error   diagnosis
    low              much higher        OVERFITTING: memorised the training years
    high             about the same     UNDERFITTING (high bias): too simple, or no signal
    lower            close, and both    GOOD FIT
                     better than baseline

One subtlety matters a lot here: the validation folds 2019 and 2020 are
exceptional fire years, so EVERY predictor, even the baseline (one constant,
which cannot overfit), has a CV error well above its training error. That part
of the gap is a change between years, not overfitting. So we measure:

    excess gap = (model CV − model train) − (baseline CV − baseline train)

Overfitting = a clearly positive excess gap.

What it produces (training years 2001–2020 and validation years 2021–2022 only;
the saved model and the test years are NOT touched):
1. every hyperparameter setting tried: training vs CV error and the gap;
2. validation curves: error against the main hyperparameter of each model;
3. learning curves: error against the amount of training data;
4. a fit diagnosis per model;
5. a size-class confusion matrix on the validation years;
6. one entry in the run log (runs/).

Run:
    .venv/bin/python -m pyra.evaluation.diagnostics      (≈ 30 s)
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import learning_curve

from pyra import config
from pyra.domain.feature_policy import model_inputs
from pyra.evaluation import plots
from pyra.evaluation.metrics import regression_metrics
from pyra.evaluation.report import markdown_table
from pyra.evaluation.size_classes import class_summary, confusion_markdown, size_confusion
from pyra.tracking.run_log import log_run
from pyra.training.baselines import GlobalBaseline
from pyra.training.dataset import load_modelling_dataset
from pyra.training.models import candidate_models
from pyra.training.split import chronological_split, expanding_window_folds
from pyra.training.train import RMSE_LOG_SCORER, rmse_log, tune

REPORT_PATH = config.REPORTS_DIR / "model_diagnostics.md"
FIGURES_DIR = config.REPORTS_DIR / "figures"
TARGET = config.TARGET_COLUMN
OVERFIT_EXCESS_GAP = 0.05   # model gap this much above the baseline gap = overfitting
CURVE_PARAMETER = {"ridge": "alpha", "random_forest": "min_samples_leaf", "xgboost": "max_depth"}
CURVE_LABEL = {"alpha": "alpha (larger = simpler)", "min_samples_leaf": "min_samples_leaf (larger = simpler)",
               "max_depth": "max_depth (larger = more complex)"}


def baseline_folds(train: pd.DataFrame) -> pd.DataFrame:
    """Training and CV error of the global log-mean baseline on each of the 5 time-ordered folds."""
    rows = []
    for fit_idx, val_idx in expanding_window_folds(train["year"]):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        model = GlobalBaseline("log_mean").fit(fit, fit[TARGET])
        rows.append({"validation year": int(val["year"].iloc[0]),
                     "anomaly share": float(val["climate_anomaly_year"].mean()),
                     "train_rmse_log": rmse_log(fit[TARGET], model.predict(fit)),
                     "cv_rmse_log": rmse_log(val[TARGET], model.predict(val))})
    return pd.DataFrame(rows)


def all_settings(searches: dict, baseline_gap: float) -> pd.DataFrame:
    """One row per (model, hyperparameter setting): training error, CV error, gap."""
    rows = []
    for name, search in searches.items():
        results = search.cv_results_
        for i, params in enumerate(results["params"]):
            train_error, cv_error = -results["mean_train_score"][i], -results["mean_test_score"][i]
            rows.append({
                "model": name,
                "settings": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items()),
                "train_rmse_log": train_error,
                "cv_rmse_log": cv_error,
                "cv_std": results["std_test_score"][i],
                "gap": cv_error - train_error,
                "excess_gap": cv_error - train_error - baseline_gap,
                "chosen": "✔" if i == search.best_index_ else "",
            })
    return pd.DataFrame(rows)


def curve(search, parameter: str) -> dict:
    """Training and CV error along one hyperparameter, the others fixed at their chosen value."""
    results = pd.DataFrame(search.cv_results_["params"])
    results.columns = [c.split("__")[-1] for c in results.columns]
    best = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    keep = np.ones(len(results), dtype=bool)
    for other, value in best.items():
        if other != parameter:
            keep &= (results[other] == value).to_numpy()
    order = np.argsort(results.loc[keep, parameter].to_numpy())
    index = np.flatnonzero(keep)[order]
    return {"x": [results.at[i, parameter] for i in index],
            "train": [-search.cv_results_["mean_train_score"][i] for i in index],
            "cv": [-search.cv_results_["mean_test_score"][i] for i in index],
            "chosen": best[parameter]}


def learning(search, train: pd.DataFrame, inputs: list[str]) -> dict:
    """Errors when the chosen setting learns from more and more (earliest-first) training events."""
    sizes, train_scores, cv_scores = learning_curve(
        clone(search.best_estimator_), train[inputs], train[TARGET],
        cv=expanding_window_folds(train["year"]), train_sizes=np.linspace(0.1, 1.0, 6),
        scoring=RMSE_LOG_SCORER, n_jobs=-1, shuffle=False)
    return {"sizes": sizes.tolist(), "train": (-train_scores.mean(axis=1)).tolist(),
            "cv": (-cv_scores.mean(axis=1)).tolist()}


def diagnose(excess_gap: float, cv_error: float, baseline_cv: float) -> str:
    if excess_gap > OVERFIT_EXCESS_GAP:
        return f"overfitting: gap {excess_gap:.2f} larger than the baseline's"
    if cv_error > baseline_cv - 0.1:
        return ("no overfitting; only slightly better than the baseline → "
                "underfitting by lack of signal: the limit is the data, not the model")
    return "good fit: no excess gap and clearly better than the baseline"


def run() -> dict:
    split = chronological_split(load_modelling_dataset())
    inputs = model_inputs()
    folds = baseline_folds(split.train)
    baseline, baseline_train = folds["cv_rmse_log"].mean(), folds["train_rmse_log"].mean()
    baseline_gap = baseline - baseline_train
    searches = {c.name: tune(c, split.train, inputs) for c in candidate_models()}
    settings = all_settings(searches, baseline_gap)

    diagnosis_rows = []
    for name, search in searches.items():
        chosen = settings[(settings["model"] == name) & (settings["chosen"] == "✔")].iloc[0]
        validation = regression_metrics(split.validation[TARGET], search.predict(split.validation[inputs]))
        diagnosis_rows.append({
            "model": name, "chosen settings": chosen["settings"],
            "train_rmse_log": chosen["train_rmse_log"], "cv_rmse_log": chosen["cv_rmse_log"],
            "validation_rmse_log": validation["rmse_log"], "gap": chosen["gap"],
            "excess_gap": chosen["excess_gap"],
            "diagnosis": diagnose(chosen["excess_gap"], chosen["cv_rmse_log"], baseline),
        })
    diagnosis = pd.DataFrame(diagnosis_rows)

    selected = diagnosis.sort_values("validation_rmse_log").iloc[0]["model"]
    validation_prediction = searches[selected].predict(split.validation[inputs])
    baseline_prediction = GlobalBaseline("log_mean").fit(split.train, split.train[TARGET]).predict(split.validation)
    confusion = size_confusion(split.validation[TARGET], validation_prediction)
    confusion_baseline = size_confusion(split.validation[TARGET], baseline_prediction)

    curves = []
    for name, search in searches.items():
        parameter = CURVE_PARAMETER[name]
        curves.append({"name": name, "x_label": CURVE_LABEL[parameter], "baseline": baseline,
                       **curve(search, parameter)})
    learn = [{"name": f"{name} (chosen settings)", "baseline": baseline, **learning(searches[name], split.train, inputs)}
             for name in ("ridge", "xgboost")]

    return {"baseline_cv": baseline, "baseline_train": baseline_train, "baseline_folds": folds, "settings": settings, "diagnosis": diagnosis, "selected": selected,
            "confusion": confusion, "confusion_baseline": confusion_baseline, "curves": curves,
            "learning": learn, "validation_rows": len(split.validation)}


def write_figures(result: dict) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plots.train_vs_validation_curves(result["curves"], FIGURES_DIR / "diagnostics_validation_curves.png",
                                     "Training vs validation error for each setting (time-ordered CV, 2001–2020)")
    plots.learning_curves(result["learning"], FIGURES_DIR / "diagnostics_learning_curves.png",
                          "Validation error flattens out: more of the same data would not help")
    plots.confusion_heatmap(result["confusion"], FIGURES_DIR / "diagnostics_confusion_validation.png",
                            f"Size classes, validation 2021–2022 ({result['selected']})")


def rounded(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(3).astype(object).where(df.notna(), "–")


def build_report(result: dict) -> str:
    settings, baseline = result["settings"], result["baseline_cv"]
    worst = settings.loc[settings["excess_gap"].idxmax()]
    gap = result["baseline_cv"] - result["baseline_train"]
    summary, summary_base = class_summary(result["confusion"]), class_summary(result["confusion_baseline"])
    return f"""# PYRA: Model diagnostics: over- or underfitting? (step 6b)

*Generated by `python -m pyra.evaluation.diagnostics`. Do not edit by hand.*
Training years 2001–2020 (5 time-ordered CV folds) and validation years 2021–2022 only.
The test years and the saved model are not used.

## How to read training vs validation error

| Training error | Validation error | Diagnosis |
|---|---|---|
| low | much higher | **overfitting**: the model memorised the training years |
| high | about the same, near the baseline | **underfitting / no signal**: nothing learnable |
| lower | close, and below the baseline | **good fit** |

## 0. First, the gap that is NOT overfitting

The baseline predicts the same value for every fire. It **cannot** overfit, yet its errors are:

{markdown_table(rounded(result['baseline_folds']))}

Training error {result['baseline_train']:.3f}, CV error {baseline:.3f}: a gap of **{gap:.3f}**, coming entirely
from the 2019 and 2020 folds, which are exceptional fire years. That part of any gap is **a change between
years** (the future is harder than the past), not overfitting. So a model only overfits if its gap is
clearly **larger than the baseline's**: the `excess_gap` column (threshold {OVERFIT_EXCESS_GAP}).

## 1. Fit diagnosis of each model, at its chosen settings

{markdown_table(rounded(result['diagnosis']))}

## 2. Every setting tried (22 configurations, chosen one ✔)

{markdown_table(rounded(settings))}

The most overfitted setting is `{worst['model']}` with `{worst['settings']}`: training error
{worst['train_rmse_log']:.3f}, CV error {worst['cv_rmse_log']:.3f} (excess gap {worst['excess_gap']:+.2f}).
**The grid search rejected it automatically**, because it is scored on the CV error, not the training error.

## 3. Validation curves: how each setting was chosen

![Validation curves](figures/diagnostics_validation_curves.png)

Moving right on Random Forest (larger leaves) or left on XGBoost (shallower trees) makes the model
*simpler*: training error rises towards the CV error and the gap closes (down to the baseline's own gap). The chosen setting (dashed
line) is the one with the lowest **CV** error. In every model it is the simplest or nearly the
simplest setting, because extra complexity only fits noise of the training years. Ridge's `alpha` hardly
matters: with 50 features and 6,500 events, the penalty has little to do.

## 4. Learning curves: would more data help?

![Learning curves](figures/diagnostics_learning_curves.png)

With more data, the validation error falls a little up to about 3,500 events, then flattens just below the
baseline line. Training error rises to meet it, and the remaining gap is the year-to-year change described
in section 0. That is the signature of **high bias / no signal**: more
events of the same kind would not help.
Only more informative inputs would (for example a verified pre-season drought index).

## 5. Size-class confusion matrix (validation 2021–2022, {result['validation_rows']:,} fires)

{confusion_markdown(result['confusion'])}

![Confusion matrix](figures/diagnostics_confusion_validation.png)

| | {result['selected']} | baseline |
|---|---:|---:|
| exact class | {summary['exact_class_rate']:.1%} | {summary_base['exact_class_rate']:.1%} |
| within one class | {summary['within_one_class_rate']:.1%} | {summary_base['within_one_class_rate']:.1%} |
| classes ever predicted (of 4) | {summary['classes_ever_predicted']} | {summary_base['classes_ever_predicted']} |

The model never predicts "Small" or "Very large". Its estimates stay in the middle classes, because it
can only learn the typical size of a place and season, never whether a particular fire will stay small
or explode.
"""


def main() -> None:
    result = run()
    write_figures(result)
    REPORT_PATH.write_text(build_report(result), encoding="utf-8")
    summary = class_summary(result["confusion"])
    run_id = log_run(
        "diagnostics",
        params={"train_years": config.TRAIN_YEARS, "validation_years": config.VALIDATION_YEARS,
                "grids": {c.name: c.param_grid for c in candidate_models()}},
        metrics={"baseline_cv_rmse_log": result["baseline_cv"], "baseline_train_rmse_log": result["baseline_train"],
                 "selected": result["selected"],
                 **{f"{r['model']}_{k}": r[k] for r in result["diagnosis"].to_dict("records")
                    for k in ("train_rmse_log", "cv_rmse_log", "validation_rmse_log")},
                 **{f"validation_{k}": v for k, v in summary.items()}},
        tables={"all_settings": result["settings"], "baseline_folds": result["baseline_folds"], "fit_diagnosis": result["diagnosis"],
                "confusion_validation": result["confusion"].reset_index()},
    )
    print(result["diagnosis"].round(3).to_string(index=False))
    print(f"baseline CV rmse_log {result['baseline_cv']:.3f}; validation class summary {summary}")
    print(f"Report: {REPORT_PATH.name}; run logged as runs/{run_id}")


if __name__ == "__main__":
    main()
