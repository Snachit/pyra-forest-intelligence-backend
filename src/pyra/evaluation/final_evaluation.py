"""
Step 6 use case: evaluate the saved model ONCE on the untouched test years.

Why this module exists
----------------------
Everything before this step (tuning, model choice) used 2001–2022 only.
The test years 2023–2026 are the closest thing we have to "the future": the
model has never seen them, and no decision was taken using them. Here we
measure how the saved model performs on them, once, and we do NOT go back
and change the model afterwards (that would turn the test set into a second
validation set and make its score optimistic).

What it reports
---------------
- overall metrics, model vs the best baseline (refitted on 2001–2022 too);
- a cluster-bootstrap interval for the difference (region-years resampled);
- the same metrics per subgroup: normal vs anomaly region-years, without
  fires > 1 M ha, per continent, per year;
- bias_log = mean(log prediction − log truth): < 0 means "predicts too small";
- two figures and reports/final_evaluation.md; the result is also written
  into the model card so the API can expose it.

Run:
    .venv/bin/python -m pyra.evaluation.final_evaluation
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from pyra import config
from pyra.evaluation import plots
from pyra.evaluation.metrics import regression_metrics
from pyra.evaluation.report import markdown_table
from pyra.evaluation.significance import bootstrap_rmse_log_difference, region_year_groups
from pyra.evaluation.size_classes import class_summary, confusion_markdown, size_confusion
from pyra.tracking.run_log import log_run
from pyra.persistence.model_store import load_model, update_card
from pyra.training.baselines import GlobalBaseline
from pyra.training.dataset import load_modelling_dataset
from pyra.training.split import chronological_split

REPORT_PATH = config.REPORTS_DIR / "final_evaluation.md"
FIGURES_DIR = config.REPORTS_DIR / "figures"
LARGE_FIRE_HA = 1_000_000
MIN_GROUP_SIZE = 30  # smaller groups give unstable metrics; they are not reported


class ContaminatedTestSetError(RuntimeError):
    """The model was trained on years that overlap the test years."""


def check_model_never_saw_test_years(card: dict) -> None:
    """Refuse to evaluate a model whose training years reach into the test period."""
    last_training_year = card["training_data"]["years"][1]
    if last_training_year >= config.TEST_YEARS[0]:
        raise ContaminatedTestSetError(
            f"Model trained up to {last_training_year}, test starts {config.TEST_YEARS[0]}: "
            "the test score would be meaningless."
        )


def subgroups(test: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks of the subgroups to report, in display order."""
    target = test[config.TARGET_COLUMN]
    groups = {
        "All test events": pd.Series(True, index=test.index),
        "Normal region-years": test["climate_anomaly_year"] == 0,
        "Anomaly region-years": test["climate_anomaly_year"] == 1,
        f"Without fires > {LARGE_FIRE_HA / 1e6:.0f} M ha": target <= LARGE_FIRE_HA,
    }
    for continent in sorted(test["continent"].unique()):
        groups[f"Continent: {continent}"] = test["continent"] == continent
    for year in sorted(test["year"].unique()):
        groups[f"Year {year}"] = test["year"] == year
    return {name: mask for name, mask in groups.items() if mask.sum() >= MIN_GROUP_SIZE}


def bias_log(y_true_ha, y_pred_ha) -> float:
    """Mean signed error on the log scale (< 0: predictions too small on average)."""
    return float(np.mean(np.log1p(np.asarray(y_pred_ha)) - np.log1p(np.asarray(y_true_ha))))


def metrics_by_group(test: pd.DataFrame, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per (subgroup, predictor) with the standard metrics plus bias_log."""
    y = test[config.TARGET_COLUMN].to_numpy()
    rows = []
    for group, mask in subgroups(test).items():
        selected = mask.to_numpy()
        for predictor, prediction in predictions.items():
            rows.append({
                "group": group,
                "predictor": predictor,
                "n": int(selected.sum()),
                **regression_metrics(y[selected], prediction[selected]),
                "bias_log": bias_log(y[selected], prediction[selected]),
            })
    return pd.DataFrame(rows)


def evaluate() -> dict:
    """Run the final evaluation and return everything needed for the report and card."""
    model, card = load_model()
    check_model_never_saw_test_years(card)
    split = chronological_split(load_modelling_dataset())
    target = config.TARGET_COLUMN
    inputs = list(card["inputs"])

    history = pd.concat([split.train, split.validation])            # 2001–2022, like the model
    baseline_name = card["selection"]["best_baseline"]
    if baseline_name != "Global log-mean":
        raise ValueError(f"Unexpected best baseline {baseline_name!r}: update evaluate().")
    baseline = GlobalBaseline("log_mean").fit(history, history[target])

    test = split.test
    predictions = {"PYRA model": model.predict(test[inputs]), "Baseline": baseline.predict(test)}
    table = metrics_by_group(test, predictions)

    groups = region_year_groups(test)
    significance = {}
    for name, mask in (("All test events", slice(None)),
                       ("Normal region-years", (test["climate_anomaly_year"] == 0).to_numpy()),
                       ("Anomaly region-years", (test["climate_anomaly_year"] == 1).to_numpy())):
        significance[name] = bootstrap_rmse_log_difference(
            test[target].to_numpy()[mask], predictions["PYRA model"][mask],
            predictions["Baseline"][mask], groups.to_numpy()[mask])

    confusion = {name: size_confusion(test[target], prediction) for name, prediction in predictions.items()}
    return {"card": card, "test": test, "predictions": predictions, "table": table, "confusion": confusion,
            "significance": significance, "baseline_name": baseline_name,
            "prediction_range_ha": (float(predictions["PYRA model"].min()),
                                    float(predictions["PYRA model"].max()))}


def write_figures(result: dict) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    test, table = result["test"], result["table"]
    plots.predicted_vs_actual(
        test[config.TARGET_COLUMN], result["predictions"]["PYRA model"], test["climate_anomaly_year"] == 1,
        FIGURES_DIR / "test_predicted_vs_actual.png",
        "Test years 2023–2026: predictions form a flat band, not a diagonal")
    shown = table[~table["group"].str.startswith(("Year ", "Continent: Europe/"))]
    plots.error_by_group(shown, FIGURES_DIR / "test_error_by_group.png",
                         "Test error per subgroup, model vs baseline (lower is better)")
    plots.confusion_heatmap(result["confusion"]["PYRA model"], FIGURES_DIR / "test_confusion_matrix.png",
                            "Size classes, test years 2023–2026 (PYRA model)")
    return ["test_predicted_vs_actual.png", "test_error_by_group.png", "test_confusion_matrix.png"]


def build_report(result: dict, figures: list[str]) -> str:
    table, significance, card = result["table"], result["significance"], result["card"]
    overall = significance["All test events"]
    wide = table.pivot_table(index="group", columns="predictor", values=["rmse_log", "within_factor_2",
                             "bias_log", "median_ae_ha"], sort=False)
    rows = []
    for group in table["group"].drop_duplicates():
        rows.append({
            "group": group,
            "n": int(table[table["group"] == group]["n"].iloc[0]),
            "rmse_log model": round(wide.loc[group, ("rmse_log", "PYRA model")], 3),
            "rmse_log baseline": round(wide.loc[group, ("rmse_log", "Baseline")], 3),
            "within ×2 model": round(wide.loc[group, ("within_factor_2", "PYRA model")], 3),
            "bias_log model": round(wide.loc[group, ("bias_log", "PYRA model")], 2),
            "median error model (ha)": int(round(wide.loc[group, ("median_ae_ha", "PYRA model")])),
        })
    group_table = markdown_table(pd.DataFrame(rows))
    full = table[table["group"] == "All test events"].drop(columns=["group", "n"]).copy()
    full = full.round(3).astype(object).where(full.notna(), "–")
    sig_rows = pd.DataFrame([{"subgroup": name, "difference (model − baseline)": round(s["difference"], 3),
                              "95 % interval": f"[{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]",
                              "region-years": s["clusters"],
                              "significantly better": "yes" if s["ci_high"] < 0 else "no"}
                             for name, s in significance.items()])
    low, high = result["prediction_range_ha"]
    overall_rows = table[table["group"] == "All test events"].set_index("predictor")
    full_r2 = overall_rows.loc["PYRA model", "r2_log"]
    model_w2 = overall_rows.loc["PYRA model", "within_factor_2"]
    base_w2 = overall_rows.loc["Baseline", "within_factor_2"]
    anomaly_bias = table[(table["group"] == "Anomaly region-years")
                         & (table["predictor"] == "PYRA model")]["bias_log"].iloc[0]
    anomaly_factor = float(np.exp(-anomaly_bias))
    model_classes = class_summary(result["confusion"]["PYRA model"])
    base_classes = class_summary(result["confusion"]["Baseline"])
    verdict = "is" if overall["ci_high"] < 0 else "is **not**"
    return f"""# PYRA: Final evaluation on the test years (step 6)

*Generated by `python -m pyra.evaluation.final_evaluation`. Do not edit by hand.*

- **Model:** `{card['model_version']}` ({card['selected_model']}, {card['hyperparameters']}), trained on
  {card['training_data']['years'][0]}–{card['training_data']['years'][1]} ({card['training_data']['rows']:,} events).
- **Test years:** {config.TEST_YEARS[0]}–{config.TEST_YEARS[1]}, {len(result['test']):,} events, never used before this step.
- **Reference:** `{result['baseline_name']}` baseline, refitted on the same 2001–2022 events (one value for every fire).
- Evaluated once. **No model or setting was changed after seeing these results.**

## Headline

The model {verdict} significantly better than the baseline on the test years:
difference in `rmse_log` = **{overall['difference']:+.3f}**, 95 % cluster-bootstrap interval
[{overall['ci_low']:+.3f}, {overall['ci_high']:+.3f}] over {overall['clusters']} region-years.

Statistically significant does not mean large. In practical terms:

- the model explains **{full_r2:.1%}** of the variance of log burned area (`r2_log`);
- the share of predictions within a factor of 2 of the truth moves from {base_w2:.1%} (baseline) to {model_w2:.1%};
- its predictions only range from **{low:,.0f} to {high:,.0f} ha**, while real test fires range
  from {result['test'][config.TARGET_COLUMN].min():,.0f} to {result['test'][config.TARGET_COLUMN].max():,.0f} ha.

It is a typical size per location and season, slightly better than one global value, and nothing more.

## All test events: every metric

{markdown_table(full)}

## Significance by subgroup

{markdown_table(sig_rows)}

## Per subgroup

`bias_log` < 0 means the model predicts fires that are too small on average (−1 ≈ 2.7 times too small).
Groups with fewer than {MIN_GROUP_SIZE} events are not shown.

{group_table}

![Predicted vs actual](figures/{figures[0]})

![Error by subgroup](figures/{figures[1]})

## Size-class confusion matrix

Fire sizes grouped with the dataset's own thresholds (1,000 / 10,000 / 50,000 ha); rows = real class,
columns = predicted class (row percentages in brackets).

{confusion_markdown(result['confusion']['PYRA model'])}

![Confusion matrix](figures/{figures[2]})

| | PYRA model | baseline |
|---|---:|---:|
| exact class | {model_classes['exact_class_rate']:.1%} | {base_classes['exact_class_rate']:.1%} |
| within one class | {model_classes['within_one_class_rate']:.1%} | {base_classes['within_one_class_rate']:.1%} |
| classes ever predicted (of 4) | {model_classes['classes_ever_predicted']} | {base_classes['classes_ever_predicted']} |

Every row has almost the same distribution: whatever the real size of a fire, the model predicts
"Medium" or "Large". It knows the typical size of a place and season; it cannot tell which fire will stay
small and which will explode.

## How to read this

1. **The gain comes from regions with a history of huge fires.** In the test years, exceptional seasons
   struck mostly the same places as in the training years (US West and Australia in 2025, as in
   2019–2020). The model learned that those places have larger fires, and that pays off here: see
   Oceania and the year 2025 in the table. In the validation years (2021–2022) the exceptional seasons
   struck *new* places (Siberia, Turkey), and the same knowledge did not help. **The improvement depends
   on whether disasters repeat in the same regions, which nothing guarantees.**
2. **Anomaly region-years are where the error is.** The model under-predicts them strongly (`bias_log`
   {anomaly_bias:+.2f}, about {anomaly_factor:.0f} times too small): nothing known before ignition says a
   season will be exceptional.
3. **Normal years are close to the irreducible noise** (`rmse_log` ≈ 2, a typical error of a factor of
   about 7): fire size varies enormously even under identical conditions.
4. **Validation and test disagree, and both are reported.** No setting was changed after seeing the test
   results, so this disagreement is information (the result is fragile), not something to tune away.
"""


def record_in_card(result: dict) -> None:
    """Add the test result to the model card (the model file itself is not modified)."""
    card = result["card"]
    overall = result["table"][result["table"]["group"] == "All test events"].set_index("predictor")
    s = result["significance"]["All test events"]
    previous = card.get("test_evaluation", {})
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    card["test_evaluation"] = {
        # first time the test years were scored; later runs only regenerate the report (same model, same numbers)
        "evaluated_at": previous.get("evaluated_at", now),
        "report_regenerated_at": now,
        "years": list(config.TEST_YEARS),
        "rows": int(len(result["test"])),
        "model": {k: float(v) for k, v in overall.loc["PYRA model"].drop(["group", "n"]).items()},
        "baseline": {k: float(v) for k, v in overall.loc["Baseline"].drop(["group", "n"]).items()},
        "difference_rmse_log": s["difference"],
        "difference_95ci": [s["ci_low"], s["ci_high"]],
        "beats_baseline": bool(s["ci_high"] < 0),
        "size_classes": class_summary(result["confusion"]["PYRA model"]),
        "note": "Evaluated once on years never used for training or selection.",
    }
    update_card(card)


def main() -> None:
    result = evaluate()
    figures = write_figures(result)
    REPORT_PATH.write_text(build_report(result, figures), encoding="utf-8")
    record_in_card(result)
    overall = result["significance"]["All test events"]
    run_id = log_run(
        "final_evaluation",
        params={"model_version": result["card"]["model_version"], "test_years": config.TEST_YEARS,
                "selected_model": result["card"]["selected_model"],
                "hyperparameters": result["card"]["hyperparameters"]},
        metrics={**{f"model_{k}": v for k, v in result["card"]["test_evaluation"]["model"].items()},
                 **{f"baseline_{k}": v for k, v in result["card"]["test_evaluation"]["baseline"].items()},
                 "difference_rmse_log": overall["difference"],
                 "difference_95ci": [overall["ci_low"], overall["ci_high"]],
                 **{f"test_{k}": v for k, v in class_summary(result["confusion"]["PYRA model"]).items()}},
        tables={"metrics_by_group": result["table"],
                "confusion_test": result["confusion"]["PYRA model"].reset_index()},
        notes="Same saved model as the first evaluation; no decision taken from the test years.")

    table = result["table"]
    shown = table[table["group"].isin(["All test events", "Normal region-years", "Anomaly region-years",
                                       f"Without fires > {LARGE_FIRE_HA / 1e6:.0f} M ha"])]
    print(shown[["group", "predictor", "n", "rmse_log", "r2_log", "within_factor_2", "bias_log"]]
          .round(3).to_string(index=False))
    for name, s in result["significance"].items():
        print(f"{name:22s} diff {s['difference']:+.3f}  95% CI [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]")
    print(f"Report: {REPORT_PATH.name}; figures: {', '.join(figures)}; model card updated; run logged as runs/{run_id}")


if __name__ == "__main__":
    main()
