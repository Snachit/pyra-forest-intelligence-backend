"""
Step 6 experiments: what WOULD happen with the wrong choices.

    .venv/bin/python experiments/run_experiments.py     (≈ 1 minute)

⚠️  This file deliberately BYPASSES the feature policy (src/pyra/domain/feature_policy.py)
    to show what leakage and a random split would do. It lives outside src/ so that no
    production code (training, API) can ever import it. Nothing here is saved as a model.

All experiments train on 2001–2020 and score on the validation years 2021–2022.
The test years 2023–2026 are NOT used here: they are reserved for the final evaluation.

A. Leakage ladder      add columns that are only known later, one group at a time
B. Random vs by-year   the same model judged by a random split and by a time split
C. Add-on features     region_id / drought / weather, under the stated assumption that they
                       are measured before ignition (their timing is unverified)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

from pyra import config
from pyra.domain.feature_policy import model_inputs
from pyra.evaluation import plots
from pyra.evaluation.metrics import regression_metrics
from pyra.evaluation.report import markdown_table
from pyra.evaluation.significance import bootstrap_rmse_log_difference, region_year_groups
from pyra.training.dataset import load_modelling_dataset
from pyra.training.models import build_model, candidate_models
from pyra.training.split import chronological_split
from pyra.training.train import RMSE_LOG_SCORER, tune
from pyra.tracking.run_log import log_run

REPORT_PATH = config.REPORTS_DIR / "experiments.md"
FIGURES_DIR = config.REPORTS_DIR / "figures"
TARGET = config.TARGET_COLUMN
SEVERITY_CODES = {"Low": 0, "Moderate": 1, "High": 2, "Extreme": 3}
CANDIDATES = {c.name: c for c in candidate_models()}


def load_data():
    df = load_modelling_dataset()
    df["severity_code"] = df["severity"].map(SEVERITY_CODES)   # text → number, experiments only
    return chronological_split(df)


def validation_score(search: GridSearchCV, split, inputs: list[str]) -> dict:
    prediction = search.predict(split.validation[inputs])
    return {"prediction": prediction, **regression_metrics(split.validation[TARGET], prediction)}


# --------------------------------------------------------------------------- #
# A. Leakage ladder
# --------------------------------------------------------------------------- #
LADDER = [
    ("Honest: pre-ignition only (PYRA)", []),
    ("+ hindsight: anomaly-season flag", ["climate_anomaly_year"]),
    ("+ during the fire: FRP, duration", ["fire_radiative_power_mw", "fire_duration_days"]),
    ("+ after the fire: severity, evacuations, structures",
     ["severity_code", "evacuation_orders", "people_evacuated", "structures_threatened", "structures_destroyed"]),
    ("+ emissions (area × factor)",
     ["co2_emissions_tonnes", "co_emissions_tonnes", "ch4_emissions_tonnes",
      "pm25_emissions_tonnes", "pm10_emissions_tonnes"]),
]


def leakage_ladder(split) -> pd.DataFrame:
    rows, inputs = [], model_inputs()
    for label, added in LADDER:
        inputs = inputs + added                                   # cumulative
        search = tune(CANDIDATES["xgboost"], split.train, inputs)
        score = validation_score(search, split, inputs)
        rows.append({"step": label, "inputs": len(inputs), "rmse_log": score["rmse_log"],
                     "r2_log": score["r2_log"], "within_factor_2": score["within_factor_2"]})
        print(f"  A  {label:55s} r2_log {score['r2_log']:+.3f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# B. Random split vs split by year
# --------------------------------------------------------------------------- #
def random_vs_chronological(split) -> pd.DataFrame:
    """
    Same model family, same inputs (place + landscape + date + region + year).
    1. Tuned and scored with a RANDOM 5-fold split of 2001–2020 (the common mistake).
    2. The configuration it picks, then judged on the later years 2021–2022.
    3. For comparison: tuned with the time-ordered folds, judged on 2021–2022.
    """
    inputs = model_inputs(extra_inputs=("region_id",)) + ["year"]
    candidate = CANDIDATES["xgboost"]
    train = split.train
    random_folds = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

    random_search = GridSearchCV(build_model(candidate, inputs), candidate.search_grid(),
                                 scoring=RMSE_LOG_SCORER, cv=random_folds, n_jobs=-1, refit=True)
    random_search.fit(train[inputs], train[TARGET])
    out_of_fold = cross_val_predict(random_search.best_estimator_, train[inputs], train[TARGET],
                                    cv=random_folds, n_jobs=-1)
    random_cv = regression_metrics(train[TARGET], out_of_fold)
    random_later = validation_score(random_search, split, inputs)

    time_search = tune(candidate, train, inputs)
    time_later = validation_score(time_search, split, inputs)

    def params(search):
        return {k.split("__")[-1]: v for k, v in search.best_params_.items()}

    rows = [
        {"evaluation": "Random 5-fold CV inside 2001–2020", "tuned with": "random folds",
         "chosen settings": params(random_search), **{k: random_cv[k] for k in ("rmse_log", "r2_log")}},
        {"evaluation": "Same model on the later years 2021–2022", "tuned with": "random folds",
         "chosen settings": params(random_search), **{k: random_later[k] for k in ("rmse_log", "r2_log")}},
        {"evaluation": "Time-ordered model on 2021–2022", "tuned with": "time-ordered folds",
         "chosen settings": params(time_search), **{k: time_later[k] for k in ("rmse_log", "r2_log")}},
    ]
    for row in rows:
        print(f"  B  {row['evaluation']:45s} r2_log {row['r2_log']:+.3f}  {row['chosen settings']}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# C. Add-on features
# --------------------------------------------------------------------------- #
WEATHER = ("air_temp_celsius", "relative_humidity_pct", "wind_speed_kmh", "wind_direction")
ADD_ONS = [
    ("Core (PYRA v1)", ()),
    ("+ region_id", ("region_id",)),
    ("+ drought_index", ("drought_index",)),
    ("+ weather (4 columns)", WEATHER),
    ("+ all six", ("region_id", "drought_index") + WEATHER),
]


def add_on_features(split) -> pd.DataFrame:
    rows = []
    groups = region_year_groups(split.validation)
    for family in ("ridge", "xgboost"):
        core_prediction = None
        for label, extra in ADD_ONS:
            inputs = model_inputs(extra_inputs=extra)             # policy-checked: allowed add-ons only
            score = validation_score(tune(CANDIDATES[family], split.train, inputs), split, inputs)
            if core_prediction is None:
                core_prediction, test = score["prediction"], None
            else:
                test = bootstrap_rmse_log_difference(split.validation[TARGET], score["prediction"],
                                                     core_prediction, groups)
            rows.append({
                "model": family, "inputs": label, "rmse_log": score["rmse_log"], "r2_log": score["r2_log"],
                "diff vs core": f"{test['difference']:+.3f}" if test else "–",
                "95 % interval": f"[{test['ci_low']:+.3f}, {test['ci_high']:+.3f}]" if test else "–",
                "significant gain": ("yes" if test["ci_high"] < 0 else "no") if test else "–",
            })
            print(f"  C  {family:8s} {label:22s} rmse_log {score['rmse_log']:.3f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def rounded(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(3).astype(object).where(df.notna(), "–")


def build_report(ladder, splits, add_ons) -> str:
    honest, leaky = ladder["r2_log"].iloc[0], ladder["r2_log"].iloc[-1]
    random_cv, random_later = splits["r2_log"].iloc[0], splits["r2_log"].iloc[1]
    tested = add_ons[add_ons["significant gain"] != "–"]
    winners = tested[tested["significant gain"] == "yes"]
    closest = tested.loc[tested["diff vs core"].astype(float).idxmin()]
    if winners.empty:
        add_on_verdict = (f"**No add-on gives a significant gain.** The closest is `{closest['inputs']}` with "
                          f"{closest['model']} ({closest['diff vs core']}, interval {closest['95 % interval']}, "
                          "which touches 0).")
    else:
        add_on_verdict = "Significant gains: " + ", ".join(
            f"`{r['inputs']}` ({r['model']}, {r['diff vs core']})" for _, r in winners.iterrows()) + "."
    return f"""# PYRA: Experiments (step 6)

*Generated by `python experiments/run_experiments.py`. Do not edit by hand.*

Train 2001–2020, score on validation 2021–2022. **The test years are not used here.**
These experiments deliberately break the project's rules, to show what the rules protect against.
None of these models is saved or served.

## A. Leakage ladder: the score a careless pipeline would report

The same XGBoost pipeline, tuned the same way. Each line **adds** columns that would not be known
before ignition.

{markdown_table(rounded(ladder))}

![Leakage ladder](figures/experiment_leakage_ladder.png)

**Reading:** with only pre-ignition information, `r2_log` = {honest:.3f}. Adding columns that exist only
during or after the fire raises it to **{leaky:.3f}**. That "excellent" model would be useless in practice:
at the moment you need the prediction, those columns do not exist yet. This is why
`feature_policy.py` refuses them.

## B. Random split vs split by year

Same inputs (place, landscape, date, `region_id` and `year`), same model family.

{markdown_table(rounded(splits))}

**Reading:** the random split reports `r2_log` = {random_cv:.3f}; on the later years, the same model gets
{random_later:.3f}. In a random split, fires from the same region-year land on both sides of the split: the
model recognises "this region-year was a bad season" from its neighbours, which it can never do for a
future year. A random split **inflates the score and picks settings that do not transfer**.

## C. Add-on features (timing unverified: assumed pre-ignition)

Each line adds columns to the core inputs; the bootstrap compares it with the core model of the
same family (negative = better, significant only if the whole interval is below 0).

{markdown_table(rounded(add_ons))}

**Reading:** {add_on_verdict}

- `drought_index` is the only add-on that moves the score, and the EDA explains why: 71 % of anomaly-year
  events have a drought index of exactly 1.0. It mostly carries the hindsight anomaly flag. If it were
  confirmed to be measured *before* the season, it would be the first feature worth adding; until then,
  it stays out.
- Weather adds nothing (it is uncorrelated with burned area in this dataset) and `region_id` adds nothing
  on top of latitude, longitude and landscape.
- An add-on is only worth its cost (verified availability, and one more field the API must ask for) if
  its gain is significant.
"""


def main() -> None:
    split = load_data()
    print("Experiments on validation years 2021–2022:")
    ladder = leakage_ladder(split)
    splits = random_vs_chronological(split)
    add_ons = add_on_features(split)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plots.horizontal_bars(ladder["step"].tolist(), ladder["r2_log"].tolist(),
                          FIGURES_DIR / "experiment_leakage_ladder.png",
                          "Adding information unavailable before ignition inflates the score",
                          "r2_log on validation years 2021–2022")
    REPORT_PATH.write_text(build_report(ladder, splits, add_ons), encoding="utf-8")
    run_id = log_run("experiments", params={"train_years": config.TRAIN_YEARS,
                                            "validation_years": config.VALIDATION_YEARS},
                     metrics={"leakage_ladder_r2_log": dict(zip(ladder["step"], ladder["r2_log"])),
                              "random_cv_r2_log": float(splits["r2_log"].iloc[0]),
                              "random_model_later_years_r2_log": float(splits["r2_log"].iloc[1])},
                     tables={"leakage_ladder": ladder, "split_comparison": splits.astype({"chosen settings": str}),
                             "add_on_features": add_ons})
    print(f"Report: {REPORT_PATH.name}; run logged as runs/{run_id}")


if __name__ == "__main__":
    sys.exit(main())
