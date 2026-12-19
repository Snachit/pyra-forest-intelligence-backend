"""
Everything the API needs besides the model itself: region presets and an
honest uncertainty range. Written to models/<version>.serving.json.

Why this module exists
----------------------
1. Region presets. Each of the 42 regions has exactly one continent, climate
   zone and vegetation type. Storing them lets a user (or the dashboard) say
   "New South Wales, 15 January" instead of typing six raw values, and lets
   the API warn when a date is outside the months in which that region has
   recorded fires.
2. Uncertainty range. A single number ("8,956 ha") hides how uncertain the
   estimate is. We measure, on years the model did NOT see, how far real fires
   fell from the estimate:
       - refit the selected configuration on 2001–2020 only,
       - predict 2021–2022 (validation years; the test years are not used),
       - take the 10th and 90th percentiles of log(actual) − log(predicted).
   The API then returns  estimate × e^p10  …  estimate × e^p90 : the range in
   which 80 % of validation-year fires fell relative to their estimate.

Run (also done automatically at the end of training):
    .venv/bin/python -m pyra.training.serving_metadata
"""

import json

import numpy as np
import pandas as pd

from pyra import config
from pyra.persistence.model_store import DEFAULT_VERSION, load_model, serving_metadata_path
from pyra.training.dataset import load_modelling_dataset
from pyra.training.models import build_model, candidate_models
from pyra.training.split import chronological_split

INTERVAL_QUANTILES = (0.10, 0.90)


def region_presets(history: pd.DataFrame) -> list[dict]:
    """One entry per region: its fixed landscape, a typical location and its fire months."""
    presets = []
    for region_id, events in history.groupby("region_id"):
        first = events.iloc[0]
        presets.append({
            "region_id": region_id,
            "region_name": first["region_name"],
            "country": first["country"],
            "continent": first["continent"],
            "climate_zone": first["climate_zone"],
            "vegetation_type": first["vegetation_type"],
            "latitude": round(float(events["latitude"].median()), 4),
            "longitude": round(float(events["longitude"].median()), 4),
            "fire_months": sorted(int(m) for m in events["month"].unique()),
            "events_2001_2022": int(len(events)),
        })
    return sorted(presets, key=lambda p: (p["continent"], p["region_name"]))


def validation_residual_interval(card: dict, train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Quantiles of log(actual / predicted) for the selected configuration, out of time."""
    candidate = {c.name: c for c in candidate_models()}[card["selected_model"]]
    inputs = list(card["inputs"])
    model = build_model(candidate, inputs)
    model.set_params(**{f"regressor__model__{k}": v for k, v in card["hyperparameters"].items()})
    model.fit(train[inputs], train[config.TARGET_COLUMN])
    residual = (np.log1p(validation[config.TARGET_COLUMN].to_numpy())
                - np.log1p(model.predict(validation[inputs])))
    low, high = np.quantile(residual, INTERVAL_QUANTILES)
    return {
        "coverage": INTERVAL_QUANTILES[1] - INTERVAL_QUANTILES[0],
        "log_residual_low": float(low),
        "log_residual_high": float(high),
        "factor_low": float(np.exp(low)),
        "factor_high": float(np.exp(high)),
        "measured_on": f"validation years {config.VALIDATION_YEARS[0]}–{config.VALIDATION_YEARS[1]} "
                       f"({len(validation):,} events), model refitted on "
                       f"{config.TRAIN_YEARS[0]}–{config.TRAIN_YEARS[1]}",
    }


def build_serving_metadata(version: str = DEFAULT_VERSION) -> dict:
    _, card = load_model(version)
    split = chronological_split(load_modelling_dataset())
    history = pd.concat([split.train, split.validation])
    return {
        "model_version": version,
        "interval": validation_residual_interval(card, split.train, split.validation),
        "regions": region_presets(history),
    }


def main() -> None:
    metadata = build_serving_metadata()
    path = serving_metadata_path(metadata["model_version"])
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    interval = metadata["interval"]
    print(f"{len(metadata['regions'])} region presets; 80 % interval = estimate × "
          f"[{interval['factor_low']:.3f}, {interval['factor_high']:.2f}]  →  {path.name}")


if __name__ == "__main__":
    main()
