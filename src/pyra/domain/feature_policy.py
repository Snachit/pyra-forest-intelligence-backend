"""
Feature policy: the role of every dataset column, with the reason for it.

Why this module exists
----------------------
Which columns may be used to predict burned area BEFORE ignition is a
business rule, not a technical detail, so it lives in the domain layer.
Every one of the 39 columns gets exactly one role. The data-validation step
checks this, so a new or renamed column can never silently become a model
input.

Roles
-----
TARGET            the value to predict
CORE_INPUTS       used by the main model (plausibly known before ignition)
ABLATION_INPUTS   tested only in clearly labelled side experiments
SPLIT_COLUMNS     used to split or filter data, never as model inputs
EXCLUDED          never used as inputs (leakage, redundant or unreliable)

Evidence for every decision: reports/dataset_audit.md and
reports/dataset_provenance.md.
"""

TARGET = "burn_area_hectares"

# Raw columns feeding the main model. Step 3 engineers them into model features:
# day_of_year -> sin/cos, latitude -> also a hemisphere flag.
CORE_INPUTS: dict[str, str] = {
    "day_of_year": "Known in advance; encoded cyclically (replaces month and season).",
    "latitude": "Location of interest; also gives the hemisphere.",
    "longitude": "Location of interest.",
    "continent": "Static descriptor; generalises to unseen regions.",
    "climate_zone": "Static landscape descriptor.",
    "vegetation_type": "Static fuel proxy.",
}

# Side experiments only, each reported separately from the main model.
ABLATION_INPUTS: dict[str, str] = {
    "region_id": "Region identity; only meaningful for regions seen in training.",
    "air_temp_celsius": "Measurement timing unverifiable; assumed pre-ignition only in the ablation.",
    "relative_humidity_pct": "Measurement timing unverifiable.",
    "wind_speed_kmh": "Measurement timing unverifiable.",
    "wind_direction": "Measurement timing unverifiable.",
    "drought_index": "Timing unverifiable; signal exists only through anomaly years.",
}

SPLIT_COLUMNS: dict[str, str] = {
    "date": "Filters future-dated events (cut-off in config).",
    "year": "Defines the chronological train/validation/test split.",
}

EXCLUDED: dict[str, str] = {
    # Leakage: derived from the target or only known during/after the fire
    "burn_area_km2": "Leakage: the target divided by 100.",
    "severity": "Leakage: exact rule on burned area and fire radiative power.",
    "fire_radiative_power_mw": "Leakage: measured on an active fire, after ignition.",
    "fire_duration_days": "Leakage: known only after the fire.",
    "contained": "Leakage: outcome of firefighting.",
    "human_caused": "Not available before ignition (post-fire investigation).",
    "detection_satellite": "Leakage: exists only after detection; anachronistic values.",
    "detection_confidence": "Leakage: exists only after detection.",
    "co2_emissions_tonnes": "Leakage: computed from burned area.",
    "pm25_emissions_tonnes": "Leakage: computed from burned area.",
    "pm10_emissions_tonnes": "Leakage: computed from burned area.",
    "co_emissions_tonnes": "Leakage: computed from burned area.",
    "ch4_emissions_tonnes": "Leakage: computed from burned area.",
    "structures_threatened": "Leakage: assessed during the fire; follows from severity.",
    "structures_destroyed": "Leakage: post-event damage.",
    "evacuation_orders": "Leakage: set for every Extreme fire; follows from severity.",
    "people_evacuated": "Leakage: post-event count.",
    "climate_anomaly_year": "Hindsight label of famous disaster seasons (used for evaluation breakdown only).",
    # Unreliable
    "enso_phase": "Not real ENSO: an exact sine wave of the year.",
    "season": "Wrong for 1,775 Southern-Hemisphere events; redundant with day_of_year.",
    # Redundant or identifiers
    "event_id": "Identifier.",
    "region_name": "Same information as region_id.",
    "country": "Determined by region.",
    "month": "Determined by day_of_year.",
}

ROLES: dict[str, dict[str, str]] = {
    "core_input": CORE_INPUTS,
    "ablation_input": ABLATION_INPUTS,
    "split": SPLIT_COLUMNS,
    "excluded": EXCLUDED,
}


def classified_columns() -> list[str]:
    """Every column the policy knows about, target included."""
    columns = [TARGET]
    for role_columns in ROLES.values():
        columns.extend(role_columns)
    return columns


def role_of(column: str) -> str:
    """Return the role of a column, or raise KeyError if the policy does not classify it."""
    if column == TARGET:
        return "target"
    for role, role_columns in ROLES.items():
        if column in role_columns:
            return role
    raise KeyError(f"Column '{column}' has no role in the feature policy.")


class FeaturePolicyViolation(ValueError):
    """Raised when code asks to use a column the policy does not allow as a model input."""


def model_inputs(extra_inputs: tuple[str, ...] = ()) -> list[str]:
    """
    Raw columns a model may receive: the core inputs, plus optional ablation inputs.

    This is the ONLY way the pipeline chooses its input columns. Asking for a
    target, split or excluded column (e.g. `severity`) raises an error, so a
    leaking column cannot be added by mistake.
    """
    not_allowed = [c for c in extra_inputs if c not in ABLATION_INPUTS]
    if not_allowed:
        reasons = {c: EXCLUDED.get(c, SPLIT_COLUMNS.get(c, "not an ablation input")) for c in not_allowed}
        raise FeaturePolicyViolation(f"Not allowed as model inputs: {reasons}")
    return list(CORE_INPUTS) + [c for c in extra_inputs if c not in CORE_INPUTS]


def _check_policy_is_consistent() -> None:
    """Fail at import time if a column was given two roles by mistake."""
    columns = classified_columns()
    duplicates = sorted({c for c in columns if columns.count(c) > 1})
    if duplicates:
        raise RuntimeError(f"Feature policy gives several roles to: {duplicates}")


_check_policy_is_consistent()
