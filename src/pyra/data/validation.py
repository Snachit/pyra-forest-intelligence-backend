"""
Dataset validation: check that the data matches what the pipeline assumes.

Why this module exists
----------------------
A model trained on silently broken data gives silently wrong answers. Before
training, we check structure (columns, types), content (missing values,
ranges, unique ids, date consistency) and identity (checksum).

Two levels of issue:
    error    the pipeline's assumptions are broken; training must stop
    warning  a KNOWN data issue (documented in the audit) that later steps
             handle explicitly, e.g. future-dated events

Usage:
    report = validate_dataset(df, sha256=file_sha256(path))
    report.raise_if_errors()
"""

from dataclasses import dataclass, field

import pandas as pd
from pandas.api import types as ptypes

from pyra import config
from pyra.domain import feature_policy

# --------------------------------------------------------------------------- #
# Expected schema: column -> kind
# --------------------------------------------------------------------------- #
STRING, INTEGER, FLOAT, BINARY, DATE = "string", "integer", "float", "binary", "date"

EXPECTED_SCHEMA: dict[str, str] = {
    "event_id": STRING, "date": DATE, "year": INTEGER, "month": INTEGER,
    "day_of_year": INTEGER, "season": STRING, "region_id": STRING, "region_name": STRING,
    "country": STRING, "continent": STRING, "latitude": FLOAT, "longitude": FLOAT,
    "climate_zone": STRING, "vegetation_type": STRING, "fire_radiative_power_mw": FLOAT,
    "burn_area_hectares": FLOAT, "burn_area_km2": FLOAT, "severity": STRING,
    "fire_duration_days": INTEGER, "contained": BINARY, "human_caused": BINARY,
    "detection_satellite": STRING, "detection_confidence": STRING,
    "co2_emissions_tonnes": FLOAT, "pm25_emissions_tonnes": FLOAT,
    "pm10_emissions_tonnes": FLOAT, "co_emissions_tonnes": FLOAT, "ch4_emissions_tonnes": FLOAT,
    "air_temp_celsius": FLOAT, "relative_humidity_pct": FLOAT, "wind_speed_kmh": FLOAT,
    "wind_direction": STRING, "drought_index": FLOAT, "structures_threatened": INTEGER,
    "structures_destroyed": INTEGER, "evacuation_orders": BINARY, "people_evacuated": INTEGER,
    "enso_phase": FLOAT, "climate_anomaly_year": BINARY,
}

# Physically or logically valid ranges (inclusive). Only columns the pipeline relies on.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "latitude": (-90, 90),
    "longitude": (-180, 180),
    "month": (1, 12),
    "day_of_year": (1, 366),
    "year": (1900, 2100),
}


# --------------------------------------------------------------------------- #
# Report objects
# --------------------------------------------------------------------------- #
@dataclass
class ValidationIssue:
    level: str  # "error" or "warning"
    check: str  # short name of the check that found it
    message: str


class DataValidationError(ValueError):
    """Raised when the dataset breaks an assumption of the pipeline."""


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.level == "warning"]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        n_errors, n_warnings = len(self.errors), len(self.warnings)
        lines = [f"Validation: {'PASSED' if self.is_valid else 'FAILED'} "
                 f"({n_errors} error{'s' * (n_errors != 1)}, "
                 f"{n_warnings} warning{'s' * (n_warnings != 1)})"]
        lines += [f"  [{i.level.upper():7s}] {i.check}: {i.message}" for i in self.issues]
        return "\n".join(lines)

    def raise_if_errors(self) -> None:
        if not self.is_valid:
            raise DataValidationError(self.summary())


# --------------------------------------------------------------------------- #
# Individual checks: each returns a list of issues
# --------------------------------------------------------------------------- #
def _check_columns(df: pd.DataFrame) -> list[ValidationIssue]:
    issues = []
    missing = [c for c in EXPECTED_SCHEMA if c not in df.columns]
    unexpected = [c for c in df.columns if c not in EXPECTED_SCHEMA]
    if missing:
        issues.append(ValidationIssue("error", "columns", f"missing columns: {missing}"))
    if unexpected:
        issues.append(ValidationIssue("error", "columns", f"unexpected columns: {unexpected}"))

    # Every column must have a role in the feature policy, so none can slip into the model.
    unclassified = [c for c in df.columns if c not in feature_policy.classified_columns()]
    if unclassified:
        issues.append(ValidationIssue("error", "feature_policy",
                                      f"columns without a role in the feature policy: {unclassified}"))
    return issues


def _has_kind(series: pd.Series, kind: str) -> bool:
    if kind == DATE:
        return ptypes.is_datetime64_any_dtype(series)
    if kind == STRING:
        return ptypes.is_string_dtype(series) or ptypes.is_object_dtype(series)
    if kind == INTEGER:
        return ptypes.is_integer_dtype(series)
    if kind == FLOAT:
        return ptypes.is_numeric_dtype(series) and not ptypes.is_bool_dtype(series)
    if kind == BINARY:
        return ptypes.is_integer_dtype(series) and series.dropna().isin([0, 1]).all()
    raise ValueError(f"Unknown kind: {kind}")


def _check_types(df: pd.DataFrame) -> list[ValidationIssue]:
    wrong = [f"{c} (expected {kind}, got {df[c].dtype})"
             for c, kind in EXPECTED_SCHEMA.items()
             if c in df.columns and not _has_kind(df[c], kind)]
    return [ValidationIssue("error", "types", "; ".join(wrong))] if wrong else []


def _check_missing_values(df: pd.DataFrame) -> list[ValidationIssue]:
    counts = df.isna().sum()
    counts = counts[counts > 0]
    if counts.empty:
        return []
    return [ValidationIssue("error", "missing_values", f"missing values: {counts.to_dict()}")]


def _check_ranges(df: pd.DataFrame) -> list[ValidationIssue]:
    issues = []
    for column, (low, high) in VALID_RANGES.items():
        if column in df.columns and ptypes.is_numeric_dtype(df[column]):
            outside = int((~df[column].between(low, high)).sum())
            if outside:
                issues.append(ValidationIssue("error", "ranges",
                                              f"{column}: {outside} values outside [{low}, {high}]"))

    target = config.TARGET_COLUMN
    if target in df.columns and ptypes.is_numeric_dtype(df[target]):
        not_positive = int((df[target] <= 0).sum())
        if not_positive:
            issues.append(ValidationIssue("error", "ranges",
                                          f"{target}: {not_positive} values <= 0 (log1p target needs > 0)"))
    return issues


def _check_unique_ids(df: pd.DataFrame) -> list[ValidationIssue]:
    if "event_id" not in df.columns:
        return []
    duplicates = int(df["event_id"].duplicated().sum())
    if duplicates:
        return [ValidationIssue("error", "unique_ids", f"{duplicates} duplicated event_id values")]
    return []


def _check_date_consistency(df: pd.DataFrame) -> list[ValidationIssue]:
    needed = {"date", "year", "month", "day_of_year"}
    if not needed.issubset(df.columns) or not ptypes.is_datetime64_any_dtype(df["date"]):
        return []
    mismatches = int(((df["date"].dt.year != df["year"])
                      | (df["date"].dt.month != df["month"])
                      | (df["date"].dt.day_of_year != df["day_of_year"])).sum())
    if mismatches:
        return [ValidationIssue("error", "date_consistency",
                                f"{mismatches} rows where date disagrees with year/month/day_of_year")]
    return []


def _check_known_issues(df: pd.DataFrame) -> list[ValidationIssue]:
    """Known, documented problems: reported as warnings because later steps handle them."""
    issues = []
    if "date" in df.columns and ptypes.is_datetime64_any_dtype(df["date"]):
        cutoff = pd.Timestamp(config.EVENT_DATE_CUTOFF)
        future = int((df["date"] > cutoff).sum())
        if future:
            issues.append(ValidationIssue(
                "warning", "future_dated",
                f"{future} events dated after the cut-off {config.EVENT_DATE_CUTOFF} "
                f"(excluded in the features step, decision D6)"))
    return issues


def _check_checksum(sha256: str | None) -> list[ValidationIssue]:
    if sha256 is None or sha256 == config.EXPECTED_DATA_SHA256:
        return []
    return [ValidationIssue(
        "warning", "checksum",
        "file differs from the audited dataset; audit findings and results may not apply")]


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def validate_dataset(df: pd.DataFrame, sha256: str | None = None) -> ValidationReport:
    """
    Run every check and collect the issues (does not raise).

    Args:
        df: the dataset as returned by load_raw_dataset().
        sha256: the file's checksum, if known, to confirm it is the audited file.
    """
    report = ValidationReport()
    for check in (_check_columns, _check_types, _check_missing_values, _check_ranges,
                  _check_unique_ids, _check_date_consistency, _check_known_issues):
        report.issues.extend(check(df))
    report.issues.extend(_check_checksum(sha256))
    return report
