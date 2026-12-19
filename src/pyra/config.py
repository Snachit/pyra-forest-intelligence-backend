"""
Central configuration: file locations and experiment settings.

Why this module exists
----------------------
Every other module imports paths and settings from here. No other module
builds a file path or hard-codes a year, so a change is made in exactly one
place and every experiment can say which settings it used.

How paths are resolved
----------------------
Paths are anchored on THIS file's location, never on the terminal's current
working directory, so the code behaves the same from any folder, a notebook,
the API server or a test runner.

    src/pyra/config.py  ->  parents[0] = src/pyra
                            parents[1] = src
                            parents[2] = backend root

The dataset location can be overridden with the environment variable
PYRA_DATA_PATH, set in the shell or in a git-ignored `.env` file at the backend
root (useful on another machine, in Docker, or in CI).
"""

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Locations
# --------------------------------------------------------------------------- #
BACKEND_ROOT = Path(__file__).resolve().parents[2]

# Optional local overrides. Variables already set in the shell take priority.
load_dotenv(BACKEND_ROOT / ".env")

DATA_DIR = BACKEND_ROOT / "Data"
DEFAULT_DATA_PATH = DATA_DIR / "wildfire_events.csv"
MODELS_DIR = BACKEND_ROOT / "models"
REPORTS_DIR = BACKEND_ROOT / "reports"
RUNS_DIR = BACKEND_ROOT / "runs"          # experiment log (one folder per run)

DATA_PATH_ENV_VAR = "PYRA_DATA_PATH"

# SHA-256 of the exact file the audits and models were built on.
# A different hash means a different dataset: results are no longer comparable.
EXPECTED_DATA_SHA256 = "c2daba4a11ef61f6ce0ca8f729624cbf620b316ccfeee32b9dff3c3604b8222c"


def get_data_path() -> Path:
    """Return the dataset path: PYRA_DATA_PATH if set, otherwise Data/wildfire_events.csv."""
    override = os.environ.get(DATA_PATH_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_DATA_PATH


# --------------------------------------------------------------------------- #
# Experiment settings (approved decisions, see docs/workmap.md §2)
# --------------------------------------------------------------------------- #
TARGET_COLUMN = "burn_area_hectares"  # D9: modelled as log1p, back-transformed with expm1

# D6: events dated after this day cannot be real observations (they were in the
# future when the project was audited). They are excluded in code; the CSV is never edited.
EVENT_DATE_CUTOFF = date(2026, 12, 18)

# D8: chronological split, inclusive year ranges.
TRAIN_YEARS = (2001, 2020)
VALIDATION_YEARS = (2021, 2022)
TEST_YEARS = (2023, 2026)

RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
# Browser origins allowed to call the API (the dashboard). Comma-separated in
# the environment, e.g. PYRA_CORS_ORIGINS="http://localhost:3000,https://pyra.example".
CORS_ORIGINS_ENV_VAR = "PYRA_CORS_ORIGINS"
CORS_ORIGINS = [origin.strip() for origin in
                os.environ.get(CORS_ORIGINS_ENV_VAR, "http://localhost:3000,http://127.0.0.1:3000").split(",")
                if origin.strip()]
