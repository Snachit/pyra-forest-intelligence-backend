"""
A minimal experiment log: every run leaves a trace you can read and compare.

Why this module exists
----------------------
Reports are overwritten each time a script runs. A log keeps the HISTORY:
which settings were tried, which data was used, which code version, and
what it scored. It is the "experiment tracking" part of MLOps, kept as plain
files so it needs no server (MLflow can replace it later with the same idea).

Layout
------
    runs/
      runs.jsonl                         one summary line per run (append-only)
      20261219-201500_diagnostics/
        run.json                         everything: params, metrics, provenance
        cv_results.csv, ...              any tables the run produced

Each run records: kind, time (UTC), git commit (+ "dirty" if uncommitted
changes), dataset SHA-256, library versions, parameters, metrics.
"""

import json
import platform
import subprocess
from datetime import datetime, timezone

import pandas as pd
import sklearn

from pyra import __version__, config


def git_commit() -> str:
    """Short commit hash, with '-dirty' if there are uncommitted changes; 'unknown' outside git."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.BACKEND_ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=config.BACKEND_ROOT, capture_output=True, text=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_run(kind: str, params: dict, metrics: dict, tables: dict[str, pd.DataFrame] | None = None,
            notes: str = "", runs_dir=None) -> str:
    """Write one run to the log and return its id."""
    runs_dir = runs_dir or config.RUNS_DIR
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%d-%H%M%S}_{kind}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "run_id": run_id,
        "kind": kind,
        "time_utc": started.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "data_sha256": config.EXPECTED_DATA_SHA256,
        "versions": {"pyra": __version__, "python": platform.python_version(),
                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
        "params": params,
        "metrics": metrics,
        "tables": sorted(f"{name}.csv" for name in (tables or {})),
        "notes": notes,
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str) + "\n",
                                      encoding="utf-8")
    for name, table in (tables or {}).items():
        table.to_csv(run_dir / f"{name}.csv", index=False)
    with (runs_dir / "runs.jsonl").open("a", encoding="utf-8") as index:
        summary = {k: record[k] for k in ("run_id", "kind", "time_utc", "git_commit", "metrics")}
        index.write(json.dumps(summary, ensure_ascii=False, default=str) + "\n")
    return run_id


def read_runs(runs_dir=None) -> pd.DataFrame:
    """All logged runs as a table (one row per run)."""
    path = (runs_dir or config.RUNS_DIR) / "runs.jsonl"
    if not path.is_file():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line])
