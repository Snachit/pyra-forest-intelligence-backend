"""Tests for the run log and the size-class confusion matrix."""

import json

import numpy as np
import pandas as pd

from pyra.evaluation.size_classes import SIZE_CLASSES, class_summary, size_class, size_confusion
from pyra.tracking.run_log import log_run, read_runs


def test_size_class_limits():
    assert size_class([999, 1_000, 9_999, 10_000, 50_000, 1e7]).tolist() == [0, 1, 1, 2, 3, 3]


def test_perfect_prediction_is_all_diagonal():
    y = np.array([10, 5_000, 20_000, 1e6])
    confusion = size_confusion(y, y)
    assert np.trace(confusion.to_numpy()) == 4 and list(confusion.index) == SIZE_CLASSES
    assert class_summary(confusion) == {"exact_class_rate": 1.0, "within_one_class_rate": 1.0,
                                        "classes_ever_predicted": 4}


def test_constant_prediction_uses_one_column():
    y = np.array([10, 5_000, 20_000, 1e6])
    summary = class_summary(size_confusion(y, np.full(4, 5_000.0)))
    assert summary["classes_ever_predicted"] == 1 and summary["exact_class_rate"] == 0.25
    assert summary["within_one_class_rate"] == 0.75


def test_log_run_writes_record_tables_and_index(tmp_path):
    run_id = log_run("unit", params={"a": 1}, metrics={"rmse_log": 2.0},
                     tables={"scores": pd.DataFrame({"x": [1, 2]})}, runs_dir=tmp_path)
    record = json.loads((tmp_path / run_id / "run.json").read_text())
    assert record["kind"] == "unit" and record["metrics"] == {"rmse_log": 2.0}
    assert record["git_commit"] and record["data_sha256"]
    assert (tmp_path / run_id / "scores.csv").is_file()
    log_run("unit", params={}, metrics={"rmse_log": 1.9}, runs_dir=tmp_path)
    assert len(read_runs(tmp_path)) == 2
