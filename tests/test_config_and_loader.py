"""Tests for path resolution (config) and file reading (loader)."""

from pathlib import Path

import pytest

from pyra import config
from pyra.data.loader import DatasetNotFoundError, file_sha256, load_raw_dataset


def test_backend_root_is_the_folder_containing_src():
    assert (config.BACKEND_ROOT / "src" / "pyra" / "config.py").is_file()


def test_default_data_path_is_inside_backend(monkeypatch):
    monkeypatch.delenv(config.DATA_PATH_ENV_VAR, raising=False)
    assert config.get_data_path() == config.BACKEND_ROOT / "Data" / "wildfire_events.csv"


def test_environment_variable_overrides_data_path(monkeypatch, tmp_path):
    custom = tmp_path / "other.csv"
    monkeypatch.setenv(config.DATA_PATH_ENV_VAR, str(custom))
    assert config.get_data_path() == custom.resolve()


def test_missing_file_gives_clear_error(tmp_path):
    missing = tmp_path / "nope.csv"
    with pytest.raises(DatasetNotFoundError) as error:
        load_raw_dataset(missing)
    message = str(error.value)
    assert str(missing) in message
    assert config.DATA_PATH_ENV_VAR in message


def test_loader_works_from_another_working_directory(monkeypatch, tmp_path, real_dataset):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(config.DATA_PATH_ENV_VAR, raising=False)
    assert load_raw_dataset().shape == real_dataset.shape


def test_real_dataset_shape_and_date_type(real_dataset):
    assert real_dataset.shape == (9277, 39)
    assert str(real_dataset["date"].dtype).startswith("datetime64")


def test_checksum_matches_audited_file(real_dataset):
    assert file_sha256(config.get_data_path()) == config.EXPECTED_DATA_SHA256


def test_sha256_of_known_content(tmp_path: Path):
    file = tmp_path / "x.txt"
    file.write_bytes(b"abc")
    assert file_sha256(file) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
