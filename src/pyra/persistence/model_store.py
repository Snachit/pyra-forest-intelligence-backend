"""
Model store: save and load a trained model together with its model card.

Why this module exists
----------------------
A saved model is useless, even dangerous, without knowing what it is: which
data, which features, which settings, how good. So every model is saved as a
pair:

    models/<version>.joblib           the fitted pipeline (binary, not in git)
    models/<version>.model_card.json  its description (text, in git)

On loading, the library versions are compared with the ones used for training:
a pickled scikit-learn model is only guaranteed to work with the same version.
"""

import json
import warnings
from pathlib import Path

import joblib
import sklearn

from pyra import config

DEFAULT_VERSION = "pyra_v1"


class ModelNotFoundError(FileNotFoundError):
    """Raised when no trained model exists at the expected location."""


def model_paths(version: str = DEFAULT_VERSION, models_dir: Path = config.MODELS_DIR) -> tuple[Path, Path]:
    return models_dir / f"{version}.joblib", models_dir / f"{version}.model_card.json"


def save_model(model, card: dict, version: str = DEFAULT_VERSION,
               models_dir: Path = config.MODELS_DIR) -> tuple[Path, Path]:
    """Write the fitted model and its card. Returns both paths."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path, card_path = model_paths(version, models_dir)
    joblib.dump(model, model_path)
    card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return model_path, card_path


def load_model(version: str = DEFAULT_VERSION, models_dir: Path = config.MODELS_DIR):
    """
    Load a model and its card.

    Raises:
        ModelNotFoundError: the model has not been trained yet (with the command to fix it).
    """
    model_path, card_path = model_paths(version, models_dir)
    if not model_path.is_file() or not card_path.is_file():
        raise ModelNotFoundError(
            f"No trained model '{version}' in {models_dir}. "
            f"Train it with: python -m pyra.training.train"
        )
    card = json.loads(card_path.read_text(encoding="utf-8"))
    trained_with = card.get("environment", {}).get("scikit-learn")
    if trained_with and trained_with != sklearn.__version__:
        warnings.warn(f"Model trained with scikit-learn {trained_with}, "
                      f"running {sklearn.__version__}: predictions may differ.")
    return joblib.load(model_path), card


def update_card(card: dict, version: str = DEFAULT_VERSION, models_dir: Path = config.MODELS_DIR) -> Path:
    """
    Rewrite only the model card (e.g. to record the final test evaluation).

    The model file itself is left untouched: evaluating a model must never change it.
    """
    _, card_path = model_paths(version, models_dir)
    if not card_path.is_file():
        raise ModelNotFoundError(f"No model card '{version}' in {models_dir}.")
    card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return card_path


def serving_metadata_path(version: str = DEFAULT_VERSION, models_dir: Path = config.MODELS_DIR) -> Path:
    """Region presets and uncertainty interval used by the API (built by training.serving_metadata)."""
    return models_dir / f"{version}.serving.json"


def load_serving_metadata(version: str = DEFAULT_VERSION, models_dir: Path = config.MODELS_DIR) -> dict:
    path = serving_metadata_path(version, models_dir)
    if not path.is_file():
        raise ModelNotFoundError(f"No serving metadata '{path.name}' in {models_dir}. "
                                 "Build it with: python -m pyra.training.serving_metadata")
    return json.loads(path.read_text(encoding="utf-8"))
