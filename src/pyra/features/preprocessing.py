"""
Preprocessing pipelines: from raw input columns to the numeric matrix a model needs.

Why this module exists
----------------------
Models need numbers, on comparable scales, with no text. The preprocessing
pipeline does that in two stages:

    raw inputs ──► engineer (sin/cos, hemisphere) ──► encode (scale / one-hot) ──► model

It is an sklearn Pipeline, so:
1. it is FITTED ON TRAINING DATA ONLY: scaler means and the list of known
   categories are learned from the training years and then reused unchanged
   on validation, test and API requests (no information leaks from the future);
2. it is SAVED TOGETHER WITH THE MODEL (step 5) as one object, so the API
   applies exactly the same transformations as training.

Two variants:
    "linear"  numeric features standardised (mean 0, std 1) and one-hot with the
              first category dropped, to avoid the exact linear dependencies seen
              in the R `alias()` analysis (the "dummy-variable trap")
    "tree"    no scaling (trees only compare values within a feature);
              full one-hot encoding

Run it to see the features produced:

    .venv/bin/python -m pyra.features.preprocessing
"""

from typing import Literal

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from pyra.features.engineering import add_engineered_features, engineered_feature_names

ModelFamily = Literal["linear", "tree"]

# Raw input columns that hold categories (text). Everything else is numeric.
CATEGORICAL_INPUTS = {"continent", "climate_zone", "vegetation_type", "region_id", "wind_direction"}
BINARY_FEATURES = ["is_southern_hemisphere"]


def build_preprocessor(input_columns: list[str], model_family: ModelFamily) -> Pipeline:
    """
    Build an unfitted preprocessing pipeline for the given raw input columns.

    Args:
        input_columns: raw columns, normally from feature_policy.model_inputs().
        model_family: "linear" (scaled, drop-first one-hot) or "tree" (unscaled, full one-hot).
    """
    if model_family not in ("linear", "tree"):
        raise ValueError(f"model_family must be 'linear' or 'tree', got {model_family!r}")
    is_linear = model_family == "linear"

    columns_after_engineering = engineered_feature_names(None, input_columns)
    categorical = [c for c in columns_after_engineering if c in CATEGORICAL_INPUTS]
    binary = [c for c in columns_after_engineering if c in BINARY_FEATURES]
    numeric = [c for c in columns_after_engineering if c not in categorical and c not in binary]

    one_hot = OneHotEncoder(
        drop="first" if is_linear else None,
        handle_unknown="ignore",  # a category never seen in training becomes all zeros
        sparse_output=False,
    )
    encoder = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler() if is_linear else "passthrough", numeric),
            ("binary", "passthrough", binary),
            ("categorical", one_hot, categorical),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor = Pipeline([
        ("engineer", FunctionTransformer(add_engineered_features,
                                         feature_names_out=engineered_feature_names)),
        ("encode", encoder),
    ])
    # Keep column names on the output: easier to inspect, explain and debug.
    return preprocessor.set_output(transform="pandas")


def main() -> None:
    """Fit both variants on the training years and show what the model will see."""
    from pyra import config
    from pyra.data.loader import load_raw_dataset
    from pyra.domain.feature_policy import model_inputs
    from pyra.features.engineering import exclude_future_events

    df = exclude_future_events(load_raw_dataset())
    inputs = model_inputs()
    first, last = config.TRAIN_YEARS
    train = df[df["year"].between(first, last)]

    print(f"Raw inputs ({len(inputs)}): {inputs}")
    print(f"Training rows used to fit: {len(train):,} (years {first}-{last})\n")
    for family in ("linear", "tree"):
        features = build_preprocessor(inputs, family).fit_transform(train[inputs])
        print(f"[{family}] {features.shape[1]} model features")
        one_hot_prefixes = tuple(f"{name}_" for name in CATEGORICAL_INPUTS)
        plain = [c for c in features.columns if not c.startswith(one_hot_prefixes)]
        print(f"   numeric/binary ({len(plain)}): {plain}")
        print(f"   one-hot columns: {features.shape[1] - len(plain)}")
        print("   first rows:")
        print(features.iloc[:2, :6].round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
