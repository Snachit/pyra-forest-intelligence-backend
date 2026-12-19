"""
The modelling dataset: load → validate → apply the row policy.

Why this module exists
----------------------
Every use case (baselines, training, evaluation, experiments) must start
from exactly the same rows. This function is that single starting point:
if validation finds an error, nothing downstream runs.
"""

import pandas as pd

from pyra import config
from pyra.data.loader import file_sha256, load_raw_dataset
from pyra.data.validation import validate_dataset
from pyra.features.engineering import exclude_future_events


def load_modelling_dataset() -> pd.DataFrame:
    """
    Return the validated dataset without future-dated events (decision D6).

    Raises:
        DataValidationError: the file breaks an assumption of the pipeline.
    """
    path = config.get_data_path()
    df = load_raw_dataset(path)
    validate_dataset(df, sha256=file_sha256(path)).raise_if_errors()
    return exclude_future_events(df)
