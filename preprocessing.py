"""Data loading and preprocessing utilities for GA feature selection.

This module intentionally has no import-time execution. Importing it must not
read a local file or start a preprocessing run.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PathLike = Union[str, Path]


def load_data(file_path: PathLike) -> pd.DataFrame:
    """Load a CSV file, normalize column names, and remove exact duplicates.

    Parameters
    ----------
    file_path:
        Path to the input CSV file.

    Returns
    -------
    pandas.DataFrame
        The cleaned dataframe.
    """
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file was not found: {path.resolve()}")

    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()

    # Remove only fully identical rows. Multiple encounters for the same
    # patient are valid observations and must be retained.
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def prepare_data(
    df: pd.DataFrame,
    target_column: str = "ReadmissionWithin_90Days",
    patient_id_column: str = "PatientId",
    return_groups: bool = False,
):
    """Separate features/target and optionally return patient grouping IDs.

    Patient and encounter identifiers are excluded from model features. When
    ``return_groups=True``, PatientId is returned separately so downstream
    splitting can keep all encounters belonging to one patient in one split.

    The target is expected to contain ``Yes`` and ``No`` values. Rows with an
    unknown/missing target are discarded. Missing patient IDs are rejected
    when grouped splitting is requested because safe patient-level separation
    cannot otherwise be guaranteed.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    # Work on a copy and normalize names in case this function is called
    # independently of load_data().
    data = df.copy()
    data.columns = data.columns.astype(str).str.strip()

    if target_column not in data.columns:
        raise KeyError(f"Target column '{target_column}' was not found.")

    if return_groups and patient_id_column not in data.columns:
        raise KeyError(
            f"Patient grouping column '{patient_id_column}' was not found. "
            "Patient-level splitting cannot be performed safely."
        )

    target = (
        data[target_column]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    valid_target = target.notna()
    data = data.loc[valid_target].copy()
    y = target.loc[valid_target].astype("int8").reset_index(drop=True)

    groups: Optional[pd.Series] = None
    if return_groups:
        groups = data[patient_id_column].reset_index(drop=True)
        if groups.isna().any():
            missing_count = int(groups.isna().sum())
            raise ValueError(
                f"{missing_count} rows have a missing '{patient_id_column}'. "
                "Resolve these identifiers before performing a patient-level split."
            )

    # IDs must never be supplied to the classifier as predictive features.
    id_columns = [patient_id_column, "EncounterId"]
    X = data.drop(
        columns=id_columns + [target_column],
        errors="ignore",
    ).reset_index(drop=True)

    if X.empty:
        raise ValueError("No feature columns remain after removing IDs and target.")

    if return_groups:
        return X, y, groups
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build numerical and categorical preprocessing pipelines.

    Fit the returned transformer on the training partition only. The same
    fitted transformer should then be used to transform validation and test
    partitions to prevent preprocessing leakage.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column for column in X.columns if column not in numerical_columns
    ]

    transformers = []

    if numerical_columns:
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numerical_pipeline, numerical_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="constant", fill_value="Unknown"),
                ),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_columns))

    if not transformers:
        raise ValueError("No numerical or categorical features were found.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )