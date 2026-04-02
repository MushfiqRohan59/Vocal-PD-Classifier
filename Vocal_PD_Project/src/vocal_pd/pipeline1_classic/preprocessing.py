from __future__ import annotations

import pandas as pd


# Columns that are metadata, identifiers, or duplicate label fields and should
# not enter the ML feature matrix.
_NON_FEATURE_COLUMNS = {
    "filepath",
    "group",
    "sample_id",
    "label",
    "label_sheet",
    "Label",
    "Sample ID",
    "Sample",
}


def _encode_sex_column(series: pd.Series) -> pd.Series:
    """
    Encode sex values into a numeric binary feature.

    Mapping:
    - M / MALE -> 1
    - F / FEMALE -> 0

    Any unknown or missing value is converted to NaN so that the model-side
    imputer can handle it inside cross-validation and final fitting.
    """
    normalized = series.astype(str).str.strip().str.upper()
    return normalized.map(
        {
            "M": 1,
            "MALE": 1,
            "F": 0,
            "FEMALE": 0,
        }
    )


def _coerce_object_columns_to_numeric(X: pd.DataFrame) -> pd.DataFrame:
    """
    Convert object columns to numeric where possible.

    This is useful after metadata merges where numeric values may arrive as
    strings. Non-convertible values become NaN intentionally so they can be
    handled later by the estimator pipeline.
    """
    X = X.copy()

    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = pd.to_numeric(X[col], errors="coerce")

    return X


def make_ml_ready(
    df: pd.DataFrame,
    use_age: bool,
    use_sex: bool,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare a dataframe for downstream ML training.

    Responsibilities:
    - extract the target label
    - remove non-feature columns
    - optionally include or exclude age
    - optionally include or exclude sex
    - coerce feature columns to numeric
    - drop columns that are entirely NaN

    Important design note:
    Missing-value imputation is intentionally not performed here.
    Imputation belongs inside the sklearn model pipeline so that it is fit only
    on training folds during cross-validation. This avoids leakage from
    validation or test rows into preprocessing statistics.
    """
    if "label" not in df.columns:
        raise KeyError("Input dataframe must contain a 'label' column.")

    data = df.copy()

    # The label is expected to be binary and already prepared upstream.
    y = data["label"].astype(int)

    # Remove metadata and identifier fields that should never be used as input
    # features.
    feature_cols = [c for c in data.columns if c not in _NON_FEATURE_COLUMNS]
    X = data[feature_cols].copy()

    # Age is optional. If enabled, force numeric conversion so invalid values
    # become NaN and are handled later by the estimator pipeline.
    if not use_age:
        X = X.drop(columns=["age"], errors="ignore")
    elif "age" in X.columns:
        X["age"] = pd.to_numeric(X["age"], errors="coerce")

    # Sex is optional. If enabled, convert common string forms to a numeric
    # representation. Unknown values remain NaN by design.
    if not use_sex:
        X = X.drop(columns=["sex"], errors="ignore")
    elif "sex" in X.columns:
        X["sex"] = _encode_sex_column(X["sex"])

    # Any object-type feature that should be numeric is coerced here. This keeps
    # the returned matrix consistent for downstream sklearn usage.
    X = _coerce_object_columns_to_numeric(X)

    # Columns that are entirely NaN are not usable for modeling and should be
    # removed before training. This often happens when optional metadata fields
    # are absent for the full dataset.
    all_nan_cols = X.columns[X.isna().all()].tolist()
    if all_nan_cols:
        X = X.drop(columns=all_nan_cols)

    return X, y