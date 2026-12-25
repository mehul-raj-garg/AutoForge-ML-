"""Transparent preprocessing for AutoForge-ML.

This module turns a raw, validated dataframe into train/test matrices that
scikit-learn models can use. Every automated choice is recorded as a
``PreprocessingDecision`` with a plain-language reason, so the user can see
exactly what was done to their data and why.

Like the rest of ``autoforge_ml``, nothing here imports Streamlit.

Leakage rule: the train/test split happens BEFORE any statistic is learned
(imputation medians, scaling means, category lists). The fitted transformer
only ever sees training rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ProblemType = Literal["classification", "regression"]

MIN_ROWS = 10


@dataclass(frozen=True)
class PreprocessingConfig:
    """Thresholds that drive the automated decisions."""

    test_size: float = 0.2
    random_state: int = 42
    # Drop a column when at least this share of its values is missing.
    max_missing_ratio: float = 0.60
    # Text/integer column whose values are (almost) all different -> an ID.
    id_unique_ratio: float = 0.95
    # Categorical columns with more distinct values than this are dropped.
    max_categories: int = 50
    scale_numeric: bool = True


@dataclass(frozen=True)
class PreprocessingDecision:
    """One automated step, explained in plain language."""

    step: str  # e.g. "clean_target", "drop_column", "impute", "encode", "scale", "split"
    column: str | None
    action: str
    reason: str


@dataclass
class PreprocessingResult:
    """Everything later phases (training, evaluation) need."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    transformer: ColumnTransformer
    decisions: list[PreprocessingDecision] = field(default_factory=list)
    dropped_columns: dict[str, str] = field(default_factory=dict)
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    problem_type: ProblemType = "classification"

    @property
    def feature_names(self) -> list[str]:
        return list(self.X_train.columns)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _is_text_like(series: pd.Series) -> bool:
    return (
        ptypes.is_object_dtype(series)
        or ptypes.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def _blank_to_nan(dataframe: pd.DataFrame, decisions: list[PreprocessingDecision]) -> pd.DataFrame:
    """Treat whitespace-only strings as missing values."""
    cleaned = dataframe.copy()
    for column in cleaned.columns:
        series = cleaned[column]
        if not (ptypes.is_object_dtype(series) or ptypes.is_string_dtype(series)):
            continue
        as_text = series.astype("string")
        blank = as_text.str.strip().eq("").fillna(False)
        count = int(blank.sum())
        if count:
            cleaned[column] = series.mask(blank.to_numpy(), np.nan)
            decisions.append(
                PreprocessingDecision(
                    "clean_values",
                    str(column),
                    f"Converted {count:,} whitespace-only value(s) to missing",
                    "Blank text carries no information, so it is handled like any other "
                    "missing value.",
                )
            )
    return cleaned


def _column_drop_reason(series: pd.Series, config: PreprocessingConfig) -> str | None:
    """Return a plain-language reason to drop the column, or None to keep it."""
    n_rows = len(series)
    non_missing = series.dropna()
    unique_count = int(non_missing.nunique())

    if ptypes.is_complex_dtype(series):
        return "it contains complex numbers, which standard models cannot use"
    if ptypes.is_timedelta64_dtype(series):
        return "it contains duration values, which are not supported yet"
    if ptypes.is_datetime64_any_dtype(series):
        return "it is a date/time column; date feature extraction is not supported yet"

    missing_ratio = 1 - len(non_missing) / n_rows if n_rows else 1.0
    if missing_ratio >= config.max_missing_ratio:
        return (
            f"{missing_ratio:.0%} of its values are missing "
            f"(limit is {config.max_missing_ratio:.0%}), too little to learn from"
        )

    if unique_count <= 1:
        return "every row has the same value, so it cannot help predict anything"

    is_integer = ptypes.is_integer_dtype(series)
    if (_is_text_like(series) or is_integer) and n_rows:
        unique_ratio = unique_count / len(non_missing)
        if unique_ratio >= config.id_unique_ratio:
            return (
                f"{unique_ratio:.0%} of its values are unique, so it looks like an "
                "identifier (e.g. a name or ID) rather than a useful feature"
            )

    if _is_text_like(series) and unique_count > config.max_categories:
        return (
            f"it has {unique_count:,} different categories "
            f"(limit is {config.max_categories}), which would create too many columns"
        )

    return None


def _build_transformer(
    numeric: list[str],
    categorical: list[str],
    config: PreprocessingConfig,
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if config.scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    transformer = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    transformer.set_output(transform="pandas")
    return transformer


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def preprocess(
    dataframe: pd.DataFrame,
    target: str,
    problem_type: ProblemType,
    config: PreprocessingConfig | None = None,
) -> PreprocessingResult:
    """Clean, split and encode ``dataframe`` for modelling.

    Raises ``ValueError`` when the data cannot be prepared (for example too few
    rows, or no usable feature columns after cleaning).
    """
    config = config or PreprocessingConfig()
    decisions: list[PreprocessingDecision] = []
    dropped: dict[str, str] = {}

    if target not in dataframe.columns:
        raise ValueError(f"Target column '{target}' was not found in the dataset.")
    if problem_type not in ("classification", "regression"):
        raise ValueError("problem_type must be 'classification' or 'regression'.")

    data = _blank_to_nan(dataframe, decisions)

    # 1. Clean the target: a row without a usable label cannot be learned from.
    target_series = data[target]
    bad_target = target_series.isna()
    if problem_type == "regression" and ptypes.is_numeric_dtype(target_series):
        bad_target = bad_target | np.isinf(target_series.astype("float64"))
    removed = int(bad_target.sum())
    if removed:
        data = data.loc[~bad_target]
        decisions.append(
            PreprocessingDecision(
                "clean_target",
                target,
                f"Removed {removed:,} row(s) with a missing or infinite target",
                "A row without a known answer cannot be used to train or test a model.",
            )
        )
    if len(data) < MIN_ROWS:
        raise ValueError(
            f"Only {len(data)} usable row(s) remain; at least {MIN_ROWS} are needed to train a model."
        )

    y = data[target]
    features = data.drop(columns=[target])

    # 2. Drop columns that would hurt or cannot be used.
    for column in list(features.columns):
        reason = _column_drop_reason(features[column], config)
        if reason is not None:
            dropped[str(column)] = reason
            decisions.append(
                PreprocessingDecision("drop_column", str(column), "Dropped the column", f"Because {reason}.")
            )
            features = features.drop(columns=[column])

    if features.empty:
        raise ValueError("No usable feature columns remain after automatic cleaning.")

    # 3. Split BEFORE learning anything, to avoid data leakage.
    stratify = None
    if problem_type == "classification":
        smallest_class = int(y.value_counts().min())
        if smallest_class >= 2:
            stratify = y
        else:
            decisions.append(
                PreprocessingDecision(
                    "split",
                    target,
                    "Used a plain random split instead of a stratified one",
                    "At least one class has a single example, so it cannot be spread "
                    "across both the training and test sets.",
                )
            )

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        features,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify,
    )
    X_train_raw = X_train_raw.copy()
    X_test_raw = X_test_raw.copy()
    split_note = " (class proportions kept equal in both sets)" if stratify is not None else ""
    decisions.append(
        PreprocessingDecision(
            "split",
            None,
            f"Split the data into {len(X_train_raw):,} training rows and {len(X_test_raw):,} test rows"
            f"{split_note}",
            f"{1 - config.test_size:.0%} is used to teach the model and {config.test_size:.0%} is "
            f"held back to test it on unseen data. Seed {config.random_state} makes this repeatable.",
        )
    )

    # 4. Decide column roles.
    numeric: list[str] = []
    categorical: list[str] = []
    for column in X_train_raw.columns:
        series = X_train_raw[column]
        if ptypes.is_bool_dtype(series):
            X_train_raw[column] = series.astype("float64")
            X_test_raw[column] = X_test_raw[column].astype("float64")
            numeric.append(str(column))
        elif ptypes.is_numeric_dtype(series):
            numeric.append(str(column))
        else:
            categorical.append(str(column))

    # Booleans stored as object (True/False/NaN) are treated as categories.
    # Replace infinities in numeric columns with missing so they get imputed.
    for column in numeric:
        for frame in (X_train_raw, X_test_raw):
            col = frame[column].astype("float64")
            if np.isinf(col).any():
                frame[column] = col.replace([np.inf, -np.inf], np.nan)
                decisions.append(
                    PreprocessingDecision(
                        "clean_values",
                        column,
                        "Replaced infinite value(s) with missing",
                        "Infinite numbers break most models, so they are filled in like missing values.",
                    )
                )

    # Make sure categorical columns are plain strings so the encoder sees one type.
    for column in categorical:
        for frame in (X_train_raw, X_test_raw):
            frame[column] = frame[column].astype("object").where(frame[column].notna(), np.nan)
            frame[column] = frame[column].map(lambda v: v if pd.isna(v) else str(v))

    transformer = _build_transformer(numeric, categorical, config)

    # 5. Learn imputation / scaling / encoding from TRAINING rows only.
    X_train = transformer.fit_transform(X_train_raw)
    X_test = transformer.transform(X_test_raw)

    # 6. Log what the pipeline does, using training-set statistics.
    for column in numeric:
        missing = int(X_train_raw[column].isna().sum() + X_test_raw[column].isna().sum())
        if missing:
            median = float(X_train_raw[column].median())
            decisions.append(
                PreprocessingDecision(
                    "impute",
                    column,
                    f"Filled {missing:,} missing value(s) with the median ({median:,.3f})",
                    "The median is not thrown off by extreme values, and it is calculated "
                    "from training rows only.",
                )
            )
    for column in categorical:
        missing = int(X_train_raw[column].isna().sum() + X_test_raw[column].isna().sum())
        if missing:
            mode_values = X_train_raw[column].mode(dropna=True)
            mode = mode_values.iloc[0] if len(mode_values) else "unknown"
            decisions.append(
                PreprocessingDecision(
                    "impute",
                    column,
                    f"Filled {missing:,} missing value(s) with the most common category ('{mode}')",
                    "A category column has no average, so the most frequent value is the safest fill.",
                )
            )
    if categorical:
        encoder = transformer.named_transformers_["categorical"].named_steps["encode"]
        for column, categories in zip(categorical, encoder.categories_, strict=True):
            decisions.append(
                PreprocessingDecision(
                    "encode",
                    column,
                    f"One-hot encoded into {len(categories)} 0/1 column(s)",
                    "Models need numbers, so each category becomes its own yes/no column. "
                    "Categories first seen in the test set are ignored safely.",
                )
            )
    if numeric and config.scale_numeric:
        decisions.append(
            PreprocessingDecision(
                "scale",
                None,
                f"Standardised {len(numeric)} numeric column(s) to mean 0 and standard deviation 1",
                "Columns measured on very different scales (e.g. age vs. income) would otherwise "
                "dominate distance- and gradient-based models.",
            )
        )

    return PreprocessingResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        transformer=transformer,
        decisions=decisions,
        dropped_columns=dropped,
        numeric_columns=numeric,
        categorical_columns=categorical,
        problem_type=problem_type,
    )


def decisions_to_rows(decisions: list[PreprocessingDecision]) -> list[dict[str, str]]:
    """Format the decision log for display in a table."""
    return [
        {
            "Step": decision.step.replace("_", " ").title(),
            "Column": decision.column or "—",
            "Action": decision.action,
            "Why": decision.reason,
        }
        for decision in decisions
    ]
