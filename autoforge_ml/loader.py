"""CSV loading and validation rules for AutoForge-ML."""

import pandas as pd
from pandas.errors import EmptyDataError, ParserError


def load_csv(uploaded_file) -> pd.DataFrame:
    """Load a CSV using supported encodings and delimiters."""
    encodings = ["utf-8", "latin-1", "cp1252"]
    delimiters = [",", ";", "\t", "|"]
    single_column_fallback = None

    for encoding in encodings:
        for separator in delimiters:
            try:
                uploaded_file.seek(0)
                dataframe = pd.read_csv(
                    uploaded_file,
                    encoding=encoding,
                    sep=separator,
                )

                if dataframe.shape[1] > 1:
                    return dataframe

                if single_column_fallback is None:
                    single_column_fallback = dataframe

            except EmptyDataError:
                return pd.DataFrame()

            except (UnicodeDecodeError, ParserError):
                continue

    if single_column_fallback is not None:
        return single_column_fallback

    raise ValueError(
        "Unable to parse the CSV file. Please use UTF-8, Latin-1, or CP1252 "
        "encoding and a comma, semicolon, tab, or pipe delimiter."
    )
def validate_dataframe(
    df: pd.DataFrame,
    required_columns: list[str] | None = None,
    min_rows: int = 1,
) -> pd.DataFrame:
    """Confirm that a dataframe can be used for supervised learning."""
    if df.empty and len(df.columns) == 0:
        raise ValueError("The uploaded CSV file is completely empty.")

    if len(df) < min_rows:
        raise ValueError(
            f"The CSV file must contain at least {min_rows} data row(s), "
            f"but found {len(df)}."
        )
    if df.shape[1] < 2:
        raise ValueError(
            "The CSV file must contain at least two columns: one target column "
            "and at least one feature column."
        )
    if df.dropna(how="all").empty:
        raise ValueError("The CSV file contains no valid data (all rows are empty).")

    if required_columns:
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required column(s): {', '.join(missing)}"
            )

    duplicate_cols = df.columns[df.columns.duplicated()].tolist()
    if duplicate_cols:
        raise ValueError(
            f"Duplicate column names detected: {', '.join(duplicate_cols)}"
        )

    return df

import pandas as pd

def validate_target(dataframe, target_column):
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' not found in the dataset.")

    target_series = dataframe[target_column].copy()

    if (
        pd.api.types.is_object_dtype(target_series)
        or pd.api.types.is_string_dtype(target_series)
    ):
        target_series = target_series.replace(r"^\s*$", pd.NA, regex=True)

    missing_count = target_series.isna().sum()
    if missing_count > 0:
        raise ValueError(
            f"Target column '{target_column}' contains {missing_count} missing value(s). "
            "Please drop or clean missing targets before training."
        )

    if target_series.nunique() < 2:
        raise ValueError(
            f"Target column '{target_column}' must have at least 2 unique values, "
            f"but found {target_series.nunique()}."
        )

    return target_series


def detect_problem_type(target_series, unique_value_limit: int = 10):
    if (
        pd.api.types.is_object_dtype(target_series)
        or pd.api.types.is_string_dtype(target_series)
        or pd.api.types.is_bool_dtype(target_series)
        or isinstance(target_series.dtype, pd.CategoricalDtype)
    ):
        return "classification"

    if pd.api.types.is_numeric_dtype(target_series):
        unique_count = target_series.nunique()

        if unique_count <= unique_value_limit:
            return "classification"

        return "regression"

    raise ValueError(f"Unsupported target data type: {target_series.dtype}")
