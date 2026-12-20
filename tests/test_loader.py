from io import BytesIO

import pandas as pd
import pytest

from autoforge_ml.loader import (
    detect_problem_type,
    load_csv,
    validate_dataframe,
    validate_target,
)


def test_load_csv_reads_semicolon_delimited_file():
    dataframe = load_csv(BytesIO(b"age;income\n21;30000\n"))

    assert dataframe.columns.tolist() == ["age", "income"]
    assert dataframe.iloc[0].tolist() == [21, 30000]


def test_validate_dataframe_rejects_a_single_column_dataset():
    dataframe = pd.DataFrame({"target": [0, 1]})

    with pytest.raises(ValueError, match="at least two columns"):
        validate_dataframe(dataframe)


def test_validate_dataframe_rejects_no_data_rows():
    dataframe = pd.DataFrame(columns=["feature", "target"])

    with pytest.raises(ValueError, match="at least 1 data row"):
        validate_dataframe(dataframe)


def test_validate_target_rejects_missing_target_values():
    dataframe = pd.DataFrame({"feature": [1, 2], "target": [1, None]})

    with pytest.raises(ValueError, match="missing value"):
        validate_target(dataframe, "target")

def test_validate_target_rejects_blank_and_whitespace_strings():
    df = pd.DataFrame({
        "feature": [10, 20],
        "target": ["", " "],
    })

    with pytest.raises(ValueError, match="missing value"):
        validate_target(df, "target")

def test_validate_target_rejects_a_constant_target():
    dataframe = pd.DataFrame({"feature": [1, 2], "target": [1, 1]})

    with pytest.raises(ValueError, match="at least 2 unique values"):
        validate_target(dataframe, "target")


def test_detect_problem_type_handles_numeric_classification_and_regression():
    class_target = pd.Series([0, 1, 0, 1])
    regression_target = pd.Series(range(20))

    assert detect_problem_type(class_target) == "classification"
    assert detect_problem_type(regression_target) == "regression"


def test_detect_problem_type_handles_text_targets():
    assert detect_problem_type(pd.Series(["no", "yes"])) == "classification"
