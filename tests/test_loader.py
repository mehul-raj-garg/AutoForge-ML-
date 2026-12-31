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


@pytest.mark.parametrize(
    ("raw_bytes", "expected_first_row"),
    [
        (b"age,income\n21,30000\n", [21, 30000]),
        (b"age\tincome\n21\t30000\n", [21, 30000]),
        (b"age|income\n21|30000\n", [21, 30000]),
    ],
)
def test_load_csv_supports_comma_tab_and_pipe_delimiters(raw_bytes, expected_first_row):
    dataframe = load_csv(BytesIO(raw_bytes))

    assert dataframe.columns.tolist() == ["age", "income"]
    assert dataframe.iloc[0].tolist() == expected_first_row


def test_load_csv_supports_utf8_latin1_and_cp1252_encodings():
    utf8_df = load_csv(BytesIO("city,score\nZürich,10\n".encode()))
    assert utf8_df.loc[0, "city"] == "Zürich"

    # 0x81 is undefined in CP1252, forcing fallback to Latin-1.
    latin1_df = load_csv(BytesIO(b"city,score\ncaf\xe9\x81,10\n"))
    assert latin1_df.loc[0, "city"] == "café\x81"

    # CP1252-specific euro sign (0x80) and smart quotes (0x93/0x94) must decode accurately.
    cp1252_df = load_csv(BytesIO("item,price\n\u201cbook\u201d,\u20ac10\n".encode("cp1252")))
    assert cp1252_df.loc[0, "item"] == "\u201cbook\u201d"
    assert cp1252_df.loc[0, "price"] == "\u20ac10"


@pytest.mark.parametrize(
    ("raw_bytes", "error_pattern"),
    [
        (b"", "completely empty"),
        (b"feature,target\n", "at least 1 data row"),
        (b"only_col\n1\n2\n", "at least two columns"),
        (b"feature,target\n,\n,\n", "no valid data"),
    ],
)
def test_validate_dataframe_rejects_invalid_csv_inputs(raw_bytes, error_pattern):
    dataframe = load_csv(BytesIO(raw_bytes))

    with pytest.raises(ValueError, match=error_pattern):
        validate_dataframe(dataframe)


def test_validate_dataframe_rejects_missing_required_and_duplicate_columns():
    dataframe = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ValueError, match="Missing required column"):
        validate_dataframe(dataframe, required_columns=["a", "missing"])

    dup_str = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="Duplicate column names"):
        validate_dataframe(dup_str)

    dup_int = pd.DataFrame([[1, 2]], columns=[1, 1])
    with pytest.raises(ValueError, match="Duplicate column names"):
        validate_dataframe(dup_int)


def test_validate_target_rejects_unknown_column_and_nan_floats():
    dataframe = pd.DataFrame({"feature": [1, 2, 3], "target": [0.0, float("nan"), 1.0]})

    with pytest.raises(ValueError, match="not found"):
        validate_target(dataframe, "nonexistent")

    with pytest.raises(ValueError, match="missing value"):
        validate_target(dataframe, "target")


def test_detect_problem_type_handles_multiclass_bool_category_and_continuous_targets():
    assert detect_problem_type(pd.Series(["cat", "dog", "bird", "cat"])) == "classification"
    assert detect_problem_type(pd.Series([True, False, True])) == "classification"
    assert detect_problem_type(pd.Series(pd.Categorical(["low", "mid", "high"]))) == "classification"
    assert detect_problem_type(pd.Series([float(i) + 0.25 for i in range(25)])) == "regression"

    with pytest.raises(ValueError, match="Unsupported target data type"):
        detect_problem_type(pd.Series(pd.to_datetime(["2026-01-01", "2026-01-02"])))
