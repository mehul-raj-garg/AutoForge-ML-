"""Tests for autoforge_ml.preprocessor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autoforge_ml.preprocessor import (
    PreprocessingConfig,
    decisions_to_rows,
    preprocess,
)


def _classification_frame(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "passenger_id": [f"P{i:04d}" for i in range(n)],  # ID-like
            "age": rng.normal(35, 10, n),
            "fare": rng.exponential(30, n),
            "city": rng.choice(["Chennai", "Delhi", "Pune"], n),
            "constant": ["same"] * n,
            "survived": rng.choice([0, 1], n),
        }
    )


def _step_columns(result, step: str) -> set[str | None]:
    return {d.column for d in result.decisions if d.step == step}


def test_drops_id_like_and_constant_columns_with_reasons() -> None:
    result = preprocess(_classification_frame(), "survived", "classification")

    assert set(result.dropped_columns) == {"passenger_id", "constant"}
    assert "identifier" in result.dropped_columns["passenger_id"]
    assert "same value" in result.dropped_columns["constant"]
    assert "passenger_id" not in result.feature_names
    assert "constant" not in result.feature_names


def test_drops_mostly_missing_column() -> None:
    frame = _classification_frame()
    frame["sparse"] = np.where(np.arange(len(frame)) < 80, np.nan, 1.0)
    frame.loc[80:, "sparse"] = np.arange(20)

    result = preprocess(frame, "survived", "classification")

    assert "sparse" in result.dropped_columns
    assert "missing" in result.dropped_columns["sparse"]


def test_imputes_and_encodes_without_leaving_missing_values() -> None:
    frame = _classification_frame()
    frame.loc[0:9, "age"] = np.nan
    frame.loc[5:14, "city"] = np.nan

    result = preprocess(frame, "survived", "classification")

    assert not result.X_train.isna().any().any()
    assert not result.X_test.isna().any().any()
    assert {"impute", "encode", "scale"} <= {d.step for d in result.decisions}
    assert any(name.startswith("city_") for name in result.feature_names)


def test_split_is_reproducible_and_has_expected_size() -> None:
    frame = _classification_frame(100)

    first = preprocess(frame, "survived", "classification")
    second = preprocess(frame, "survived", "classification")

    assert len(first.X_test) == 20
    assert len(first.X_train) == 80
    pd.testing.assert_frame_equal(first.X_train, second.X_train)


def test_classification_split_is_stratified() -> None:
    frame = _classification_frame(200)
    frame["survived"] = [1] * 40 + [0] * 160  # 20% positive

    result = preprocess(frame, "survived", "classification")

    assert result.y_train.mean() == pytest.approx(0.2, abs=0.01)
    assert result.y_test.mean() == pytest.approx(0.2, abs=0.01)


def test_scaling_statistics_come_from_training_rows_only() -> None:
    frame = _classification_frame(100)
    result = preprocess(frame, "survived", "classification")

    # Training data is standardised to mean ~0 by construction.
    assert result.X_train["age"].mean() == pytest.approx(0.0, abs=1e-9)
    # The test set is transformed with training statistics, so it is not forced to 0.
    assert abs(result.X_test["age"].mean()) > 1e-9


def test_rows_with_missing_target_are_removed_and_logged() -> None:
    frame = _classification_frame(100)
    frame.loc[0:4, "survived"] = np.nan

    result = preprocess(frame, "survived", "classification")

    assert len(result.X_train) + len(result.X_test) == 95
    assert "survived" in _step_columns(result, "clean_target")


def test_regression_removes_infinite_target_rows() -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {"x": rng.normal(size=60), "price": rng.normal(100, 10, 60)}
    )
    frame.loc[0, "price"] = np.inf

    result = preprocess(frame, "price", "regression")

    assert len(result.X_train) + len(result.X_test) == 59
    assert np.isfinite(result.y_train).all()


def test_whitespace_only_values_become_missing() -> None:
    frame = _classification_frame(100)
    frame.loc[0:9, "city"] = "   "

    result = preprocess(frame, "survived", "classification")

    assert "city" in _step_columns(result, "clean_values")
    assert not result.X_train.isna().any().any()


def test_rare_class_falls_back_to_unstratified_split() -> None:
    frame = _classification_frame(50)
    frame["survived"] = [0] * 49 + [1]  # one example of class 1

    result = preprocess(frame, "survived", "classification")

    assert any(d.step == "split" and "plain random split" in d.action for d in result.decisions)


def test_boolean_columns_are_numeric() -> None:
    frame = _classification_frame(100)
    frame["is_member"] = np.random.default_rng(2).choice([True, False], 100)

    result = preprocess(frame, "survived", "classification")

    assert "is_member" in result.numeric_columns
    assert "is_member" in result.feature_names


def test_scaling_can_be_disabled() -> None:
    result = preprocess(
        _classification_frame(),
        "survived",
        "classification",
        PreprocessingConfig(scale_numeric=False),
    )

    assert "scale" not in {d.step for d in result.decisions}


def test_too_few_rows_raises() -> None:
    frame = _classification_frame(5)
    with pytest.raises(ValueError, match="usable row"):
        preprocess(frame, "survived", "classification")


def test_no_usable_features_raises() -> None:
    frame = pd.DataFrame({"id": [f"a{i}" for i in range(30)], "y": [0, 1] * 15})
    with pytest.raises(ValueError, match="No usable feature"):
        preprocess(frame, "y", "classification")


def test_unknown_target_or_problem_type_raises() -> None:
    frame = _classification_frame()
    with pytest.raises(ValueError, match="not found"):
        preprocess(frame, "missing_column", "classification")
    with pytest.raises(ValueError, match="problem_type"):
        preprocess(frame, "survived", "clustering")  # type: ignore[arg-type]


def test_decision_rows_are_display_ready() -> None:
    result = preprocess(_classification_frame(), "survived", "classification")
    rows = decisions_to_rows(result.decisions)

    assert rows
    assert set(rows[0]) == {"Step", "Column", "Action", "Why"}
    assert all(row["Why"] for row in rows)
