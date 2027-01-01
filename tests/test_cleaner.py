"""Unit, edge-case, serialization, and non-mutation tests for autoforge_ml.cleaner."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from autoforge_ml.cleaner import (
    EXECUTION_ORDER,
    CleaningConfig,
    CleaningDecision,
    CleaningResult,
    CleaningSummary,
    ColumnDescriptor,
    clean_dataframe,
    decisions_to_rows,
    handle_duplicate_rows,
    handle_infinite_values,
    normalize_whitespace_values,
    validate_cleaning_inputs,
)


def test_default_cleaning_config_matches_agreed_policies():
    config = CleaningConfig()

    assert config.normalize_whitespace is True
    assert config.duplicate_policy == "report_only"
    assert config.infinite_policy == "to_nan"
    assert config.reset_index is False
    assert config.report_missing_values is True
    assert config.report_constant_columns is True
    assert config.report_invalid_values is True


@pytest.mark.parametrize(
    ("kwargs", "error_type", "pattern"),
    [
        ({"duplicate_policy": "invalid"}, ValueError, "duplicate_policy"),
        ({"infinite_policy": "clip"}, ValueError, "infinite_policy"),
        ({"normalize_whitespace": "yes"}, TypeError, "normalize_whitespace"),
        ({"reset_index": 1}, TypeError, "reset_index"),
    ],
)
def test_cleaning_config_rejects_invalid_values(kwargs, error_type, pattern):
    with pytest.raises(error_type, match=pattern):
        CleaningConfig(**kwargs)


def test_validate_cleaning_inputs_guards_df_config_and_target():
    df = pd.DataFrame({("a", 1): [1, 2], "b": [3, 4]})

    cfg = validate_cleaning_inputs(df, None, target_col=("a", 1))
    assert isinstance(cfg, CleaningConfig)

    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        validate_cleaning_inputs("not a dataframe")

    with pytest.raises(TypeError, match="CleaningConfig"):
        validate_cleaning_inputs(df, config={"duplicate_policy": "keep_first"})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not found"):
        validate_cleaning_inputs(df, target_col="missing")

    dup_df = pd.DataFrame([[1, 2]], columns=["t", "t"])
    with pytest.raises(ValueError, match="ambiguous"):
        validate_cleaning_inputs(dup_df, target_col="t")


def test_result_to_dict_is_strict_json_with_numpy_pandas_and_non_string_labels():
    descriptor = ColumnDescriptor(
        column=("sensor", 1),
        position=0,
        key="('sensor', 1)",
        dtype="complex128",
        reason="Unsupported complex dtype.",
        details={
            ("meta", 0): np.int64(3),
            "bad_float": np.float64("inf"),
            "nan_val": np.nan,
            "na_val": pd.NA,
            "nat_val": pd.NaT,
            "ts": pd.Timestamp("2026-01-02T03:04:05"),
            "td": pd.Timedelta("2 days"),
            "flag": np.bool_(True),
            "cplx": complex(1.0, float("nan")),
        },
    )
    decision = CleaningDecision(
        operation="report_invalid_values",
        status="reported",
        column=123,
        column_position=1,
        detected="Non-finite and complex values detected.",
        action="None — reported only.",
        reason="Preserved for explicit user review.",
        affected_count=np.int64(2),  # type: ignore[arg-type]
        unit="cells",
        before={"count": np.float64(2.0), "bad": float("-inf")},
        after={"count": np.int32(2), "bad": np.nan},
    )
    summary = CleaningSummary(
        original_rows=5,
        cleaned_rows=5,
        rows_removed=0,
        original_columns=2,
        cleaned_columns=2,
        whitespace_cells_normalized=0,
        duplicate_rows_detected=0,
        duplicate_group_rows=0,
        duplicate_rows_removed=0,
        infinite_cells_detected=0,
        infinite_cells_replaced=0,
        infinite_rows_removed=0,
        columns_with_missing_values=[],
        constant_columns=[],
        invalid_columns=[descriptor],
        applied_operations=0,
        reported_findings=1,
        skipped_operations=0,
        execution_order=EXECUTION_ORDER,
        notes=("test_note",),
    )
    result = CleaningResult(
        cleaned_df=pd.DataFrame({123: [1, 2]}),
        config=CleaningConfig(),
        decisions=(decision,),
        summary=summary,
    )

    payload = result.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)

    assert "cleaned_df" not in decoded
    assert decoded["decisions"][0]["column"] == 123
    assert decoded["decisions"][0]["before"]["bad"] is None
    assert decoded["decisions"][0]["after"]["bad"] is None
    assert decoded["summary"]["invalid_columns"][0]["column"] == ["sensor", 1]
    assert decoded["summary"]["invalid_columns"][0]["details"]["('meta', 0)"] == 3
    assert decoded["summary"]["invalid_columns"][0]["details"]["bad_float"] is None
    assert decoded["summary"]["invalid_columns"][0]["details"]["nan_val"] is None
    assert decoded["summary"]["invalid_columns"][0]["details"]["na_val"] is None
    assert decoded["summary"]["invalid_columns"][0]["details"]["nat_val"] is None
    assert decoded["summary"]["invalid_columns"][0]["details"]["ts"] == "2026-01-02T03:04:05"
    assert decoded["summary"]["invalid_columns"][0]["details"]["td"] == "2 days 00:00:00"
    assert decoded["summary"]["invalid_columns"][0]["details"]["flag"] is True
    assert decoded["summary"]["invalid_columns"][0]["details"]["cplx"] == {
        "real": 1.0,
        "imag": None,
    }


def test_normalize_whitespace_telco_style_and_dtypes():
    values = [f"{i * 10.5:.2f}" for i in range(1, 20)] + [" "] * 11
    df = pd.DataFrame(
        {
            "TotalCharges": pd.Series(values, dtype=object),
            "notes": pd.Series(["ok", "\t", "  \n  ", " 123.45 "] + ["fine"] * 26, dtype="string"),
            "tier": pd.Categorical(["gold", "   ", "silver"] + ["gold"] * 27),
        }
    )
    snapshot = df.copy(deep=True)

    cleaned, decisions, total = normalize_whitespace_values(df)

    assert total == 14
    assert cleaned["TotalCharges"].isna().sum() == 11
    assert cleaned["TotalCharges"].dtype == object  # No silent numeric conversion
    assert cleaned["notes"].isna().sum() == 2
    assert cleaned.loc[3, "notes"] == " 123.45 "  # Non-empty string preserved
    assert pd.isna(cleaned.loc[1, "tier"])
    assert set(cleaned["tier"].cat.categories) == {"   ", "gold", "silver"}
    assert all(d.status == "applied" and d.operation == "normalize_whitespace" for d in decisions)
    assert df.equals(snapshot)


def test_normalize_whitespace_disabled_emits_skipped_decision():
    df = pd.DataFrame({"city": ["NYC", "   ", "LA"]})
    cleaned, decisions, total = normalize_whitespace_values(df, enabled=False)

    assert total == 0
    assert cleaned.loc[1, "city"] == "   "
    assert len(decisions) == 1
    assert decisions[0].status == "skipped"
    assert decisions[0].affected_count == 0


def test_duplicate_policies_report_only_keep_first_keep_last_and_drop_all():
    df = pd.DataFrame(
        {
            "order_id": [101, 101, 102, 101],
            "product": ["A", "A", "B", "A"],
            "qty": [1, 1, 2, 1],
        },
        index=[10, 20, 30, 40],
    )
    snapshot = df.copy(deep=True)

    # Default report_only keeps every row (protects legitimate repeated transactions).
    r_report = clean_dataframe(df)
    assert len(r_report.cleaned_df) == 4
    assert r_report.summary.duplicate_rows_detected == 2
    assert r_report.summary.duplicate_group_rows == 3
    assert r_report.summary.duplicate_rows_removed == 0
    assert r_report.decisions[0].status == "reported"

    # keep_first keeps row index 10 and unique row index 30.
    cleaned_first, dec_first, extra, removed = handle_duplicate_rows(df, policy="keep_first")
    assert cleaned_first.index.tolist() == [10, 30]
    assert extra == 2 and removed == 2
    assert dec_first[0].status == "applied"

    # keep_last keeps unique row index 30 and last copy index 40.
    cleaned_last, _, _, removed_last = handle_duplicate_rows(df, policy="keep_last")
    assert cleaned_last.index.tolist() == [30, 40]
    assert removed_last == 2

    # drop_all removes EVERY row belonging to a duplicated group (0 copies retained).
    cleaned_none, dec_none, _, removed_all = handle_duplicate_rows(df, policy="drop_all")
    assert cleaned_none.index.tolist() == [30]
    assert removed_all == 3
    assert dec_none[0].details["policy"] == "drop_all"
    assert dec_none[0].affected_count == 3

    # Original DataFrame is completely untouched.
    assert df.equals(snapshot)


def test_whitespace_runs_before_duplicate_detection():
    df = pd.DataFrame(
        {
            "name": ["Alice", "Alice", "Bob"],
            "note": [" ", "   \t  ", "ok"],
        }
    )

    result = clean_dataframe(df, CleaningConfig(duplicate_policy="keep_first"))

    assert result.summary.execution_order == EXECUTION_ORDER
    assert result.summary.whitespace_cells_normalized == 2
    assert result.summary.duplicate_rows_detected == 1
    assert result.summary.duplicate_rows_removed == 1
    assert len(result.cleaned_df) == 2
    assert result.cleaned_df["name"].tolist() == ["Alice", "Bob"]


def test_duplicate_detection_with_unhashable_values():
    df = pd.DataFrame(
        {
            "tags": [{"a": 1, "b": 2}, {"b": 2, "a": 1}, {"c": 3}],
            "arr": [np.array([1, 2]), np.array([1, 2]), np.array([3, 4])],
        }
    )
    cleaned, decisions, extra, removed = handle_duplicate_rows(df, policy="keep_first")

    assert extra == 1
    assert removed == 1
    assert len(cleaned) == 2
    assert decisions[0].status == "applied"


def test_infinite_value_policies_and_complex_safety():
    df = pd.DataFrame(
        {
            "x": [1.0, np.inf, -np.inf, 4.0],
            "y": [10.0, np.inf, 30.0, 40.0],
            "nf": pd.Series([1.5, np.inf, 3.5, pd.NA], index=[5, 6, 7, 8], dtype="Float64"),
            "z": [1 + 2j, 3 + 4j, 5 + 6j, 7 + 8j],
        },
        index=[5, 6, 7, 8],
    )
    snapshot = df.copy(deep=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Default to_nan preserves all rows and converts +/-inf to missing.
        cleaned_nan, dec_nan, det, repl, rows_rem = handle_infinite_values(df, policy="to_nan")

    assert [w for w in caught if "Complex" in w.category.__name__] == []
    assert det == 4 and repl == 4 and rows_rem == 0
    assert len(cleaned_nan) == 4
    assert cleaned_nan["x"].isna().sum() == 2
    assert cleaned_nan["y"].isna().sum() == 1
    assert cleaned_nan["nf"].isna().sum() == 2
    # Complex column imaginary parts remain untouched.
    assert np.all(cleaned_nan["z"].to_numpy() == df["z"].to_numpy())
    x_dec = next(d for d in dec_nan if d.column == "x")
    assert x_dec.before["pos_inf_count"] == 1
    assert x_dec.before["neg_inf_count"] == 1
    assert x_dec.after["infinite_count"] == 0

    # report_only preserves infinities untouched.
    cleaned_rep, dec_rep, det_rep, repl_rep, _ = handle_infinite_values(df, policy="report_only")
    assert det_rep == 4 and repl_rep == 0
    assert np.isinf(cleaned_rep["x"]).sum() == 2
    assert all(d.status == "reported" for d in dec_rep)

    # drop_rows drops row 6 once even though both x and y are inf in row 6.
    cleaned_drop, dec_drop, _, _, rows_rem_drop = handle_infinite_values(df, policy="drop_rows")
    assert rows_rem_drop == 2
    assert cleaned_drop.index.tolist() == [5, 8]
    assert dec_drop[0].affected_count == 2
    assert df.equals(snapshot)


def test_reset_index_option_and_read_only_reporting():
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "const": ["same"] * 4,
            "miss": [1.0, 1.0, np.nan, 4.0],
            "td": pd.to_timedelta([1, 1, 2, 3], unit="D"),
            "z": [1 + 1j, 1 + 1j, 2 + 0j, 3 + 2j],
            "target": [0, 0, 1, 1],
        },
        index=[10, 20, 30, 40],
    )

    result = clean_dataframe(
        df,
        CleaningConfig(duplicate_policy="keep_first", reset_index=True),
        target_col="target",
    )

    assert result.cleaned_df.index.tolist() == [0, 1, 2]
    # No columns (including target, const, td, z) are silently removed in Phase 3.
    assert list(result.cleaned_df.columns) == list(df.columns)
    assert "target_column_preserved" in result.summary.notes
    # Missing values preserved for Phase 4 imputation (not imputed!).
    assert result.cleaned_df["miss"].isna().sum() == 1
    assert [d.column for d in result.summary.columns_with_missing_values] == ["miss"]
    assert [d.column for d in result.summary.constant_columns] == ["const"]
    assert {d.column for d in result.summary.invalid_columns} == {"td", "z"}
    assert any(d.operation == "reset_index" and d.status == "applied" for d in result.decisions)


def test_nested_list_objects_are_not_mutated_in_place():
    list_a = [1, 2]
    list_b = [3, 4]
    list_c = [5, 6]
    df = pd.DataFrame(
        {
            "tags": pd.Series([list_a, list_b, list_c], dtype=object),
            "text": pd.Series(["ok", "   ", "fine"], dtype=object),
            "num": [1.0, np.inf, 3.0],
        }
    )

    result = clean_dataframe(df)

    # Original nested lists and source DataFrame must stay completely untouched.
    assert list_a == [1, 2]
    assert list_b == [3, 4]
    assert list_c == [5, 6]
    assert df.loc[0, "tags"] == [1, 2]
    assert df.loc[1, "tags"] == [3, 4]
    assert df.loc[2, "tags"] == [5, 6]
    assert df.loc[1, "text"] == "   "
    assert np.isinf(df.loc[1, "num"])
    assert pd.isna(result.cleaned_df.loc[1, "text"])
    assert pd.isna(result.cleaned_df.loc[1, "num"])
    assert any(d.column == "tags" for d in result.summary.invalid_columns)


def test_duplicate_and_non_string_column_labels_stay_isolated():
    df = pd.DataFrame(
        [
            ["   ", 1.0, "ok"],
            ["hi", np.inf, "ok"],
            ["hi", 3.0, "ok"],
        ],
        columns=["x", "x", ("group", 1)],
    )
    snapshot = df.copy(deep=True)

    result = clean_dataframe(df)

    assert result.cleaned_df.shape == (3, 3)
    assert pd.isna(result.cleaned_df.iloc[0, 0])
    assert pd.isna(result.cleaned_df.iloc[1, 1])
    assert result.cleaned_df.iloc[2, 0] == "hi"
    assert result.cleaned_df.iloc[2, 1] == 3.0
    assert "duplicate_or_colliding_column_names" in result.summary.notes
    assert df.equals(snapshot)

    ws_dec = next(d for d in result.decisions if d.operation == "normalize_whitespace")
    assert ws_dec.column == "x" and ws_dec.column_position == 0
    inf_dec = next(d for d in result.decisions if d.operation == "handle_infinite_values")
    assert inf_dec.column == "x" and inf_dec.column_position == 1

    # Strict JSON serialization succeeds even with tuple labels and non-finite inputs.
    encoded = json.dumps(result.to_dict(), allow_nan=False)
    decoded = json.loads(encoded)
    const_entries = [(c["position"], c["column"]) for c in decoded["summary"]["constant_columns"]]
    assert const_entries == [(0, "x"), (2, ["group", 1])]


def test_empty_dataframe_and_determinism_and_decisions_to_rows():
    empty_res = clean_dataframe(pd.DataFrame())
    assert empty_res.cleaned_df.empty
    assert empty_res.summary.original_rows == 0
    assert empty_res.summary.cleaned_columns == 0
    assert json.loads(json.dumps(empty_res.to_dict(), allow_nan=False))["summary"]["rows_removed"] == 0

    df = pd.DataFrame(
        {
            "a": ["x", " ", "x", "y"],
            "b": [1.0, np.inf, 1.0, 2.0],
        }
    )
    r1 = clean_dataframe(df, CleaningConfig(duplicate_policy="keep_first"))
    r2 = clean_dataframe(df, CleaningConfig(duplicate_policy="keep_first"))
    pd.testing.assert_frame_equal(r1.cleaned_df, r2.cleaned_df)
    assert r1.to_dict() == r2.to_dict()

    rows = decisions_to_rows(r1.decisions)
    assert rows
    assert set(rows[0]) == {
        "Operation",
        "Status",
        "Column",
        "Position",
        "Detected",
        "Action",
        "Reason",
        "Affected",
    }


def test_drop_rows_counts_unique_affected_rows_when_multiple_cells_are_inf():
    df = pd.DataFrame({"a": [1.0, np.inf, 3.0], "b": [2.0, -np.inf, 4.0]})
    cleaned, decisions, detected_cells, replaced_cells, rows_removed = handle_infinite_values(
        df,
        policy="drop_rows",
    )

    assert detected_cells == 2
    assert replaced_cells == 0
    assert rows_removed == 1
    assert len(cleaned) == 2
    assert decisions[0].affected_count == 1
    assert decisions[0].unit == "rows"
    assert decisions[0].before["infinite_cells"] == 2
    assert decisions[0].after["infinite_cells"] == 0


def test_unsigned_float16_float32_and_complex_inf_dtypes():
    df = pd.DataFrame(
        {
            "u64": pd.Series([0, 2**64 - 1, 2**64 - 2], dtype="uint64"),
            "f16": pd.Series([1.0, np.inf, -np.inf], dtype="float16"),
            "f32": pd.Series([1.0, np.inf, pd.NA], dtype="Float32"),
            "z": [1 + 2j, complex(np.inf, 1), 3 + 4j],
        }
    )
    result = clean_dataframe(df)

    # Exact uint64 precision preserved.
    assert result.cleaned_df["u64"].dtype == np.dtype("uint64")
    assert result.cleaned_df["u64"].equals(df["u64"])
    # Float16 and nullable Float32 infinities converted safely.
    assert result.cleaned_df["f16"].dtype == np.dtype("float16")
    assert result.cleaned_df["f16"].isna().sum() == 2
    assert str(result.cleaned_df["f32"].dtype) == "Float32"
    assert result.cleaned_df["f32"].isna().sum() == 2
    # Complex column untouched (imaginary part and complex inf preserved).
    assert result.cleaned_df["z"].dtype == np.dtype("complex128")
    assert np.array_equal(result.cleaned_df["z"].to_numpy(), df["z"].to_numpy())
    assert any(d.column == "z" for d in result.summary.invalid_columns)


def test_all_duplicates_under_drop_all_yields_empty_dataframe():
    df = pd.DataFrame({"a": [1, 1, 2, 2], "b": ["x", "x", "y", "y"]})
    cleaned, decisions, extra, removed = handle_duplicate_rows(df, policy="drop_all")

    assert extra == 2
    assert removed == 4
    assert cleaned.empty
    assert list(cleaned.columns) == ["a", "b"]
    assert decisions[0].affected_count == 4


def test_duplicate_row_index_labels_with_duplicate_policies():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]}, index=[5, 5, 9])

    c_first, _, extra_f, rem_f = handle_duplicate_rows(df, policy="keep_first")
    assert extra_f == 1 and rem_f == 1
    assert c_first.index.tolist() == [5, 9]

    c_last, _, _, rem_l = handle_duplicate_rows(df, policy="keep_last")
    assert rem_l == 1
    assert c_last.index.tolist() == [5, 9]

    c_all, _, _, rem_a = handle_duplicate_rows(df, policy="drop_all")
    assert rem_a == 2
    assert c_all.index.tolist() == [9]


def test_bool_and_int_target_column_collision_is_ambiguous():
    df = pd.DataFrame([[1, 2], [3, 4]], columns=[True, 1])

    with pytest.raises(ValueError, match="ambiguous"):
        clean_dataframe(df, target_col=1)


def test_period_extension_dtype_reported_as_invalid_and_json_safe():
    df = pd.DataFrame({"period": pd.period_range("2026-01", periods=3, freq="M"), "v": [1, 2, 3]})
    result = clean_dataframe(df)

    assert [d.column for d in result.summary.invalid_columns] == ["period"]
    assert result.summary.invalid_columns[0].dtype == "period[M]"
    encoded = json.dumps(result.to_dict(), allow_nan=False)
    assert json.loads(encoded)["summary"]["invalid_columns"][0]["dtype"] == "period[M]"


def test_object_mixed_column_with_infinities_is_reported_not_mutated():
    df = pd.DataFrame(
        {
            "mixed": pd.Series([1.0, np.inf, "bad", -np.inf], dtype=object),
            "miss": [1.0, np.nan, 3.0, 4.0],
        }
    )
    snapshot = df.copy(deep=True)
    result = clean_dataframe(df)

    # Mixed object column must NOT be coerced or mutated.
    assert result.cleaned_df["mixed"].dtype == object
    assert result.cleaned_df["mixed"].isna().sum() == 0
    assert df.equals(snapshot)
    assert result.summary.infinite_cells_detected == 0
    assert result.summary.infinite_cells_replaced == 0

    mixed_desc = [d for d in result.summary.invalid_columns if d.column == "mixed"]
    assert len(mixed_desc) == 1
    assert "2 infinite float value(s)" in mixed_desc[0].reason

    # All reported-status decisions (including report_missing_values) have affected_count == 0.
    reported = [d for d in result.decisions if d.status == "reported"]
    assert reported
    assert all(d.affected_count == 0 for d in reported)
    miss_dec = next(d for d in reported if d.operation == "report_missing_values")
    assert miss_dec.before["missing_count"] == 1
    assert miss_dec.after["missing_count"] == 1

