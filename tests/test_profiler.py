"""Comprehensive unit and edge-case tests for autoforge_ml.profiler."""

from __future__ import annotations

import json
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoforge_ml.config import RunConfig
from autoforge_ml.loader import (
    detect_problem_type,
    load_csv,
    validate_dataframe,
    validate_target,
)
from autoforge_ml.profiler import (
    analyze_numerical_columns,
    analyze_target,
    build_dataset_overview,
    compute_memory_metrics,
    count_duplicate_rows,
    detect_high_correlations,
    detect_quality_issues,
    infer_problem_type,
    profile_columns,
    run_full_profile,
)


def test_basic_dataset_overview_mixed_types():
    df = pd.DataFrame(
        {
            "age": [20, 30, 40],
            "income": [1000.0, 2000.5, 3000.0],
            "city": ["NY", "LA", "NY"],
            "active": [True, False, True],
            "joined": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
            "tenure": pd.to_timedelta([10, 20, 30], unit="D"),
        }
    )

    overview = build_dataset_overview(df)

    assert overview.row_count == 3
    assert overview.column_count == 6
    assert overview.duplicate_rows == 0
    assert overview.column_types.numerical == 2
    assert overview.column_types.categorical == 1
    assert overview.column_types.boolean == 1
    assert overview.column_types.datetime == 1
    assert overview.column_types.timedelta == 1
    assert overview.column_types.complex == 0
    assert overview.memory.index_bytes + sum(overview.memory.columns_bytes.values()) == overview.memory.total_bytes
    assert "contains_timedelta_columns" in overview.notes


def test_empty_dataframe_overview_and_issues():
    df = pd.DataFrame()
    report = run_full_profile(df)

    assert report.overview.row_count == 0
    assert report.overview.column_count == 0
    assert report.overview.duplicate_rows == 0
    assert "empty_dataframe_0x0" in report.overview.notes
    codes = {q.code for q in report.quality_issues}
    assert {"empty_rows", "empty_columns"}.issubset(codes)
    assert report.columns == []
    assert report.numerical == []


def test_all_missing_column_not_flagged_as_constant():
    df = pd.DataFrame({"empty_col": [np.nan, np.nan, np.nan], "ok": [1, 2, 3]})
    report = run_full_profile(df)

    empty_profile = next(c for c in report.columns if c.name == "empty_col")
    assert empty_profile.missing_count == 3
    assert empty_profile.missing_pct == 100.0
    assert empty_profile.unique_count == 0

    codes = [(q.code, q.column) for q in report.quality_issues]
    assert ("all_missing", "empty_col") in codes
    assert ("constant_column", "empty_col") not in codes


def test_duplicate_rows_including_nulls():
    df = pd.DataFrame({"a": [1, 1, 2, np.nan, np.nan], "b": ["x", "x", "y", None, None]})
    assert count_duplicate_rows(df) == 2

    issues = detect_quality_issues(df)
    dup_issue = next(q for q in issues if q.code == "duplicate_rows")
    assert dup_issue.severity == "critical"
    assert "2 exact duplicate rows" in dup_issue.detail


def test_duplicate_column_labels_preserve_position_and_invariants():
    df = pd.DataFrame([[1, "a", 10.0], [2, "b", 20.0]], columns=["x", "x", "x"])
    report = run_full_profile(df)

    assert report.overview.column_count == 3
    assert len(report.columns) == 3
    assert [c.position for c in report.columns] == [0, 1, 2]
    assert [c.role for c in report.columns] == ["numerical", "categorical", "numerical"]
    assert len({c.key for c in report.columns}) == 3
    assert [n.column for n in report.numerical] == ["x", "x"]
    assert [n.position for n in report.numerical] == [0, 2]

    mem = report.overview.memory
    assert len(mem.columns_bytes) == 3
    assert mem.index_bytes + sum(mem.columns_bytes.values()) == mem.total_bytes
    assert "duplicate_column_names" in report.overview.notes
    assert any(q.code == "duplicate_column_names" for q in report.quality_issues)


def test_heterogeneous_and_adversarial_column_labels():
    df = pd.DataFrame([[10, "a", 99.0]], columns=[1, "1", "1__col0"])
    report = run_full_profile(df)

    assert report.overview.column_count == 3
    assert len(report.overview.column_types.roles) == 3
    assert report.overview.column_types.numerical == 2
    assert report.overview.column_types.categorical == 1
    assert [c.role for c in report.columns] == ["numerical", "categorical", "numerical"]
    assert len({c.key for c in report.columns}) == 3
    mem = compute_memory_metrics(df)
    assert len(mem.columns_bytes) == 3
    assert mem.index_bytes + sum(mem.columns_bytes.values()) == mem.total_bytes


def test_numerical_and_categorical_column_profiling():
    df = pd.DataFrame(
        {
            "score": [10.0, 20.0, np.nan, 10.0],
            "grade": ["A", "B", "A", None],
        }
    )
    profiles = profile_columns(df, top_k=2, sample_k=2)

    score = profiles[0]
    assert score.name == "score"
    assert score.role == "numerical"
    assert score.missing_count == 1
    assert score.missing_pct == 25.0
    assert score.unique_count == 2
    assert score.unique_ratio == 0.5
    assert score.sample_values == [10.0, 20.0]

    grade = profiles[1]
    assert grade.name == "grade"
    assert grade.role == "categorical"
    assert grade.missing_count == 1
    assert grade.unique_count == 2
    assert grade.top_values == {"A": 2, "B": 1}


def test_boolean_datetime_timedelta_and_nullable_dtypes():
    df = pd.DataFrame(
        {
            "bool_std": [True, False, True],
            "bool_nullable": pd.Series([True, pd.NA, False], dtype="boolean"),
            "bool_object": pd.Series([True, None, False], dtype=object),
            "dt_tz": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"], utc=True),
            "td": pd.to_timedelta([1, 2, 3], unit="h"),
            "int_nullable": pd.Series([1, pd.NA, 3], dtype="Int64"),
            "float_nullable": pd.Series([1.5, pd.NA, 3.5], dtype="Float64"),
            "str_nullable": pd.Series(["a", pd.NA, "c"], dtype="string"),
        }
    )

    overview = build_dataset_overview(df, strict_warnings=True)
    ct = overview.column_types
    assert ct.boolean == 3
    assert ct.datetime == 1
    assert ct.timedelta == 1
    assert ct.numerical == 2
    assert ct.categorical == 1
    assert "object_dtype_boolean_columns" in overview.notes
    assert "contains_timedelta_columns" in overview.notes
    # Only string_nullable is categorical — no real unparsed object columns exist
    assert "categorical_includes_unparsed_objects" not in overview.notes


def test_complex_columns_never_lose_imaginary_part_or_warn():
    df = pd.DataFrame({"z": [1 + 2j, 3 + 100j, 5 + 200j], "r": [1.0, 2.0, 3.0]})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = run_full_profile(df, target_col="z")

    complex_warnings = [w for w in caught if "Complex" in w.category.__name__ or "complex" in str(w.message).lower()]
    assert complex_warnings == []
    assert report.overview.column_types.complex == 1
    assert report.overview.column_types.numerical == 1
    assert [n.column for n in report.numerical] == ["r"]
    assert "contains_complex_columns" in report.overview.notes

    c_stat = report.complex_columns[0]
    assert c_stat.column == "z"
    assert c_stat.count == 3
    assert c_stat.nonzero_imag_count == 3
    assert c_stat.mean_real == pytest.approx(3.0)
    assert c_stat.mean_imag == pytest.approx(100.6666667, rel=1e-5)

    assert any(q.code == "complex_values" and q.column == "z" for q in report.quality_issues)
    assert report.target is not None
    assert report.target.problem_type == "unknown"
    assert "complex_target_unsupported" in report.target.notes


def test_unhashable_list_dict_set_and_ndarray_values():
    df = pd.DataFrame(
        {
            "lists": [[1, 2], [1, 2], "[1, 2]", None],
            "dicts": [{"a": 1, "b": 2}, {"b": 2, "a": 1}, {"a": 1}, {1: "a"}],
            "sets": [{1, 2}, {2, 1}, {3}, None],
            "arrays": [np.array([1, 2]), np.array([1, 2]), np.array([3, 4]), None],
        }
    )

    report = run_full_profile(df)
    by_name = {c.name: c for c in report.columns}

    # [1, 2] and "[1, 2]" stay distinct!
    assert by_name["lists"].unique_count == 2
    assert by_name["lists"].missing_count == 1
    # dict key order canonicalized; {1: "a"} distinct
    assert by_name["dicts"].unique_count == 3
    assert by_name["dicts"].missing_count == 0
    # sets {1, 2} == {2, 1}
    assert by_name["sets"].unique_count == 2
    assert by_name["sets"].missing_count == 1
    # numpy arrays compared by shape/dtype/content
    assert by_name["arrays"].unique_count == 2
    assert by_name["arrays"].missing_count == 1

    # Duplicate row detection with unhashable values (no crash)
    dup_df = pd.DataFrame(
        {
            "d": [{"a": 1, "b": 2}, {"b": 2, "a": 1}, {"x": 9}],
            "arr": [np.array([1, 2]), np.array([1, 2]), np.array([3, 4])],
            "lst": [[1], [1], [2]],
        }
    )
    assert count_duplicate_rows(dup_df) == 1

    # Target analysis on unhashable values returns explicit unknown without crashing
    t = analyze_target(df, "lists")
    assert t.problem_type == "unknown"
    assert "unhashable_target_unsupported" in t.notes


def test_top_values_disambiguate_type_collisions():
    df = pd.DataFrame({"mixed": [[1, 2], "[1, 2]", [1, 2]]})
    prof = profile_columns(df, top_k=5)[0]
    assert prof.unique_count == 2
    assert len(prof.top_values) == 2
    assert sum(prof.top_values.values()) == 3


def test_numerical_statistics_correctness_and_infinite_values():
    df = pd.DataFrame(
        {
            "clean": [1.0, 2.0, 3.0, 4.0, 5.0],
            "with_inf": [1.0, np.inf, -np.inf, 2.0, 3.0],
            "all_inf": [np.inf, -np.inf, np.inf, np.inf, np.inf],
            "all_nan": [np.nan, np.nan, np.nan, np.nan, np.nan],
        }
    )
    stats = {s.column: s for s in analyze_numerical_columns(df)}

    clean = stats["clean"]
    assert clean.count == 5
    assert clean.mean == pytest.approx(3.0)
    assert clean.median == pytest.approx(3.0)
    assert clean.std == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    assert clean.min == pytest.approx(1.0)
    assert clean.p25 == pytest.approx(2.0)
    assert clean.p75 == pytest.approx(4.0)
    assert clean.max == pytest.approx(5.0)
    assert clean.iqr == pytest.approx(2.0)
    assert clean.skew == pytest.approx(0.0)
    assert clean.inf_count == 0

    w_inf = stats["with_inf"]
    assert w_inf.count == 3
    assert w_inf.inf_count == 2
    assert w_inf.mean == pytest.approx(2.0)

    a_inf = stats["all_inf"]
    assert a_inf.count == 0
    assert a_inf.inf_count == 5
    assert a_inf.mean is None

    a_nan = stats["all_nan"]
    assert a_nan.count == 0
    assert a_nan.mean is None

    issues = detect_quality_issues(df)
    assert any(q.code == "infinite_values" and q.column == "with_inf" for q in issues)
    assert any(q.code == "infinite_values" and q.column == "all_inf" for q in issues)


def test_constant_identifier_and_high_cardinality_detection():
    n = 25
    df = pd.DataFrame(
        {
            "const_num": [7] * n,
            "const_cat": ["same"] * n,
            "user_id": list(range(1, n + 1)),
            "order_id": [f"ORD-{i:04d}" for i in range(n)],
            "free_text": [f"Distinct sentence number {i} about something" for i in range(n)],
        }
    )
    issues = detect_quality_issues(df)
    code_by_col = {(q.code, q.column) for q in issues}

    assert ("constant_column", "const_num") in code_by_col
    assert ("constant_column", "const_cat") in code_by_col
    assert ("numeric_identifier", "user_id") in code_by_col
    assert ("identifier_like", "order_id") in code_by_col
    # Free text should be high_cardinality, NOT labeled identifier_like
    assert ("high_cardinality", "free_text") in code_by_col
    assert ("identifier_like", "free_text") not in code_by_col


def test_high_correlation_detection_and_min_periods():
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0],
            "const": [5.0, 5.0, 5.0, 5.0, 5.0],
        }
    )
    pairs = detect_high_correlations(df, threshold=0.9)
    assert len(pairs) == 1
    assert pairs[0].col_a == "a"
    assert pairs[0].col_b == "b"
    assert pairs[0].pearson_r == pytest.approx(1.0)

    issues = detect_quality_issues(df, high_correlations=pairs)
    corr_issue = next(q for q in issues if q.code == "high_correlation")
    assert "not necessarily data leakage" in corr_issue.detail.lower()

    # Insufficient observations (< min_periods=3) should produce no pair warning
    tiny = pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 4.0]})
    assert detect_high_correlations(tiny, threshold=0.9) == []


def test_classification_target_percentages_majority_and_imbalance():
    df = pd.DataFrame({"x": range(10), "target": ["yes"] * 8 + ["no"] * 2})
    target = analyze_target(df, "target")

    assert target.problem_type == "classification"
    assert target.unique_count == 2
    assert target.class_counts == {"yes": 8, "no": 2}
    assert target.class_percentages == {"yes": 80.0, "no": 20.0}
    assert sum(target.class_percentages.values()) == pytest.approx(100.0)
    assert target.majority_class == "yes"
    assert target.majority_class_pct == 80.0
    assert target.imbalance_ratio == pytest.approx(4.0)
    assert "class_imbalance" in target.notes


def test_regression_target_stats_and_single_observation_consistency():
    df = pd.DataFrame({"x": range(5), "y": [10.0, 20.0, 30.0, 40.0, 50.0]})
    target = analyze_target(df, "y", problem_type_override="regression")

    assert target.problem_type == "regression"
    assert target.numeric_summary is not None
    assert target.numeric_summary["valid_count"] == 5
    assert target.numeric_summary["mean"] == pytest.approx(30.0)
    assert target.numeric_summary["median"] == pytest.approx(30.0)
    assert target.numeric_summary["p25"] == pytest.approx(20.0)
    assert target.numeric_summary["p75"] == pytest.approx(40.0)
    assert target.numeric_summary["iqr"] == pytest.approx(20.0)
    assert target.numeric_summary["skew"] == pytest.approx(0.0)
    assert target.inf_count == 0

    # Single-observation regression std matches analyze_numerical_columns (0.0)
    single_df = pd.DataFrame({"x": [1], "y": [12.5]})
    t_single = analyze_target(single_df, "y", problem_type_override="regression")
    n_single = analyze_numerical_columns(single_df)[1]
    assert t_single.numeric_summary is not None
    assert t_single.numeric_summary["std"] == 0.0
    assert n_single.std == 0.0

    # All-infinite regression target emits explicit notes
    inf_df = pd.DataFrame({"x": [1, 2], "y": [np.inf, -np.inf]})
    t_inf = analyze_target(inf_df, "y", problem_type_override="regression")
    assert t_inf.inf_count == 2
    assert "target_has_infinite_values" in t_inf.notes
    assert "target_all_infinite" in t_inf.notes
    assert t_inf.numeric_summary is not None
    assert t_inf.numeric_summary["mean"] is None


@pytest.mark.parametrize(
    "series",
    [
        pd.Series([0, 1, 0, 1]),
        pd.Series(list(range(15))),
        pd.Series([1.5, 2.5, 3.5, 1.5, 2.5]),
        pd.Series([float(i) + 0.1 for i in range(25)]),
        pd.Series(["a", "b", "a", "b"]),
        pd.Series([True, False, True, False]),
        pd.Series(pd.Categorical(["low", "mid", "high", "low"])),
        pd.Series([1, 2, 3, 1, 2], dtype="Int64"),
        pd.Series(["x", "y", "z"], dtype="string"),
    ],
)
def test_loader_and_profiler_problem_type_consistency(series):
    limit = RunConfig().classification_unique_value_limit
    assert infer_problem_type(series) == detect_problem_type(series, unique_value_limit=limit)


def test_invalid_inputs_and_invalid_targets():
    with pytest.raises(TypeError, match="Expected a pandas DataFrame"):
        run_full_profile("not a dataframe")

    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ValueError, match="not found"):
        analyze_target(df, "missing")

    dup_df = pd.DataFrame([[1, 2], [3, 4]], columns=["t", "t"])
    with pytest.raises(ValueError, match="ambiguous"):
        analyze_target(dup_df, "t")

    const_df = pd.DataFrame({"a": [1, 2, 3], "t": [5, 5, 5]})
    const_target = analyze_target(const_df, "t")
    assert "constant_target" in const_target.notes

    empty_df = pd.DataFrame({"a": [1, 2], "t": [np.nan, np.nan]})
    empty_target = analyze_target(empty_df, "t")
    assert empty_target.problem_type == "unknown"
    assert "target_all_missing" in empty_target.notes

    td_df = pd.DataFrame({"a": [1, 2], "t": pd.to_timedelta([1, 2], unit="D")})
    td_target = analyze_target(td_df, "t")
    assert td_target.problem_type == "unknown"
    assert "timedelta_target_unsupported" in td_target.notes


def test_strict_warnings_only_triggers_for_unparsed_objects():
    cat_only = pd.DataFrame({"c": pd.Categorical(["a", "b", "a"])})
    assert "categorical_includes_unparsed_objects" not in build_dataset_overview(
        cat_only, strict_warnings=True
    ).notes

    with_obj = pd.DataFrame({"o": pd.Series(["a", 1, "b"], dtype=object)})
    assert "categorical_includes_unparsed_objects" in build_dataset_overview(
        with_obj, strict_warnings=True
    ).notes


def test_empty_list_overrides_respected_in_detect_quality_issues():
    df = pd.DataFrame({"a": [np.nan, np.nan], "b": [1.0, 2.0], "c": [2.0, 4.0]})
    issues = detect_quality_issues(
        df,
        column_profiles=[],
        numerical_stats=[],
        complex_stats=[],
        high_correlations=[],
    )
    codes = {q.code for q in issues}
    assert "all_missing" not in codes
    assert "constant_column" not in codes
    assert "high_correlation" not in codes


def test_input_dataframe_not_mutated_and_report_is_json_serializable():
    df = pd.DataFrame(
        {
            "num": [1.0, np.nan, 3.0, 4.0, np.inf],
            "cat": ["a", "b", None, "a", "a"],
            "flag": [True, False, True, True, False],
            "dt": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"]),
            "td": pd.to_timedelta([1, 2, 3, 4, 5], unit="D"),
            "z": [1 + 0j, 2 + 1j, 3 + 0j, 4 + 2j, 5 + 0j],
            "target": [0, 0, 0, 1, 1],
        }
    )
    snapshot = df.copy(deep=True)
    report = run_full_profile(df, target_col="target")

    assert df.equals(snapshot)
    payload = json.dumps(report.to_dict())
    parsed = json.loads(payload)
    assert parsed["overview"]["row_count"] == 5
    assert parsed["target"]["class_counts"] == {"0": 3, "1": 2}
    assert parsed["target"]["class_percentages"] == {"0": 60.0, "1": 40.0}


def test_telco_style_total_charges_whitespace_detection():
    values = [f"{i * 10.5:.2f}" for i in range(1, 90)] + [" "] * 11
    df = pd.DataFrame({"TotalCharges": pd.Series(values, dtype=object)})
    snapshot = df.copy(deep=True)

    report = run_full_profile(df)
    prof = report.columns[0]

    assert prof.name == "TotalCharges"
    assert prof.role == "categorical"
    assert prof.missing_count == 0
    assert prof.missing_pct == 0.0
    assert prof.whitespace_only_count == 11
    assert prof.whitespace_only_pct == 11.0

    ws_issues = [q for q in report.quality_issues if q.code == "whitespace_only_values"]
    assert len(ws_issues) == 1
    assert ws_issues[0].severity == "warning"
    assert ws_issues[0].column == "TotalCharges"
    assert "11 whitespace-only" in ws_issues[0].detail
    assert "11.00%" in ws_issues[0].detail

    # Original DataFrame must remain untouched (no NaN replacement or numeric cast)
    assert df.equals(snapshot)
    assert df["TotalCharges"].dtype == object
    assert df["TotalCharges"].isna().sum() == 0


def test_whitespace_variants_and_clean_strings_kept_separate():
    df = pd.DataFrame(
        {
            "variants": pd.Series(["ok", " ", "\t", "  \t\n  ", "\u00a0", "", " 123.45 "], dtype=object),
            "clean": pd.Series(["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta"], dtype=object),
            "numbers": [1, 2, 3, 4, 5, 6, 7],
        }
    )
    report = run_full_profile(df)
    by_name = {c.name: c for c in report.columns}

    # "ok" and " 123.45 " are legitimate non-empty strings; the other 5 are empty/whitespace-only
    assert by_name["variants"].missing_count == 0
    assert by_name["variants"].whitespace_only_count == 5
    assert by_name["variants"].whitespace_only_pct == pytest.approx(round(5 / 7 * 100, 2))

    assert by_name["clean"].whitespace_only_count == 0
    assert by_name["clean"].whitespace_only_pct == 0.0
    assert by_name["numbers"].whitespace_only_count == 0
    assert by_name["numbers"].whitespace_only_pct == 0.0

    flagged = {q.column for q in report.quality_issues if q.code == "whitespace_only_values"}
    assert flagged == {"variants"}


def test_whitespace_alongside_nan_and_nullable_string_dtype():
    df = pd.DataFrame(
        {
            "obj_mixed": pd.Series(["29.85", " ", np.nan, "\t", None], dtype=object),
            "nullable_str": pd.Series(["valid", " ", pd.NA, "\n\t", " 42 "], dtype="string"),
        }
    )
    snapshot = df.copy(deep=True)
    report = run_full_profile(df)
    by_name = {c.name: c for c in report.columns}

    assert by_name["obj_mixed"].missing_count == 2
    assert by_name["obj_mixed"].missing_pct == 40.0
    assert by_name["obj_mixed"].whitespace_only_count == 2
    assert by_name["obj_mixed"].whitespace_only_pct == 40.0

    assert by_name["nullable_str"].missing_count == 1
    assert by_name["nullable_str"].missing_pct == 20.0
    assert by_name["nullable_str"].whitespace_only_count == 2
    assert by_name["nullable_str"].whitespace_only_pct == 40.0

    assert df.equals(snapshot)


def test_all_whitespace_column_and_categorical_dtype():
    df = pd.DataFrame(
        {
            "all_ws": pd.Series([" ", "  ", "\t"], dtype="string"),
            "cat_ws": pd.Categorical(["a", " ", "b"]),
        }
    )
    snapshot = df.copy(deep=True)
    report = run_full_profile(df)
    by_name = {c.name: c for c in report.columns}

    assert by_name["all_ws"].missing_count == 0
    assert by_name["all_ws"].whitespace_only_count == 3
    assert by_name["all_ws"].whitespace_only_pct == 100.0
    assert by_name["cat_ws"].missing_count == 0
    assert by_name["cat_ws"].whitespace_only_count == 1
    assert by_name["cat_ws"].whitespace_only_pct == pytest.approx(33.33)

    codes = {(q.code, q.column) for q in report.quality_issues}
    assert ("whitespace_only_values", "all_ws") in codes
    assert ("whitespace_only_values", "cat_ws") in codes
    assert ("all_missing", "all_ws") not in codes
    assert df.equals(snapshot)


def test_end_to_end_csv_to_profile_produces_strict_json_without_nan():
    raw = (
        b"age,income,city,churn\n"
        b"25,50000,Delhi,0\n"
        b"35,75000,Mumbai,1\n"
        b"45,90000,Delhi,0\n"
        b"30,60000,Pune,1\n"
    )
    df = validate_dataframe(load_csv(BytesIO(raw)))
    snapshot = df.copy(deep=True)
    target_series = validate_target(df, "churn")
    problem_type = detect_problem_type(target_series)
    report = run_full_profile(df, target_col="churn")

    assert problem_type == "classification"
    assert report.target is not None
    assert report.target.problem_type == problem_type
    assert report.overview.row_count == 4
    assert report.overview.column_count == 4
    assert df.equals(snapshot)
    # allow_nan=False enforces that no NaN/Infinity leaks into serialized JSON output.
    payload = json.dumps(report.to_dict(), allow_nan=False)
    assert json.loads(payload)["target"]["class_percentages"] == {"0": 50.0, "1": 50.0}


def test_sample_directory_csvs_smoke_test():
    sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample"
    csv_files = sorted(sample_dir.glob("*.csv"))
    if not csv_files:
        pytest.skip("No sample CSV files present in data/sample/ yet.")

    for csv_path in csv_files:
        with csv_path.open("rb") as handle:
            df = validate_dataframe(load_csv(handle))
        report = run_full_profile(df)
        assert report.overview.row_count == len(df)
        assert report.overview.column_count == len(df.columns)
        json.dumps(report.to_dict(), allow_nan=False)
