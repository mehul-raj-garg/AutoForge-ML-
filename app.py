"""Streamlit entry point for the AutoForge-ML user interface.

This file owns presentation and user interaction. Data validation, profiling,
and future machine-learning logic live in ``autoforge_ml`` modules and remain
independent of Streamlit.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from autoforge_ml.loader import (
    detect_problem_type,
    load_csv,
    validate_dataframe,
    validate_target,
)
from autoforge_ml.profiler import (
    ProfileReport,
    TargetAnalysis,
    analyze_target,
    run_full_profile,
)
from autoforge_ml.preprocessor import decisions_to_rows, preprocess

_NOTE_LABELS = {
    "empty_dataframe_0x0": "The dataset has no rows or columns.",
    "zero_rows": "The dataset contains column headers but no data rows.",
    "zero_columns": "The dataset contains rows but no columns.",
    "duplicate_column_names": "Some column names are duplicated or collide when converted to text.",
    "duplicate_index_labels": "The dataset index contains duplicate labels.",
    "contains_complex_columns": (
        "One or more columns contain complex numbers and are summarized separately "
        "from real-valued numerical statistics."
    ),
    "contains_timedelta_columns": "One or more columns contain duration (timedelta) values.",
    "contains_unsupported_columns": "One or more columns use an unsupported data type.",
    "object_dtype_boolean_columns": (
        "One or more object-typed columns contain only boolean values and were classified as boolean."
    ),
    "categorical_includes_unparsed_objects": (
        "Some categorical columns have raw object dtype and may contain mixed or unparsed values."
    ),
    "target_has_missing_values": "The target column contains missing values.",
    "target_all_missing": "The target column contains only missing values.",
    "target_has_infinite_values": "The target column contains infinite values excluded from summary stats.",
    "target_all_infinite": "All non-missing target values are infinite.",
    "constant_target": "The target column has only one unique non-missing value.",
    "class_imbalance": "The target classes are imbalanced (majority/minority ratio exceeds threshold).",
    "complex_target_unsupported": "Complex-valued targets are not supported for tabular modeling.",
    "unhashable_target_unsupported": "Targets containing nested or unhashable values are not supported.",
    "timedelta_target_unsupported": "Duration (timedelta) targets are not supported for tabular modeling.",
    "unsupported_target_dtype": "This target data type is not supported.",
}

st.set_page_config(
    page_title="AutoForge-ML",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _format_sample_values(values: list[object]) -> str:
    if not values:
        return "—"
    return ", ".join(str(value) for value in values)


def _format_number(value: float | int | None, decimals: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.{decimals}f}"


def _get_dataset_profile(dataframe: pd.DataFrame, cache_key: str) -> ProfileReport:
    """Cache dataset-level profiling in session state to avoid redundant reruns."""
    if (
        st.session_state.get("_profile_cache_key") != cache_key
        or "_cached_profile_report" not in st.session_state
    ):
        report = run_full_profile(dataframe, strict_warnings=True)
        st.session_state["_profile_cache_key"] = cache_key
        st.session_state["_cached_profile_report"] = report
    return st.session_state["_cached_profile_report"]


def render_sidebar() -> None:
    """Show the planned workflow without enabling unfinished sections."""

    with st.sidebar:
        st.header("AutoForge-ML")
        st.caption("Transparent AutoML for tabular data")
        st.divider()
        st.markdown("**Workflow**")
        st.markdown("✅ 1. Upload data")
        st.markdown("✅ 2. Profile data")
        st.markdown("✅ 3. Clean and prepare")
        st.markdown("🔒 4. Train models")
        st.markdown("🔒 5. Evaluate and export")
        st.divider()
        st.caption("Phase 2 interface")


def render_empty_state() -> None:
    """Explain the first action before a file is available."""

    st.markdown("### Start with your dataset")
    st.write(
        "Upload one CSV file to preview its columns, choose a prediction target, "
        "and review automated data profiling and quality warnings."
    )
    st.info(
        "Your data stays in this browser session while you work. Do not upload "
        "private or sensitive data unless you are authorised to use it."
    )


def render_overview_section(report: ProfileReport) -> None:
    """Display dataset-level counts, memory usage, and column-role breakdown."""
    overview = report.overview
    types = overview.column_types

    st.markdown("### Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{overview.row_count:,}")
    c2.metric("Columns", f"{overview.column_count:,}")
    c3.metric("Memory", f"{overview.memory.total_mb:.2f} MB")
    c4.metric("Duplicate rows", f"{overview.duplicate_rows:,}")

    role_rows = [
        {"Type": "Numerical", "Columns": types.numerical},
        {"Type": "Categorical", "Columns": types.categorical},
        {"Type": "Boolean", "Columns": types.boolean},
        {"Type": "Datetime", "Columns": types.datetime},
    ]
    if types.timedelta > 0:
        role_rows.append({"Type": "Timedelta", "Columns": types.timedelta})
    if types.complex > 0:
        role_rows.append({"Type": "Complex (unsupported)", "Columns": types.complex})
    if types.unsupported > 0:
        role_rows.append({"Type": "Unsupported", "Columns": types.unsupported})

    st.dataframe(pd.DataFrame(role_rows), width="stretch", hide_index=True)

    for note in overview.notes:
        st.caption(f"Note: {_NOTE_LABELS.get(note, note.replace('_', ' ').capitalize())}")


def render_quality_warnings(report: ProfileReport) -> None:
    """Display diagnostic data-quality findings without modifying any columns."""
    st.markdown("### Data quality warnings")
    st.caption("Warnings are diagnostic only and do not delete or change any columns.")

    if not report.quality_issues:
        st.success("No data quality warnings were detected for this dataset.")
        return

    for issue in report.quality_issues:
        prefix = f"**{issue.column}** — " if issue.column else ""
        message = f"{prefix}{issue.detail}"
        if issue.severity == "critical":
            st.error(message)
        elif issue.severity == "warning":
            st.warning(message)
        else:
            st.info(message)


def render_column_profiles(report: ProfileReport) -> None:
    """Display per-column profiling metrics."""
    st.markdown("### Column profiles")
    if not report.columns:
        st.caption("No columns available to profile.")
        return

    rows = [
        {
            "Column": col.name,
            "Position": col.position,
            "Role": col.role.title(),
            "Data type": col.dtype,
            "Missing": col.missing_count,
            "Missing %": f"{col.missing_pct:.2f}%",
            "Whitespace-only": col.whitespace_only_count,
            "Whitespace-only %": f"{col.whitespace_only_pct:.2f}%",
            "Unique": col.unique_count,
            "Unique ratio": f"{col.unique_ratio:.2%}",
            "Samples": _format_sample_values(col.sample_values),
        }
        for col in report.columns
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_numerical_analysis(report: ProfileReport) -> None:
    """Display summary statistics, skewness, and correlation findings."""
    st.markdown("### Numerical analysis")
    if not report.numerical:
        st.caption("No real-valued numerical columns detected.")
    else:
        rows = [
            {
                "Column": s.column,
                "Count": s.count,
                "Mean": _format_number(s.mean),
                "Std": _format_number(s.std),
                "Min": _format_number(s.min),
                "25%": _format_number(s.p25),
                "Median": _format_number(s.median),
                "75%": _format_number(s.p75),
                "Max": _format_number(s.max),
                "IQR": _format_number(s.iqr),
                "Skewness": _format_number(s.skew),
                "Zeros": s.zeros_count,
                "Negatives": s.negatives_count,
                "Infinite": s.inf_count,
                "IQR outliers %": f"{s.iqr_outlier_pct:.2f}%",
            }
            for s in report.numerical
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if report.complex_columns:
        st.markdown("#### Complex-valued columns")
        st.caption(
            "Complex columns are excluded from real-valued numerical statistics "
            "so imaginary components are never discarded."
        )
        complex_rows = [
            {
                "Column": c.column,
                "Count": c.count,
                "Non-zero imaginary": c.nonzero_imag_count,
                "Mean (real)": _format_number(c.mean_real),
                "Mean (imag)": _format_number(c.mean_imag),
                "Max magnitude": _format_number(c.max_magnitude),
            }
            for c in report.complex_columns
        ]
        st.dataframe(pd.DataFrame(complex_rows), width="stretch", hide_index=True)

    if report.high_correlations:
        st.markdown("#### Highly correlated numerical pairs")
        st.caption(
            "High correlation indicates linear redundancy or association between columns, "
            "not necessarily data leakage."
        )
        corr_rows = [
            {
                "Column A": pair.col_a,
                "Column B": pair.col_b,
                "Pearson r": f"{pair.pearson_r:.4f}",
            }
            for pair in report.high_correlations
        ]
        st.dataframe(pd.DataFrame(corr_rows), width="stretch", hide_index=True)


def render_target_analysis(target: TargetAnalysis) -> None:
    """Display classification or regression target profiling results."""
    st.markdown("### Target analysis")
    c1, c2, c3 = st.columns(3)
    c1.metric("Problem type", target.problem_type.title())
    c2.metric("Unique values", f"{target.unique_count:,}")
    c3.metric("Missing values", f"{target.missing_count:,} ({target.missing_pct:.2f}%)")

    if target.problem_type == "classification" and target.class_counts:
        if target.majority_class is not None and target.majority_class_pct is not None:
            st.caption(
                f"Majority class: **{target.majority_class}** "
                f"({target.majority_class_pct:.2f}%) · "
                f"Imbalance ratio: **{_format_number(target.imbalance_ratio, decimals=2)}**"
            )
        dist_rows = [
            {
                "Class": cls,
                "Count": count,
                "Percentage": f"{(target.class_percentages or {}).get(cls, 0.0):.2f}%",
            }
            for cls, count in target.class_counts.items()
        ]
        st.dataframe(pd.DataFrame(dist_rows), width="stretch", hide_index=True)
    elif target.problem_type == "regression" and target.numeric_summary:
        summary = target.numeric_summary
        stat_rows = [
            {"Metric": "Valid count", "Value": _format_number(summary.get("valid_count"))},
            {"Metric": "Infinite count", "Value": _format_number(target.inf_count)},
            {"Metric": "Mean", "Value": _format_number(summary.get("mean"))},
            {"Metric": "Std dev", "Value": _format_number(summary.get("std"))},
            {"Metric": "Min", "Value": _format_number(summary.get("min"))},
            {"Metric": "25th percentile", "Value": _format_number(summary.get("p25"))},
            {"Metric": "Median", "Value": _format_number(summary.get("median"))},
            {"Metric": "75th percentile", "Value": _format_number(summary.get("p75"))},
            {"Metric": "Max", "Value": _format_number(summary.get("max"))},
            {"Metric": "IQR", "Value": _format_number(summary.get("iqr"))},
            {"Metric": "Skewness", "Value": _format_number(summary.get("skew"))},
        ]
        st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)

    for note in target.notes:
        label = _NOTE_LABELS.get(note, note.replace("_", " ").capitalize())
        if note == "class_imbalance" or "unsupported" in note:
            st.warning(label)
        else:
            st.info(label)

def render_preparation_section(dataframe: pd.DataFrame, target: str, problem_type: str) -> None:
    """Run automatic cleaning and show every decision that was made."""
    st.markdown("### Clean and prepare")
    st.caption("AutoForge-ML cleans the data automatically and explains each decision.")

    prep_key = (target, problem_type, dataframe.shape)
    if st.session_state.get("prep_key") != prep_key:
        st.session_state.pop("prep_result", None)

    if st.button("Prepare data", type="primary"):
        try:
            st.session_state["prep_result"] = preprocess(dataframe, target, problem_type)
            st.session_state["prep_key"] = prep_key
        except ValueError as error:
            st.session_state.pop("prep_result", None)
            st.error(str(error))

    result = st.session_state.get("prep_result")
    if result is None:
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Training rows", f"{len(result.X_train):,}")
    c2.metric("Test rows", f"{len(result.X_test):,}")
    c3.metric("Model features", f"{len(result.feature_names):,}")
    st.dataframe(pd.DataFrame(decisions_to_rows(result.decisions)), width="stretch", hide_index=True)

def render_dataset_workspace(
    dataframe: pd.DataFrame,
    filename: str,
    cache_key: str | None = None,
) -> None:
    """Display the Phase 1 + Phase 2 upload, target-selection, and profiling workspace."""

    st.success(f"Loaded **{filename}** successfully.")

    resolved_key = cache_key or f"{filename}:{dataframe.shape}:{tuple(map(str, dataframe.columns))}"
    try:
        report = _get_dataset_profile(dataframe, resolved_key)
    except (TypeError, ValueError) as error:
        st.error(f"Could not profile this dataset: {error}")
        st.markdown("### Data preview")
        st.dataframe(dataframe.head(), width="stretch", hide_index=True)
        return

    summary_column, target_column = st.columns((1, 1), gap="large")
    validated_target_name: str | None = None
    target_analysis: TargetAnalysis | None = None

    with summary_column:
        render_overview_section(report)

    with target_column:
        st.markdown("### Choose prediction target")
        selected_target = st.selectbox(
            "Which column should AutoForge-ML predict?",
            options=list(dataframe.columns),
            index=None,
            placeholder="Select a target column",
            help=(
                "For Titanic, choose Survived. For House Prices, choose SalePrice. "
                "The selected target is validated before target profiling runs."
            ),
        )

        if selected_target is None:
            st.session_state.pop("selected_target", None)
            st.caption("Choose a column to continue.")
        else:
            try:
                target_series = validate_target(dataframe, selected_target)
                problem_type = detect_problem_type(target_series)
                target_analysis = analyze_target(dataframe, selected_target)
            except (TypeError, ValueError) as error:
                st.session_state.pop("selected_target", None)
                st.error(str(error))
            else:
                validated_target_name = selected_target
                unique_values = target_series.nunique(dropna=True)
                missing_values = target_series.isna().sum()
                left_metric, right_metric = st.columns(2)
                left_metric.metric("Unique values", f"{unique_values:,}")
                right_metric.metric("Missing values", f"{missing_values:,}")
                st.session_state["selected_target"] = selected_target
                st.info(
                    f"Selected target: **{selected_target}** · Detected problem type: "
                    f"**{problem_type.title()}**. You will be able to override this in a later phase."
                )

    st.divider()
    render_quality_warnings(report)

    st.divider()
    if validated_target_name is not None and target_analysis is not None:
        render_target_analysis(target_analysis)
        st.divider()
        render_preparation_section(dataframe, validated_target_name, target_analysis.problem_type)
        st.divider()

    render_column_profiles(report)

    st.divider()
    render_numerical_analysis(report)

    st.divider()
    st.markdown("### Data preview")
    st.caption("First five rows of the uploaded file")
    st.dataframe(dataframe.head(), width="stretch", hide_index=True)

    with st.expander("Show available columns"):
        column_table = pd.DataFrame(
            {"Column": dataframe.columns, "Data type": dataframe.dtypes.astype(str)}
        )
        st.dataframe(column_table, width="stretch", hide_index=True)


def main() -> None:
    """Render the Phase 2 AutoForge-ML interface."""

    render_sidebar()
    st.title("AutoForge-ML")
    st.subheader("A transparent AutoML assistant for tabular data")
    st.caption("Phase 2 · Upload a CSV file, select a target, and inspect data quality")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help="Supports comma, semicolon, tab, and pipe-delimited CSV files.",
    )

    if uploaded_file is None:
        st.session_state.pop("selected_target", None)
        st.session_state.pop("_profile_cache_key", None)
        st.session_state.pop("_cached_profile_report", None)
        render_empty_state()
        return

    try:
        dataframe = validate_dataframe(load_csv(uploaded_file))
    except ValueError as error:
        st.error(str(error))
        return

    file_id = getattr(uploaded_file, "file_id", None) or f"{uploaded_file.name}:{uploaded_file.size}"
    render_dataset_workspace(dataframe, uploaded_file.name, cache_key=str(file_id))


if __name__ == "__main__":
    main()
