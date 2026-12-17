"""Streamlit entry point for the AutoForge-ML user interface.

This file owns presentation and user interaction. The data-validation,
profiling, and machine-learning rules will live in ``autoforge_ml`` modules
and be connected here as those modules are completed.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="AutoForge-ML",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def read_preview(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> pd.DataFrame:
    """Read a CSV only for the Phase 1 visual preview.

    Replace this small UI helper with ``loader.py`` once the team finishes the
    validated CSV-loading logic. It deliberately makes no cleaning or machine
    learning decisions.
    """

    try:
        return pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding="latin-1")


def render_sidebar() -> None:
    """Show the planned workflow without enabling unfinished sections."""

    with st.sidebar:
        st.header("AutoForge-ML")
        st.caption("Transparent AutoML for tabular data")
        st.divider()
        st.markdown("**Workflow**")
        st.markdown("✅ 1. Upload data")
        st.markdown("🔒 2. Profile data")
        st.markdown("🔒 3. Clean and prepare")
        st.markdown("🔒 4. Train models")
        st.markdown("🔒 5. Evaluate and export")
        st.divider()
        st.caption("Phase 1 interface")


def render_empty_state() -> None:
    """Explain the first action before a file is available."""

    st.markdown("### Start with your dataset")
    st.write(
        "Upload one CSV file to preview its columns and choose the column you want "
        "AutoForge-ML to predict."
    )
    st.info(
        "Your data stays in this browser session while you work. Do not upload "
        "private or sensitive data unless you are authorised to use it."
    )


def render_dataset_workspace(dataframe: pd.DataFrame, filename: str) -> None:
    """Display the Phase 1 data-preview and target-selection workspace."""

    st.success(f"Loaded **{filename}** successfully.")
    summary_column, target_column = st.columns((1, 1), gap="large")

    with summary_column:
        st.markdown("### Dataset overview")
        first_metric, second_metric = st.columns(2)
        first_metric.metric("Rows", f"{len(dataframe):,}")
        second_metric.metric("Columns", f"{len(dataframe.columns):,}")
        st.caption("This is a display-only overview. Detailed profiling is coming next.")

    with target_column:
        st.markdown("### Choose prediction target")
        selected_target = st.selectbox(
            "Which column should AutoForge-ML predict?",
            options=list(dataframe.columns),
            index=None,
            placeholder="Select a target column",
            help=(
                "For Titanic, choose Survived. For House Prices, choose SalePrice. "
                "Your pipeline team will later validate this selection."
            ),
        )

        if selected_target is None:
            st.caption("Choose a column to continue.")
        else:
            unique_values = dataframe[selected_target].nunique(dropna=True)
            missing_values = dataframe[selected_target].isna().sum()
            left_metric, right_metric = st.columns(2)
            left_metric.metric("Unique values", f"{unique_values:,}")
            right_metric.metric("Missing values", f"{missing_values:,}")
            st.session_state["selected_target"] = selected_target
            st.info(
                f"Selected target: **{selected_target}**. Problem-type detection and "
                "target validation will appear here when the profiling module is connected."
            )

    st.divider()
    st.markdown("### Data preview")
    st.caption("First five rows of the uploaded file")
    st.dataframe(dataframe.head(), use_container_width=True, hide_index=True)

    with st.expander("Show available columns"):
        column_table = pd.DataFrame(
            {"Column": dataframe.columns, "Data type": dataframe.dtypes.astype(str)}
        )
        st.dataframe(column_table, use_container_width=True, hide_index=True)


def main() -> None:
    """Render the Phase 1 AutoForge-ML interface."""

    render_sidebar()
    st.title("AutoForge-ML")
    st.subheader("A transparent AutoML assistant for tabular data")
    st.caption("Phase 1 · Upload a CSV file and select its prediction target")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help="Start with a standard comma-separated CSV file.",
    )

    if uploaded_file is None:
        render_empty_state()
        return

    try:
        dataframe = read_preview(uploaded_file)
    except (pd.errors.EmptyDataError, UnicodeDecodeError, pd.errors.ParserError) as error:
        st.error("We could not read this as a valid CSV file.")
        st.caption(f"Technical detail: {error}")
        return

    if dataframe.empty:
        st.error("This CSV has no data rows. Please upload a file with at least one row.")
        return

    if len(dataframe.columns) < 2:
        st.error("This CSV needs at least two columns: one target and one input feature.")
        return

    render_dataset_workspace(dataframe, uploaded_file.name)


if __name__ == "__main__":
    main()
