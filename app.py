"""Streamlit entry point for AutoForge-ML."""

import streamlit as st


st.set_page_config(page_title="AutoForge-ML", page_icon="📊", layout="wide")

st.title("AutoForge-ML")
st.subheader("A transparent AutoML assistant for tabular data")

st.info(
    "Phase 0 complete: the AutoForge-ML application is ready for its first feature. "
    "CSV upload and profiling will be added in Phase 1."
)

st.markdown("### Planned workflow")
st.markdown(
    "1. Upload a CSV file\n"
    "2. Profile the dataset\n"
    "3. Review transparent cleaning decisions\n"
    "4. Train and compare models\n"
    "5. Evaluate and export results"
)
