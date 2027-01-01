"""Streamlit AppTest checks for Phase 3 cleaning UI, cache safety, and warning polish."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

_APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _write_harness(tmp_path, body: str):
    script = tmp_path / "harness.py"
    script.write_text(body, encoding="utf-8")
    return str(script)


def test_empty_state_privacy_wording_and_stale_cleaning_cleanup():
    at = AppTest.from_file(_APP_PATH, default_timeout=15)
    at.session_state["_cleaning_cache_key"] = "stale_key"
    at.session_state["_cleaning_result"] = "stale_result"
    at.run()

    assert not at.exception
    assert "_cleaning_cache_key" not in at.session_state
    assert "_cleaning_result" not in at.session_state

    info_text = " ".join(item.value for item in at.info)
    assert "processed by the application during your session" in info_text
    assert "does not intentionally save your uploaded dataset" in info_text
    assert "stays in this browser session" not in info_text


def test_quality_warnings_display_falsy_column_label(tmp_path):
    script = _write_harness(
        tmp_path,
        """
import pandas as pd
from app import render_quality_warnings
from autoforge_ml.profiler import run_full_profile

df = pd.DataFrame({0: [1, 1, 1], "ok": [1, 2, 3]})
render_quality_warnings(run_full_profile(df))
""",
    )
    at = AppTest.from_file(script, default_timeout=15).run()

    assert not at.exception
    warning_texts = [item.value for item in at.warning]
    assert any(text.startswith("**0** — ") for text in warning_texts)


def test_cleaning_ui_outputs_positions_non_mutation_and_cache_invalidation(tmp_path):
    script = _write_harness(
        tmp_path,
        """
import numpy as np
import pandas as pd
import streamlit as st
from app import render_cleaning_section

if "orig_df" not in st.session_state:
    st.session_state["orig_df"] = pd.DataFrame(
        [
            [101, "ok", 1.0, 1 + 2j, 3 + 4j],
            [101, "ok", 1.0, 1 + 2j, 3 + 4j],
            [102, "   ", np.inf, 5 + 6j, 7 + 8j],
            [103, "fine", 4.0, 9 + 0j, 2 + 1j],
        ],
        columns=["order_id", "note", "score", "z", "z"],
    )
    st.session_state["orig_snap"] = st.session_state["orig_df"].copy(deep=True)

cache_key = st.session_state.get("test_file_key", "file_v1")
target_col = st.session_state.get("test_target_col", None)
render_cleaning_section(st.session_state["orig_df"], cache_key=cache_key, target_col=target_col)
""",
    )
    ws = AppTest.from_file(script, default_timeout=15).run()
    assert not ws.exception
    assert "_cleaning_result" not in ws.session_state

    # Run with defaults: report_only duplicates, to_nan infinities, normalize_whitespace=True.
    run_btn = next(b for b in ws.button if b.label == "Run cleaning")
    run_btn.click().run()
    assert not ws.exception

    res = ws.session_state["_cleaning_result"]
    assert res.summary.original_rows == 4
    assert res.summary.cleaned_rows == 4
    assert res.summary.duplicate_rows_detected == 1
    assert res.summary.duplicate_rows_removed == 0
    assert res.summary.whitespace_cells_normalized == 1
    assert res.summary.infinite_cells_replaced == 1
    assert ws.session_state["orig_df"].equals(ws.session_state["orig_snap"])

    # Decision log table rendered via decisions_to_rows().
    dec_tables = [
        d.value for d in ws.dataframe if "Operation" in d.value.columns and "Affected" in d.value.columns
    ]
    assert len(dec_tables) == 1

    # Duplicate unsupported columns must include positional identifiers.
    invalid_warnings = [w.value for w in ws.warning if "Unsupported or mixed columns" in w.value]
    assert len(invalid_warnings) == 1
    assert "`z` (pos 3, complex128)" in invalid_warnings[0]
    assert "`z` (pos 4, complex128)" in invalid_warnings[0]

    # Changing duplicate_policy invalidates stale cached result.
    ws.selectbox(key="clean_duplicate_policy").select("drop_all").run()
    assert not ws.exception
    assert "_cleaning_result" not in ws.session_state

    # Re-run under drop_all verifies updated output and preserved index gaps.
    run_btn = next(b for b in ws.button if b.label == "Run cleaning")
    run_btn.click().run()
    res_drop = ws.session_state["_cleaning_result"]
    assert res_drop.summary.duplicate_rows_removed == 2
    assert res_drop.cleaned_df.index.tolist() == [2, 3]
    assert ws.session_state["orig_df"].equals(ws.session_state["orig_snap"])

    # Changing infinite_policy invalidates stale cached result.
    ws.selectbox(key="clean_infinite_policy").select("report_only").run()
    assert "_cleaning_result" not in ws.session_state

    # Re-run then test normalize_whitespace toggle invalidation.
    next(b for b in ws.button if b.label == "Run cleaning").click().run()
    assert "_cleaning_result" in ws.session_state
    ws.checkbox(key="clean_normalize_whitespace").uncheck().run()
    assert "_cleaning_result" not in ws.session_state

    # Re-run then test reset_index toggle invalidation.
    next(b for b in ws.button if b.label == "Run cleaning").click().run()
    assert "_cleaning_result" in ws.session_state
    ws.checkbox(key="clean_reset_index").check().run()
    assert "_cleaning_result" not in ws.session_state

    # Re-run then test dataset cache_key change invalidation.
    next(b for b in ws.button if b.label == "Run cleaning").click().run()
    assert "_cleaning_result" in ws.session_state
    ws.session_state["test_file_key"] = "file_v2"
    ws.run()
    assert "_cleaning_result" not in ws.session_state

    # Re-run then test target_col change invalidation.
    next(b for b in ws.button if b.label == "Run cleaning").click().run()
    assert "_cleaning_result" in ws.session_state
    ws.session_state["test_target_col"] = "order_id"
    ws.run()
    assert "_cleaning_result" not in ws.session_state


def test_cleaning_ui_handles_errors_without_stale_result(tmp_path):
    script = _write_harness(
        tmp_path,
        """
import pandas as pd
import streamlit as st
from app import render_cleaning_section

df = pd.DataFrame([[1, 2], [3, 4]], columns=["t", "t"])
st.session_state["_cleaning_cache_key"] = "old"
st.session_state["_cleaning_result"] = "stale"
render_cleaning_section(df, cache_key="dup_file", target_col="t")
""",
    )
    ws = AppTest.from_file(script, default_timeout=15).run()
    assert not ws.exception
    assert "_cleaning_result" not in ws.session_state

    next(b for b in ws.button if b.label == "Run cleaning").click().run()
    assert not ws.exception
    assert "_cleaning_result" not in ws.session_state
    assert "_cleaning_cache_key" not in ws.session_state
    assert any("Could not clean this dataset" in err.value for err in ws.error)
    assert any("ambiguous" in err.value.lower() for err in ws.error)


def test_cleaning_preview_disambiguates_stringified_column_collisions(tmp_path):
    script = _write_harness(
        tmp_path,
        """
import pandas as pd
import streamlit as st
from app import render_cleaning_section

df = pd.DataFrame([[10, "a"], [20, "b"]], columns=[1, "1"])
render_cleaning_section(df, cache_key="collision_file", target_col=None)
""",
    )
    ws = AppTest.from_file(script, default_timeout=15).run()
    assert not ws.exception

    next(b for b in ws.button if b.label == "Run cleaning").click().run()
    assert not ws.exception

    # Stored cleaned DataFrame must retain its original heterogeneous labels [1, "1"].
    result = ws.session_state["_cleaning_result"]
    assert list(result.cleaned_df.columns) == [1, "1"]

    # Rendered preview dataframe must disambiguate the stringified collision.
    preview_tables = [d.value for d in ws.dataframe if "1 (pos 0)" in d.value.columns]
    assert len(preview_tables) == 1
    assert list(preview_tables[0].columns) == ["1 (pos 0)", "1 (pos 1)"]
