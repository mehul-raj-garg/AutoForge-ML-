"""Deterministic, leakage-safe data cleaning engine for AutoForge-ML (Phase 3).

This module implements Phase 3 cleaning rules without any Streamlit dependency
and without modifying the caller's original DataFrame (or nested mutable objects
stored inside object-dtype cells).

Execution order in ``clean_dataframe``:
1. Validate input DataFrame, ``CleaningConfig``, and optional ``target_col``.
2. Normalize empty/whitespace-only strings to missing values.
3. Detect (and optionally remove) exact full-row duplicates.
   Because whitespace normalization runs first, rows that previously differed
   only by whitespace become exact duplicates at this stage.
4. Detect (and optionally convert/drop) positive and negative infinity in
   real-valued numerical columns (complex columns are never cast to real).
5. Optionally reset the index (default ``False`` preserves source row indices).
6. Read-only reporting of missing values (preserved for Phase 4 imputation),
   genuine constant columns (never silently dropped), and invalid/unsupported
   columns (never dropped or silently coerced).

Out of scope for Phase 3 (deferred to Phase 4+):
- Mean/median/mode imputation
- Feature scaling or normalization
- One-hot encoding
- Statistical outlier treatment
- Data-dependent feature selection
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from autoforge_ml.profiler import (
    _build_column_keys,
    _count_whitespace_only,
    _freeze_value,
    _has_unhashable_values,
    _is_scalar_na,
    _is_unhashable_container,
    _safe_series_nunique,
    classify_column_types,
    validate_dataframe_profiler,
)

DuplicatePolicy = Literal["report_only", "keep_first", "keep_last", "drop_all"]
InfinitePolicy = Literal["to_nan", "drop_rows", "report_only"]
DecisionStatus = Literal["applied", "reported", "skipped"]
AffectedUnit = Literal["cells", "rows", "columns"]

_VALID_DUPLICATE_POLICIES: tuple[str, ...] = (
    "report_only",
    "keep_first",
    "keep_last",
    "drop_all",
)
_VALID_INFINITE_POLICIES: tuple[str, ...] = (
    "to_nan",
    "drop_rows",
    "report_only",
)

EXECUTION_ORDER: tuple[str, ...] = (
    "validate_inputs",
    "normalize_whitespace",
    "handle_duplicates",
    "handle_infinite_values",
    "reset_index",
    "report_missing_values",
    "report_constant_columns",
    "report_invalid_values",
)


def _serialize_json_key(key: Any) -> str:
    """Convert arbitrary dictionary keys into deterministic JSON-safe strings."""
    if isinstance(key, str):
        return key
    if isinstance(key, (tuple, list)):
        return repr(key)
    return str(key)


def _serialize_for_json(value: Any) -> Any:
    """Recursively convert Python/NumPy/pandas values into strict JSON values.

    Guarantees compatibility with ``json.dumps(..., allow_nan=False)``:
    - ``np.integer`` -> ``int``
    - ``np.floating`` / ``float`` -> ``float`` (or ``None`` if non-finite)
    - ``np.bool_`` / ``bool`` -> ``bool``
    - ``complex`` / ``np.complexfloating`` -> ``{"real": ..., "imag": ...}``
    - ``pd.Timestamp`` -> ISO 8601 string (or ``None`` if ``NaT``)
    - ``pd.Timedelta`` -> string (or ``None`` if ``NaT``)
    - ``pd.NA``, ``pd.NaT``, ``None`` -> ``None``
    - ``tuple``, ``list``, ``np.ndarray`` -> JSON list
    - ``dict`` -> JSON dict with stringified keys
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if np.isfinite(fval) else None
    if isinstance(value, (complex, np.complexfloating)):
        real = float(np.real(value))
        imag = float(np.imag(value))
        return {
            "real": real if np.isfinite(real) else None,
            "imag": imag if np.isfinite(imag) else None,
        }
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, pd.Timedelta):
        return None if pd.isna(value) else str(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return [_serialize_for_json(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {
            _serialize_json_key(k): _serialize_for_json(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_serialize_for_json(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_serialize_for_json(item) for item in value]
        return sorted(items, key=repr)
    if isinstance(value, (bytes, bytearray)):
        return repr(value)
    if isinstance(value, str):
        return value
    try:
        na_check = pd.isna(value)
        if isinstance(na_check, (bool, np.bool_)) and na_check:
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


@dataclass(frozen=True)
class CleaningConfig:
    """Validated configuration governing Phase 3 deterministic cleaning."""

    normalize_whitespace: bool = True
    duplicate_policy: DuplicatePolicy = "report_only"
    infinite_policy: InfinitePolicy = "to_nan"
    reset_index: bool = False
    report_missing_values: bool = True
    report_constant_columns: bool = True
    report_invalid_values: bool = True

    def __post_init__(self) -> None:
        bool_fields = (
            "normalize_whitespace",
            "reset_index",
            "report_missing_values",
            "report_constant_columns",
            "report_invalid_values",
        )
        for field_name in bool_fields:
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(
                    f"CleaningConfig.{field_name} must be a bool, "
                    f"got {type(getattr(self, field_name)).__name__}."
                )

        if self.duplicate_policy not in _VALID_DUPLICATE_POLICIES:
            raise ValueError(
                f"Invalid duplicate_policy {self.duplicate_policy!r}. "
                f"Expected one of: {', '.join(_VALID_DUPLICATE_POLICIES)}."
            )

        if self.infinite_policy not in _VALID_INFINITE_POLICIES:
            raise ValueError(
                f"Invalid infinite_policy {self.infinite_policy!r}. "
                f"Expected one of: {', '.join(_VALID_INFINITE_POLICIES)}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the configuration."""
        return {
            "normalize_whitespace": self.normalize_whitespace,
            "duplicate_policy": self.duplicate_policy,
            "infinite_policy": self.infinite_policy,
            "reset_index": self.reset_index,
            "report_missing_values": self.report_missing_values,
            "report_constant_columns": self.report_constant_columns,
            "report_invalid_values": self.report_invalid_values,
        }


@dataclass(frozen=True)
class ColumnDescriptor:
    """Rich column descriptor preserving the original label and positional identity."""

    column: Any
    position: int
    key: str
    dtype: str
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary for this descriptor."""
        return {
            "column": _serialize_for_json(self.column),
            "position": int(self.position),
            "key": self.key,
            "dtype": self.dtype,
            "reason": self.reason,
            "details": _serialize_for_json(self.details),
        }


@dataclass(frozen=True)
class CleaningDecision:
    """Structured audit record for a single cleaning operation or finding.

    ``affected_count`` strictly counts items actually modified; it is ``0``
    whenever ``status`` is ``"reported"`` or ``"skipped"`` (detected counts
    live in ``detected``, ``before``, and ``after``).
    """

    operation: str
    status: DecisionStatus
    column: Any | None
    column_position: int | None
    detected: str
    action: str
    reason: str
    affected_count: int
    unit: AffectedUnit
    before: dict[str, Any]
    after: dict[str, Any]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary for this decision."""
        return {
            "operation": self.operation,
            "status": self.status,
            "column": _serialize_for_json(self.column),
            "column_position": (
                None if self.column_position is None else int(self.column_position)
            ),
            "detected": self.detected,
            "action": self.action,
            "reason": self.reason,
            "affected_count": int(self.affected_count),
            "unit": self.unit,
            "before": _serialize_for_json(self.before),
            "after": _serialize_for_json(self.after),
            "details": _serialize_for_json(self.details),
        }


@dataclass(frozen=True)
class CleaningSummary:
    """Typed summary of all Phase 3 operations and read-only findings."""

    original_rows: int
    cleaned_rows: int
    rows_removed: int
    original_columns: int
    cleaned_columns: int
    whitespace_cells_normalized: int
    duplicate_rows_detected: int
    duplicate_group_rows: int
    duplicate_rows_removed: int
    infinite_cells_detected: int
    infinite_cells_replaced: int
    infinite_rows_removed: int
    columns_with_missing_values: list[ColumnDescriptor]
    constant_columns: list[ColumnDescriptor]
    invalid_columns: list[ColumnDescriptor]
    applied_operations: int
    reported_findings: int
    skipped_operations: int
    execution_order: tuple[str, ...] = EXECUTION_ORDER
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary for this summary."""
        return {
            "original_rows": int(self.original_rows),
            "cleaned_rows": int(self.cleaned_rows),
            "rows_removed": int(self.rows_removed),
            "original_columns": int(self.original_columns),
            "cleaned_columns": int(self.cleaned_columns),
            "whitespace_cells_normalized": int(self.whitespace_cells_normalized),
            "duplicate_rows_detected": int(self.duplicate_rows_detected),
            "duplicate_group_rows": int(self.duplicate_group_rows),
            "duplicate_rows_removed": int(self.duplicate_rows_removed),
            "infinite_cells_detected": int(self.infinite_cells_detected),
            "infinite_cells_replaced": int(self.infinite_cells_replaced),
            "infinite_rows_removed": int(self.infinite_rows_removed),
            "columns_with_missing_values": [
                desc.to_dict() for desc in self.columns_with_missing_values
            ],
            "constant_columns": [desc.to_dict() for desc in self.constant_columns],
            "invalid_columns": [desc.to_dict() for desc in self.invalid_columns],
            "applied_operations": int(self.applied_operations),
            "reported_findings": int(self.reported_findings),
            "skipped_operations": int(self.skipped_operations),
            "execution_order": list(self.execution_order),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class CleaningResult:
    """Immutable container returned by ``clean_dataframe``."""

    cleaned_df: pd.DataFrame
    config: CleaningConfig
    decisions: tuple[CleaningDecision, ...]
    summary: CleaningSummary

    def to_dict(self) -> dict[str, Any]:
        """Return strict JSON-serializable metadata without embedding raw rows."""
        return {
            "config": self.config.to_dict(),
            "summary": self.summary.to_dict(),
            "decisions": [decision.to_dict() for decision in self.decisions],
        }


def validate_cleaning_inputs(
    df: Any,
    config: CleaningConfig | None = None,
    *,
    target_col: Any | None = None,
) -> CleaningConfig:
    """Validate DataFrame, configuration object, and optional target column guard."""
    validate_dataframe_profiler(df)
    if config is None:
        resolved = CleaningConfig()
    elif isinstance(config, CleaningConfig):
        resolved = config
    else:
        raise TypeError(
            f"Expected a CleaningConfig instance or None, got {type(config).__name__}."
        )

    if target_col is not None:
        matches = [idx for idx, col in enumerate(df.columns) if col == target_col]
        if not matches:
            raise ValueError(f"Target column {target_col!r} not found in DataFrame.")
        if len(matches) > 1:
            raise ValueError(
                f"Target column {target_col!r} is ambiguous (duplicate column name)."
            )

    return resolved


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _rebuild_dataframe(
    columns: pd.Index,
    series_list: list[pd.Series],
    index: pd.Index,
) -> pd.DataFrame:
    """Reconstruct a DataFrame positionally so duplicate/non-string labels never collide."""
    if len(columns) == 0:
        return pd.DataFrame(index=index.copy())
    frame = pd.DataFrame(
        {pos: series.reset_index(drop=True) for pos, series in enumerate(series_list)}
    )
    frame.index = index.copy()
    frame.columns = columns.copy()
    return frame


def _count_conventional_missing(series: pd.Series) -> int:
    return int(
        sum(
            1
            for val in series.tolist()
            if not _is_unhashable_container(val) and _is_scalar_na(val)
        )
    )


def _duplicate_masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return boolean masks for (keep_first, keep_last, keep_False) exact full-row duplicates."""
    if df.empty or len(df.columns) == 0:
        empty_mask = pd.Series(False, index=df.index, dtype=bool)
        return empty_mask, empty_mask.copy(), empty_mask.copy()

    has_unhashable = any(
        _has_unhashable_values(df.iloc[:, idx]) for idx in range(len(df.columns))
    )
    if not has_unhashable:
        try:
            return (
                df.duplicated(keep="first"),
                df.duplicated(keep="last"),
                df.duplicated(keep=False),
            )
        except TypeError:
            pass

    frozen_cols = {
        idx: [_freeze_value(val) for val in df.iloc[:, idx].tolist()]
        for idx in range(len(df.columns))
    }
    frozen_df = pd.DataFrame(frozen_cols, index=df.index)
    return (
        frozen_df.duplicated(keep="first"),
        frozen_df.duplicated(keep="last"),
        frozen_df.duplicated(keep=False),
    )


# ---------------------------------------------------------------------------
# Milestone 3.2 — Whitespace normalization
# ---------------------------------------------------------------------------


def normalize_whitespace_values(
    df: pd.DataFrame,
    *,
    enabled: bool = True,
) -> tuple[pd.DataFrame, list[CleaningDecision], int]:
    """Convert empty/whitespace-only strings to missing values without mutating ``df``.

    Preserves dtype semantics (``np.nan`` for ``object``, ``pd.NA`` for pandas
    nullable ``string``, missing entries for ``CategoricalDtype``) and never casts
    string columns to numeric.
    """
    validate_dataframe_profiler(df)
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be a bool, got {type(enabled).__name__}.")

    decisions: list[CleaningDecision] = []
    new_columns: list[pd.Series] = []
    total_normalized = 0

    for pos, col in enumerate(df.columns):
        series = df.iloc[:, pos]
        dtype = series.dtype
        ws_count = _count_whitespace_only(series)

        if ws_count == 0:
            new_columns.append(series.copy(deep=True))
            continue

        missing_before = _count_conventional_missing(series)

        if not enabled:
            new_columns.append(series.copy(deep=True))
            decisions.append(
                CleaningDecision(
                    operation="normalize_whitespace",
                    status="skipped",
                    column=col,
                    column_position=pos,
                    detected=f"{ws_count} empty/whitespace-only string value(s).",
                    action="Skipped — whitespace normalization is disabled.",
                    reason="Configuration disabled whitespace normalization.",
                    affected_count=0,
                    unit="cells",
                    before={
                        "whitespace_only_count": ws_count,
                        "missing_count": missing_before,
                    },
                    after={
                        "whitespace_only_count": ws_count,
                        "missing_count": missing_before,
                    },
                )
            )
            continue

        values = series.tolist()
        is_ws = [isinstance(val, str) and val.strip() == "" for val in values]

        if isinstance(dtype, pd.CategoricalDtype):
            mask = pd.Series(is_ws, index=series.index, dtype=bool)
            cleaned_series = series.mask(mask, np.nan)
        elif ptypes.is_string_dtype(dtype):
            mask = pd.Series(is_ws, index=series.index, dtype=bool)
            cleaned_series = series.mask(mask, pd.NA)
        else:
            # Object dtype: construct a brand-new list so nested mutable objects are untouched.
            replaced = [np.nan if flag else val for val, flag in zip(values, is_ws, strict=True)]
            cleaned_series = pd.Series(replaced, index=series.index, dtype=dtype, name=series.name)

        new_columns.append(cleaned_series)
        total_normalized += ws_count
        decisions.append(
            CleaningDecision(
                operation="normalize_whitespace",
                status="applied",
                column=col,
                column_position=pos,
                detected=f"{ws_count} empty/whitespace-only string value(s).",
                action=f"Converted {ws_count} whitespace-only cell(s) to missing.",
                reason=(
                    "Whitespace-only strings carry no data and are normalized to missing "
                    "values without automatic numeric conversion or imputation."
                ),
                affected_count=ws_count,
                unit="cells",
                before={
                    "whitespace_only_count": ws_count,
                    "missing_count": missing_before,
                },
                after={
                    "whitespace_only_count": 0,
                    "missing_count": missing_before + ws_count,
                },
                details={"dtype_before": str(dtype), "dtype_after": str(cleaned_series.dtype)},
            )
        )

    cleaned_df = _rebuild_dataframe(df.columns, new_columns, df.index)
    return cleaned_df, decisions, total_normalized


# ---------------------------------------------------------------------------
# Milestone 3.3 — Exact full-row duplicate handling
# ---------------------------------------------------------------------------


def handle_duplicate_rows(
    df: pd.DataFrame,
    *,
    policy: DuplicatePolicy = "report_only",
) -> tuple[pd.DataFrame, list[CleaningDecision], int, int]:
    """Detect (and optionally remove) exact full-row duplicates.

    Semantics:
    - ``report_only``: detect and report only; retain all rows.
    - ``keep_first``: remove ``duplicated(keep="first")`` (keep first copy).
    - ``keep_last``: remove ``duplicated(keep="last")`` (keep last copy).
    - ``drop_all``: remove ``duplicated(keep=False)`` (remove every row in a
      duplicated group; retain 0 copies of duplicated rows).

    Returns ``(cleaned_df, decisions, extra_duplicate_rows, removed_rows)`` and
    includes ``duplicate_group_rows`` inside the decision payload.
    """
    validate_dataframe_profiler(df)
    if policy not in _VALID_DUPLICATE_POLICIES:
        raise ValueError(
            f"Invalid duplicate_policy {policy!r}. "
            f"Expected one of: {', '.join(_VALID_DUPLICATE_POLICIES)}."
        )

    mask_first, mask_last, mask_all = _duplicate_masks(df)
    extra_dups = int(mask_first.sum())
    group_dups = int(mask_all.sum())
    rows_before = len(df)

    if extra_dups == 0:
        return df.copy(deep=True), [], 0, 0

    if policy == "report_only":
        decision = CleaningDecision(
            operation="handle_duplicates",
            status="reported",
            column=None,
            column_position=None,
            detected=(
                f"{extra_dups} extra exact duplicate row(s) across "
                f"{group_dups} row(s) in duplicated groups."
            ),
            action="None — reported only (all rows retained).",
            reason=(
                "Duplicate rows may represent legitimate repeated records (for example, "
                "identical transactions), so automatic removal is disabled by default."
            ),
            affected_count=0,
            unit="rows",
            before={
                "row_count": rows_before,
                "duplicate_extra_rows": extra_dups,
                "duplicate_group_rows": group_dups,
            },
            after={
                "row_count": rows_before,
                "duplicate_extra_rows": extra_dups,
                "duplicate_group_rows": group_dups,
            },
            details={"policy": policy},
        )
        return df.copy(deep=True), [decision], extra_dups, 0

    drop_mask = {
        "keep_first": mask_first,
        "keep_last": mask_last,
        "drop_all": mask_all,
    }[policy]

    cleaned_df = df.loc[~drop_mask].copy(deep=True)
    removed = rows_before - len(cleaned_df)
    policy_description = {
        "keep_first": "Removed duplicate copies while retaining the first occurrence.",
        "keep_last": "Removed duplicate copies while retaining the last occurrence.",
        "drop_all": (
            "Removed every row belonging to a duplicated group "
            "(0 copies retained for duplicated rows)."
        ),
    }[policy]

    decision = CleaningDecision(
        operation="handle_duplicates",
        status="applied",
        column=None,
        column_position=None,
        detected=(
            f"{extra_dups} extra exact duplicate row(s) across "
            f"{group_dups} row(s) in duplicated groups."
        ),
        action=f"Removed {removed} row(s) using policy '{policy}'.",
        reason=policy_description,
        affected_count=removed,
        unit="rows",
        before={
            "row_count": rows_before,
            "duplicate_extra_rows": extra_dups,
            "duplicate_group_rows": group_dups,
        },
        after={
            "row_count": len(cleaned_df),
            "duplicate_extra_rows": 0,
            "duplicate_group_rows": 0,
        },
        details={"policy": policy, "scope": "exact_full_row"},
    )
    return cleaned_df, [decision], extra_dups, removed


# ---------------------------------------------------------------------------
# Milestone 3.4 — Infinite-value handling
# ---------------------------------------------------------------------------


def handle_infinite_values(
    df: pd.DataFrame,
    *,
    policy: InfinitePolicy = "to_nan",
) -> tuple[pd.DataFrame, list[CleaningDecision], int, int, int]:
    """Detect (and optionally replace or drop) ``+inf`` / ``-inf`` in real numeric columns.

    Complex columns are skipped so imaginary parts are never discarded.
    Returns ``(cleaned_df, decisions, detected_cells, replaced_cells, rows_removed)``.
    """
    validate_dataframe_profiler(df)
    if policy not in _VALID_INFINITE_POLICIES:
        raise ValueError(
            f"Invalid infinite_policy {policy!r}. "
            f"Expected one of: {', '.join(_VALID_INFINITE_POLICIES)}."
        )

    decisions: list[CleaningDecision] = []
    new_columns: list[pd.Series] = []
    row_has_inf = np.zeros(len(df), dtype=bool)
    total_detected = 0
    total_replaced = 0

    for pos, col in enumerate(df.columns):
        series = df.iloc[:, pos]
        dtype = series.dtype

        is_real_numeric = (
            ptypes.is_numeric_dtype(dtype)
            and not ptypes.is_bool_dtype(dtype)
            and not ptypes.is_complex_dtype(dtype)
        )
        if not is_real_numeric or len(series) == 0:
            new_columns.append(series.copy(deep=True))
            continue

        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        pos_mask = np.isposinf(arr)
        neg_mask = np.isneginf(arr)
        inf_mask = pos_mask | neg_mask
        inf_count = int(inf_mask.sum())

        if inf_count == 0:
            new_columns.append(series.copy(deep=True))
            continue

        pos_count = int(pos_mask.sum())
        neg_count = int(neg_mask.sum())
        total_detected += inf_count
        row_has_inf |= inf_mask
        missing_before = _count_conventional_missing(series)

        if policy == "to_nan":
            na_value: Any = pd.NA if isinstance(dtype, pd.Float64Dtype | pd.Float32Dtype) else np.nan
            mask_series = pd.Series(inf_mask, index=series.index, dtype=bool)
            cleaned_series = series.mask(mask_series, na_value)
            new_columns.append(cleaned_series)
            total_replaced += inf_count
            decisions.append(
                CleaningDecision(
                    operation="handle_infinite_values",
                    status="applied",
                    column=col,
                    column_position=pos,
                    detected=(
                        f"{inf_count} infinite value(s) "
                        f"({pos_count} +inf, {neg_count} -inf)."
                    ),
                    action=f"Converted {inf_count} infinite value(s) to missing.",
                    reason=(
                        "Infinite values are invalid for standard ML models; converting them "
                        "to missing preserves rows for train-only imputation in Phase 4."
                    ),
                    affected_count=inf_count,
                    unit="cells",
                    before={
                        "infinite_count": inf_count,
                        "pos_inf_count": pos_count,
                        "neg_inf_count": neg_count,
                        "missing_count": missing_before,
                    },
                    after={
                        "infinite_count": 0,
                        "pos_inf_count": 0,
                        "neg_inf_count": 0,
                        "missing_count": missing_before + inf_count,
                    },
                    details={"policy": policy},
                )
            )
        elif policy == "report_only":
            new_columns.append(series.copy(deep=True))
            decisions.append(
                CleaningDecision(
                    operation="handle_infinite_values",
                    status="reported",
                    column=col,
                    column_position=pos,
                    detected=(
                        f"{inf_count} infinite value(s) "
                        f"({pos_count} +inf, {neg_count} -inf)."
                    ),
                    action="None — reported only.",
                    reason="Configuration set infinite_policy='report_only'.",
                    affected_count=0,
                    unit="cells",
                    before={
                        "infinite_count": inf_count,
                        "pos_inf_count": pos_count,
                        "neg_inf_count": neg_count,
                    },
                    after={
                        "infinite_count": inf_count,
                        "pos_inf_count": pos_count,
                        "neg_inf_count": neg_count,
                    },
                    details={"policy": policy},
                )
            )
        else:
            # drop_rows: defer row filtering until after inspecting all numeric columns.
            new_columns.append(series.copy(deep=True))

    rebuilt = _rebuild_dataframe(df.columns, new_columns, df.index)
    rows_removed = 0
    if policy == "drop_rows" and total_detected > 0:
        rows_before = len(rebuilt)
        drop_series = pd.Series(row_has_inf, index=rebuilt.index, dtype=bool)
        rebuilt = rebuilt.loc[~drop_series].copy(deep=True)
        rows_removed = rows_before - len(rebuilt)
        decisions.append(
            CleaningDecision(
                operation="handle_infinite_values",
                status="applied",
                column=None,
                column_position=None,
                detected=f"{total_detected} infinite cell(s) across {rows_removed} row(s).",
                action=f"Removed {rows_removed} row(s) containing infinite values.",
                reason="Configuration set infinite_policy='drop_rows'.",
                affected_count=rows_removed,
                unit="rows",
                before={
                    "row_count": rows_before,
                    "infinite_cells": total_detected,
                },
                after={
                    "row_count": len(rebuilt),
                    "infinite_cells": 0,
                },
                details={"policy": policy},
            )
        )

    return rebuilt, decisions, total_detected, total_replaced, rows_removed


# ---------------------------------------------------------------------------
# Read-only reporting for missing, constant, and invalid/unsupported columns
# ---------------------------------------------------------------------------


def report_preserved_and_invalid_issues(
    df: pd.DataFrame,
    *,
    config: CleaningConfig,
) -> tuple[
    list[CleaningDecision],
    list[ColumnDescriptor],
    list[ColumnDescriptor],
    list[ColumnDescriptor],
]:
    """Emit read-only descriptors and decisions without deleting or coercing columns."""
    validate_dataframe_profiler(df)
    type_summary = classify_column_types(df)
    col_keys = _build_column_keys(df.columns)
    n_rows = len(df)

    decisions: list[CleaningDecision] = []
    missing_cols: list[ColumnDescriptor] = []
    constant_cols: list[ColumnDescriptor] = []
    invalid_cols: list[ColumnDescriptor] = []

    for pos, col in enumerate(df.columns):
        series = df.iloc[:, pos]
        key = col_keys[pos]
        dtype_str = str(series.dtype)
        role = type_summary.roles_by_position[pos]["role"]

        if config.report_missing_values and n_rows > 0:
            missing_count = _count_conventional_missing(series)
            if missing_count > 0:
                missing_pct = round((missing_count / n_rows) * 100, 2)
                reason = (
                    f"{missing_count} missing value(s) ({missing_pct:.2f}%) preserved "
                    "for Phase 4 train-only imputation."
                )
                missing_cols.append(
                    ColumnDescriptor(
                        column=col,
                        position=pos,
                        key=key,
                        dtype=dtype_str,
                        reason=reason,
                        details={
                            "missing_count": missing_count,
                            "missing_pct": missing_pct,
                        },
                    )
                )
                decisions.append(
                    CleaningDecision(
                        operation="report_missing_values",
                        status="reported",
                        column=col,
                        column_position=pos,
                        detected=f"{missing_count} missing value(s) ({missing_pct:.2f}%).",
                        action="None — preserved for Phase 4 imputation.",
                        reason=(
                            "Filling missing values in Phase 3 would risk data leakage "
                            "before train/test splitting."
                        ),
                        affected_count=0,
                        unit="cells",
                        before={"missing_count": missing_count, "missing_pct": missing_pct},
                        after={"missing_count": missing_count, "missing_pct": missing_pct},
                    )
                )

        if config.report_constant_columns and n_rows > 1:
            unique_count = _safe_series_nunique(series)
            if unique_count == 1:
                reason = "Column has only 1 unique non-missing value (not removed in Phase 3)."
                constant_cols.append(
                    ColumnDescriptor(
                        column=col,
                        position=pos,
                        key=key,
                        dtype=dtype_str,
                        reason=reason,
                        details={"unique_count": unique_count},
                    )
                )
                decisions.append(
                    CleaningDecision(
                        operation="report_constant_column",
                        status="reported",
                        column=col,
                        column_position=pos,
                        detected="Constant column (1 unique non-missing value).",
                        action="None — retained and reported only.",
                        reason=(
                            "Constant columns are flagged for review rather than silently "
                            "removed during Phase 3 cleaning."
                        ),
                        affected_count=0,
                        unit="columns",
                        before={"unique_count": unique_count},
                        after={"unique_count": unique_count},
                    )
                )

        if config.report_invalid_values:
            invalid_reason: str | None = None
            if role == "complex":
                invalid_reason = (
                    "Complex-valued dtype is unsupported by ordinary tabular models; "
                    "imaginary components were preserved untouched."
                )
            elif role == "timedelta":
                invalid_reason = "Duration (timedelta) dtype is unsupported for direct modeling."
            elif role == "unsupported":
                invalid_reason = f"Unsupported pandas extension dtype '{dtype_str}'."
            elif _has_unhashable_values(series):
                invalid_reason = (
                    "Contains nested or unhashable Python objects (e.g. list, dict, set, ndarray); "
                    "preserved untouched without casting."
                )
            elif ptypes.is_object_dtype(series.dtype) and any(
                isinstance(val, (float, np.floating)) and np.isinf(val)
                for val in series.tolist()
            ):
                obj_inf_count = sum(
                    1
                    for val in series.tolist()
                    if isinstance(val, (float, np.floating)) and np.isinf(val)
                )
                invalid_reason = (
                    f"Mixed object-dtype column contains {obj_inf_count} infinite float "
                    "value(s); preserved untouched without coercion."
                )

            if invalid_reason is not None:
                invalid_cols.append(
                    ColumnDescriptor(
                        column=col,
                        position=pos,
                        key=key,
                        dtype=dtype_str,
                        reason=invalid_reason,
                        details={"role": role},
                    )
                )
                decisions.append(
                    CleaningDecision(
                        operation="report_invalid_values",
                        status="reported",
                        column=col,
                        column_position=pos,
                        detected=invalid_reason,
                        action="None — preserved untouched for explicit user review.",
                        reason="Phase 3 never silently drops or corrupts unsupported columns.",
                        affected_count=0,
                        unit="columns",
                        before={"dtype": dtype_str, "role": role},
                        after={"dtype": dtype_str, "role": role},
                    )
                )

    return decisions, missing_cols, constant_cols, invalid_cols


# ---------------------------------------------------------------------------
# Milestone 3.5 — Unified orchestrator & display helper
# ---------------------------------------------------------------------------


def clean_dataframe(
    df: Any,
    config: CleaningConfig | None = None,
    *,
    target_col: Any | None = None,
) -> CleaningResult:
    """Execute the deterministic Phase 3 cleaning pipeline without mutating ``df``.

    Guarantees:
    - Original DataFrame and any nested mutable objects are never modified in-place.
    - No columns (including ``target_col``) are ever removed.
    - Same input + same ``CleaningConfig`` always yields identical output and log.

    Note on shallow object references:
    ``DataFrame.copy(deep=True)`` does not recursively copy mutable Python objects
    stored inside ``object``-dtype cells. Phase 3 never mutates those objects, but
    downstream callers should avoid mutating nested cells in ``cleaned_df`` in place.
    """
    resolved_config = validate_cleaning_inputs(df, config, target_col=target_col)
    source: pd.DataFrame = df

    original_rows, original_columns = source.shape
    working = source.copy(deep=True)
    decisions: list[CleaningDecision] = []
    notes: list[str] = ["source_dataframe_preserved"]

    if original_columns > 0 and len({str(c) for c in source.columns}) != original_columns:
        notes.append("duplicate_or_colliding_column_names")
    if target_col is not None:
        notes.append("target_column_preserved")

    # 1. Whitespace normalization (runs before duplicate detection by design).
    working, ws_decisions, ws_normalized = normalize_whitespace_values(
        working,
        enabled=resolved_config.normalize_whitespace,
    )
    decisions.extend(ws_decisions)

    # 2. Exact full-row duplicate detection / optional removal.
    working, dup_decisions, dup_detected, dup_removed = handle_duplicate_rows(
        working,
        policy=resolved_config.duplicate_policy,
    )
    decisions.extend(dup_decisions)
    dup_group_rows = (
        int(dup_decisions[0].before.get("duplicate_group_rows", 0))
        if dup_decisions
        else 0
    )

    # 3. Infinite-value detection / handling in real-valued numerical columns.
    working, inf_decisions, inf_detected, inf_replaced, inf_rows_removed = (
        handle_infinite_values(working, policy=resolved_config.infinite_policy)
    )
    decisions.extend(inf_decisions)

    # 4. Optional index reset (default False preserves source index traceability).
    if resolved_config.reset_index:
        before_reset = {"index_is_default_range": isinstance(working.index, pd.RangeIndex)}
        working = working.reset_index(drop=True)
        decisions.append(
            CleaningDecision(
                operation="reset_index",
                status="applied",
                column=None,
                column_position=None,
                detected="reset_index=True requested.",
                action="Reset DataFrame index to a contiguous RangeIndex (0..n-1).",
                reason="Explicitly enabled via CleaningConfig.reset_index.",
                affected_count=len(working),
                unit="rows",
                before=before_reset,
                after={"index_is_default_range": True},
            )
        )

    # 5. Read-only reporting (missing, constant, invalid/unsupported columns).
    report_decisions, missing_cols, constant_cols, invalid_cols = (
        report_preserved_and_invalid_issues(working, config=resolved_config)
    )
    decisions.extend(report_decisions)

    applied_count = sum(1 for d in decisions if d.status == "applied")
    reported_count = sum(1 for d in decisions if d.status == "reported")
    skipped_count = sum(1 for d in decisions if d.status == "skipped")

    summary = CleaningSummary(
        original_rows=original_rows,
        cleaned_rows=len(working),
        rows_removed=original_rows - len(working),
        original_columns=original_columns,
        cleaned_columns=len(working.columns),
        whitespace_cells_normalized=ws_normalized,
        duplicate_rows_detected=dup_detected,
        duplicate_group_rows=dup_group_rows,
        duplicate_rows_removed=dup_removed,
        infinite_cells_detected=inf_detected,
        infinite_cells_replaced=inf_replaced,
        infinite_rows_removed=inf_rows_removed,
        columns_with_missing_values=missing_cols,
        constant_columns=constant_cols,
        invalid_columns=invalid_cols,
        applied_operations=applied_count,
        reported_findings=reported_count,
        skipped_operations=skipped_count,
        execution_order=EXECUTION_ORDER,
        notes=tuple(notes),
    )

    return CleaningResult(
        cleaned_df=working,
        config=resolved_config,
        decisions=tuple(decisions),
        summary=summary,
    )


def decisions_to_rows(decisions: tuple[CleaningDecision, ...] | list[CleaningDecision]) -> list[dict[str, Any]]:
    """Format cleaning decisions as flat display-ready dictionaries."""
    return [
        {
            "Operation": d.operation.replace("_", " ").title(),
            "Status": d.status.title(),
            "Column": "Dataset" if d.column is None else str(d.column),
            "Position": "—" if d.column_position is None else d.column_position,
            "Detected": d.detected,
            "Action": d.action,
            "Reason": d.reason,
            "Affected": f"{d.affected_count:,} {d.unit}",
        }
        for d in decisions
    ]
