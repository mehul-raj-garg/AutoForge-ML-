from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from autoforge_ml.config import RunConfig
from autoforge_ml.loader import detect_problem_type

ColumnRole = Literal[
    "boolean",
    "datetime",
    "timedelta",
    "numerical",
    "categorical",
    "complex",
    "unsupported",
]
ProblemType = Literal["classification", "regression", "unknown"]
Severity = Literal["info", "warning", "critical"]

_NA_TOKEN = ("__na__",)
_ID_NAME_PATTERN = re.compile(r"(?:^|[_\-\s])(id|uuid|guid|key|code|idx|index)$", re.IGNORECASE)
_DEFAULT_CLASSIFICATION_LIMIT = RunConfig().classification_unique_value_limit


# ---------------------------------------------------------------------------
# Helpers for unhashable values, complex numbers, and collision-safe keys
# ---------------------------------------------------------------------------


def _is_unhashable_container(val: Any) -> bool:
    return isinstance(val, (dict, list, set, frozenset, np.ndarray, bytearray))


def _is_scalar_na(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return True
    if isinstance(val, (complex, np.complexfloating)) and (np.isnan(val.real) or np.isnan(val.imag)):
        return True
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _freeze_value(val: Any) -> Any:
    """Convert arbitrary values into deterministic, type-tagged hashable tokens."""
    if not _is_unhashable_container(val) and _is_scalar_na(val):
        return _NA_TOKEN
    if isinstance(val, np.ndarray):
        return (
            "ndarray",
            val.shape,
            str(val.dtype),
            tuple(_freeze_value(x) for x in val.ravel().tolist()),
        )
    if isinstance(val, dict):
        items = [(_freeze_value(k), _freeze_value(v)) for k, v in val.items()]
        items.sort(key=lambda pair: repr(pair[0]))
        return ("dict", tuple(items))
    if isinstance(val, (list, tuple)):
        kind = "list" if isinstance(val, list) else "tuple"
        return (kind, tuple(_freeze_value(x) for x in val))
    if isinstance(val, (set, frozenset)):
        kind = "set" if isinstance(val, set) else "frozenset"
        frozen = sorted((_freeze_value(x) for x in val), key=repr)
        return (kind, tuple(frozen))
    if isinstance(val, bytearray):
        return ("bytearray", bytes(val))
    if isinstance(val, (bool, np.bool_)):
        return ("bool", bool(val))
    if isinstance(val, (int, np.integer)):
        return ("int", int(val))
    if isinstance(val, (float, np.floating)):
        return ("float", float(val))
    if isinstance(val, (complex, np.complexfloating)):
        return ("complex", float(val.real), float(val.imag))
    if isinstance(val, str):
        return ("str", val)
    if isinstance(val, bytes):
        return ("bytes", val)
    if isinstance(val, pd.Timestamp):
        return ("timestamp", val.isoformat())
    if isinstance(val, pd.Timedelta):
        return ("timedelta", str(val))
    try:
        hash(val)
        return (type(val).__name__, val)
    except TypeError:
        return ("unhashable", type(val).__name__, repr(val))


def _display_value_label(val: Any) -> str:
    if isinstance(val, (np.ndarray, dict, list, tuple, set, frozenset, bytearray)):
        return repr(val)
    return str(val)


def _to_json_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (np.complexfloating, complex)):
        if np.isnan(val.real) or np.isnan(val.imag):
            return None
        return {"real": float(np.real(val)), "imag": float(np.imag(val))}
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return None if not np.isfinite(val) else float(val)
    if isinstance(val, float):
        return None if not np.isfinite(val) else val
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    if isinstance(val, pd.Timedelta):
        return str(val)
    if isinstance(val, np.ndarray):
        return [_to_json_scalar(x) for x in val.tolist()]
    if isinstance(val, (dict, list, tuple, set, frozenset)):
        return repr(val)
    if isinstance(val, (bytes, bytearray)):
        return repr(val)
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def _build_column_keys(columns: pd.Index) -> list[str]:
    """Generate guaranteed-unique string keys aligned positionally with ``columns``."""
    raw_names = [str(col) for col in columns]
    has_dups = len(set(raw_names)) != len(raw_names)
    if not has_dups:
        return raw_names

    used: set[str] = set()
    keys: list[str] = []
    for idx, base in enumerate(raw_names):
        candidate = f"{base}__col{idx}"
        suffix = idx
        while candidate in used:
            suffix += 1
            candidate = f"{base}__col{idx}_{suffix}"
        used.add(candidate)
        keys.append(candidate)
    return keys


def _has_unhashable_values(series: pd.Series) -> bool:
    if not ptypes.is_object_dtype(series.dtype):
        return False
    for val in series.tolist():
        if _is_unhashable_container(val):
            return True
        try:
            hash(val)
        except TypeError:
            return True
    return False


def _is_object_bool_series(series: pd.Series) -> bool:
    """Return True when an object-dtype series holds only booleans (plus optional nulls)."""
    if not ptypes.is_object_dtype(series.dtype):
        return False
    saw_bool = False
    for val in series.tolist():
        if _is_unhashable_container(val):
            return False
        if _is_scalar_na(val):
            continue
        if isinstance(val, (bool, np.bool_)):
            saw_bool = True
        else:
            return False
    return saw_bool


def _safe_series_nunique(series: pd.Series) -> int:
    if _has_unhashable_values(series):
        cleaned = [
            _freeze_value(v)
            for v in series.tolist()
            if not (not _is_unhashable_container(v) and _is_scalar_na(v))
        ]
        return len(set(cleaned))
    try:
        return int(series.nunique(dropna=True))
    except TypeError:
        cleaned = [
            _freeze_value(v)
            for v in series.tolist()
            if not (not _is_unhashable_container(v) and _is_scalar_na(v))
        ]
        return len(set(cleaned))


def _safe_value_counts(non_null: pd.Series, top_k: int) -> dict[str, int]:
    if not _has_unhashable_values(non_null):
        try:
            vc = non_null.value_counts(dropna=True).head(top_k)
            return {str(k): int(v) for k, v in vc.items()}
        except TypeError:
            pass

    counts: dict[Any, tuple[str, str, int]] = {}
    for val in non_null.tolist():
        key = _freeze_value(val)
        if key not in counts:
            counts[key] = (_display_value_label(val), type(val).__name__, 0)
        label, type_name, cnt = counts[key]
        counts[key] = (label, type_name, cnt + 1)

    ordered = sorted(counts.values(), key=lambda item: (-item[2], item[1], item[0]))[:top_k]
    label_totals: dict[str, int] = {}
    for label, _, _ in ordered:
        label_totals[label] = label_totals.get(label, 0) + 1

    result: dict[str, int] = {}
    for label, type_name, cnt in ordered:
        final_label = f"{type_name}({label})" if label_totals[label] > 1 else label
        suffix = 1
        while final_label in result:
            suffix += 1
            final_label = f"{type_name}({label})#{suffix}"
        result[final_label] = cnt
    return result


# ---------------------------------------------------------------------------
# 1. Validation & Dataset Overview
# ---------------------------------------------------------------------------


def validate_dataframe_profiler(df: Any) -> None:
    """Guard the profiling boundary by validating that ``df`` is a pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        actual_type = type(df).__name__
        raise TypeError(f"Expected a pandas DataFrame, got {actual_type}.")


validate_dataframe = validate_dataframe_profiler


@dataclass(frozen=True)
class MemoryMetrics:
    """Structured memory summary for a pandas DataFrame."""

    total_bytes: int
    total_mb: float
    index_bytes: int
    columns_bytes: dict[str, int]
    column_entries: list[dict[str, Any]] = field(default_factory=list)


def compute_memory_metrics(
    df: pd.DataFrame,
    *,
    mb_decimals: int = 2,
) -> MemoryMetrics:
    """Compute deep memory usage across index and columns without mutating ``df``."""
    per_series = df.memory_usage(deep=True, index=True)
    index_bytes = int(per_series.iloc[0])

    col_keys = _build_column_keys(df.columns)

    columns_bytes: dict[str, int] = {}
    column_entries: list[dict[str, Any]] = []
    for idx, col in enumerate(df.columns):
        col_bytes = int(per_series.iloc[idx + 1])
        key = col_keys[idx]
        columns_bytes[key] = col_bytes
        column_entries.append(
            {
                "position": idx,
                "name": str(col),
                "key": key,
                "bytes": col_bytes,
            }
        )

    total_bytes = int(per_series.sum())
    total_mb = round(total_bytes / (1024 * 1024), mb_decimals)

    return MemoryMetrics(
        total_bytes=total_bytes,
        total_mb=total_mb,
        index_bytes=index_bytes,
        columns_bytes=columns_bytes,
        column_entries=column_entries,
    )


def count_duplicate_rows(df: pd.DataFrame) -> int:
    """Count exact duplicate rows using first-occurrence semantics."""
    if df.empty or len(df.columns) == 0:
        return 0

    has_unhashable = any(_has_unhashable_values(df.iloc[:, idx]) for idx in range(len(df.columns)))
    if not has_unhashable:
        try:
            return int(df.duplicated(keep="first").sum())
        except TypeError:
            pass

    frozen_cols = {}
    for idx in range(len(df.columns)):
        series = df.iloc[:, idx]
        frozen_cols[f"__col_{idx}"] = [_freeze_value(v) for v in series.tolist()]
    frozen_df = pd.DataFrame(frozen_cols, index=df.index)
    return int(frozen_df.duplicated(keep="first").sum())


@dataclass(frozen=True)
class ColumnTypeSummary:
    """Partitioned column counts and collision-safe role mappings."""

    numerical: int
    categorical: int
    boolean: int
    datetime: int
    complex: int
    roles: dict[str, ColumnRole]
    timedelta: int = 0
    unsupported: int = 0
    roles_by_position: list[dict[str, str]] = field(default_factory=list)


def classify_column_types(df: pd.DataFrame) -> ColumnTypeSummary:
    """Partition columns into disjoint semantic roles.

    Order of precedence:
    1. boolean (including nullable ``boolean`` / object columns of booleans)
    2. datetime (including timezone-aware timestamps)
    3. timedelta (duration dtypes)
    4. complex (kept separate from real-valued numerical stats)
    5. numerical (real-valued numeric dtypes, including nullable integers/floats)
    6. categorical (category, string, object)
    7. unsupported (any other extension dtype)
    """
    roles: dict[str, ColumnRole] = {}
    roles_by_position: list[dict[str, str]] = []
    counts = {
        "boolean": 0,
        "datetime": 0,
        "timedelta": 0,
        "complex": 0,
        "numerical": 0,
        "categorical": 0,
        "unsupported": 0,
    }

    col_keys = _build_column_keys(df.columns)

    for idx, col in enumerate(df.columns):
        series = df.iloc[:, idx]
        dtype = series.dtype

        if ptypes.is_bool_dtype(dtype) or _is_object_bool_series(series):
            role: ColumnRole = "boolean"
        elif ptypes.is_datetime64_any_dtype(dtype):
            role = "datetime"
        elif ptypes.is_timedelta64_dtype(dtype):
            role = "timedelta"
        elif ptypes.is_complex_dtype(dtype):
            role = "complex"
        elif ptypes.is_numeric_dtype(dtype):
            role = "numerical"
        elif (
            isinstance(dtype, pd.CategoricalDtype)
            or ptypes.is_string_dtype(dtype)
            or ptypes.is_object_dtype(dtype)
        ):
            role = "categorical"
        else:
            role = "unsupported"

        key = col_keys[idx]
        roles[key] = role
        roles_by_position.append({"position": str(idx), "name": str(col), "key": key, "role": role})
        counts[role] += 1

    return ColumnTypeSummary(
        numerical=counts["numerical"],
        categorical=counts["categorical"],
        boolean=counts["boolean"],
        datetime=counts["datetime"],
        complex=counts["complex"],
        timedelta=counts["timedelta"],
        unsupported=counts["unsupported"],
        roles=roles,
        roles_by_position=roles_by_position,
    )


@dataclass(frozen=True)
class DatasetOverview:
    """Immutable profiling overview for a pandas DataFrame."""

    row_count: int
    column_count: int
    column_names: list[str]
    memory: MemoryMetrics
    duplicate_rows: int
    column_types: ColumnTypeSummary
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for JSON serialization."""
        return asdict(self)


def build_dataset_overview(
    df: Any,
    *,
    strict_warnings: bool = False,
    mb_decimals: int = 2,
) -> DatasetOverview:
    """Orchestrate validation and core profiling helpers into one report."""
    validate_dataframe_profiler(df)
    frame: pd.DataFrame = df

    row_count, column_count = frame.shape
    column_names = [str(col) for col in frame.columns]

    memory = compute_memory_metrics(frame, mb_decimals=mb_decimals)
    duplicate_rows = count_duplicate_rows(frame)
    column_types = classify_column_types(frame)

    notes: list[str] = []
    if row_count == 0 and column_count == 0:
        notes.append("empty_dataframe_0x0")
    elif row_count == 0:
        notes.append("zero_rows")
    elif column_count == 0:
        notes.append("zero_columns")

    if column_count > 0 and len(set(column_names)) != len(column_names):
        notes.append("duplicate_column_names")

    if row_count > 0 and frame.index.has_duplicates:
        notes.append("duplicate_index_labels")

    if column_types.complex > 0:
        notes.append("contains_complex_columns")

    if column_types.timedelta > 0:
        notes.append("contains_timedelta_columns")

    if column_types.unsupported > 0:
        notes.append("contains_unsupported_columns")

    has_object_bool = any(
        _is_object_bool_series(frame.iloc[:, idx]) for idx in range(column_count)
    )
    if has_object_bool:
        notes.append("object_dtype_boolean_columns")

    has_unparsed_objects = any(
        ptypes.is_object_dtype(frame.iloc[:, idx].dtype)
        and not _is_object_bool_series(frame.iloc[:, idx])
        for idx in range(column_count)
    )
    if strict_warnings and has_unparsed_objects:
        notes.append("categorical_includes_unparsed_objects")

    return DatasetOverview(
        row_count=row_count,
        column_count=column_count,
        column_names=column_names,
        memory=memory,
        duplicate_rows=duplicate_rows,
        column_types=column_types,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 2. Column Profiling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnProfile:
    """Per-column summary stats, missingness, cardinality, and samples."""

    name: str
    key: str
    position: int
    role: ColumnRole
    dtype: str
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_ratio: float
    likely_numeric_id: bool
    sample_values: list[Any]
    top_values: dict[str, int]
    whitespace_only_count: int = 0
    whitespace_only_pct: float = 0.0


def _count_whitespace_only(series: pd.Series) -> int:
    """Count empty or whitespace-only string entries without modifying ``series``.

    Uses ``isinstance(val, str) and val.strip() == ""`` (matching spaces, tabs,
    newlines, Unicode whitespace, and empty strings), consistent with
    ``loader.py``'s ``r"^\\s*$"`` convention. Conventional missing values
    (``NaN``, ``None``, ``pd.NA``) are excluded so counts remain separate.
    """
    dtype = series.dtype
    if not (
        ptypes.is_string_dtype(dtype)
        or ptypes.is_object_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    ):
        return 0

    return int(
        sum(
            1
            for val in series.tolist()
            if isinstance(val, str) and val.strip() == ""
        )
    )


def _is_likely_numeric_id(series: pd.Series, role: ColumnRole, unique_count: int, n_rows: int) -> bool:
    if role != "numerical" or n_rows < 20 or unique_count == 0:
        return False
    if not ptypes.is_integer_dtype(series.dtype):
        return False
    unique_ratio = unique_count / n_rows
    if unique_ratio < 0.98:
        return False
    non_null = pd.to_numeric(series.dropna(), errors="coerce")
    if non_null.empty:
        return False
    return bool(non_null.is_monotonic_increasing or non_null.is_monotonic_decreasing)


def profile_columns(
    df: pd.DataFrame,
    *,
    type_summary: ColumnTypeSummary | None = None,
    top_k: int = 5,
    sample_k: int = 3,
) -> list[ColumnProfile]:
    """Build per-column stats using positional access so duplicate names stay safe."""
    validate_dataframe_profiler(df)
    summary = type_summary or classify_column_types(df)
    n_rows = len(df)

    col_keys = _build_column_keys(df.columns)

    profiles: list[ColumnProfile] = []
    for idx, col in enumerate(df.columns):
        series = df.iloc[:, idx]
        name = str(col)
        key = col_keys[idx]

        if idx < len(summary.roles_by_position):
            role: ColumnRole = summary.roles_by_position[idx]["role"]  # type: ignore[assignment]
        else:
            role = summary.roles.get(key, "categorical")

        missing_count = int(
            sum(
                1
                for v in series.tolist()
                if not _is_unhashable_container(v) and _is_scalar_na(v)
            )
        )
        missing_pct = round((missing_count / n_rows) * 100, 2) if n_rows else 0.0
        whitespace_only_count = _count_whitespace_only(series)
        whitespace_only_pct = (
            round((whitespace_only_count / n_rows) * 100, 2) if n_rows else 0.0
        )

        unique_count = _safe_series_nunique(series)
        unique_ratio = round(unique_count / n_rows, 4) if n_rows else 0.0
        likely_id = _is_likely_numeric_id(series, role, unique_count, n_rows)

        non_null_vals = [
            v for v in series.tolist() if not (not _is_unhashable_container(v) and _is_scalar_na(v))
        ]
        sample_values = [_to_json_scalar(v) for v in non_null_vals[:sample_k]]
        top_values = _safe_value_counts(pd.Series(non_null_vals, dtype="object"), top_k)

        profiles.append(
            ColumnProfile(
                name=name,
                key=key,
                position=idx,
                role=role,
                dtype=str(series.dtype),
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                unique_ratio=unique_ratio,
                likely_numeric_id=likely_id,
                sample_values=sample_values,
                top_values=top_values,
                whitespace_only_count=whitespace_only_count,
                whitespace_only_pct=whitespace_only_pct,
            )
        )

    return profiles


# ---------------------------------------------------------------------------
# 3. Numerical, Complex & Correlation Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NumericalStats:
    """Distribution, dispersion, sign counts, and IQR outlier metrics."""

    column: str
    key: str
    position: int
    count: int
    mean: float | None
    std: float | None
    min: float | None
    p25: float | None
    median: float | None
    p75: float | None
    max: float | None
    iqr: float | None
    skew: float | None
    zeros_count: int
    negatives_count: int
    inf_count: int
    iqr_outlier_count: int
    iqr_outlier_pct: float


@dataclass(frozen=True)
class ComplexStats:
    """Summary for complex-valued columns without discarding imaginary components."""

    column: str
    key: str
    position: int
    count: int
    nonzero_imag_count: int
    mean_real: float | None
    mean_imag: float | None
    max_magnitude: float | None


@dataclass(frozen=True)
class CorrelationPair:
    """Pairwise high-correlation finding between numerical columns."""

    col_a: str
    col_b: str
    pearson_r: float
    abs_r: float


def analyze_numerical_columns(
    df: pd.DataFrame,
    *,
    type_summary: ColumnTypeSummary | None = None,
    iqr_multiplier: float = 1.5,
) -> list[NumericalStats]:
    """Compute distribution, skew, sign counts, and IQR outlier metrics."""
    validate_dataframe_profiler(df)
    summary = type_summary or classify_column_types(df)
    col_keys = _build_column_keys(df.columns)

    results: list[NumericalStats] = []
    for idx, col in enumerate(df.columns):
        name = str(col)
        key = col_keys[idx]
        role = summary.roles_by_position[idx]["role"] if idx < len(summary.roles_by_position) else summary.roles.get(key)
        if role != "numerical":
            continue

        raw = pd.to_numeric(df.iloc[:, idx], errors="coerce")
        arr = raw.to_numpy(dtype=np.float64, na_value=np.nan)

        inf_count = int(np.isinf(arr).sum())
        finite = arr[np.isfinite(arr)]
        count = int(finite.size)

        if count == 0:
            results.append(
                NumericalStats(
                    column=name,
                    key=key,
                    position=idx,
                    count=0,
                    mean=None,
                    std=None,
                    min=None,
                    p25=None,
                    median=None,
                    p75=None,
                    max=None,
                    iqr=None,
                    skew=None,
                    zeros_count=0,
                    negatives_count=0,
                    inf_count=inf_count,
                    iqr_outlier_count=0,
                    iqr_outlier_pct=0.0,
                )
            )
            continue

        q25, q50, q75 = np.percentile(finite, [25, 50, 75])
        iqr = float(q75 - q25)
        if iqr > 0:
            lower = q25 - iqr_multiplier * iqr
            upper = q75 + iqr_multiplier * iqr
            outliers = int(((finite < lower) | (finite > upper)).sum())
        else:
            outliers = 0

        skew_val = float(pd.Series(finite).skew()) if count >= 3 else None
        if skew_val is not None and not np.isfinite(skew_val):
            skew_val = None

        results.append(
            NumericalStats(
                column=name,
                key=key,
                position=idx,
                count=count,
                mean=float(np.mean(finite)),
                std=float(np.std(finite, ddof=1)) if count > 1 else 0.0,
                min=float(np.min(finite)),
                p25=float(q25),
                median=float(q50),
                p75=float(q75),
                max=float(np.max(finite)),
                iqr=iqr,
                skew=skew_val,
                zeros_count=int((finite == 0).sum()),
                negatives_count=int((finite < 0).sum()),
                inf_count=inf_count,
                iqr_outlier_count=outliers,
                iqr_outlier_pct=round((outliers / count) * 100, 2),
            )
        )

    return results


def analyze_complex_columns(
    df: pd.DataFrame,
    *,
    type_summary: ColumnTypeSummary | None = None,
) -> list[ComplexStats]:
    """Summarize complex columns while preserving real and imaginary parts."""
    validate_dataframe_profiler(df)
    summary = type_summary or classify_column_types(df)
    col_keys = _build_column_keys(df.columns)

    stats: list[ComplexStats] = []
    for idx, col in enumerate(df.columns):
        name = str(col)
        key = col_keys[idx]
        role = summary.roles_by_position[idx]["role"] if idx < len(summary.roles_by_position) else summary.roles.get(key)
        if role != "complex":
            continue

        arr = df.iloc[:, idx].to_numpy(dtype=np.complex128, na_value=np.nan + 1j * np.nan)
        finite_mask = np.isfinite(arr.real) & np.isfinite(arr.imag)
        finite = arr[finite_mask]
        if finite.size == 0:
            stats.append(
                ComplexStats(
                    column=name,
                    key=key,
                    position=idx,
                    count=0,
                    nonzero_imag_count=0,
                    mean_real=None,
                    mean_imag=None,
                    max_magnitude=None,
                )
            )
            continue

        stats.append(
            ComplexStats(
                column=name,
                key=key,
                position=idx,
                count=int(finite.size),
                nonzero_imag_count=int((finite.imag != 0).sum()),
                mean_real=float(np.mean(finite.real)),
                mean_imag=float(np.mean(finite.imag)),
                max_magnitude=float(np.max(np.abs(finite))),
            )
        )
    return stats


def detect_high_correlations(
    df: pd.DataFrame,
    *,
    threshold: float = 0.9,
    min_periods: int = 3,
    type_summary: ColumnTypeSummary | None = None,
) -> list[CorrelationPair]:
    """Find pairs of numerical columns whose absolute Pearson correlation >= threshold."""
    validate_dataframe_profiler(df)
    summary = type_summary or classify_column_types(df)
    col_keys = _build_column_keys(df.columns)

    numeric_cols: list[tuple[int, str, pd.Series]] = []
    for idx, col in enumerate(df.columns):
        role = summary.roles_by_position[idx]["role"] if idx < len(summary.roles_by_position) else None
        if role == "numerical":
            s = pd.to_numeric(df.iloc[:, idx], errors="coerce").replace([np.inf, -np.inf], np.nan)
            numeric_cols.append((idx, col_keys[idx], s))

    if len(numeric_cols) < 2:
        return []

    aligned = pd.DataFrame({f"c{idx}": s for idx, _, s in numeric_cols})
    corr = aligned.corr(method="pearson", min_periods=min_periods)

    pairs: list[CorrelationPair] = []
    for i in range(len(numeric_cols)):
        _, key_a, _ = numeric_cols[i]
        for j in range(i + 1, len(numeric_cols)):
            _, key_b, _ = numeric_cols[j]
            r = corr.iloc[i, j]
            if pd.notna(r) and abs(float(r)) >= threshold:
                pairs.append(
                    CorrelationPair(
                        col_a=key_a,
                        col_b=key_b,
                        pearson_r=round(float(r), 4),
                        abs_r=round(abs(float(r)), 4),
                    )
                )

    pairs.sort(key=lambda p: p.abs_r, reverse=True)
    return pairs


# ---------------------------------------------------------------------------
# 4. Data Quality Detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityIssue:
    """Structured dataset-level or column-level quality finding."""

    code: str
    severity: Severity
    column: str | None
    detail: str


def detect_quality_issues(
    df: pd.DataFrame,
    *,
    overview: DatasetOverview | None = None,
    column_profiles: list[ColumnProfile] | None = None,
    numerical_stats: list[NumericalStats] | None = None,
    complex_stats: list[ComplexStats] | None = None,
    high_correlations: list[CorrelationPair] | None = None,
    high_missing_pct: float = 40.0,
    high_cardinality_ratio: float = 0.9,
    high_skew_abs: float = 2.0,
    correlation_threshold: float = 0.9,
) -> list[QualityIssue]:
    """Emit structured quality findings without mutating ``df``."""
    validate_dataframe_profiler(df)
    ov = overview if overview is not None else build_dataset_overview(df)
    profiles = (
        column_profiles
        if column_profiles is not None
        else profile_columns(df, type_summary=ov.column_types)
    )
    num_stats = (
        numerical_stats
        if numerical_stats is not None
        else analyze_numerical_columns(df, type_summary=ov.column_types)
    )
    cmp_stats = (
        complex_stats
        if complex_stats is not None
        else analyze_complex_columns(df, type_summary=ov.column_types)
    )
    corrs = (
        high_correlations
        if high_correlations is not None
        else detect_high_correlations(
            df,
            threshold=correlation_threshold,
            type_summary=ov.column_types,
        )
    )

    issues: list[QualityIssue] = []

    if ov.row_count == 0:
        issues.append(QualityIssue("empty_rows", "critical", None, "Dataset has 0 rows."))
    if ov.column_count == 0:
        issues.append(QualityIssue("empty_columns", "critical", None, "Dataset has 0 columns."))
    if ov.row_count > 0 and ov.duplicate_rows > 0:
        pct = (ov.duplicate_rows / ov.row_count) * 100
        sev: Severity = "warning" if pct < 20 else "critical"
        issues.append(
            QualityIssue(
                "duplicate_rows",
                sev,
                None,
                f"{ov.duplicate_rows} exact duplicate rows ({pct:.1f}%).",
            )
        )
    if "duplicate_column_names" in ov.notes:
        seen_names: dict[str, int] = {}
        for col_name in ov.column_names:
            seen_names[col_name] = seen_names.get(col_name, 0) + 1
        dups = [name for name, count in seen_names.items() if count > 1]
        issues.append(
            QualityIssue(
                "duplicate_column_names",
                "critical",
                None,
                f"Duplicate or colliding column names detected: {', '.join(dups)}.",
            )
        )

    for p in profiles:
        if ov.row_count > 0 and p.missing_count == ov.row_count:
            issues.append(QualityIssue("all_missing", "critical", p.name, "Column is 100% null."))
        else:
            if ov.row_count > 0 and p.missing_pct >= high_missing_pct:
                issues.append(
                    QualityIssue("high_missingness", "warning", p.name, f"{p.missing_pct}% missing.")
                )
            if ov.row_count > 1 and p.unique_count == 1:
                issues.append(
                    QualityIssue("constant_column", "warning", p.name, "Zero variance / constant.")
                )

        if ov.row_count > 0 and p.whitespace_only_count > 0:
            issues.append(
                QualityIssue(
                    "whitespace_only_values",
                    "warning",
                    p.name,
                    (
                        f"{p.whitespace_only_count} whitespace-only string value(s) "
                        f"({p.whitespace_only_pct:.2f}%). Kept separate from conventional "
                        "missing values; inspect before cleaning or numeric conversion."
                    ),
                )
            )

        if p.likely_numeric_id:
            issues.append(
                QualityIssue(
                    "numeric_identifier",
                    "info",
                    p.name,
                    "Monotonic integer values with near-unique cardinality (possible row identifier).",
                )
            )
        elif (
            p.role == "categorical"
            and ov.row_count >= 20
            and p.unique_ratio >= 0.98
            and _ID_NAME_PATTERN.search(p.name)
        ):
            issues.append(
                QualityIssue(
                    "identifier_like",
                    "info",
                    p.name,
                    f"Identifier-like column name with unique ratio {p.unique_ratio:.2f}.",
                )
            )
        elif p.role == "categorical" and p.unique_ratio >= high_cardinality_ratio and ov.row_count >= 20:
            issues.append(
                QualityIssue(
                    "high_cardinality",
                    "info",
                    p.name,
                    f"Unique ratio {p.unique_ratio:.2f} (high-cardinality categorical or free text).",
                )
            )

    for c in cmp_stats:
        issues.append(
            QualityIssue(
                "complex_values",
                "warning",
                c.column,
                f"Complex dtype ({c.nonzero_imag_count} rows with non-zero imaginary part); excluded from real-valued numerical stats.",
            )
        )

    for n in num_stats:
        if n.inf_count > 0:
            issues.append(
                QualityIssue("infinite_values", "critical", n.column, f"{n.inf_count} +/-inf values.")
            )
        if n.skew is not None and abs(n.skew) >= high_skew_abs:
            issues.append(
                QualityIssue("heavy_skew", "info", n.column, f"Skewness={n.skew:.2f}.")
            )
        if n.iqr is not None and n.iqr > 0 and n.iqr_outlier_pct >= 10.0:
            issues.append(
                QualityIssue(
                    "high_outliers",
                    "warning",
                    n.column,
                    f"{n.iqr_outlier_pct}% IQR outliers.",
                )
            )

    for pair in corrs:
        issues.append(
            QualityIssue(
                "high_correlation",
                "info",
                f"{pair.col_a}, {pair.col_b}",
                (
                    f"Pearson r={pair.pearson_r:.4f} (threshold {correlation_threshold}). "
                    "Indicates linear redundancy or association, not necessarily data leakage."
                ),
            )
        )

    return issues


# ---------------------------------------------------------------------------
# 5. Target Analysis (loader-aligned problem-type detection)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetAnalysis:
    """Target distribution, imbalance, quartiles, skew, and missingness summary."""

    column: str
    problem_type: ProblemType
    missing_count: int
    missing_pct: float
    unique_count: int
    class_counts: dict[str, int] | None = None
    class_percentages: dict[str, float] | None = None
    majority_class: str | None = None
    majority_class_pct: float | None = None
    imbalance_ratio: float | None = None
    numeric_summary: dict[str, float | int | None] | None = None
    inf_count: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)


def infer_problem_type(
    series: pd.Series,
    *,
    classification_max_classes: int | None = None,
    problem_type_override: ProblemType | None = None,
) -> ProblemType:
    """Loader-consistent problem-type inference reusing ``RunConfig`` defaults."""
    if problem_type_override in ("classification", "regression"):
        return problem_type_override

    limit = (
        _DEFAULT_CLASSIFICATION_LIMIT
        if classification_max_classes is None
        else classification_max_classes
    )

    if ptypes.is_complex_dtype(series.dtype) or ptypes.is_timedelta64_dtype(series.dtype):
        return "unknown"

    if _has_unhashable_values(series):
        return "unknown"

    non_null = series.dropna()
    if non_null.empty:
        return "unknown"

    if _is_object_bool_series(non_null):
        return "classification"

    try:
        return detect_problem_type(non_null, unique_value_limit=limit)  # type: ignore[return-value]
    except ValueError:
        return "unknown"


def analyze_target(
    df: pd.DataFrame,
    target_col: str,
    *,
    classification_max_classes: int | None = None,
    imbalance_threshold: float = 3.0,
    problem_type_override: ProblemType | None = None,
) -> TargetAnalysis:
    """Inspect target distribution, class imbalance/percentages, quartiles, skew, and infinities."""
    validate_dataframe_profiler(df)
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not found in DataFrame.")

    series = df[target_col]
    if isinstance(series, pd.DataFrame):
        raise ValueError(  # noqa: TRY004
            f"Target column {target_col!r} is ambiguous (duplicate column name)."
        )

    n_rows = len(series)
    missing_count = int(
        sum(
            1
            for v in series.tolist()
            if not _is_unhashable_container(v) and _is_scalar_na(v)
        )
    )
    missing_pct = round((missing_count / n_rows) * 100, 2) if n_rows else 0.0

    notes: list[str] = []
    if missing_count > 0:
        notes.append("target_has_missing_values")

    has_unhashable = _has_unhashable_values(series)
    unique_count = _safe_series_nunique(series)

    if ptypes.is_complex_dtype(series.dtype):
        return TargetAnalysis(
            column=target_col,
            problem_type="unknown",
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=unique_count,
            notes=tuple(notes + ["complex_target_unsupported"]),
        )

    if has_unhashable:
        return TargetAnalysis(
            column=target_col,
            problem_type="unknown",
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=unique_count,
            notes=tuple(notes + ["unhashable_target_unsupported"]),
        )

    if ptypes.is_timedelta64_dtype(series.dtype):
        return TargetAnalysis(
            column=target_col,
            problem_type="unknown",
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=unique_count,
            notes=tuple(notes + ["timedelta_target_unsupported"]),
        )

    non_null = series.dropna()
    if unique_count == 0:
        return TargetAnalysis(
            column=target_col,
            problem_type="unknown",
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=0,
            notes=tuple(notes + ["target_all_missing"]),
        )

    if unique_count == 1:
        notes.append("constant_target")

    problem_type = infer_problem_type(
        series,
        classification_max_classes=classification_max_classes,
        problem_type_override=problem_type_override,
    )

    if problem_type == "unknown":
        return TargetAnalysis(
            column=target_col,
            problem_type="unknown",
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=unique_count,
            notes=tuple(notes + ["unsupported_target_dtype"]),
        )

    if problem_type == "classification":
        vc = non_null.value_counts(dropna=True)
        total_non_null = int(vc.sum())
        class_counts = {str(k): int(v) for k, v in vc.items()}
        class_percentages = {
            str(k): round((int(v) / total_non_null) * 100, 2) if total_non_null else 0.0
            for k, v in vc.items()
        }
        majority_class = str(vc.index[0]) if not vc.empty else None
        majority_class_pct = class_percentages.get(majority_class) if majority_class is not None else None
        minority = int(vc.min())
        imbalance_ratio = round(float(vc.max()) / minority, 2) if minority > 0 else None
        if unique_count > 1 and imbalance_ratio is not None and imbalance_ratio >= imbalance_threshold:
            notes.append("class_imbalance")
        return TargetAnalysis(
            column=target_col,
            problem_type="classification",
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=unique_count,
            class_counts=class_counts,
            class_percentages=class_percentages,
            majority_class=majority_class,
            majority_class_pct=majority_class_pct,
            imbalance_ratio=imbalance_ratio,
            notes=tuple(notes),
        )

    arr = pd.to_numeric(non_null, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    inf_count = int(np.isinf(arr).sum())
    if inf_count > 0:
        notes.append("target_has_infinite_values")

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        if inf_count > 0:
            notes.append("target_all_infinite")
        summary: dict[str, float | int | None] = {
            "valid_count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
            "iqr": None,
            "skew": None,
        }
    else:
        q25, q50, q75 = np.percentile(finite, [25, 50, 75])
        skew_val = float(pd.Series(finite).skew()) if finite.size >= 3 else None
        if skew_val is not None and not np.isfinite(skew_val):
            skew_val = None
        summary = {
            "valid_count": int(finite.size),
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
            "min": float(np.min(finite)),
            "p25": float(q25),
            "median": float(q50),
            "p75": float(q75),
            "max": float(np.max(finite)),
            "iqr": float(q75 - q25),
            "skew": skew_val,
        }

    return TargetAnalysis(
        column=target_col,
        problem_type="regression",
        missing_count=missing_count,
        missing_pct=missing_pct,
        unique_count=unique_count,
        numeric_summary=summary,
        inf_count=inf_count,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# Unified Report Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProfileReport:
    """Complete immutable profiling output across all stages."""

    overview: DatasetOverview
    columns: list[ColumnProfile]
    numerical: list[NumericalStats]
    complex_columns: list[ComplexStats]
    high_correlations: list[CorrelationPair]
    quality_issues: list[QualityIssue]
    target: TargetAnalysis | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for JSON serialization."""
        return asdict(self)


def run_full_profile(
    df: Any,
    *,
    target_col: str | None = None,
    problem_type_override: ProblemType | None = None,
    classification_max_classes: int | None = None,
    imbalance_threshold: float = 3.0,
    correlation_threshold: float = 0.9,
    strict_warnings: bool = False,
) -> ProfileReport:
    """Run overview, column, numerical, complex, correlation, quality, and target profiling."""
    overview = build_dataset_overview(df, strict_warnings=strict_warnings)
    columns = profile_columns(df, type_summary=overview.column_types)
    numerical = analyze_numerical_columns(df, type_summary=overview.column_types)
    complex_cols = analyze_complex_columns(df, type_summary=overview.column_types)
    correlations = detect_high_correlations(
        df,
        threshold=correlation_threshold,
        type_summary=overview.column_types,
    )
    quality_issues = detect_quality_issues(
        df,
        overview=overview,
        column_profiles=columns,
        numerical_stats=numerical,
        complex_stats=complex_cols,
        high_correlations=correlations,
        correlation_threshold=correlation_threshold,
    )
    target = (
        analyze_target(
            df,
            target_col,
            classification_max_classes=classification_max_classes,
            imbalance_threshold=imbalance_threshold,
            problem_type_override=problem_type_override,
        )
        if target_col is not None
        else None
    )
    return ProfileReport(
        overview=overview,
        columns=columns,
        numerical=numerical,
        complex_columns=complex_cols,
        high_correlations=correlations,
        quality_issues=quality_issues,
        target=target,
    )
