"""Source and fit tables keyed by SourceId. No integer-index joins."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.errors import AlignmentError, ContractError
from qsokit.ids import _CANONICAL_SOURCE_ID_RE, SourceId, parse_source_ids

SOURCE_ID_COL = "source_id"
FIT_ID_COL = "fit_id"


def assert_aligned(
    ids_a: Sequence[str] | np.ndarray,
    ids_b: Sequence[str] | np.ndarray,
    *,
    name: str = "ids",
) -> None:
    """Require two ID sequences to be equal elementwise, same order."""
    a = np.asarray(ids_a, dtype=object)
    b = np.asarray(ids_b, dtype=object)
    if a.shape != b.shape or not np.array_equal(a, b):
        n_a, n_b = a.size, b.size
        raise AlignmentError(
            f"{name} not aligned: len {n_a} vs {n_b}; "
            f"first mismatch at index {_first_mismatch(a, b)}"
        )


def _first_mismatch(a: np.ndarray, b: np.ndarray) -> int | str:
    n = min(a.size, b.size)
    for i in range(n):
        if a[i] != b[i]:
            return i
    return "length"


def _source_ids_are_canonical(column: pd.Series) -> bool:
    try:
        mask = column.str.fullmatch(_CANONICAL_SOURCE_ID_RE)
    except (AttributeError, TypeError):
        return False
    try:
        return bool(mask.all(skipna=False))
    except TypeError:
        return False


# dtype token -> dtype a list[str] assignment produces on a column of that dtype.
_LIST_ASSIGNMENT_DTYPE: dict[tuple, object] = {}


def _dtype_token(dtype: object) -> tuple:
    """Identity of a pandas dtype, including string NA sentinel and storage."""
    na = getattr(dtype, "na_value", None)
    if isinstance(na, (float, np.floating)) and np.isnan(na):
        na_token: object = ("float", "nan")
    elif na is None and not hasattr(dtype, "na_value"):
        na_token = None
    else:
        na_token = (type(na).__name__, repr(na))
    return (type(dtype), str(dtype), getattr(dtype, "storage", None), na_token)


def _same_dtype(left: object, right: object) -> bool:
    return _dtype_token(left) == _dtype_token(right)


def _list_assignment_dtype(dtype: object):
    """Dtype of ``frame[col] = ["x"]`` when ``col`` starts as ``dtype``.

    Empty columns are not probed: assigning ``[]`` can change a string dtype
    to float64, and that path stays on the historical list assignment.
    """
    key = _dtype_token(dtype)
    if key in _LIST_ASSIGNMENT_DTYPE:
        return _LIST_ASSIGNMENT_DTYPE[key]
    try:
        probe = pd.DataFrame({SOURCE_ID_COL: pd.Series(["x"], dtype=dtype)})
        probe[SOURCE_ID_COL] = ["x"]
        result = probe[SOURCE_ID_COL].dtype
    except (TypeError, ValueError):
        result = None
    _LIST_ASSIGNMENT_DTYPE[key] = result
    return result


def _python_strings(values: np.ndarray) -> list[str] | None:
    """Builtin ``str`` values, or None when any element is not text."""
    out: list[str] = []
    append = out.append
    for value in values:
        kind = type(value)
        if kind is str:
            append(value)
        elif kind is np.str_:
            append(str(value))
        else:
            return None
    return out


def _object_has_non_str(column: pd.Series) -> bool:
    if not pd.api.types.is_object_dtype(column):
        return False
    return any(type(value) is not str for value in column.to_numpy())


def _assign_canonical_source_ids(df: pd.DataFrame) -> None:
    """Match ``[str(SourceId.parse(s)) for s in column]``, including errors.

    When every id is already canonical, write a ``list[str]`` from
    ``to_numpy()`` instead of parsing. Leave the column untouched only when
    that assignment would keep this exact dtype (NA sentinel and storage
    included). An empty column still takes the list assignment, because
    ``[]`` can change a string dtype to float64.
    """
    column = df[SOURCE_ID_COL]
    if len(column) and _source_ids_are_canonical(column):
        target = _list_assignment_dtype(column.dtype)
        if (
            target is not None
            and _same_dtype(column.dtype, target)
            and not _object_has_non_str(column)
        ):
            return
        texts = _python_strings(column.to_numpy())
        if texts is not None:
            df[SOURCE_ID_COL] = texts
            return
    df[SOURCE_ID_COL] = [str(SourceId.parse(value)) for value in column]


class SourceTable:
    """One row per source. Primary key is ``source_id`` (string form of SourceId)."""

    def __init__(self, frame: pd.DataFrame, *, copy: bool = True):
        if SOURCE_ID_COL not in frame.columns:
            raise ContractError(f"missing column {SOURCE_ID_COL!r}")
        df = frame.copy() if copy else frame
        if df[SOURCE_ID_COL].isna().any():
            raise ContractError("null source_id")
        _assign_canonical_source_ids(df)
        if df[SOURCE_ID_COL].duplicated().any():
            dup = df.loc[df[SOURCE_ID_COL].duplicated(), SOURCE_ID_COL].iloc[0]
            raise ContractError(f"duplicate source_id: {dup}")
        self._frame = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self._frame)

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame

    def ids(self) -> list[SourceId]:
        # Iterating a pandas string column is slower than the ndarray.
        return parse_source_ids(self._frame[SOURCE_ID_COL].to_numpy())

    def id_strings(self) -> np.ndarray:
        return self._frame[SOURCE_ID_COL].to_numpy()

    def column(self, name: str) -> np.ndarray:
        return self._frame[name].to_numpy()

    def bool_mask(self, name: str) -> np.ndarray:
        """Boolean column. Left-join NaNs count as False."""
        series = self._frame[name]
        if pd.api.types.is_bool_dtype(series):
            return np.asarray(series.fillna(False), dtype=bool)
        normalized = series.replace({1: True, 0: False})
        valid = normalized.isna() | normalized.isin([True, False])
        if not bool(valid.all()):
            raise ContractError(f"{name!r} must be bool, got {series.dtype}")
        return np.asarray(normalized.fillna(False), dtype=bool)

    def assign(self, **columns) -> SourceTable:
        df = self._frame.copy()
        n = len(df)
        for name, values in columns.items():
            arr = np.asarray(values)
            if arr.shape != (n,):
                raise ContractError(
                    f"{name!r} length {arr.shape} does not match table ({n},)"
                )
            df[name] = arr
        return SourceTable(df, copy=False)

    def join_by_id(
        self,
        other: SourceTable | pd.DataFrame,
        *,
        how: str = "left",
    ) -> SourceTable:
        right = other.frame if isinstance(other, SourceTable) else other
        if SOURCE_ID_COL not in right.columns:
            raise ContractError(f"right table missing {SOURCE_ID_COL!r}")
        overlap = (set(self._frame.columns) & set(right.columns)) - {SOURCE_ID_COL}
        if overlap:
            raise ContractError(f"overlapping columns, join refused: {sorted(overlap)}")
        validate = "1:1" if how in {"left", "right", "inner"} else None
        merged = self._frame.merge(right, on=SOURCE_ID_COL, how=how, validate=validate)
        return SourceTable(merged, copy=False)

    def overlay_by_source_id(
        self,
        other: SourceTable | pd.DataFrame,
        columns: Sequence[str],
    ) -> SourceTable:
        """Replace named columns from ``other`` by SourceId. Overlap is required.

        ``join_by_id`` refuses overlapping names, so placeholder parent columns
        cannot be updated that way.
        """
        right = other if isinstance(other, SourceTable) else SourceTable(other)
        ordered = right.reorder_to(self.id_strings())
        missing = [c for c in columns if c not in ordered.frame.columns]
        if missing:
            raise ContractError(f"overlay missing columns {missing}")
        updates = {c: np.asarray(ordered.frame[c]) for c in columns}
        return self.assign(**updates)

    def reorder_to(self, target_ids: Sequence[str] | np.ndarray) -> SourceTable:
        """Return a copy whose row order matches ``target_ids`` exactly."""
        wanted = [str(SourceId.parse(s)) for s in target_ids]
        pos = {sid: i for i, sid in enumerate(self._frame[SOURCE_ID_COL])}
        missing = [sid for sid in wanted if sid not in pos]
        if missing:
            raise AlignmentError(
                f"reorder missing {len(missing)} ids, e.g. {missing[0]}"
            )
        extra = len(self._frame) - len(wanted)
        if extra:
            raise AlignmentError(
                f"reorder would drop {extra} rows; pass the full id list"
            )
        idx = [pos[sid] for sid in wanted]
        return SourceTable(self._frame.iloc[idx].reset_index(drop=True), copy=False)

    def shuffled(self, rng: np.random.Generator) -> SourceTable:
        perm = rng.permutation(len(self._frame))
        return SourceTable(self._frame.iloc[perm].reset_index(drop=True), copy=False)

    def to_parquet(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._frame.to_parquet(path, index=False)

    @classmethod
    def from_parquet(cls, path: Path) -> SourceTable:
        return cls(pd.read_parquet(path))

    @classmethod
    def from_records(cls, rows: Iterable[dict]) -> SourceTable:
        return cls(pd.DataFrame.from_records(list(rows)))


class FitTable:
    """Per-source SED fits. Primary key is ``(source_id, fit_id)``.

    ``ALLOWED_FIT_IDS`` is ``None`` unless a subclass sets a collection of
    allowed ids. ``None`` does not check. A subclass rejects unknown ids
    with the historical ``ContractError`` text.
    """

    # None skips the check. Subclasses set a frozenset to restore it.
    ALLOWED_FIT_IDS: frozenset[str] | None = None

    def __init__(self, frame: pd.DataFrame, *, copy: bool = True):
        needed = {SOURCE_ID_COL, FIT_ID_COL}
        missing = needed - set(frame.columns)
        if missing:
            raise ContractError(f"FitTable missing columns {sorted(missing)}")
        df = frame.copy() if copy else frame
        _assign_canonical_source_ids(df)
        allowed = self.ALLOWED_FIT_IDS
        if allowed is not None:
            unknown = set(df[FIT_ID_COL].unique()) - set(allowed)
            if unknown:
                raise ContractError(f"unknown fit_id: {sorted(unknown)}")
        if df.duplicated(list(needed)).any():
            raise ContractError("duplicate (source_id, fit_id)")
        self._frame = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self._frame)

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame

    def for_fit(self, fit_id: str) -> pd.DataFrame:
        allowed = self.ALLOWED_FIT_IDS
        if allowed is not None and fit_id not in allowed:
            raise ContractError(f"unknown fit_id: {fit_id}")
        out = self._frame.loc[self._frame[FIT_ID_COL] == fit_id].drop(
            columns=[FIT_ID_COL]
        )
        return out.reset_index(drop=True)

    def join_onto(self, sources: SourceTable, *, fit_id: str) -> SourceTable:
        """Attach one campaign's fit columns. Parent table stays χ²-free."""
        return sources.join_by_id(self.for_fit(fit_id), how="left")

    def to_parquet(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._frame.to_parquet(path, index=False)

    @classmethod
    def from_parquet(cls, path: Path) -> FitTable:
        return cls(pd.read_parquet(path))


def scatter_fit_columns(
    sources: SourceTable,
    fits: FitTable,
    pairs: Sequence[tuple[str, str]],
    columns: Sequence[str],
    *,
    mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Place fit columns onto parent rows, one fit_id per survey name.

    ``pairs`` is ``(survey, fit_id)``. A row is written only when its survey
    matches a pair and, if ``mask`` is given, that positional entry is true.
    ``mask`` follows row order, not index labels. Left-join misses stay NaN.
    This function does not fit CF_k.
    """
    survey = np.asarray(sources.column("survey"))
    out = {col: np.full(len(sources), np.nan) for col in columns}
    gate = None if mask is None else np.asarray(mask, dtype=bool)
    for name, fit_id in pairs:
        use = survey == name
        if gate is not None:
            use = use & gate
        if not use.any():
            continue
        sub = SourceTable(sources.frame.loc[use].reset_index(drop=True))
        joined = fits.join_onto(sub, fit_id=fit_id)
        for col in columns:
            out[col][use] = joined.column(col)
    return out
