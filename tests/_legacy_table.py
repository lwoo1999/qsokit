"""Table construction and scatter from before the canonical-id fast path."""

from __future__ import annotations

import numpy as np
import pandas as pd
from tests._legacy_ids import legacy_parse

from qsokit.errors import ContractError
from qsokit.table import FIT_ID_COL, SOURCE_ID_COL

__all__ = [
    "legacy_fit_frame",
    "legacy_join_onto_frame",
    "legacy_scatter",
    "legacy_source_frame",
]


def legacy_source_frame(frame: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    if SOURCE_ID_COL not in frame.columns:
        raise ContractError(f"missing column {SOURCE_ID_COL!r}")
    df = frame.copy() if copy else frame
    if df[SOURCE_ID_COL].isna().any():
        raise ContractError("null source_id")
    df[SOURCE_ID_COL] = [str(legacy_parse(value)) for value in df[SOURCE_ID_COL]]
    if df[SOURCE_ID_COL].duplicated().any():
        dup = df.loc[df[SOURCE_ID_COL].duplicated(), SOURCE_ID_COL].iloc[0]
        raise ContractError(f"duplicate source_id: {dup}")
    return df.reset_index(drop=True)


def legacy_fit_frame(
    frame: pd.DataFrame,
    *,
    copy: bool = True,
    allowed: frozenset[str] | None = None,
) -> pd.DataFrame:
    needed = [SOURCE_ID_COL, FIT_ID_COL]
    missing = set(needed) - set(frame.columns)
    if missing:
        raise ContractError(f"FitTable missing columns {sorted(missing)}")
    df = frame.copy() if copy else frame
    df[SOURCE_ID_COL] = [str(legacy_parse(value)) for value in df[SOURCE_ID_COL]]
    if allowed is not None:
        unknown = set(df[FIT_ID_COL].unique()) - set(allowed)
        if unknown:
            raise ContractError(f"unknown fit_id: {sorted(unknown)}")
    if df.duplicated(needed).any():
        raise ContractError("duplicate (source_id, fit_id)")
    return df.reset_index(drop=True)


def legacy_join_onto_frame(
    source_frame: pd.DataFrame, fits, fit_id: str
) -> pd.DataFrame:
    allowed = fits.ALLOWED_FIT_IDS
    if allowed is not None and fit_id not in allowed:
        raise ContractError(f"unknown fit_id: {fit_id}")
    right = fits.frame.loc[fits.frame[FIT_ID_COL] == fit_id].drop(columns=[FIT_ID_COL])
    right = right.reset_index(drop=True)
    if SOURCE_ID_COL not in right.columns:
        raise ContractError(f"right table missing {SOURCE_ID_COL!r}")
    overlap = (set(source_frame.columns) & set(right.columns)) - {SOURCE_ID_COL}
    if overlap:
        raise ContractError(f"overlapping columns, join refused: {sorted(overlap)}")
    merged = source_frame.merge(right, on=SOURCE_ID_COL, how="left", validate="1:1")
    return legacy_source_frame(merged, copy=False)


def legacy_scatter(
    sources, fits, pairs, columns, *, mask=None
) -> dict[str, np.ndarray]:
    survey = np.asarray(sources.column("survey"))
    out = {col: np.full(len(sources), np.nan) for col in columns}
    gate = None if mask is None else np.asarray(mask, dtype=bool)
    for name, fit_id in pairs:
        use = survey == name
        if gate is not None:
            use = use & gate
        if not use.any():
            continue
        sub = legacy_source_frame(sources.frame.loc[use].reset_index(drop=True))
        joined = legacy_join_onto_frame(sub, fits, fit_id)
        for col in columns:
            out[col][use] = joined[col].to_numpy()
    return out
