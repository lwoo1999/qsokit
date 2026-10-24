"""Spectral matrix + sidecar IDs. Axis 0 is SourceId order."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.errors import AlignmentError
from qsokit.ids import SourceId
from qsokit.table import SOURCE_ID_COL, SourceTable, assert_aligned


class SpecmBundle:
    def __init__(
        self, flux: np.ndarray, ids: np.ndarray, err: np.ndarray | None = None
    ):
        flux = np.asarray(flux)
        ids = np.asarray([str(SourceId.parse(s)) for s in ids], dtype=object)
        if flux.ndim == 3:
            if flux.shape[1] != 2:
                raise AlignmentError(
                    f"specm cube axis 1 must be 2 (flux, err), got {flux.shape}"
                )
            data = flux
        elif flux.ndim == 2:
            err_arr = np.full_like(flux, np.nan) if err is None else np.asarray(err)
            if err_arr.shape != flux.shape:
                raise AlignmentError("specm err shape != flux shape")
            data = np.stack([flux, err_arr], axis=1)
        else:
            raise AlignmentError(f"specm flux must be 2-D or 3-D, got {flux.shape}")
        if data.shape[0] != ids.shape[0]:
            raise AlignmentError(
                f"specm flux rows {data.shape[0]} != n_ids {ids.shape[0]}"
            )
        self._data = data
        self.ids = ids

    @property
    def data(self) -> np.ndarray:
        return self._data

    @property
    def flux(self) -> np.ndarray:
        return self._data[:, 0]

    @property
    def err(self) -> np.ndarray:
        return self._data[:, 1]

    def restrict(self, wanted_ids) -> SpecmBundle:
        wanted = np.asarray([str(SourceId.parse(s)) for s in wanted_ids], dtype=object)
        pos = {sid: i for i, sid in enumerate(self.ids)}
        missing = [sid for sid in wanted if sid not in pos]
        if missing:
            raise AlignmentError(f"specm missing {len(missing)} ids, e.g. {missing[0]}")
        idx = np.array([pos[sid] for sid in wanted], dtype=int)
        return SpecmBundle(self._data[idx], wanted)

    def aligned_to(self, table: SourceTable, mask: np.ndarray) -> SpecmBundle:
        wanted = table.id_strings()[mask]
        return self.restrict(wanted)

    def save(self, npy_path: Path, ids_path: Path) -> None:
        np.save(npy_path, self._data)
        pd.DataFrame({SOURCE_ID_COL: self.ids}).to_parquet(ids_path, index=False)

    @classmethod
    def load(cls, npy_path: Path, ids_path: Path) -> SpecmBundle:
        flux = np.load(npy_path, mmap_mode="r")
        ids = pd.read_parquet(ids_path)[SOURCE_ID_COL].to_numpy()
        bundle = cls(np.asarray(flux), ids)
        assert_aligned(bundle.ids, ids, name="specm")
        return bundle


def concat_specm(parts: list[SpecmBundle]) -> SpecmBundle:
    if not parts:
        raise AlignmentError("concat_specm: empty")
    data = np.concatenate([p.data for p in parts], axis=0)
    ids = np.concatenate([p.ids for p in parts])
    return SpecmBundle(data, ids)
