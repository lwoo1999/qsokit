"""Lyke20 + WS22 → SourceTable. Row order of the two FITS files must match."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.catalogs.io import as_array, open_table
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.table import SourceTable

IDENTITY_COLS = ("PLATE", "MJD", "FIBERID")


def assert_lyke_ws22_identity(lyke, ws22) -> None:
    """Require Lyke20 and WS22 to be the same objects, same row order."""
    if len(lyke) != len(ws22):
        raise ContractError(
            f"Lyke20 ({len(lyke)}) and WS22 ({len(ws22)}) length mismatch"
        )
    for name in IDENTITY_COLS:
        a = as_array(lyke, name, dtype=int)
        b = as_array(ws22, name, dtype=int)
        if a.shape != b.shape or not np.array_equal(a, b):
            n = min(a.size, b.size)
            bad = int(np.flatnonzero(a[:n] != b[:n])[0]) if n else "length"
            raise ContractError(
                f"Lyke20/WS22 {name} mismatch at row {bad}: "
                f"{a[bad] if n else a.shape} vs {b[bad] if n else b.shape}"
            )


def load_sdss_parent(lyke20_path: Path, ws22_path: Path) -> SourceTable:
    lyke, h_lyke = open_table(lyke20_path)
    ws22, h_ws = open_table(ws22_path)
    try:
        assert_lyke_ws22_identity(lyke, ws22)
        plate = as_array(lyke, "PLATE", dtype=int)
        mjd = as_array(lyke, "MJD", dtype=int)
        fiber = as_array(lyke, "FIBERID", dtype=int)
        psfmag = as_array(lyke, "PSFMAG", "psfmag")
        log_lbol = as_array(ws22, "LOGLBOL", "loglbol")
        ids = [
            str(SourceId.sdss(int(p), int(m), int(f)))
            for p, m, f in zip(plate, mjd, fiber, strict=True)
        ]
        mbh = as_array(ws22, "LOGMBH_MGII")
        n = len(ids)
        frame = pd.DataFrame(
            {
                "source_id": ids,
                "survey": np.full(n, "sdss"),
                "ra": as_array(lyke, "RA"),
                "dec": as_array(lyke, "DEC"),
                "z": as_array(lyke, "Z", "z"),
                "log_lbol": log_lbol,
                "log_mbh": mbh,
                "log_l3000": _optional(ws22, n, "LOGL3000", "logl3000"),
                "log_ledd": _optional(ws22, n, "LOGLEDD_RATIO", "logledd", "LOGLEDD"),
                "psfmag_ok": np.all(psfmag > 0, axis=1),
                "w1_ok": as_array(lyke, "W1_MAG") > 0,
                "w2_ok": as_array(lyke, "W2_MAG") > 0,
                "snr_conti": np.full(n, np.nan),
                "log_l3000_positive": np.zeros(n, dtype=bool),
                "first_rq": as_array(lyke, "FIRST_MATCHED", dtype=int) == 0,
                "vlass_rq": np.ones(n, dtype=bool),
                "in_first_footprint": np.ones(n, dtype=bool),
                "in_hatlas": np.zeros(n, dtype=bool),
                "w3_det_clean_oii": np.zeros(n, dtype=bool),
                "w3_det_clean_fir": np.zeros(n, dtype=bool),
                "w3_snr_proxy": np.zeros(n, dtype=bool),
                "wise_w12_match": np.ones(n, dtype=bool),
                "has_specm": np.zeros(n, dtype=bool),
                "is_sdss_duplicate": np.zeros(n, dtype=bool),
                "weight_inv_lbol": 1.0 / np.power(10.0, log_lbol),
            }
        )
        return SourceTable(frame)
    finally:
        if h_lyke is not None:
            h_lyke.close()
        if h_ws is not None:
            h_ws.close()


def _optional(rec, n: int, *names) -> np.ndarray:
    try:
        return as_array(rec, *names)
    except ContractError:
        return np.full(n, np.nan)
