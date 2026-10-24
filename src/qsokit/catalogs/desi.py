"""DESI JK rows and 2″ SDSS duplicate flag. Radio filters stay in radio.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from qsokit.catalogs.io import as_array, open_table
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.table import SourceTable


def load_desi_parent(jk_path: Path, *, log_l3000_min: float) -> SourceTable:
    t, hdul = open_table(jk_path)
    try:
        tid = as_array(t, "Target_ID", "TARGETID", dtype=np.int64)
        z = as_array(t, "Z_fit", "Z")
        log_lbol = as_array(t, "LOGLBOL")
        log_mbh = as_array(t, "LOGMBH")
        log_l3000 = as_array(t, "LOGL3000")
        snr = as_array(t, "SNR_conti", "SNR_CONTI")
        ids = [str(SourceId.desi(int(x))) for x in tid]
        n = len(ids)
        try:
            log_ledd = as_array(t, "LOGLEDD_RATIO", "LOGLEDD")
        except ContractError:
            log_ledd = np.full(n, np.nan)
        frame = pd.DataFrame(
            {
                "source_id": ids,
                "survey": np.full(n, "desi"),
                "ra": as_array(t, "RA"),
                "dec": as_array(t, "DEC"),
                "z": z,
                "log_lbol": log_lbol,
                "log_mbh": log_mbh,
                "log_l3000": log_l3000,
                "log_ledd": log_ledd,
                "psfmag_ok": np.ones(n, dtype=bool),
                "w1_ok": np.ones(n, dtype=bool),
                "w2_ok": np.ones(n, dtype=bool),
                "snr_conti": snr,
                "log_l3000_positive": log_l3000 > log_l3000_min,
                "first_rq": np.ones(n, dtype=bool),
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
        if hdul is not None:
            hdul.close()


def desi_preselect(
    table: SourceTable,
    *,
    z_lo: float,
    z_hi: float,
    log_lbol_min: float,
    snr_conti_min: float,
) -> np.ndarray:
    z = table.column("z")
    return (
        (z > z_lo)
        & (z < z_hi)
        & (table.column("log_lbol") > log_lbol_min)
        & (table.column("log_mbh") > 0)
        & table.bool_mask("log_l3000_positive")
        & (table.column("snr_conti") > snr_conti_min)
    )


def sdss_duplicate_mask(
    desi_ra, desi_dec, sdss_ra, sdss_dec, *, radius_arcsec: float
) -> np.ndarray:
    if len(np.atleast_1d(sdss_ra)) == 0:
        return np.zeros(len(np.atleast_1d(desi_ra)), dtype=bool)
    c_d = SkyCoord(ra=desi_ra, dec=desi_dec, unit="deg", frame="icrs")
    c_s = SkyCoord(ra=sdss_ra, dec=sdss_dec, unit="deg", frame="icrs")
    _, d2d, _ = c_d.match_to_catalog_sky(c_s)
    return np.asarray(d2d.arcsec < radius_arcsec)
