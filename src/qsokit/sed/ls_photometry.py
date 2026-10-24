"""LS DR9 coordinate-query rows to the common no-NIR photometry table."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from qsokit.errors import ContractError
from qsokit.sed.censoring import threshold_censor
from qsokit.sed.linear import desi_optical_bands, ls_dr9_w12_bands, ls_dr9_w34_bands
from qsokit.sed.photometry_table import PHOTOMETRY_COLUMNS, validate_photometry
from qsokit.table import SourceTable


def ls_dr9_photometry(rows, *, w3_censor_nsigma=3.0, include_ls_w4=False):
    """Convert matched LS rows using the same converters as DESI production.

    Optical release/camera is encoded in LS_ID and checked against release:
    9010/9012 use DECam; 9011 uses BASS/MzLS. W3 uses statistical-SNR threshold
    censoring without replacing the raw signed measurement. Unmatched sources
    produce no photometry, but remain in the caller's source table.

    LS W4 is excluded by default: it is approximately 40% higher than AllWISE.
    ``include_ls_w4=True`` is an explicit opt-in, not a recommendation; prefer
    independently validated W4 photometry or the documented forced-photometry
    pathway, with its provisional calibration caveats.
    """
    if not np.isfinite(w3_censor_nsigma) or w3_censor_nsigma <= 0:
        raise ContractError("w3_censor_nsigma must be finite and > 0")
    frame = SourceTable(rows).frame
    required = {"matched", "ls_id", "release", "ebv"}
    required |= {
        f"flux{suffix}_{band}"
        for suffix in ("", "_ivar")
        for band in ("g", "r", "z", "w1", "w2", "w3")
    }
    if include_ls_w4:
        required |= {"flux_w4", "flux_ivar_w4"}
    missing = required - set(frame.columns)
    if missing:
        raise ContractError(f"LS photometry rows missing columns: {sorted(missing)}")
    if not frame["matched"].isin([True, False]).all() or frame["matched"].isna().any():
        raise ContractError("matched must contain only non-null booleans")
    records = []
    for row in frame.to_dict("records"):
        if not row["matched"]:
            continue
        sid = row["source_id"]
        ls_id, release = row["ls_id"], row["release"]
        if not isinstance(ls_id, (int, np.integer)) or not isinstance(
            release, (int, np.integer)
        ):
            raise ContractError(f"{sid}: ls_id and release must be integers")
        if (int(ls_id) >> 40) != release:
            raise ContractError(f"{sid}: release disagrees with the LS_ID release bits")
        optical = desi_optical_bands(
            flux_g=row["flux_g"],
            flux_r=row["flux_r"],
            flux_z=row["flux_z"],
            ivar_g=row["flux_ivar_g"],
            ivar_r=row["flux_ivar_r"],
            ivar_z=row["flux_ivar_z"],
            ebv=row["ebv"],
            ls_id=ls_id,
        )
        w12 = ls_dr9_w12_bands(
            w1_flux=row["flux_w1"],
            w1_ivar=row["flux_ivar_w1"],
            w2_flux=row["flux_w2"],
            w2_ivar=row["flux_ivar_w2"],
        )
        w34 = ls_dr9_w34_bands(
            w3_flux=row["flux_w3"],
            w3_ivar=row["flux_ivar_w3"],
            w4_flux=row["flux_w4"] if include_ls_w4 else np.nan,
            w4_ivar=row["flux_ivar_w4"] if include_ls_w4 else np.nan,
        )
        records.extend({"source_id": sid, **asdict(b)} for b in optical + w12 + w34)
    long = pd.DataFrame(records, columns=PHOTOMETRY_COLUMNS)
    w3 = long["band"] == "wise_w3"
    if w3.any():
        censored = threshold_censor(long.loc[w3], nsigma=w3_censor_nsigma)
        for name in ("kind", "limit_nsigma"):
            long.loc[w3, name] = censored[name]
    return validate_photometry(long)
