"""WISE quality flags. [O II] and FIR must not share a W3 table."""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.table import SOURCE_ID_COL, SourceTable

W12_BANDS = ("wise_w1", "wise_w2")

W3_SNR_PROXY_MIN = 3.0
W3_SNR_FACTOR = 1.086  # 2.5 / ln(10)
WISE_MATCH_ARCSEC = 1.0


def w3_snr_proxy(e_w3mag) -> np.ndarray:
    """DESI BL: SNR_W3 = 1.086 / e_W3mag ≥ 3. SDSS must not use this."""
    err = np.asarray(e_w3mag, dtype=float)
    snr = np.full(err.shape, np.nan)
    ok = np.isfinite(err) & (err > 0)
    snr[ok] = W3_SNR_FACTOR / err[ok]
    return np.isfinite(snr) & (snr >= W3_SNR_PROXY_MIN)


def w3_det_clean(det, clean) -> np.ndarray:
    det = np.asarray(det, dtype=float)
    clean = np.asarray(clean, dtype=float)
    return (det >= 2) & (clean == 1)


def desi_w3_snr_proxy(seq_index, w3mag, e_w3mag) -> np.ndarray:
    """BL catalog rows indexed by JK seq_DESI_all. SNR = 1.086 / e_W3mag."""
    seq_index = np.asarray(seq_index, dtype=int)
    w3mag = np.asarray(w3mag, dtype=float)
    e_w3mag = np.asarray(e_w3mag, dtype=float)
    n = seq_index.size
    ok = (seq_index >= 0) & (seq_index < len(w3mag))
    mag = np.full(n, np.nan)
    err = np.full(n, np.nan)
    mag[ok] = w3mag[seq_index[ok]]
    err[ok] = e_w3mag[seq_index[ok]]
    snr = np.full(n, np.nan)
    good_err = np.isfinite(err) & (err > 0)
    snr[good_err] = W3_SNR_FACTOR / err[good_err]
    return np.isfinite(mag) & (mag > 0) & np.isfinite(snr) & (snr >= W3_SNR_PROXY_MIN)


def match_w3_det_clean(
    src_ra,
    src_dec,
    wise_ra,
    wise_dec,
    det,
    clean,
    *,
    radius_arcsec: float = WISE_MATCH_ARCSEC,
) -> np.ndarray:
    """1″ match onto an AllWISE table, then DET≥2 & CLEAN==1."""
    src = SkyCoord(ra=src_ra, dec=src_dec, unit="deg", frame="icrs")
    cat = SkyCoord(ra=wise_ra, dec=wise_dec, unit="deg", frame="icrs")
    idx, d2d, _ = src.match_to_catalog_sky(cat)
    matched = d2d.arcsec < radius_arcsec
    flags = w3_det_clean(det, clean)
    out = np.zeros(len(np.atleast_1d(src_ra)), dtype=bool)
    out[matched] = flags[idx[matched]]
    return out


def _w12_long_alignment(source_ids, long: pd.DataFrame):
    """W1/W2 band presence, ``fnu_jy`` and ``sigma_stat_jy`` on source_ids order."""
    ids = np.asarray([str(SourceId.parse(s)) for s in source_ids], dtype=object)
    df = long if isinstance(long, pd.DataFrame) else pd.DataFrame(long)
    need = {SOURCE_ID_COL, "band", "fnu_jy", "sigma_stat_jy"}
    missing = need - set(df.columns)
    if missing:
        raise ContractError(f"photometry long missing {sorted(missing)}")
    n = len(ids)
    present = {band: np.zeros(n, dtype=bool) for band in W12_BANDS}
    fnu = {band: np.full(n, np.nan) for band in W12_BANDS}
    sig = {band: np.full(n, np.nan) for band in W12_BANDS}
    if len(df):
        pos = {sid: i for i, sid in enumerate(ids)}
        bands = np.asarray(df["band"].astype(str))
        keep = np.isin(bands, W12_BANDS)
        if keep.any():
            sids = [str(SourceId.parse(s)) for s in df.loc[keep, SOURCE_ID_COL]]
            band_kept = bands[keep]
            f = np.asarray(df.loc[keep, "fnu_jy"], dtype=float)
            s = np.asarray(df.loc[keep, "sigma_stat_jy"], dtype=float)
            for sid, band, fv, sv in zip(sids, band_kept, f, s, strict=True):
                i = pos.get(sid)
                if i is None or band not in present:
                    continue
                present[band][i] = True
                fnu[band][i] = fv
                sig[band][i] = sv
    return ids, present, fnu, sig


def w12_available_from_photometry(
    source_ids,
    *,
    long: pd.DataFrame,
    sources: SourceTable | pd.DataFrame | None = None,
) -> np.ndarray:
    """W1 and W2 both present with finite ``fnu_jy`` and ``sigma_stat_jy > 0``.

    Same rule for SDSS and DESI. ``n_w12 == 2`` is band presence, not
    availability: a successful SED fit does not imply W12 is complete.
    """
    ids, present, fnu, sig = _w12_long_alignment(source_ids, long)
    available = {
        band: present[band]
        & np.isfinite(fnu[band])
        & np.isfinite(sig[band])
        & (sig[band] > 0)
        for band in W12_BANDS
    }
    both_present = present["wise_w1"] & present["wise_w2"]
    if sources is not None:
        src = sources if isinstance(sources, SourceTable) else SourceTable(sources)
        ordered = src.reorder_to(ids)
        if "n_w12" not in ordered.frame.columns:
            raise ContractError("photometry sources missing n_w12")
        n_w12 = np.asarray(ordered.column("n_w12"), dtype=int)
        if not np.array_equal(both_present, n_w12 == 2):
            raise ContractError("n_w12 does not match long W12 band presence")
    return available["wise_w1"] & available["wise_w2"]


def w12_snr_from_photometry(
    source_ids,
    *,
    long: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Signed ``fnu_jy / sigma_stat_jy`` for W1 and W2, aligned to source_ids.

    Statistical sigma only; the calibration term is a separate column and is
    not folded in here. NaN where the band is absent or the flux/sigma is not
    finite or ``sigma_stat_jy <= 0``. Negative flux gives a negative SNR,
    which fails a ``>= min`` cut naturally; no clipping or absolutizing.
    """
    _, present, fnu, sig = _w12_long_alignment(source_ids, long)
    out = []
    for band in W12_BANDS:
        ok = (
            present[band]
            & np.isfinite(fnu[band])
            & np.isfinite(sig[band])
            & (sig[band] > 0)
        )
        snr = np.full(len(fnu[band]), np.nan)
        snr[ok] = fnu[band][ok] / sig[band][ok]
        out.append(snr)
    return out[0], out[1]
