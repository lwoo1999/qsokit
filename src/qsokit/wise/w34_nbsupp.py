"""Neighbour-catalogue supplement for parents outside the LS DR9 footprint (2026-09-24).

The W3/W4 operator models neighbours by POSITION only (free PSF amplitudes): 'outer' = W1 SNR >= 5 sources (far
neighbours, 0.5 FWHM .. 60"), 'inner' = all optical sources within 6" of a parent (blend partners). Both came from
LS DR9 (jobs/w34_neighbours). Parents with no LS DR9 row (w12_ls_row False, a coverage label) lie outside the LS
footprint; their LS queries correctly returned nothing, so they were measured with no neighbour model at all.

Supplement (positions only; LS rows are never changed or removed):
  outer: unWISE DR1 catalogue, primary, flux_w1 >= 5 dflux_w1 (the LS outer criterion, same unWISE coadds)
  inner: Pan-STARRS1 DR2 mean objects with nDetections >= 2 within the 6" box of each LS-less parent
Identity / region rules (deterministic, geometry only -- never W3/W4 flux or status):
  I1  PS1 self-duplicates within PS1_SELF_ARCSEC collapse to one (most detections, then smallest objID).
  I2  a PS1 row with any LS row within PS1_LS_ARCSEC is dropped (LS identity wins).
  O1  an unWISE row with an LS outer row within W1_MATCH_ARCSEC is dropped (LS identity wins).
  O2  an unWISE row with a kept PS1 row within W1_MATCH_ARCSEC becomes an outer row of THAT PS1 identity
      (id and position), as a W1-bright LS source is one ls_id in both sets.
  O3  any other unWISE row within ZONE_INNER_ARCSEC of an LS-less parent is dropped: the region inside 0.5 W4 FWHM
      is modelled by optical (inner) sources only, as with LS; this also removes the parent's own W1 detection.
Supplement ids are negative int64 (hash of catalogue:objid) and cannot collide with LS ls_id (positive).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

PS1_SELF_ARCSEC = 1.0
PS1_LS_ARCSEC = 1.0
W1_MATCH_ARCSEC = 3.0  # ~0.5 W1 FWHM
ZONE_INNER_ARCSEC = 6.0  # 0.5 W4 FWHM (partner radius)
ZONE_OUTER_ARCSEC = (
    66.0  # 60" neighbour radius + 0.5 W4 FWHM (partial-tile zone box half-size)
)
W1_VEGA_TO_AB_MAG = 2.699
COLS = [
    "ls_id",
    "ra",
    "dec",
    "type",
    "flux_w1",
    "flux_ivar_w1",
    "set",
    "source_catalog",
]


def supp_id(catalog: str, objid) -> np.int64:
    return np.int64(
        -int(hashlib.sha256(f"{catalog}:{objid}".encode()).hexdigest()[:15], 16)
    )


def _sep(ra1, dec1, ra2, dec2):
    """Pairwise separation (arcsec), small-angle; shape (len1, len2)."""
    ra1, dec1, ra2, dec2 = (np.asarray(v, float) for v in (ra1, dec1, ra2, dec2))
    dra = (ra1[:, None] - ra2[None, :] + 180.0) % 360.0 - 180.0
    return (
        np.hypot(
            dra * np.cos(np.radians(0.5 * (dec1[:, None] + dec2[None, :]))),
            dec1[:, None] - dec2[None, :],
        )
        * 3600
    )


def _near_any(ra, dec, ra2, dec2, r, chunk=4000):
    out = np.zeros(len(ra), bool)
    if len(ra) == 0 or len(ra2) == 0:
        return out
    ra2, dec2 = np.asarray(ra2, float), np.asarray(dec2, float)
    for i in range(0, len(ra), chunk):
        a, d = (
            np.asarray(ra[i : i + chunk], float),
            np.asarray(dec[i : i + chunk], float),
        )
        # prefilter by dec to keep the pair matrix small
        m = (dec2 >= d.min() - r / 3600) & (dec2 <= d.max() + r / 3600)
        if m.any():
            out[i : i + chunk] = (_sep(a, d, ra2[m], dec2[m]) <= r).any(axis=1)
    return out


def _nearest(ra, dec, ra2, dec2):
    s = _sep(ra, dec, ra2, dec2)
    j = s.argmin(axis=1)
    return j, s[np.arange(len(j)), j]


def ps1_rows(ps1: pd.DataFrame, ls_all: pd.DataFrame) -> pd.DataFrame:
    """ps1: objID, raMean, decMean, nDetections (already nDetections >= 2). Applies I1, I2."""
    if ps1.empty:
        return pd.DataFrame(columns=COLS)
    p = (
        ps1.drop_duplicates("objID")
        .sort_values(["nDetections", "objID"], ascending=[False, True])
        .reset_index(drop=True)
    )
    keep = np.ones(len(p), bool)
    s = _sep(p.raMean, p.decMean, p.raMean, p.decMean)
    for i in range(len(p)):  # greedy in priority order (I1)
        if keep[i]:
            dup = (s[i] <= PS1_SELF_ARCSEC) & (np.arange(len(p)) > i)
            keep[dup] = False
    p = p[keep]
    p = p[
        ~_near_any(
            p.raMean.values,
            p.decMean.values,
            ls_all.ra.values,
            ls_all.dec.values,
            PS1_LS_ARCSEC,
        )
    ]  # I2
    return pd.DataFrame(
        {
            "ls_id": [supp_id("ps1_dr2", o) for o in p.objID],
            "ra": p.raMean.values,
            "dec": p.decMean.values,
            "type": "PS1",
            "flux_w1": np.nan,
            "flux_ivar_w1": np.nan,
            "set": "inner",
            "source_catalog": "ps1_dr2",
        }
    ).astype({"ls_id": np.int64})


def unwise_rows(
    uw: pd.DataFrame,
    ls_outer: pd.DataFrame,
    ps1_kept: pd.DataFrame,
    lsless: pd.DataFrame,
) -> pd.DataFrame:
    """uw: unwise_objid, ra, dec, flux_w1, dflux_w1 (Vega nmgy; already primary & SNR >= 5). Applies O1-O3."""
    if uw.empty:
        return pd.DataFrame(columns=COLS)
    u = (
        uw.drop_duplicates("unwise_objid")
        .sort_values("unwise_objid")
        .reset_index(drop=True)
    )
    u = u[
        ~_near_any(
            u.ra.values,
            u.dec.values,
            ls_outer.ra.values,
            ls_outer.dec.values,
            W1_MATCH_ARCSEC,
        )
    ]  # O1
    f = 10 ** (-0.4 * W1_VEGA_TO_AB_MAG)
    ids = np.array([supp_id("unwise_dr1", o) for o in u.unwise_objid], dtype=np.int64)
    ra, dec = u.ra.values.astype(float), u.dec.values.astype(float)
    to_ps1 = np.zeros(len(u), bool)
    if len(ps1_kept) and len(u):
        near = _near_any(
            ra, dec, ps1_kept.ra.values, ps1_kept.dec.values, W1_MATCH_ARCSEC
        )
        if near.any():
            j, _ = _nearest(
                ra[near], dec[near], ps1_kept.ra.values, ps1_kept.dec.values
            )  # O2
            idx = np.flatnonzero(near)
            ids[idx] = ps1_kept.ls_id.values[j]
            ra[idx], dec[idx] = ps1_kept.ra.values[j], ps1_kept.dec.values[j]
            to_ps1[idx] = True
    drop = ~to_ps1 & _near_any(
        u.ra.values,
        u.dec.values,
        lsless.ra.values,
        lsless.dec.values,
        ZONE_INNER_ARCSEC,
    )  # O3
    out = pd.DataFrame(
        {
            "ls_id": ids,
            "ra": ra,
            "dec": dec,
            "type": np.where(to_ps1, "PS1", "UNWISE"),
            "flux_w1": u.flux_w1.values * f,
            "flux_ivar_w1": 1.0 / (u.dflux_w1.values * f) ** 2,
            "set": "outer",
            "source_catalog": np.where(to_ps1, "ps1_dr2+unwise_dr1", "unwise_dr1"),
        }
    )[~drop]
    return out.drop_duplicates(["ls_id", "set"]).astype({"ls_id": np.int64})


def merge(ls_nb: pd.DataFrame, supp: list[pd.DataFrame]) -> pd.DataFrame:
    """LS rows unchanged (source_catalog ls_dr9) + supplement rows; dtypes fixed."""
    base = (
        ls_nb.assign(source_catalog="ls_dr9")
        if len(ls_nb)
        else pd.DataFrame(columns=COLS)
    )
    parts = [x for x in [base, *supp] if len(x)]
    if not parts:
        return pd.DataFrame(columns=COLS)
    out = (
        pd.concat(parts, ignore_index=True)[COLS]
        .drop_duplicates(["ls_id", "set"])
        .reset_index(drop=True)
    )
    return out.astype(
        {
            "ls_id": np.int64,
            "ra": float,
            "dec": float,
            "flux_w1": float,
            "flux_ivar_w1": float,
            "type": object,
            "set": object,
            "source_catalog": object,
        }
    )
