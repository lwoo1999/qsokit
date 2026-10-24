"""Match sky positions back onto source rows."""

from __future__ import annotations

import numpy as np
from astropy.coordinates import SkyCoord

from qsokit.errors import ContractError


def match_source_ids(
    src_ra, src_dec, cat_ra, cat_dec, cat_ids, *, radius_arcsec: float
):
    """Return cat_ids aligned to src, or raise if unmatched fraction is high."""
    src = SkyCoord(ra=src_ra, dec=src_dec, unit="deg", frame="icrs")
    cat = SkyCoord(ra=cat_ra, dec=cat_dec, unit="deg", frame="icrs")
    idx, d2d, _ = src.match_to_catalog_sky(cat)
    ok = d2d.arcsec < radius_arcsec
    ids = np.asarray(cat_ids, dtype=object)[idx]
    n_miss = int((~ok).sum())
    if n_miss:
        raise ContractError(
            f'{n_miss}/{ok.size} sources unmatched within {radius_arcsec}" '
            f'(max sep {float(d2d.arcsec.max()):.4f}")'
        )
    return ids, ok
