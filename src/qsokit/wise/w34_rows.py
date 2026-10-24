"""Contract photometry rows for unWISE forced W3/W4 measurements.

``source`` is a fixed string. ``cal_version`` is the packaged AllWISE-transfer
string unless ``forced_photometry_rows`` is given a W4 K other than the
packaged value, in which case the rows use ``USER_K_CAL_VERSION``. The
provisional state of K is recorded on the packaged asset, not in these strings.

``threshold_censor`` lives in ``qsokit.sed.censoring`` and is not copied here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qsokit.constants import WISE_CAL_FRAC
from qsokit.errors import ContractError
from qsokit.sed import censoring as C

# operator x global per-band K
CAL_VERSION = "unwise_allwise_forced_allwiseK_v2"
# Caller passed a W4 K that is not the packaged AllWISE-transfer factor.
USER_K_CAL_VERSION = "unwise_allwise_forced_userK"
SOURCE = "unwise_image_forced"
SUSPECT_NEG_NSIGMA = -5.0  # P(z <= -5) ~ 3e-7 per band
LONG_COLUMNS = (
    "source_id",
    "band",
    "cal_version",
    "source",
    "cal_frac",
    "ph_qual",
    "cc_flag",
    "limit_nsigma",
    "fnu_jy",
    "sigma_stat_jy",
    "kind",
)


def w34_rows(
    meas: pd.DataFrame, k_band: dict[str, float] | None = None
) -> pd.DataFrame:
    """Contract rows.

    ``k_band`` is the global AllWISE-transfer factor per band (``wise_w3`` /
    ``wise_w4``). It multiplies flux and sigma of every kind. SNR, statuses
    and the k-sigma limit semantics are unchanged. ``None`` leaves fluxes
    unscaled (factor 1).
    """
    rows = []
    for record in meas.itertuples():
        idx = 2 if record.band == "wise_w3" else 3
        scale = 1.0 if k_band is None else float(k_band[record.band])
        base = {
            "source_id": record.source_id,
            "band": record.band,
            "cal_version": CAL_VERSION,
            "source": SOURCE,
            "cal_frac": WISE_CAL_FRAC[idx],
            "ph_qual": None,
            "cc_flag": None,
            "limit_nsigma": np.nan,
        }
        if record.status == C.DETECTION:
            rows.append(
                {
                    **base,
                    "fnu_jy": scale * record.flux_jy,
                    "sigma_stat_jy": scale * record.sigma_jy,
                    "kind": "gaussian",
                }
            )
        elif record.status == C.UPPER_LIMIT:
            rows.append(
                {
                    **base,
                    "fnu_jy": scale * record.flux_jy,
                    "sigma_stat_jy": scale * record.sigma_jy,
                    "kind": "upper_limit",
                    "limit_nsigma": float(record.threshold_nsigma),
                }
            )
        elif record.status == C.BLEND_UPPER:
            rows.append(
                {
                    **base,
                    "fnu_jy": scale * record.blend_flux_jy,
                    "sigma_stat_jy": scale * record.blend_sigma_jy,
                    "kind": "blend_upper",
                }
            )
        elif record.status not in (C.NO_COVERAGE, C.INVALID):
            raise ContractError(f"unknown W3/W4 status {record.status!r}")
    if not rows:
        return pd.DataFrame(columns=list(LONG_COLUMNS))
    return pd.DataFrame(rows)


def suspect_negative_flags(
    long: pd.DataFrame, nsigma: float = SUSPECT_NEG_NSIGMA
) -> pd.DataFrame:
    """Diagnostic flag, not a gate. The input rows are not modified.

    A W3/W4 flux at or below ``nsigma`` (default -5) times its statistical
    sigma is not an ordinary non-detection. The raw signed flux stays in the
    long table and the likelihood kind is unchanged.
    """
    wise = long[long.band.isin(["wise_w3", "wise_w4"])]
    snr = wise.fnu_jy.to_numpy(float) / wise.sigma_stat_jy.to_numpy(float)
    bad = snr <= nsigma
    return pd.DataFrame(
        {
            "source_id": wise.source_id.to_numpy()[bad],
            "band": wise.band.to_numpy()[bad],
            "kind": wise.kind.to_numpy()[bad],
            "source": wise.source.to_numpy()[bad],
            "fnu_jy": wise.fnu_jy.to_numpy()[bad],
            "sigma_stat_jy": wise.sigma_stat_jy.to_numpy()[bad],
            "snr": snr[bad],
            "flag": "suspect_negative_flux",
        }
    )
