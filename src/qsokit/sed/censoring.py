"""W3/W4 measurement contract: detection / upper limit / blend bound / no coverage.

Per SourceId and band a measurement record keeps the raw signed flux f, its
statistical sigma s and provenance whatever the status. Status (explicit):

  detection    f / s >= k                   -> Gaussian term
  upper_limit  f / s <  k (incl. f < 0)     -> censored CDF term
  blend_upper  target not identifiable from an optical blend partner
               (split |rho| > RHO_MAX or sigma_split > SIG_RATIO_MAX * sigma_blend)
               -> nuisance-flux-marginalized blend term (flat prior p >= 0)
  no_coverage  no valid pixels / ivar <= 0 / n == 0 -> band omitted (NOT a limit)
  invalid      non-finite measurement            -> band omitted, reported
  no_coverage / invalid may stay in the parent diagnostic, but a final
  sample requiring W3 AND W4 constraints must FAIL readiness for them
  (w34_constraint_audit); no bound is invented and no source is silently
  excluded.

k = 3: W3/W4 detection / upper-limit convention CONFIRMED by the user
(2026-09-23), same 3 sigma as W1/W2. It is a parameter, not tuned to data.

Generative censoring event (upper_limit). The measurement is
f = m + e, e ~ N(0, s_eff^2), with m the model flux and
s_eff = hypot(s, cal_frac * |m|) when calibration error is included. A band is
reported as a non-detection exactly when the event {f < k s} occurred, with
the same s used for classification. Its likelihood is the probability of that
event, P(f < k s | m) = Phi((k s - m) / s_eff), and -2 ln L =
-2 log_ndtr((k s - m) / s_eff) (scipy.special.log_ndtr: stable for large |u|).
The Gaussian term of f is NOT added for such bands: one band, one term.

Blend term (blend_upper). NOT an ordinary non-detection and NOT a calibrated
frequentist upper limit: it is nuisance-flux marginalization. The measured
blend flux F ~ N(m + p, s_b^2), with p >= 0 the unknown flux of the
unresolved partner(s); under a flat (improper) prior on p >= 0 the marginal
likelihood is int_0^inf N(F; m + p, s_b) dp = Phi((F - m) / s_b). Its
behaviour depends on that prior and on the assumptions (non-negative partner
flux, same PSF, blend contains target + partners); it is not unconditionally
conservative. Coverage and limitations must be validated before adoption.

Goodness of fit: the Gaussian chi2 is summed over detections (and optical)
only; censored terms are reported separately as cens_deviance (not chi2
residuals; a threshold on summed cens_deviance has no general "N sigma"
meaning and is NOT a cut). Any chi2/MAD gate must be re-estimated on its
declared statistic and domain; see w34_contract.md.
"""

from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr

from qsokit.errors import ContractError

W34_DETECT_NSIGMA = 3.0  # user-confirmed 2026-09-23
W34_DETECT_NSIGMA_PROVISIONAL = W34_DETECT_NSIGMA  # backward-compatible alias
RHO_MAX = 0.9
SIG_RATIO_MAX = 3.0

DETECTION = "detection"
UPPER_LIMIT = "upper_limit"
BLEND_UPPER = "blend_upper"
NO_COVERAGE = "no_coverage"
INVALID = "invalid"
STATUSES = (DETECTION, UPPER_LIMIT, BLEND_UPPER, NO_COVERAGE, INVALID)


def blend_identifiable(max_abs_rho, sigma_split, sigma_blend) -> bool:
    """False when the target cannot be separated from an optical blend partner."""
    if not np.isfinite(max_abs_rho):
        return True  # no partner within the blend radius
    return bool(max_abs_rho <= RHO_MAX and sigma_split <= SIG_RATIO_MAX * sigma_blend)


def classify(
    flux,
    sigma,
    *,
    coverage: bool,
    identifiable: bool = True,
    nsigma: float = W34_DETECT_NSIGMA,
) -> str:
    """Status for one band. Missing pixels are never an upper limit."""
    if not np.isfinite(nsigma) or nsigma <= 0:
        raise ContractError("detection threshold must be finite > 0")
    if not coverage:
        return NO_COVERAGE
    if not (np.isfinite(flux) and np.isfinite(sigma) and sigma > 0):
        return INVALID
    if not identifiable:
        return BLEND_UPPER
    return DETECTION if flux / sigma >= nsigma else UPPER_LIMIT


def w34_constraint_audit(records) -> dict:
    """Final-sample readiness: every SourceId needs a W3 and a W4 constraint.

    ``records``: rows with source_id, band ('wise_w3'/'wise_w4'), status.
    A source fails when a band is missing or has status no_coverage/invalid.
    Failing IDs are returned (never silently dropped, no bound invented).
    """
    import pandas as pd

    frame = pd.DataFrame(records)[["source_id", "band", "status"]]
    ok = {DETECTION, UPPER_LIMIT, BLEND_UPPER}
    failing: dict[str, list[str]] = {}
    for sid, g in frame.groupby("source_id"):
        st = dict(zip(g["band"], g["status"]))
        bad = [b for b in ("wise_w3", "wise_w4") if st.get(b, "missing") not in ok]
        if bad:
            failing[str(sid)] = [f"{b}:{st.get(b, 'missing')}" for b in bad]
    return {
        "n_source": int(frame["source_id"].nunique()),
        "n_failing": len(failing),
        "failing": failing,
        "ready": not failing,
    }


def neg2loglike_censored(
    model, *, kind: str, fnu, sigma_stat, cal_frac=None, nsigma=None
):
    """-2 ln L of one censored band for model flux(es) ``model``."""
    m = np.asarray(model, dtype=float)
    s_eff = np.hypot(sigma_stat, (cal_frac or 0.0) * np.abs(m))
    if kind == UPPER_LIMIT:
        if nsigma is None:
            raise ContractError("upper_limit needs nsigma")
        u = (nsigma * sigma_stat - m) / s_eff
    elif kind == BLEND_UPPER:
        u = (fnu - m) / s_eff
    else:
        raise ContractError(f"{kind!r} is not a censored kind")
    return -2.0 * log_ndtr(u)


def threshold_censor(rows, nsigma: float = W34_DETECT_NSIGMA):
    """Re-classify gaussian/upper_limit rows at ONE threshold on the statistical SNR fnu_jy / sigma_stat_jy:
    SNR >= nsigma -> gaussian; else upper_limit with limit_nsigma = nsigma (raw signed flux kept; the likelihood is the
    event f < nsigma * s that occurred). blend_upper rows are unchanged. No row is ever bounded at a threshold below
    its own measured SNR."""
    if not (np.isfinite(nsigma) and nsigma > 0):
        raise ContractError("censoring threshold must be finite > 0")
    out = rows.copy()
    if "limit_nsigma" not in out.columns:
        out["limit_nsigma"] = np.nan
    bad = set(out["kind"]) - {"gaussian", "upper_limit", "blend_upper"}
    if bad:
        raise ContractError(f"unknown kinds {sorted(bad)}")
    m = out["kind"].isin(["gaussian", "upper_limit"]).to_numpy()
    f = out["fnu_jy"].to_numpy(float)
    s = out["sigma_stat_jy"].to_numpy(float)
    if not (np.isfinite(f[m]).all() and np.isfinite(s[m]).all() and (s[m] > 0).all()):
        raise ContractError("censoring needs finite flux and sigma_stat > 0")
    det = np.zeros(len(out), bool)
    det[m] = f[m] / s[m] >= nsigma
    ul = m & ~det
    out.loc[det, "kind"] = "gaussian"
    out.loc[det, "limit_nsigma"] = np.nan
    out.loc[ul, "kind"] = "upper_limit"
    out.loc[ul, "limit_nsigma"] = float(nsigma)
    return out
