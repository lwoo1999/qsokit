"""W4-specific calibration of the stacked-unWISE aperture operator.

Conventions, kept separate:
- unit: unWISE full-depth coadd pixels are Vega nanomaggies (header MAGZP =
  22.5), so a net aperture sum ``net`` is m_Vega = 22.5 - 2.5 log10(net).
- zero point: Vega mag -> Jy with the run's catalogue convention
  F0 = WISE_FLAT_FNU_JY (8.363 Jy for W4), the same F0 as the AllWISE
  reference fluxes and all SED photometry of the run.
- throughput: the production stack operator (60-px integer-pixel stamp,
  16.5" aperture, 3-sigma-clipped mean sky in 50-70") collects only part of
  a point source on these coadds. The AllWISE Atlas aperture correction
  (0.616 mag) was derived on matched-filter Atlas images and does not apply.
  C_ap = median over the frozen TRAIN AllWISE references of
  F_AllWISE(profile fit) / (F0 * net * 1e-9), same operator on single
  stamps; HELDOUT references test transfer; sigma(C_ap) is a bootstrap
  shared systematic.
- colour / effective wavelength: not applied (as everywhere in the run); the
  W4 red-source term (several to ~10 %) is common to AllWISE and the stacks
  and is carried as a stated systematic.

The stack CSV flux (legacy operator: Atlas correction and WISE_VEGA_ZP_JY)
is linear in ``net``; ``factor_on_stack_csv`` converts it exactly:
  F = net*1e-9*F0*C_ap = F_csv * F0 * C_ap / (ZP_iso * 10^(0.4*0.616)).
Each band is calibrated ONLY by its own reference block (W3 refs -> W3, W4
refs -> W4); no factor crosses bands. Production use goes through the
per-band acceptance records (``accept_band`` / ``load_band_cal``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from qsokit.constants import (
    UNWISE_VEGA_MAGZP,
    WISE_AP_CORR_MAG,
    WISE_FLAT_FNU_JY,
    WISE_VEGA_ZP_JY,
)
from qsokit.errors import ContractError

KIND = "w4_stack_aperture_cal_v1"
BAND_INDEX = {"w3": 2, "w4": 3}
N_BOOT = 1000
SEED = 20260924
TOL_OVERALL = 0.02
TOL_BIN = 0.05
MIN_BIN_N = 30


def net_to_jy(net_nmgy, band: str) -> np.ndarray:
    """Vega nanomaggies (MAGZP 22.5) -> Jy with the catalogue F0; no throughput."""
    if UNWISE_VEGA_MAGZP != 22.5:
        raise ContractError("unWISE Vega MAGZP must be 22.5 nanomaggies")
    return (
        np.asarray(net_nmgy, dtype=float)
        * 1e-9
        * float(WISE_FLAT_FNU_JY[BAND_INDEX[band]])
    )


def csv_flux_per_net_jy(band: str) -> float:
    """Jy per net nMgy that the legacy stack CSV operator applies."""
    return 1e-9 * float(WISE_VEGA_ZP_JY[band]) * 10.0 ** (0.4 * WISE_AP_CORR_MAG[band])


def factor_on_stack_csv(c_ap: float, band: str = "w4") -> float:
    """Multiply a stack-CSV flux (and its errors) by this to get F0*C_ap*net."""
    return float(net_to_jy(1.0, band)) * float(c_ap) / csv_flux_per_net_jy(band)


def fit_c_ap(aw_fnu_jy, net_nmgy, band: str, *, n_boot: int = N_BOOT, seed: int = SEED):
    """(C_ap, sigma_C) = median(F_AllWISE / F0 net) and its bootstrap std."""
    ratio = np.asarray(aw_fnu_jy, float) / net_to_jy(net_nmgy, band)
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if ratio.size < 20:
        raise ContractError(f"too few references to fit C_ap ({ratio.size})")
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(ratio, size=(int(n_boot), ratio.size)), axis=1)
    return float(np.median(ratio)), float(np.std(boot, ddof=1)), int(ratio.size)


def heldout_residuals(aw_fnu_jy, net_nmgy, c_ap: float, band: str) -> np.ndarray:
    """r = C_ap * F0 * net / F_AllWISE - 1."""
    return c_ap * net_to_jy(net_nmgy, band) / np.asarray(aw_fnu_jy, float) - 1.0


def bin_tests(frame, r, *, tol_overall=TOL_OVERALL, tol_bin=TOL_BIN) -> dict:
    """Median-residual transfer tests on HELDOUT (predeclared bins)."""
    import pandas as pd

    d = frame.assign(r=np.asarray(r, float))
    d = d[np.isfinite(d["r"])]
    out = {"n": int(len(d)), "median_r": float(np.median(d["r"]))}
    out["T1_pass"] = bool(abs(out["median_r"]) <= tol_overall)
    bins = {}
    specs = []
    if "aw_snr" in d:
        specs.append(("aw_snr_tertile", pd.qcut(d["aw_snr"], 3, labels=False)))
    if "abs_beta" in d:
        specs.append(
            ("abs_beta", pd.cut(d["abs_beta"], [0, 20, 42, 90.1], right=False))
        )
    if "nobs" in d:
        specs.append(("coverage", pd.cut(d["nobs"], [0, 15, 23, np.inf], right=False)))
    if {"aw_w3", "aw_w4"} <= set(d.columns):
        col = -2.5 * np.log10(d["aw_w4"] / d["aw_w3"])
        specs.append(("w3_w4_colour_tertile", pd.qcut(col, 3, labels=False)))
    if "survey" in d:
        specs.append(("survey", d["survey"]))
    ok = True
    for name, key in specs:
        rec = {}
        for label, grp in d.groupby(key, observed=True):
            if len(grp) < MIN_BIN_N:
                rec[str(label)] = {
                    "n": int(len(grp)),
                    "median_r": None,
                    "tested": False,
                }
                continue
            med = float(np.median(grp["r"]))
            passed = abs(med) <= tol_bin
            ok &= passed
            rec[str(label)] = {"n": int(len(grp)), "median_r": med, "pass": passed}
        bins[name] = rec
    out["bins"] = bins
    out["T2_pass"] = bool(ok)
    return out


def record_sha(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "record_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, default=str).encode()
    ).hexdigest()


def load_w4_stack_cal(path: Path) -> dict:
    """Verified calibration record; refuses a record whose tests failed."""
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"W4 stack aperture calibration record missing: {path}")
    rec = json.loads(path.read_text())
    if rec.get("kind") != KIND or rec.get("record_sha256") != record_sha(rec):
        raise ContractError(f"{path}: kind/hash mismatch")
    w4 = rec["bands"]["w4"]
    if not (w4["heldout"]["T1_pass"] and w4["heldout"]["T2_pass"]):
        raise ContractError("W4 stack aperture calibration failed its held-out tests")
    return rec


# ---------------------------------------------------------------------------
# Per-band acceptance (production gate). W3 and W4 are accepted separately from
# the SAME measured reference record; nothing is transferred between bands.
ACCEPT_KIND = "stack_aperture_band_acceptance_v1"
TOL_BIN_BAND = {"w3": 0.03, "w4": 0.05}  # frozen protocol T2 tolerances


def acceptance_path(cal_dir: Path, band: str) -> Path:
    return Path(cal_dir) / f"stack_aperture_accept_{band}.json"


def operator_fingerprint(*, stamp_px: int) -> dict:
    """Constants that define the stack operator + CSV conversion. A record made
    under different constants is stale and is refused."""
    from qsokit.constants import (
        UNWISE_PIXSCALE,
        WISE_ANNULUS_ARCSEC,
        WISE_AP_ARCSEC,
    )

    return {
        "pixscale": UNWISE_PIXSCALE,
        "stamp_px": int(stamp_px),
        "aperture_arcsec": dict(WISE_AP_ARCSEC),
        "annulus_arcsec": list(WISE_ANNULUS_ARCSEC),
        "csv_ap_corr_mag": dict(WISE_AP_CORR_MAG),
        "csv_zero_point_jy": dict(WISE_VEGA_ZP_JY),
        "catalogue_zero_point_jy": [float(x) for x in WISE_FLAT_FNU_JY],
        "unwise_magzp": UNWISE_VEGA_MAGZP,
    }


def accept_band(
    parent: dict,
    parent_file_sha256: str,
    per_ref,
    band: str,
    *,
    unit_header: dict,
    normalization: dict,
    stamp_px: int,
) -> dict:
    """Re-evaluate one band of an existing reference record (no remeasurement):
    TRAIN refit must reproduce the record, HELDOUT tested with the band's own
    protocol tolerance, unit header and reference normalization verified."""
    import numpy as _np

    brec = parent["bands"][band]
    m = per_ref[per_ref["band_op"] == band]
    good = m["stamp_ok"].astype(bool) & (m["net_nmgy"] > 0)
    train = m[good & (m["split"] == "TRAIN")]
    held = m[good & (m["split"] == "HELDOUT")]
    c_ap, s_c, n = fit_c_ap(train["aw_fnu_jy"], train["net_nmgy"], band)
    reproduced = bool(
        _np.isclose(c_ap, brec["C_ap"], rtol=1e-12) and n == brec["n_train_fit"]
    )
    r = heldout_residuals(held["aw_fnu_jy"], held["net_nmgy"], c_ap, band)
    tests = bin_tests(held, r, tol_bin=TOL_BIN_BAND[band])
    unit_ok = float(unit_header.get("MAGZP", _np.nan)) == UNWISE_VEGA_MAGZP
    norm_ok = bool(normalization.get("max_rel_diff", _np.inf) <= 1e-6)
    rec = {
        "kind": ACCEPT_KIND,
        "band": band,
        "parent_record_sha256": parent["record_sha256"],
        "parent_file_sha256": parent_file_sha256,
        "per_ref_sha256": parent["per_ref_sha256"],
        "operator_fingerprint": operator_fingerprint(stamp_px=stamp_px),
        "unit_header": unit_header,
        "unit_ok": bool(unit_ok),
        "reference_normalization": normalization,
        "normalization_ok": norm_ok,
        "C_ap": c_ap,
        "C_ap_mag": float(2.5 * _np.log10(c_ap)),
        "sigma_C_ap_shared_systematic": s_c,
        "factor_on_stack_csv": factor_on_stack_csv(c_ap, band),
        "n_train_fit": n,
        "train_refit_reproduces_record": reproduced,
        "heldout": tests,
        "tolerances": {"overall": TOL_OVERALL, "bin": TOL_BIN_BAND[band]},
        "stack_check_heldout": brec["stack_check_heldout"],
        "caveats": [
            "bright AllWISE-reference transfer (correlated WISE data), not an "
            "independent absolute calibration",
            "not a proof for faint, noise-dominated median stacks",
            "colour / effective-wavelength terms not applied (shared systematic)",
            "sigma_C_ap is a shared systematic of the calibrated stack, never "
            "added to per-source or per-bin statistical errors",
        ],
    }
    rec["accepted"] = bool(
        reproduced and unit_ok and norm_ok and tests["T1_pass"] and tests["T2_pass"]
    )
    rec["record_sha256"] = record_sha(rec)
    return rec


def load_band_cal(
    cal_dir: Path,
    band: str,
    *,
    stamp_px: int,
    pinned_sha256: str | None = None,
) -> dict:
    """Verified, accepted, current-operator calibration of ONE band.

    Refuses: missing/edited records, a parent record whose file hash changed,
    a record made under different operator constants (stale), a failed
    acceptance, or a record other than the one pinned in the run contract.
    """
    cal_dir = Path(cal_dir)
    path = acceptance_path(cal_dir, band)
    if not path.is_file():
        raise ContractError(f"{band} stack calibration acceptance missing: {path}")
    rec = json.loads(path.read_text())
    if rec.get("kind") != ACCEPT_KIND or rec.get("band") != band:
        raise ContractError(f"{path}: kind/band mismatch")
    if rec.get("record_sha256") != record_sha(rec):
        raise ContractError(f"{path}: record hash mismatch")
    parent = cal_dir / "stack_aperture_cal.json"
    from qsokit.hashing import file_sha256

    if not parent.is_file() or file_sha256(parent) != rec["parent_file_sha256"]:
        raise ContractError(f"{path}: parent reference record missing or changed")
    if rec["operator_fingerprint"] != json.loads(
        json.dumps(operator_fingerprint(stamp_px=stamp_px))
    ):
        raise ContractError(f"{path}: stale (stack operator constants changed)")
    if not rec.get("accepted"):
        raise ContractError(f"{band} stack calibration not accepted")
    if pinned_sha256 is not None and rec["record_sha256"] != pinned_sha256:
        raise ContractError(f"{band} stack calibration differs from the run pin")
    return rec
