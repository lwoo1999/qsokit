"""H-ATLAS stamp cutouts, inverse-Lbol stacks, PACS and SPIRE photometry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
from astropy.wcs import WCS

from qsokit.constants import (
    GAMA_DR1_SPIRE_TO_DR2,
    PACS_BG,
    PACS_EEF,
    PACS_R_AP,
)

SPIRE_PSF_REL = {
    "250um": "hatlas/PSF250_fromNeptune_wcs.fits",
    "350um": "hatlas/PSF350_fromNeptune_wcs.fits",
    "500um": "hatlas/PSF500_fromNeptune_wcs.fits",
}

BAND_INFO = {
    "100um": dict(pixscale=3.0, fwhm=11.4, kind="pacs"),
    "160um": dict(pixscale=4.0, fwhm=13.7, kind="pacs"),
    "250um": dict(pixscale=6.0, fwhm=18.1, kind="spire"),
    "350um": dict(pixscale=8.0, fwhm=25.2, kind="spire"),
    "500um": dict(pixscale=12.0, fwhm=36.3, kind="spire"),
}


def load_map(fits_path):
    """Return (data, wcs) from the first 2-D HDU, or (None, None)."""
    from astropy.io import fits

    path = Path(fits_path)
    if not path.exists():
        return None, None
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and getattr(hdu.data, "ndim", 0) >= 2:
                data = np.squeeze(hdu.data).astype(np.float64)
                return data, WCS(hdu.header, naxis=2)
    return None, None


def parse_gama_spire_to_dr2(value) -> bool:
    """Accept only JSON/Python booleans. Unknown values must not pick a scale."""
    if value is True or value is False:
        return value
    raise ValueError(f"unknown gama_spire_to_dr2={value!r}; expected true or false")


def is_gama_dr1_map(path) -> bool:
    """True only for GAMA DR1 filenames. Future GAMA DR2 must not inherit the scale."""
    name = Path(path).name.upper()
    return "GAMA" in name and "_DR1" in name


def gama_spire_map_scale(path, band: str, *, gama_spire_to_dr2) -> float:
    """DR1 GAMA SPIRE factor, or 1.0 for PACS, NGP, GAMA DR2, and switch-off."""
    enabled = parse_gama_spire_to_dr2(gama_spire_to_dr2)
    if not enabled or band not in GAMA_DR1_SPIRE_TO_DR2:
        return 1.0
    if not is_gama_dr1_map(path):
        return 1.0
    return float(GAMA_DR1_SPIRE_TO_DR2[band])


def apply_gama_spire_to_dr2(data, path, band: str, *, gama_spire_to_dr2):
    """In-memory scale of a loaded map. Never writes the FITS file."""
    scale = gama_spire_map_scale(path, band, gama_spire_to_dr2=gama_spire_to_dr2)
    if scale == 1.0:
        return data
    return np.asarray(data, dtype=float) * scale


def inverse_lbol_weights(log_lbol) -> np.ndarray:
    return 1.0 / np.power(10.0, np.asarray(log_lbol, dtype=float))


def stamp_size_pix(band: str, *, stamp_arcmin: float) -> int:
    pixscale = float(BAND_INFO[band]["pixscale"])
    n = int(round(float(stamp_arcmin) * 60.0 / pixscale))
    return n + 1 if n % 2 == 0 else n


def cut_stamp(
    coord,
    data,
    wcs: WCS,
    size_pix: int,
    *,
    nan_max_frac: float,
    zero_max_frac: float,
):
    try:
        cutout = Cutout2D(
            data,
            coord,
            (size_pix, size_pix),
            wcs=wcs,
            mode="partial",
            fill_value=np.nan,
        )
    except Exception:
        return None
    stamp = cutout.data
    if stamp.shape != (size_pix, size_pix):
        return None
    if np.sum(np.isnan(stamp)) > float(nan_max_frac) * stamp.size:
        return None
    if np.sum(stamp == 0) > float(zero_max_frac) * stamp.size:
        return None
    return stamp


def collect_stamps(
    ra,
    dec,
    data,
    wcs: WCS,
    size_pix: int,
    *,
    nan_max_frac: float,
    zero_max_frac: float,
):
    """Serial cutouts. Returns (stamps [N,s,s], used_idx)."""
    coords = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    stamps = []
    used = []
    for i, coord in enumerate(coords):
        stamp = cut_stamp(
            coord,
            data,
            wcs,
            size_pix,
            nan_max_frac=nan_max_frac,
            zero_max_frac=zero_max_frac,
        )
        if stamp is None:
            continue
        stamps.append(stamp)
        used.append(i)
    if not stamps:
        return np.empty((0, size_pix, size_pix)), np.array([], dtype=int)
    return np.asarray(stamps), np.asarray(used, dtype=int)


def combine_stamps(stamps, weights=None):
    """Inverse-Lbol (or equal) weighted mean over finite pixels. Axis 0 is source."""
    stamps = np.asarray(stamps, dtype=float)
    n = stamps.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,):
        raise ValueError(f"weights length {w.shape} != n_stamps {n}")
    valid = np.isfinite(stamps)
    w_img = w[:, None, None]
    num = np.sum(np.where(valid, stamps * w_img, 0.0), axis=0)
    den = np.sum(np.where(valid, w_img, 0.0), axis=0)
    out = np.full(stamps.shape[1:], np.nan, dtype=float)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def combine_stamps_median(stamps):
    """Unweighted per-pixel median over finite pixels. Axis 0 is source.

    Even member counts average the two middle pixels, matching np.nanmedian.
    Pixels with no finite member are NaN.
    """
    stamps = np.asarray(stamps, dtype=float)
    if stamps.ndim != 3:
        raise ValueError(f"stamps must be (n, ny, nx), got {stamps.shape}")
    med = np.ma.median(np.ma.masked_invalid(stamps), axis=0)
    return np.asarray(med.filled(np.nan), dtype=float)


def _radial_grid(shape, pixscale):
    ny, nx = shape
    cy, cx = ny // 2, nx // 2
    yy, xx = np.mgrid[0:ny, 0:nx]
    return np.hypot(xx - cx, yy - cy) * pixscale


def measure_flux_pacs(stacked, band: str) -> dict:
    pixscale = float(BAND_INFO[band]["pixscale"])
    r_ap = PACS_R_AP[band]
    r_bg_in, r_bg_out = PACS_BG
    eef = PACS_EEF[band]
    r = _radial_grid(stacked.shape, pixscale)
    in_ap = (r <= r_ap) & np.isfinite(stacked)
    in_bg = (r >= r_bg_in) & (r <= r_bg_out) & np.isfinite(stacked)
    bg = np.nanmedian(stacked[in_bg]) if in_bg.any() else 0.0
    raw = np.nansum(stacked[in_ap] - bg)
    n_ap = int(in_ap.sum())
    bg_rms = float(np.nanstd(stacked[in_bg])) if in_bg.any() else np.nan
    err = bg_rms * np.sqrt(n_ap) / eef if n_ap and np.isfinite(bg_rms) else np.nan
    return {
        "flux": raw / eef,
        "flux_err": err,
        "flux_raw": raw,
        "bg_per_pix": bg,
        "n_ap_pix": n_ap,
        "eef": eef,
        "method": "pacs_aperture",
    }


def _center_to_shape(arr, shape):
    """Crop or pad ``arr`` so its centre sits in ``shape``."""
    ny, nx = shape
    out = np.zeros((ny, nx), dtype=float)
    py, px = arr.shape
    src_y0 = max(0, py // 2 - ny // 2)
    src_x0 = max(0, px // 2 - nx // 2)
    dst_y0 = max(0, ny // 2 - py // 2)
    dst_x0 = max(0, nx // 2 - px // 2)
    hy = min(py - src_y0, ny - dst_y0)
    wx = min(px - src_x0, nx - dst_x0)
    out[dst_y0 : dst_y0 + hy, dst_x0 : dst_x0 + wx] = arr[
        src_y0 : src_y0 + hy, src_x0 : src_x0 + wx
    ]
    return out


def load_spire_psf(band: str, shape, pixscale_stack: float, *, path: Path):
    """Neptune PSF resampled to the stack pixel scale and peak-normalised."""
    from astropy.io import fits
    from scipy.ndimage import zoom

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"SPIRE PSF missing: {path}")
    with fits.open(path) as hdul:
        psf = np.asarray(hdul[0].data, dtype=float)
        hdr = hdul[0].header
    if "CDELT1" in hdr:
        pixscale_psf = abs(float(hdr["CDELT1"])) * 3600.0
    elif "CD1_1" in hdr:
        pixscale_psf = abs(float(hdr["CD1_1"])) * 3600.0
    else:
        pixscale_psf = 3600.0
    psf = np.nan_to_num(psf, nan=0.0)
    scale = pixscale_psf / float(pixscale_stack)
    resampled = zoom(psf, scale, order=1)
    if np.nansum(resampled) > 0:
        resampled *= np.nansum(psf) / np.nansum(resampled)
    peak = np.nanmax(resampled)
    if peak > 0:
        resampled = resampled / peak
    return _center_to_shape(resampled, shape)


def measure_flux_spire(
    stacked, band: str, *, psf=None, psf_path: Path | None = None
) -> dict:
    """SPIRE Jy/beam: fit A * PSF + C. Point-source flux is A (Jy)."""
    from scipy.optimize import curve_fit

    info = BAND_INFO[band]
    stacked = np.asarray(stacked, dtype=float)
    if psf is None:
        if psf_path is None:
            raise TypeError("psf_path is required when psf is not given")
        psf = load_spire_psf(band, stacked.shape, info["pixscale"], path=psf_path)
    else:
        psf = _center_to_shape(np.asarray(psf, dtype=float), stacked.shape)
        peak = np.nanmax(psf)
        if peak > 0:
            psf = psf / peak
    mask = np.isfinite(stacked) & np.isfinite(psf)
    data = stacked[mask].ravel()
    psfv = psf[mask].ravel()
    info_fwhm = float(info["fwhm"])
    failed = {
        "flux": np.nan,
        "flux_err": np.nan,
        "flux_peak": np.nan,
        "bg": np.nan,
        "fwhm_nominal": info_fwhm,
        "method": "spire_psf_fit",
        "success": False,
    }
    if data.size < 8:
        return failed

    def model(_x, amp, bg):
        return amp * psfv + bg

    try:
        popt, pcov = curve_fit(
            model,
            np.arange(data.size),
            data,
            p0=[float(np.nanmax(data)), 0.0],
            maxfev=20000,
        )
    except RuntimeError:
        return failed
    amp, bg = popt
    err = float(np.sqrt(pcov[0, 0])) if np.isfinite(pcov[0, 0]) else np.nan
    cy, cx = np.array(stacked.shape) // 2
    return {
        "flux": float(amp),
        "flux_err": err,
        "flux_peak": float(amp),
        "bg": float(bg),
        "peak_pixel": float(stacked[cy, cx]),
        "fwhm_nominal": info_fwhm,
        "method": "spire_psf_fit",
        "success": True,
    }


def measure_flux(stacked, band: str, *, psf=None, psf_path: Path | None = None) -> dict:
    if stacked is None:
        return {"flux": np.nan, "flux_err": np.nan, "method": "none"}
    if BAND_INFO[band]["kind"] == "spire":
        return measure_flux_spire(stacked, band, psf=psf, psf_path=psf_path)
    return measure_flux_pacs(stacked, band)


def bootstrap_flux(
    stamps,
    weights,
    band: str,
    *,
    n_boot: int,
    seed: int = 2,
    draws=None,
    estimator: str = "legacy",
    w_bol=None,
    psf_path: Path | None = None,
):
    """Source-list bootstrap. Returns (err in Jy, flux array in Jy).

    Legacy: per-draw inverse-Lbol weighted-mean stack, internal RNG seeded per
    band, error = std of the draw fluxes.

    Estimator "A"/"B": ``draws`` is a sequence of per-draw stamp-row index
    arrays shared across all bands of the bin (member-level draws mapped to
    this band's kept rows), the stack uses the estimator combine, and the
    error is 0.5 * (p84 - p16) of the draw fluxes.
    """
    stamps = np.asarray(stamps, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = stamps.shape[0]
    if n == 0 or (draws is None and n_boot <= 0):
        return np.nan, np.empty(0)
    psf = None
    if BAND_INFO[band]["kind"] == "spire":
        if psf_path is None:
            raise TypeError("psf_path is required for a SPIRE bootstrap")
        psf = load_spire_psf(
            band, stamps.shape[1:], BAND_INFO[band]["pixscale"], path=psf_path
        )
    if draws is None:
        rng = np.random.default_rng(seed)
        draw_list = [rng.integers(0, n, n) for _ in range(int(n_boot))]
    else:
        draw_list = [np.asarray(d, dtype=int) for d in draws]
    if estimator != "legacy":
        from qsokit.fir.estimators import stack_image
    fluxes = np.full(len(draw_list), np.nan)
    for i, idx in enumerate(draw_list):
        if estimator == "legacy":
            stacked = combine_stamps(stamps[idx], weights=weights[idx])
        else:
            if idx.size == 0:
                continue
            wb = None if w_bol is None else np.asarray(w_bol, dtype=float)[idx]
            stacked = stack_image(stamps[idx], estimator, w_bol=wb)
        fluxes[i] = measure_flux(stacked, band, psf=psf)["flux"]
    ok = fluxes[np.isfinite(fluxes)]
    if estimator == "legacy":
        err = float(np.std(ok, ddof=1)) if ok.size >= 2 else np.nan
    else:
        err = (
            float(0.5 * np.abs(np.diff(np.percentile(ok, [16, 84]))[0]))
            if ok.size >= 2
            else np.nan
        )
    return err, fluxes


def photometry_err_mjy(row: dict) -> float:
    """The MC error is the source bootstrap, not the single-stack RMS."""
    for key in ("err_bootstrap_mJy", "err_mJy"):
        raw = row.get(key, "nan")
        if raw in ("", "nan", "None", None):
            continue
        val = float(raw)
        if np.isfinite(val) and val > 0:
            return val
    return np.nan


def photometry_map_err_mjy(row: dict) -> float:
    """Nominal stack-fit weight, retained when bootstrap replaces err_mJy."""
    for key in ("err_map_mJy", "err_mJy"):
        raw = row.get(key, "nan")
        if raw in ("", "nan", "None", None):
            continue
        val = float(raw)
        if np.isfinite(val) and val > 0:
            return val
    return np.nan
