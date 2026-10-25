"""Forced W3/W4 photometry on unWISE allwise full-depth tiles (measurement contract).

Per parent SourceId and band this measures the target PSF flux with the
target + LS DR9 blend partners (all LS sources within 0.5 FWHM, fitted as
separate components) + W1-SNR>=5 LS neighbours (0.5 FWHM .. 60") + constant
sky, keeps the full covariance (marginal sigma) and classifies the band with
``qsokit.sed.censoring`` (k = 3, user-confirmed):
detection / upper_limit / blend_upper / no_coverage / invalid.

Conventions (tractor/legacypipe): pixels = img-m (Vega nanomaggies, ZP 22.5);
weight = invvar-m, zero where n-m == 0; W4 invvar x 0.25; fluxes reported in
Jy via the Vega->AB offsets 5.174 / 6.620.

Errors: sigma_raw = marginal sigma from the weighted least squares; a per-
tile, per-band blank-sky calibration (forced fits at blank positions with the
same neighbour model) gives s_tile = max(1, 1.4826 * MAD(pull)); the reported
sigma = s_tile * sigma_raw. Errors are never shrunk below sigma_raw.

PSF rotation code below is adapted from legacysurvey/unwise_psf
(Copyright 2016-2019 Aaron Meisner, Eddie Schlafly, Dustin Lang; BSD 3-clause)
with the astrometry.net ecliptic helpers replaced by numpy (J2000 obliquity).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates, spline_filter

from qsokit.sed import censoring as C

PIX_ARCSEC = 2.75
FWHM_ARCSEC = {3: 6.5, 4: 12.0}
FIT_RADIUS_ARCSEC = {3: 20.0, 4: 45.0}
NEIGHBOUR_RADIUS_ARCSEC = 60.0
TARGET_MATCH_ARCSEC = 1.5
DUPLICATE_ARCSEC = 0.05
STAMP_HALF = 30  # 61 x 61 px
VEGA_TO_AB = {3: 5.174, 4: 6.620}
JY_PER_AB_NMGY = 3.631e-6
W4_IVAR_FACTOR = 0.25
N_BLANK = 60
MIN_FIT_PIXELS = 20
OBLIQUITY = np.radians(23.4392911)
CODE_VERSION = "w34_forced_v1_20260923"


# ------------------------------------------------------------ unwise_psf port
def _radec_to_ecl(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    x, y, z = np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)
    ye = y * np.cos(OBLIQUITY) + z * np.sin(OBLIQUITY)
    ze = -y * np.sin(OBLIQUITY) + z * np.cos(OBLIQUITY)
    return np.degrees(np.arctan2(ye, x)) % 360, np.degrees(np.arcsin(ze))


def _ecl_to_radec(lam, beta):
    lam, beta = np.radians(lam), np.radians(beta)
    x, ye, ze = np.cos(beta) * np.cos(lam), np.cos(beta) * np.sin(lam), np.sin(beta)
    y = ye * np.cos(OBLIQUITY) - ze * np.sin(OBLIQUITY)
    z = ye * np.sin(OBLIQUITY) + ze * np.cos(OBLIQUITY)
    return np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arcsin(z))


def _ad2xy_tan(ra, dec, ra0, dec0, scale):
    a = np.cos(dec) * np.cos(ra - ra0)
    f = scale / (np.sin(dec0) * np.sin(dec) + a * np.cos(dec0))
    return -f * np.cos(dec) * np.sin(ra - ra0), f * (
        np.cos(dec0) * np.sin(dec) - a * np.sin(dec0)
    )


def _dtheta_diff_spike(beta):
    sz = 1016.0 * 2.754 / 3600.0
    dtheta = 2.0 * np.pi * (sz / (360.0 * np.cos(np.radians(beta))))
    return np.degrees(np.minimum(dtheta, np.pi / 2.0))


def _pos_angle_ecliptic(ra, dec):
    lam, beta = _radec_to_ecl(ra, dec)
    ra_t, dec_t = _ecl_to_radec(lam, beta + 10 * 2.75 / 3600.0)
    r = np.pi / 180.0
    scale = 3600.0 / r / 2.75
    xt, yt = _ad2xy_tan(ra_t * r, dec_t * r, ra * r, dec * r, scale)
    return np.degrees(np.arctan2(-xt, yt))


def _rotate_using_convolution(model, fconv, oversample=2):
    from numpy import fft

    ntheta = 4 * model.shape[0] * oversample
    nrad = model.shape[0] * oversample
    szo2 = model.shape[0] // 2
    rr = np.linspace(-5, szo2 * np.sqrt(2), nrad)
    tt = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    xx = rr[:, None] * np.cos(tt[None, :]) + szo2
    yy = rr[:, None] * np.sin(tt[None, :]) + szo2
    polar = fft.rfft(
        map_coordinates(
            model, [xx, yy], order=4, mode="nearest", output=np.dtype("f4")
        ),
        axis=1,
    )
    polar = fft.irfft(polar * fconv, axis=1)
    xo, yo = np.mgrid[-szo2 : szo2 + 1, -szo2 : szo2 + 1]
    ro = np.interp(np.hypot(xo, yo), rr, np.arange(len(rr)).astype("f4"))
    to = np.interp(
        np.arctan2(yo, xo) % (2 * np.pi), tt, np.arange(len(tt)).astype("f4")
    )
    return map_coordinates(polar, [ro, to], order=4, mode="wrap", output=np.dtype("f4"))


def unwise_model_psf(
    band: int, tile_ra: float, tile_dec: float, psf_dir: Path
) -> np.ndarray:
    """unwise_psf model rotated/broadened for the tile centre; W4 oversampled 2x (Lanczos3)."""
    model = np.asarray(
        fits.getdata(Path(psf_dir) / f"psf_model_w{band}.fits"), dtype=float
    )
    model = (model + model[::-1, ::-1]) / 2.0
    pa = _pos_angle_ecliptic(tile_ra, tile_dec) % 360.0
    _, beta = _radec_to_ecl(tile_ra, tile_dec)
    dpa = _dtheta_diff_spike(beta)
    ntheta = 4 * model.shape[0] * 2
    from numpy import fft

    freq = fft.rfftfreq(ntheta)
    p1 = np.exp(-2j * np.pi * (((-pa) % 360) * ntheta / 360.0) * freq)
    p2 = np.exp(-2j * np.pi * (((-pa + 180) % 360) * ntheta / 360.0) * freq)
    kern = (p1 + p2) / 2 * np.sinc(2 * freq * dpa * ntheta / 360.0 / 2)
    psf = np.asarray(_rotate_using_convolution(model, kern), dtype=float)
    if band == 4:
        psf = lanczos3_upsample2(psf)
    return psf / psf.sum()


def lanczos3_upsample2(psf: np.ndarray) -> np.ndarray:
    def kern(x):
        out = np.sinc(x) * np.sinc(x / 3.0)
        out[np.abs(x) >= 3] = 0.0
        return out

    n = psf.shape[0]
    w = kern(np.arange(0.0, n - 0.51, 0.5)[:, None] - np.arange(n)[None, :])
    return w @ psf @ w.T


# ---------------------------------------------------------------- fitting
class _FilteredPSF:
    """A PSF with its cubic B-spline coefficients computed once.

    ``map_coordinates(order=3, mode="constant")`` runs this same
    ``spline_filter`` (constant mode has no pre-padding) on every call, so
    rendering from the stored coefficients with ``prefilter=False`` gives
    bitwise identical stamps.
    """

    def __init__(self, psf) -> None:
        self.psf = np.asarray(psf)
        self.coef = spline_filter(self.psf, 3, output=np.float64, mode="constant")

    def matches(self, psf) -> bool:
        return psf is self.psf or (
            isinstance(psf, np.ndarray)
            and psf.dtype == self.psf.dtype
            and np.array_equal(psf, self.psf)
        )


def _filtered(psf) -> _FilteredPSF:
    return psf if isinstance(psf, _FilteredPSF) else _FilteredPSF(psf)


def _render(fp: _FilteredPSF, x: float, y: float, shape) -> np.ndarray:
    c = (fp.psf.shape[0] - 1) / 2.0
    yy, xx = np.indices(shape, dtype=float)
    return map_coordinates(
        fp.coef,
        [c + (yy - y), c + (xx - x)],
        output=fp.psf.dtype,
        order=3,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )


def render(psf: np.ndarray, x: float, y: float, shape) -> np.ndarray:
    return _render(_FilteredPSF(psf), x, y, shape)


def solve(img, iv, cols, mask):
    a = np.stack([c[mask] for c in cols], axis=1)
    w = iv[mask]
    ata = a.T @ (a * w[:, None])
    cov = np.linalg.pinv(ata)
    p = cov @ (a.T @ (img[mask] * w))
    return p, cov


@dataclass
class Stamp:
    img: np.ndarray
    iv: np.ndarray
    x: float  # target position in stamp pixels
    y: float
    wcs: WCS  # full-tile WCS
    x0: int
    y0: int


def cut_stamp(img, iv, wcs, ra, dec) -> Stamp | None:
    x, y = (float(v) for v in wcs.all_world2pix(ra, dec, 0))
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    xi, yi = int(round(x)), int(round(y))
    n = 2 * STAMP_HALF + 1
    s_img = np.zeros((n, n))
    s_iv = np.zeros((n, n))
    ys0, xs0 = yi - STAMP_HALF, xi - STAMP_HALF
    ya, yb = max(0, ys0), min(img.shape[0], ys0 + n)
    xa, xb = max(0, xs0), min(img.shape[1], xs0 + n)
    if ya >= yb or xa >= xb:
        return None
    s_img[ya - ys0 : yb - ys0, xa - xs0 : xb - xs0] = img[ya:yb, xa:xb]
    s_iv[ya - ys0 : yb - ys0, xa - xs0 : xb - xs0] = iv[ya:yb, xa:xb]
    return Stamp(s_img, s_iv, x - xs0, y - ys0, wcs, xs0, ys0)


def measure_stamp(st: Stamp, band: int, psf: np.ndarray, partners, far) -> dict:
    """Split + blend fits for one target. partners/far: arrays of (x, y) in stamp px."""
    yy, xx = np.indices(st.img.shape, dtype=float)
    mask = (np.hypot(xx - st.x, yy - st.y) * PIX_ARCSEC <= FIT_RADIUS_ARCSEC[band]) & (
        st.iv > 0
    )
    ic = (int(round(st.y)), int(round(st.x)))
    if (
        not (0 <= ic[0] < st.iv.shape[0] and 0 <= ic[1] < st.iv.shape[1])
        or st.iv[ic] <= 0
        or mask.sum() <= MIN_FIT_PIXELS
    ):
        return {"coverage": False}
    fp = _filtered(psf)
    tcol = [_render(fp, st.x, st.y, st.img.shape), np.ones(st.img.shape)]
    fcols = [_render(fp, px, py, st.img.shape) for px, py in far]
    pb, cb = solve(st.img, st.iv, tcol + fcols, mask)
    ccols = [_render(fp, px, py, st.img.shape) for px, py in partners]
    ps, cs = solve(st.img, st.iv, tcol + ccols + fcols, mask)
    sd = np.sqrt(np.clip(np.diag(cs), 0, None))
    rho = [
        cs[0, 2 + k] / (sd[0] * sd[2 + k])
        for k in range(len(ccols))
        if sd[0] > 0 and sd[2 + k] > 0
    ]
    return {
        "coverage": True,
        "blend_flux": pb[0],
        "blend_sigma": float(np.sqrt(max(cb[0, 0], 0))),
        "split_flux": ps[0],
        "split_sigma": float(sd[0]),
        "max_abs_rho": float(np.max(np.abs(rho))) if rho else np.nan,
        "n_partner": len(ccols),
        "n_far": len(fcols),
        "n_fit_pix": int(mask.sum()),
    }


def _world2pix(wcs, ra, dec) -> tuple[np.ndarray, np.ndarray]:
    """Tile pixel coordinates. The same input array gives the same output, so
    callers convert a fixed source list once and subtract each stamp origin."""
    x, y = wcs.all_world2pix(np.asarray(ra, float), np.asarray(dec, float), 0)
    return np.asarray(x), np.asarray(y)


def _xy(wcs, st: Stamp, ra, dec):
    x, y = _world2pix(wcs, ra, dec)
    return x - st.x0, y - st.y0


def load_tile_band(tile_dir: Path, tile: str, band: int, return_n: bool = False):
    base = Path(tile_dir) / f"unwise-{tile}-w{band}-"
    with fits.open(str(base) + "img-m.fits") as h:
        img = np.asarray(h[0].data, dtype=float)
        wcs = WCS(h[0].header)
    iv = np.asarray(fits.getdata(str(base) + "invvar-m.fits.gz"), dtype=float)
    n = fits.getdata(str(base) + "n-m.fits.gz")
    iv = np.where((n > 0) & np.isfinite(img) & np.isfinite(iv), iv, 0.0)
    if band == 4:
        iv = iv * W4_IVAR_FACTOR
    if return_n:
        return img, iv, wcs, n
    return img, iv, wcs


def blank_sigma_scale(
    img, iv, wcs, band, psf, outer: pd.DataFrame, parents: pd.DataFrame, rng
) -> tuple[float, int]:
    """s_tile = max(1, 1.4826 MAD(flux/sigma)) from forced fits at blank positions."""
    ny, nx = img.shape
    sx, sy = (
        wcs.all_world2pix(outer.ra.values, outer.dec.values, 0)
        if len(outer)
        else (np.empty(0), np.empty(0))
    )
    px, py = wcs.all_world2pix(parents.ra.values, parents.dec.values, 0)
    fw = FWHM_ARCSEC[band] / PIX_ARCSEC
    fp = None
    outer_xy = None
    pulls = []
    for _ in range(20 * N_BLANK):
        x, y = (
            rng.uniform(STAMP_HALF, nx - STAMP_HALF - 1),
            rng.uniform(STAMP_HALF, ny - STAMP_HALF - 1),
        )
        if (np.hypot(sx - x, sy - y) < fw).any() or (
            np.hypot(px - x, py - y) < fw
        ).any():
            continue
        ra, dec = (float(v) for v in wcs.all_pix2world(x, y, 0))
        st = cut_stamp(img, iv, wcs, ra, dec)
        if st is None:
            continue
        if outer_xy is None:
            outer_xy = _world2pix(wcs, outer.ra.values, outer.dec.values)
        oxs, oys = outer_xy[0] - st.x0, outer_xy[1] - st.y0
        r = np.hypot(oxs - st.x, oys - st.y) * PIX_ARCSEC
        far = list(
            zip(
                oxs[(r >= 0.5 * FWHM_ARCSEC[band]) & (r <= NEIGHBOUR_RADIUS_ARCSEC)],
                oys[(r >= 0.5 * FWHM_ARCSEC[band]) & (r <= NEIGHBOUR_RADIUS_ARCSEC)],
            )
        )
        if fp is None:
            fp = _FilteredPSF(psf)
        m = measure_stamp(st, band, fp, [], far)
        if m.get("coverage") and m["blend_sigma"] > 0:
            pulls.append(m["blend_flux"] / m["blend_sigma"])
        if len(pulls) >= N_BLANK:
            break
    if len(pulls) < 10:
        return 1.0, len(pulls)
    p = np.asarray(pulls)
    return max(1.0, float(1.4826 * np.median(np.abs(p - np.median(p))))), len(pulls)


def measure_tile(
    tile: str,
    tile_dir: Path,
    parents: pd.DataFrame,
    neighbours: pd.DataFrame,
    psf_for,
    seed: int = 0,
    bands: tuple[int, ...] = (3, 4),
) -> pd.DataFrame:
    """All parents of one tile, per band in ``bands``. One row per SourceId x band.

    Bands are independent (per-band RNG ``seed + band``), so measuring W3 and W4
    in separate calls gives the same rows as one joint call.

    ``psf_for(band, abs_beta, nobs) -> (psf, psf_id)`` picks the PSF (W3: tile
    model; W4: empirical core of the sky/coverage cell).
    """
    outer = neighbours[neighbours["set"] == "outer"]
    allsrc = neighbours.drop_duplicates("ls_id")
    filtered: dict[str, _FilteredPSF] = {}
    rows = []
    for band in bands:
        base_ok = all(
            (Path(tile_dir) / f"unwise-{tile}-w{band}-{k}").is_file()
            for k in ("img-m.fits", "invvar-m.fits.gz", "n-m.fits.gz")
        )
        if not base_ok:
            for r in parents.itertuples():
                rows.append(
                    {
                        "source_id": r.source_id,
                        "band": f"wise_w{band}",
                        "status": C.NO_COVERAGE,
                        "tile": tile,
                        "reason": "tile_missing",
                    }
                )
            continue
        img, iv, wcs, nmap = load_tile_band(tile_dir, tile, band, return_n=True)
        rng = np.random.default_rng(seed + band)
        cra, cdec = (
            float(v) for v in wcs.all_pix2world(img.shape[1] / 2, img.shape[0] / 2, 0)
        )
        tile_beta = float(abs(_radec_to_ecl(cra, cdec)[1]))
        blank_psf, _ = psf_for(
            band,
            tile_beta,
            float(np.median(nmap[nmap > 0])) if (nmap > 0).any() else 0.0,
        )
        s_tile, n_blank = blank_sigma_scale(
            img, iv, wcs, band, blank_psf, outer, parents, rng
        )
        f_jy = 10 ** (-VEGA_TO_AB[band] / 2.5) * JY_PER_AB_NMGY
        half = 0.5 * FWHM_ARCSEC[band]
        is_outer = np.isin(allsrc.ls_id.values, outer.ls_id.values)
        all_xy = None
        for r in parents.itertuples():
            base = {
                "source_id": r.source_id,
                "band": f"wise_w{band}",
                "tile": tile,
                "sigma_scale_tile": s_tile,
                "n_blank": n_blank,
                "threshold_nsigma": C.W34_DETECT_NSIGMA,
                "method": CODE_VERSION,
            }
            d_all = (
                np.hypot(
                    (allsrc.ra.values - r.ra) * np.cos(np.radians(r.dec)),
                    allsrc.dec.values - r.dec,
                )
                * 3600
            )
            tgt = int(np.argmin(d_all)) if len(d_all) else -1
            has_tgt = tgt >= 0 and d_all[tgt] <= TARGET_MATCH_ARCSEC
            tra, tdec = (
                (allsrc.ra.values[tgt], allsrc.dec.values[tgt])
                if has_tgt
                else (r.ra, r.dec)
            )
            st = cut_stamp(img, iv, wcs, tra, tdec)
            if st is None:
                rows.append({**base, "status": C.NO_COVERAGE, "reason": "outside_tile"})
                continue
            d = (
                np.hypot(
                    (allsrc.ra.values - tra) * np.cos(np.radians(tdec)),
                    allsrc.dec.values - tdec,
                )
                * 3600
            )
            others = (d > DUPLICATE_ARCSEC) & ~((np.arange(len(d)) == tgt) & has_tgt)
            if all_xy is None:
                all_xy = _world2pix(wcs, allsrc.ra.values, allsrc.dec.values)
            ax, ay = all_xy[0] - st.x0, all_xy[1] - st.y0
            close = others & (d < half)
            far = others & is_outer & (d >= half) & (d <= NEIGHBOUR_RADIUS_ARCSEC)
            ic = (int(round(st.y0 + st.y)), int(round(st.x0 + st.x)))
            nobs = (
                float(nmap[ic])
                if 0 <= ic[0] < nmap.shape[0] and 0 <= ic[1] < nmap.shape[1]
                else 0.0
            )
            psf, psf_id = psf_for(band, float(abs(_radec_to_ecl(tra, tdec)[1])), nobs)
            base["psf"] = psf_id
            base["nobs"] = nobs
            fp = filtered.get(psf_id)
            if fp is None or not fp.matches(psf):
                fp = filtered[psf_id] = _FilteredPSF(psf)
            m = measure_stamp(
                st,
                band,
                fp,
                list(zip(ax[close], ay[close])),
                list(zip(ax[far], ay[far])),
            )
            w1 = allsrc.flux_w1.values
            w1_t = float(w1[tgt]) if has_tgt else np.nan
            base["min_partner_sep_arcsec"] = (
                float(d[close].min()) if close.any() else np.nan
            )
            base["partner_w1_ratio_max"] = (
                float(np.nanmax(w1[close]) / w1_t)
                if close.any() and np.isfinite(w1_t) and w1_t > 0
                else np.nan
            )
            base["partner_types"] = (
                ",".join(sorted(set(map(str, allsrc["type"].values[close]))))
                if close.any() and "type" in allsrc
                else ""
            )
            if not m.get("coverage"):
                # a masked centre pixel inside a covered fit region is NOT absent coverage; still never an upper limit
                cy, cx = int(round(st.y)), int(round(st.x))
                fitr = (
                    np.hypot(
                        *np.meshgrid(
                            np.arange(st.iv.shape[1]) - st.x,
                            np.arange(st.iv.shape[0]) - st.y,
                        )
                    )
                    * PIX_ARCSEC
                    <= FIT_RADIUS_ARCSEC[band]
                )
                masked = (
                    0 <= cy < st.iv.shape[0]
                    and 0 <= cx < st.iv.shape[1]
                    and st.iv[cy, cx] <= 0
                    and int(((st.iv > 0) & fitr).sum()) > MIN_FIT_PIXELS
                )
                rows.append(
                    {
                        **base,
                        "status": C.NO_COVERAGE,
                        "reason": "centre_pixel_masked"
                        if masked
                        else "no_valid_pixels",
                    }
                )
                continue
            ident = C.blend_identifiable(
                m["max_abs_rho"], m["split_sigma"], m["blend_sigma"]
            )
            use_split = m["n_partner"] > 0 and ident
            flux = m["split_flux"] if use_split else m["blend_flux"]
            sig_raw = m["split_sigma"] if use_split else m["blend_sigma"]
            sig = s_tile * sig_raw
            status = C.classify(flux, sig, coverage=True, identifiable=ident)
            rows.append(
                {
                    **base,
                    "status": status,
                    "flux_jy": flux * f_jy,
                    "sigma_jy": sig * f_jy,
                    "sigma_raw_jy": sig_raw * f_jy,
                    "blend_flux_jy": m["blend_flux"] * f_jy,
                    "blend_sigma_jy": s_tile * m["blend_sigma"] * f_jy,
                    "split_flux_jy": m["split_flux"] * f_jy,
                    "split_sigma_jy": s_tile * m["split_sigma"] * f_jy,
                    "n_partner_within_half_fwhm": m["n_partner"],
                    "max_abs_rho": m["max_abs_rho"],
                    "n_far_neighbours": m["n_far"],
                    "n_fit_pix": m["n_fit_pix"],
                    "ls_target_id": int(allsrc.ls_id.values[tgt]) if has_tgt else -1,
                    "ls_target_sep_arcsec": float(d_all[tgt]) if has_tgt else np.nan,
                }
            )
    return pd.DataFrame(rows)
