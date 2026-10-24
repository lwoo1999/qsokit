"""Frozen numerical contracts for fir_stacking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from goldenutil import GoldenCase, same
from qsokit.fir.stacking import (
    BAND_INFO,
    SPIRE_PSF_REL,
    bootstrap_flux,
    collect_stamps,
    combine_stamps,
    combine_stamps_median,
    cut_stamp,
    gama_spire_map_scale,
    inverse_lbol_weights,
    load_spire_psf,
    measure_flux,
    measure_flux_pacs,
    measure_flux_spire,
    photometry_err_mjy,
    stamp_size_pix,
)

STAMP_ARCMIN = 5.0
NAN_MAX_FRAC = 0.5
ZERO_MAX_FRAC = 0.5


def _wcs(n: int = 80, scale_arcsec: float = 3.0) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    wcs.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    wcs.wcs.crval = [180.0, 0.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _gauss_psf(n: int = 21) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    c = n // 2
    return np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / 8.0)


def test_paper_kwargs_are_required():
    with pytest.raises(TypeError):
        stamp_size_pix("100um")
    data = np.ones((11, 11))
    coord = SkyCoord(180.0, 0.0, unit="deg")
    wcs = _wcs(11)
    with pytest.raises(TypeError):
        cut_stamp(coord, data, wcs, 5)
    with pytest.raises(TypeError):
        collect_stamps([180.0], [0.0], data, wcs, 5)
    stamps = np.ones((2, 5, 5))
    with pytest.raises(TypeError):
        bootstrap_flux(stamps, np.ones(2), "100um")
    with pytest.raises(TypeError):
        load_spire_psf("250um", (5, 5), 6.0)
    stacked = _gauss_psf()
    with pytest.raises(TypeError):
        measure_flux_spire(stacked, "250um")
    with pytest.raises(TypeError, match="psf_path"):
        bootstrap_flux(stamps, np.ones(2), "250um", n_boot=2)


def test_golden_stacking_matches():
    golden = GoldenCase("fir_stacking__stacking_matches", "")
    same(SPIRE_PSF_REL, golden("line_101_28"))
    for band in BAND_INFO:
        same(BAND_INFO[band], golden("line_103_34"))
        same(stamp_size_pix(band, stamp_arcmin=STAMP_ARCMIN), golden("line_104_66"))
    log_lbol = np.array([45.5, 46.0, np.nan])
    same(inverse_lbol_weights(log_lbol), golden("line_109_42"))
    rng = np.random.default_rng(7)
    stamps = rng.normal(size=(5, 9, 9))
    stamps[1, 2, 2] = np.nan
    weights = np.array([1.0, 0.4, 2.0, 0.2, 3.0])
    same(combine_stamps(stamps, weights), golden("line_115_43"))
    same(combine_stamps_median(stamps), golden("line_116_41"))
    image = np.zeros((41, 41))
    image[20, 20] = 1.5
    same(measure_flux_pacs(image, "100um"), golden("line_120_45"))
    psf = _gauss_psf(41)
    stacked = 2.5 * psf + 0.01
    same(measure_flux_spire(stacked, "350um", psf=psf), golden("line_125_8"))
    same(measure_flux(stacked, "250um", psf=psf), golden("line_129_8"))
    same(measure_flux(None, "100um"), golden("line_131_39"))
    row = {"err_bootstrap_mJy": "1.25", "err_map_mJy": "0.4", "err_mJy": "9"}
    same(photometry_err_mjy(row), golden("line_134_38"))
    for path, band, flag in (
        ("HATLAS_GAMA9_DR1_BACKSUB250.fits", "250um", True),
        ("HATLAS_GAMA9_DR2_BACKSUB250.fits", "250um", True),
        ("HATLAS_NGP_BACKSUB500.fits", "500um", True),
        ("HATLAS_GAMA9_DR1_BACKSUB100.fits", "100um", True),
        ("HATLAS_GAMA9_DR1_BACKSUB250.fits", "250um", False),
    ):
        same(
            gama_spire_map_scale(path, band, gama_spire_to_dr2=flag),
            golden("line_145_13"),
        )
    wcs = _wcs(90, 3.0)
    data = np.ones((90, 90))
    data[40:50, 40:50] = np.nan
    ra = np.array([180.0, 180.02, 181.5])
    dec = np.array([0.0, 0.01, 0.0])
    q_stamps, q_used = collect_stamps(
        ra, dec, data, wcs, 21, nan_max_frac=NAN_MAX_FRAC, zero_max_frac=ZERO_MAX_FRAC
    )
    same(q_stamps, golden("line_162_20"))
    same(q_used, golden("line_163_18"))
    coord = SkyCoord(ra[0], dec[0], unit="deg")
    same(
        cut_stamp(
            coord, data, wcs, 21, nan_max_frac=NAN_MAX_FRAC, zero_max_frac=ZERO_MAX_FRAC
        ),
        golden("line_174_8"),
    )
    boot = rng.normal(1.0, 0.2, (6, 21, 21))
    boot[:, 10, 10] += np.arange(6)
    w = np.linspace(0.5, 1.5, 6)
    same(bootstrap_flux(boot, w, "100um", n_boot=8, seed=3), golden("line_182_8"))
    golden.finish()


def test_golden_spire_psf_resample(tmp_path: Path):
    golden = GoldenCase("fir_stacking__spire_psf_resample", "", tmp_path=tmp_path)
    n = 15
    psf = _gauss_psf(n)
    hdr = fits.Header()
    hdr["CDELT1"] = -6.0 / 3600.0
    hdr["CDELT2"] = 6.0 / 3600.0
    path = tmp_path / "psf.fits"
    fits.PrimaryHDU(psf, header=hdr).writeto(path)
    same(load_spire_psf("250um", (11, 13), 8.0, path=path), golden("line_198_8"))
    golden.finish()
