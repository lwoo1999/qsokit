"""Analytic and asset-based checks for the line-to-band photon conversion."""

import numpy as np
import pytest

from qsokit.constants import AB_FNU_JY, AB_NMGY_CGS, C_CM_S
from qsokit.errors import ContractError
from qsokit.sed.photon import (
    PhotonKernel,
    decam_grz_kernels,
    line_band_fnu_nmgy,
)


def rectangular_kernel(lo_um=0.60, hi_um=0.70, n=100001):
    lam = np.linspace(lo_um, hi_um, n)
    return PhotonKernel("rect", lam, np.ones(n), AB_FNU_JY)


def test_rectangular_line_at_center_matches_analytic():
    kernel = rectangular_kernel()
    z = 0.3
    lam0_um = 0.65
    rest_angstrom = lam0_um * 1e4 / (1 + z)
    flux = 2.5e-15
    expected = (
        flux
        * (lam0_um * 1e-4)
        / (C_CM_S * np.log(kernel.wavelength_um[-1] / kernel.wavelength_um[0]))
        / AB_NMGY_CGS
    )
    got = line_band_fnu_nmgy(flux, rest_angstrom, z, kernel)
    assert got == pytest.approx(expected, rel=1e-9)


def test_rectangular_line_off_center_scales_with_observed_wavelength():
    kernel = rectangular_kernel()
    z = 0.2
    flux = 1e-14
    denom = np.log(kernel.wavelength_um[-1] / kernel.wavelength_um[0])
    for lam0_um in (0.61, 0.65, 0.69):
        rest = lam0_um * 1e4 / (1 + z)
        expected = flux * (lam0_um * 1e-4) / (C_CM_S * denom) / AB_NMGY_CGS
        got = line_band_fnu_nmgy(flux, rest, z, kernel)
        assert got == pytest.approx(expected, rel=1e-9)


def test_narrow_gaussian_line_matches_photon_mean_fnu():
    kernel = rectangular_kernel()
    z = 0.3
    lam0_um = 0.65
    sigma_um = 1e-3
    flux = 3e-15
    lam = np.linspace(0.55, 0.75, 400001)
    lam_cm = lam * 1e-4
    sigma_cm = sigma_um * 1e-4
    flam = (
        flux
        / (np.sqrt(2 * np.pi) * sigma_cm)
        * np.exp(-0.5 * ((lam_cm - lam0_um * 1e-4) / sigma_cm) ** 2)
    )
    fnu_cgs = flam * lam_cm**2 / C_CM_S
    mean_nmgy = kernel.mean_fnu(lam, fnu_cgs) / AB_NMGY_CGS
    got = line_band_fnu_nmgy(flux, lam0_um * 1e4 / (1 + z), z, kernel)
    assert got == pytest.approx(mean_nmgy, rel=1e-5)


def test_line_outside_band_is_exactly_zero_and_edges_use_tabulated_response():
    kernel = rectangular_kernel()
    z = 0.3
    flux = 1e-14
    rest_center = 0.65e4 / (1 + z)
    below = line_band_fnu_nmgy(flux, 0.5999e4 / (1 + z), z, kernel)
    above = line_band_fnu_nmgy(flux, 0.7001e4 / (1 + z), z, kernel)
    assert below == 0.0
    assert above == 0.0
    denom = np.log(kernel.wavelength_um[-1] / kernel.wavelength_um[0])
    for lam_edge in (0.60, 0.70):
        expected = flux * (lam_edge * 1e-4) / (C_CM_S * denom) / AB_NMGY_CGS
        got = line_band_fnu_nmgy(flux, lam_edge * 1e4 / (1 + z), z, kernel)
        assert got == pytest.approx(expected, rel=1e-9)
    assert line_band_fnu_nmgy(0.0, rest_center, z, kernel) == 0.0


def test_decam_broad_lines_land_in_expected_bands():
    g, r, zband = decam_grz_kernels()
    redshift = 0.3
    ha = line_band_fnu_nmgy(1e-14, 6563.0, redshift, zband)
    hb = line_band_fnu_nmgy(1e-14, 4861.0, redshift, r)
    oiii = line_band_fnu_nmgy(1e-14, 5007.0, redshift, r)
    assert ha > 0.0
    assert hb > 0.0
    assert oiii > 0.0
    assert line_band_fnu_nmgy(1e-14, 6563.0, redshift, r) == 0.0
    assert line_band_fnu_nmgy(1e-14, 6563.0, redshift, g) == 0.0
    assert line_band_fnu_nmgy(1e-14, 4861.0, redshift, g) == 0.0
    assert line_band_fnu_nmgy(1e-14, 4861.0, redshift, zband) == 0.0
    doubled = line_band_fnu_nmgy(2e-14, 6563.0, redshift, zband)
    assert doubled == pytest.approx(2 * ha, rel=1e-12)


def test_broadcast_and_contract_errors():
    kernel = rectangular_kernel()
    flux = np.array([1e-14, 2e-14, 3e-14])
    z = np.array([0.2, 0.3, 0.4])
    got = line_band_fnu_nmgy(flux, 5000.0, z, kernel)
    assert got.shape == (3,)
    assert (got > 0).all()
    scalar = line_band_fnu_nmgy(1e-14, 5000.0, 0.2, kernel)
    assert scalar == got[0]
    with pytest.raises(ContractError, match="line flux"):
        line_band_fnu_nmgy(-1.0, 5000.0, 0.2, kernel)
    with pytest.raises(ContractError, match="line flux"):
        line_band_fnu_nmgy(np.nan, 5000.0, 0.2, kernel)
    with pytest.raises(ContractError, match="z must"):
        line_band_fnu_nmgy(1e-14, 5000.0, 0.0, kernel)
    with pytest.raises(ContractError, match="rest wavelength"):
        line_band_fnu_nmgy(1e-14, -1.0, 0.2, kernel)
