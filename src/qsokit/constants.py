"""Physical, literature and instrument constants.

Only values that do not depend on which paper uses them: unit conversions,
published calibrations, survey zero points and aperture corrections. Sample
cuts, redshift ranges, bin counts, bootstrap sizes and the cosmology choice
belong to the analysis repository and are passed in as arguments.

Tests freeze every value.
"""

from __future__ import annotations

import numpy as np

# Units.
C_CM_S = 2.99792458e10
CM_PER_MPC = 3.085677581e24
LSUN_TO_ERGS = 3.828e33
AB_FNU_JY = 3631.0
NMGY_TO_JY_AB = 3.631e-6  # optical AB nanomaggy only; never unWISE W1/W2

# Literature calibrations.
SFR_OII_CAL = 1.4e-41  # Msun/yr per erg/s; Kennicutt 1998
SFR_IR_CAL = 4.5e-44  # Msun/yr per erg/s
IMF_SALPETER_TO_KROUPA = 0.66
CALZETTI_RV = 4.05
KAPPA_850 = 0.077  # m²/kg
KORMENDY_HO_NORM = 0.49e9
KORMENDY_HO_SLOPE = 1.16
# Greene et al. 2020 Table 9, early types: log M_BH = 7.89 + 1.33 log(M_star/3e10)
GREENE_EARLY_MSTAR_NORM = 3.0e10
GREENE_EARLY_LOGMBH_PIVOT = 7.89
GREENE_EARLY_SLOPE = 1.33


def smc_av_to_physical(av_smc):
    """SMC fit parameter → physical A_V. npz['av'] is not A_V."""
    return np.log10(np.exp(-np.asarray(av_smc, dtype=float))) / 0.4


# Accretion-disk template amplitude → log L5100.
DISK_AMP_TO_L5100 = float(np.log10(0.89191642))


def calzetti_k(wavelength_micron: float, rv: float = CALZETTI_RV) -> float:
    """Calzetti et al. (2000) k(λ) for 0.12–2.2 μm."""
    wave = wavelength_micron
    if wave < 0.63:
        return 2.659 * (-2.156 + 1.509 / wave - 0.198 / wave**2 + 0.011 / wave**3) + rv
    return 2.659 * (-1.857 + 1.040 / wave) + rv


AOII_TO_AV = CALZETTI_RV / calzetti_k(0.3727)


def log_mstar_from_mbh(logmbh: float, *, bt_ratio: float) -> float:
    """Kormendy & Ho bulge mass, converted to total M_star with B/T.

    ``bt_ratio`` is M_bulge/M_star, so M_star = M_bulge / (B/T).
    """
    bt = float(bt_ratio)
    if not np.isfinite(bt) or bt <= 0.0 or bt > 1.0:
        raise ValueError(f"bt_ratio must be finite and 0 < B/T <= 1, got {bt_ratio}")
    mbh = 10.0 ** float(logmbh)
    m_bulge = 1.0e11 * (mbh / KORMENDY_HO_NORM) ** (1.0 / KORMENDY_HO_SLOPE)
    return float(np.log10(m_bulge / bt_ratio))


def log_mstar_from_mbh_greene(logmbh: float) -> float:
    """Greene et al. (2020) Table 9 early-type M_BH–M_star (total stellar)."""
    return float(
        np.log10(GREENE_EARLY_MSTAR_NORM)
        + (float(logmbh) - GREENE_EARLY_LOGMBH_PIVOT) / GREENE_EARLY_SLOPE
    )


# Herschel PACS apertures and GAMA SPIRE DR1 → DR2 rescaling.
PACS_R_AP = {"100um": 12.0, "160um": 22.0}
PACS_EEF = {"100um": 0.705279201, "160um": 0.795959145}
PACS_BG = (35.0, 45.0)
GAMA_DR1_SPIRE_TO_DR2 = {"250um": 1.025, "350um": 1.018, "500um": 1.013}

# WISE / unWISE aperture photometry.
UNWISE_PIXSCALE = 2.75
WISE_AP_ARCSEC = {"w3": 8.25, "w4": 16.50}
WISE_ANNULUS_ARCSEC = (50.0, 70.0)
WISE_VEGA_ZP_JY = {"w3": 29.0448, "w4": 8.2839}
WISE_AP_CORR_MAG = {"w3": 0.665, "w4": 0.616}
# AllWISE catalog Vega f_lambda zero points (W cm^-2 um^-1) and pivot λ.
# Values used by the WISE per-source and FIR conversions.
WISE_CATALOG_ZP_FLAMBDA = (8.1787e-15, 2.4150e-15, 6.5151e-17, 5.0901e-18)
WISE_CATALOG_LAM_UM = (3.4, 4.6, 12.0, 22.0)
WISE_CATALOG_ZP_UNC_FLAMBDA = (1.2118e-16, 3.5454e-17, 9.8851e-19, 1.0783e-19)

# Linear photometry / photon kernels. Independent of sed.filters / prepare.
PHOTOMETRY_CAL_VERSION = "v20260914"
UNWISE_VEGA_MAGZP = 22.5
WISE_FLAT_FNU_JY = (309.54, 171.787, 31.674, 8.363)
ALLWISE_DN_MAGZP = (20.5, 19.5, 18.0, 13.0)
SDSS_AB_OFFSET = (-0.04, 0.0, 0.0, 0.0, 0.02)  # m_AB − m_SDSS
SDSS_AG_OVER_EBV = 3.303
DESI_A_OVER_EBV = {"g": 3.214, "r": 2.165, "z": 1.211}
WISE_A_OVER_EBV = (0.184, 0.113, 0.0241, 0.00910)
SDSS_CAL_FRAC = (0.0135, 0.009, 0.009, 0.009, 0.0135)
DESI_CAL_FRAC = 0.009
WISE_CAL_FRAC = tuple(
    u / z
    for u, z in zip(WISE_CATALOG_ZP_UNC_FLAMBDA, WISE_CATALOG_ZP_FLAMBDA, strict=True)
)
WISE_PHOTON_PIVOT_UM = (3.36822, 4.61790, 12.07467, 22.19549)
CAL_VERSION_SDSS = f"sdss_ab_nmgy_{PHOTOMETRY_CAL_VERSION}"
CAL_VERSION_DESI = f"legacy_decam_ab_nmgy_{PHOTOMETRY_CAL_VERSION}"
CAL_VERSION_UNWISE = f"unwise_vega_magzp22.5_flatfnu_{PHOTOMETRY_CAL_VERSION}"
CAL_VERSION_DESI_BL_W12 = f"desi_bl_vega_mag_flatfnu_{PHOTOMETRY_CAL_VERSION}"
CAL_VERSION_ALLWISE = f"allwise_dn_flatfnu_{PHOTOMETRY_CAL_VERSION}"
CAL_VERSION_LS_DR9_W34 = f"ls_dr9_tractor_ab_nmgy_{PHOTOMETRY_CAL_VERSION}"
# LS DR9 W1/W2: tractor AB nmgy -> unWISE Vega nmgy by legacypipe's exact
# Vega->AB offsets, then the SAME flat-Fnu Vega zero points as the SDSS unWISE path.
LS_DR9_W12_VEGA_TO_AB = (2.699, 3.339)
CAL_VERSION_LS_DR9_W12 = f"ls_dr9_tractor_w12_ab2vega_flatfnu_{PHOTOMETRY_CAL_VERSION}"

# unWISE products at NERSC.
UNWISE_NERSC_BASE = (
    "https://portal.nersc.gov/project/cosmo/data/unwise/allwise/unwise-coadds/fulldepth"
)
UNWISE_ATLAS_NAME = "allsky-atlas.fits"
SDSSWISE_NERSC_BASE = (
    "https://portal.nersc.gov/cfs/cosmo/data/unwise/allwise/unwise-phot"
)
SDSSWISE_ATLAS_NAME = "sdss-dr13-atlas.fits"
# Catalog nmgy identity; W1/W2 Vega science fluxes use WISE_FLAT_FNU_JY.
SDSSWISE_NMGY_TO_JY = 3.631e-6
SDSSWISE_FOOTPRINT_DEG = 1.2  # > max observed nearest-center offset 1.05 deg (pilot)
SDSSWISE_NEIGHBOR_MAX_DEG = 2.5  # covers the 3x3 tile block (~1.56 deg step)

# Greene & Ho (2005), ADS 2005ApJ...630..122G.
# Eq. 1, optical continuum for broad-line AGN. The published fit uses the
# total Hα line; using the broad component assumes it dominates the line.
GH05_L5100_PIVOT_LOG_ERG_S = 44.0
GH05_LHA_NORM_ERG_S = 5.25e42
GH05_LHA_POWER = 1.157
# Eq. 6, virial mass for broad-line AGN, using broad Hα luminosity and FWHM.
GH05_MASS_NORM_MSUN = 2.0e6
GH05_MASS_LHA_PIVOT_LOG_ERG_S = 42.0
GH05_MASS_LHA_POWER = 0.55
GH05_MASS_FWHM_PIVOT_KM_S = 1000.0
GH05_MASS_FWHM_POWER = 2.06

# Exact unit factors for wavelength-space and AB-equivalent flux calculations.
C_ANGSTROM_S = 2.99792458e18
AB_NMGY_CGS = 3.631e-29
