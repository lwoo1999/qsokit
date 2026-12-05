"""Explicit DESI reference settings and their provenance."""

from dataclasses import dataclass, replace

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from qsokit.constants import AB_NMGY_CGS, C_ANGSTROM_S
from qsokit.lowlum import kernels, model, twins, validate


@dataclass(frozen=True)
class CatalogSelection:
    """Survey selection, input units and physical-source deduplication."""

    redshift: tuple[float, float]
    ha_snr: float
    ha_fwhm_kms: float
    control_vac_ha_snr: float
    control_fsf_snr: float
    control_fsf_sigma_kms: float
    wise_snr: float
    wise_vega_color: float
    dedup_arcsec: float


# Sample and purity cuts from the low-redshift DESI selection.
SELECTION = CatalogSelection(
    redshift=(0.01, 0.10),
    ha_snr=5.0,
    ha_fwhm_kms=1000.0,
    control_vac_ha_snr=3.0,
    control_fsf_snr=5.0,
    control_fsf_sigma_kms=400.0,
    wise_snr=2.0,
    wise_vega_color=0.8,
    dedup_arcsec=1.0,
)

# Distance convention and Greene–Ho literature calibrations.
COSMOLOGY = FlatLambdaCDM(H0=70, Om0=0.3)
LUMINOSITY_CALIBRATION = "gh05_ha"
MASS_CALIBRATION = "gh05_ha_virial"

# Optical band wavelengths and illustrative aperture/seeing model. Fractions
# are the assumed throughput for a point source inside and outside the aperture.
OPTICAL = twins.OpticalConfig(
    wavelengths_angstrom=(4770.0, 6231.0, 9134.0),
    fnu_power=-0.5,
    nuclear_scale=1.0,
    fiber_fraction=0.79,
    outer_fraction=0.21,
    max_r_fraction=0.35,
    max_4000_fraction=0.4,
    nuclear_dn4000=0.96,
    dn4000_range=(0.7, 2.5),
)

# Local optical matching choices, including the redshift search and MAD scale.
MATCH = twins.MatchConfig(
    features=("log_outer_r", "outer_g_r", "outer_r_z", "concentration_r", "dn4000"),
    k=30,
    dz=0.005,
    z_slice=0.001,
    chunk_size=25_000,
    mad_scale=1.4826,
)
PAIR_FEATURES = ("log_outer_r", "outer_g_r", "outer_r_z")
SEED = 20261204


def pair_config(reference, match):
    """Use optical dispersions measured from the supplied reference sample."""
    return validate.PairConfig(
        features=PAIR_FEATURES,
        feature_scales=tuple(reference.frame[list(PAIR_FEATURES)].std(ddof=0)),
        dz=match.dz,
        z_slice=match.z_slice,
        candidates=30,
        repeats=20,
        per_target=5,
    )


# Prespecified ordinary/pressure gates, WISE band ratio and bootstrap design.
NULL = validate.NullConfig(
    match=MATCH,
    proxy_features=("log_outer_g", "log_outer_r", "log_outer_z", "z"),
    proxy_wavelength_angstrom=6231.0,
    correlation_features=("dn4000", "outer_g_r", "outer_r_z", "concentration_r"),
    correlation_control="log_outer_r",
    max_abs_median=0.03,
    max_abs_rank_correlation=0.10,
    pressure_concentration=0.35,
    pressure_max_median=0.05,
    w1_w2_frequency_ratio=4.60 / 3.35,
    color_range=(-0.10, 0.10),
    score_threshold=3.0,
    support_masks=(0, 1, 2, 3),
    support_quantile=0.99,
    n_boot=1000,
    interval=(0.025, 0.975),
)

# Injection scatter and spectral color assumptions, and WISE band wavelengths.
INJECTION = validate.InjectionConfig(
    amplitude_error_dex=0.20,
    forced_mask=0,
    w1_w2_color_dex=-0.05,
    w1_wavelength_micron=3.35,
    w2_wavelength_micron=4.60,
)

# Production luminosity ranges, mixture selection and physical-source support.
LAYER_EDGES = (42.5, 43.0, 43.5, np.inf)
LAYERS = ("42.5–43", "43–43.5", "≥43.5")
KERNEL = kernels.KernelConfig(
    layers=LAYERS,
    min_weighted_native=2000,
    min_unique_preferred=100,
    min_unique_available=20,
    seed_offset=5000,
    layer_stride=13,
    photometry_convention="DESI FastSpecFit single aperture correction",
    mixture=kernels.MixtureConfig(
        components=(2, 3),
        nu_floor=1.5,
        scale_floor=0.001,
        center_quantiles=(0.10, 0.90),
        init_scale=0.6,
        init_nu_above_floor=3.0,
        starts=2,
        perturbation=0.3,
        maxiter=1200,
        xatol=1e-4,
        fatol=1.0,
        adaptive=True,
    ),
)

# Observation-space integration and production numerical settings. Bootstrap
# uses the analysis setting of 500 draws and 16 workers.
FIT = model.FitConfig(
    grid=model.ModelGrid(
        main_min=-3.0, main_max=2.0, main_count=501, tail_min=-8.0, tail_step=0.05
    ),
    mu_bounds=(-65.0, 2.0),
    sigma_bounds=(0.02, np.exp(2.0)),
    start=(-0.8, 0.2),
    coarse_mu=(-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5),
    coarse_sigma=(0.1, 0.25, 0.5),
    coarse_best=2,
    maxiter=200,
    ftol=1e-13,
    gtol=2e-5,
    nm_maxiter=1000,
    nm_xatol=1e-6,
    nm_fatol=1e-8,
    n_boot=500,
    workers=16,
)
PROFILE = model.ProfileConfig(
    coarse_mu=(-30, -21, -15, -11, -8, -7, -6, -5, -4, -3, -2, -1, 0),
    coarse_sigma=(0.02, 0.1, 0.5, 1.0, 2.0, 4.0, np.exp(2.0)),
    coarse_best=4,
    extra_starts=((-9.0, 0.02), (-4.0, 0.2)),
    mu_probes=tuple(np.r_[np.arange(-65, -12.0, 1.0), np.arange(-12, 0.51, 0.10)]),
    sigma_probes=13,
    lr_target=2.71,
    root_xtol=0.0001,
)
LINEAR = model.LinearConfig(
    trim_fraction=0.0,
    ivw_cap_percentile=90.0,
    min_trim_count=20,
    min_count=5,
    n_boot=500,
    interval=(0.025, 0.975),
    additive_zero_ratio=None,
)
HELDOUT_SIZE = 6000
RECOVERY_SEEDS = (SEED, SEED + 101, SEED + 202)


def w2_conversion(z, cosmology, wavelength_micron):
    """Convert observed-band W2 νLν (erg/s) to AB nanomaggies."""
    cm = cosmology.luminosity_distance(z).to_value("cm")
    c_micron = C_ANGSTROM_S / 1e4
    return 10.0 ** (
        -(
            2 * np.log10(cm)
            + np.log10(4 * np.pi * AB_NMGY_CGS * c_micron / wavelength_micron)
        )
    )


def recovery_config(layer, base_mu):
    """Build a validation grid centered on a held-out host estimate."""
    index = LAYERS.index(layer)
    return validate.RecoveryConfig(
        layer=layer,
        fit=replace(FIT, n_boot=0, coarse_best=FIT.coarse_best if index else 0),
        profile=PROFILE,
        base_mu=base_mu,
        nominal_log_l5100=None if index else 42.75,
        mu_offsets=(-0.3, 0.0, 0.3),
        sigmas=(0.1, 0.2, 0.3),
        zero_lum_seed=SEED + 5100 + 100 * index,
        zero_optical_seed=SEED + 5101 + 100 * index,
        optical_seed_offset=1000 + 100 * index,
        lum_seed_offset=5200 + 100 * index,
        max_lr=4.0,
        upper_margin=1.5,
        max_abs_mu_bias=0.05,
        max_abs_sigma_bias=0.05,
    )
