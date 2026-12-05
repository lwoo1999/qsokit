"""Named broad Hα calibrations for the optical continuum and black-hole mass."""

from typing import Literal

import numpy as np
from astropy.cosmology import Cosmology

from qsokit.constants import (
    GH05_L5100_PIVOT_LOG_ERG_S,
    GH05_LHA_NORM_ERG_S,
    GH05_LHA_POWER,
    GH05_MASS_FWHM_PIVOT_KM_S,
    GH05_MASS_FWHM_POWER,
    GH05_MASS_LHA_PIVOT_LOG_ERG_S,
    GH05_MASS_LHA_POWER,
    GH05_MASS_NORM_MSUN,
)
from qsokit.errors import ContractError
from qsokit.table import SourceTable


def broad_line_properties(
    agn: SourceTable,
    *,
    cosmology: Cosmology,
    luminosity_calibration: Literal["gh05_ha"],
    mass_calibration: Literal["gh05_ha_virial"],
) -> SourceTable:
    """Add line luminosity, 5100 Å proxy and virial mass to a source table.

    Supply broad Hα flux in erg s⁻¹ cm⁻² and FWHM in km s⁻¹. The luminosity
    relation is for broad-line AGN, using broad Hα as a proxy for the
    total line when the broad component dominates. No extinction correction
    or source cut is applied. Invalid line measurements yield missing values.
    """
    if luminosity_calibration != "gh05_ha":
        raise ContractError(f"Unknown luminosity calibration: {luminosity_calibration}")
    if mass_calibration != "gh05_ha_virial":
        raise ContractError(f"Unknown mass calibration: {mass_calibration}")
    missing = {"z", "ha_flux", "ha_fwhm"} - set(agn.frame)
    if missing:
        raise ContractError(f"Missing broad-line columns: {sorted(missing)}")
    z = agn.column("z").astype(float)
    if not (np.isfinite(z) & (z > 0)).all():
        raise ContractError("z must be finite and positive")
    flux = agn.column("ha_flux").astype(float)
    fwhm = agn.column("ha_fwhm").astype(float)
    distance = cosmology.luminosity_distance(z).to_value("cm")
    luminosity = flux * 4 * np.pi * distance**2
    log_l_ha = np.log10(
        luminosity,
        out=np.full(len(agn), np.nan),
        where=np.isfinite(luminosity) & (luminosity > 0),
    )
    width = np.log10(
        fwhm / GH05_MASS_FWHM_PIVOT_KM_S,
        out=np.full(len(agn), np.nan),
        where=np.isfinite(fwhm) & (fwhm > 0),
    )
    return agn.assign(
        log_l_ha=log_l_ha,
        log_l5100_ha=GH05_L5100_PIVOT_LOG_ERG_S
        + (log_l_ha - np.log10(GH05_LHA_NORM_ERG_S)) / GH05_LHA_POWER,
        log_mbh=np.log10(GH05_MASS_NORM_MSUN)
        + GH05_MASS_LHA_POWER * (log_l_ha - GH05_MASS_LHA_PIVOT_LOG_ERG_S)
        + GH05_MASS_FWHM_POWER * width,
    )
