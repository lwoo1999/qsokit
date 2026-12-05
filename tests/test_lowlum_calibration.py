import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from qsokit.errors import ContractError
from qsokit.lowlum.calibration import broad_line_properties
from qsokit.table import SourceTable


def test_broad_ha_pivots_and_invalid_measurements():
    cosmology = FlatLambdaCDM(H0=70, Om0=0.3)
    z = 0.05
    distance = cosmology.luminosity_distance(z).to_value("cm")
    sources = SourceTable.from_records(
        [
            dict(
                source_id=f"ext:line{i}",
                z=z,
                ha_flux=lum / (4 * np.pi * distance**2),
                ha_fwhm=width,
            )
            for i, (lum, width) in enumerate(
                [(5.25e42, 0.0), (1e42, 1000.0), (-1e42, 1000.0)]
            )
        ]
    )
    calibrated = broad_line_properties(
        sources,
        cosmology=cosmology,
        luminosity_calibration="gh05_ha",
        mass_calibration="gh05_ha_virial",
    )
    assert calibrated.id_strings().tolist() == sources.id_strings().tolist()
    assert calibrated.column("log_l5100_ha")[0] == 44.0
    np.testing.assert_equal(
        calibrated.column("log_mbh"), [np.nan, np.log10(2e6), np.nan]
    )
    with pytest.raises(ContractError, match="Unknown luminosity calibration"):
        broad_line_properties(
            sources,
            cosmology=cosmology,
            luminosity_calibration="unknown",
            mass_calibration="gh05_ha_virial",
        )
