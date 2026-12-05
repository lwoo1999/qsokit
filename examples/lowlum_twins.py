"""Offline optical host subtraction with synthetic source tables."""

from astropy.cosmology import FlatLambdaCDM

from qsokit.lowlum.calibration import broad_line_properties
from qsokit.lowlum.twins import MatchConfig, OpticalConfig, host_features, predict_host
from qsokit.table import SourceTable


def main():
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    optical = OpticalConfig(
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
    matching = MatchConfig(
        features=("log_outer_r", "outer_g_r", "outer_r_z", "concentration_r", "dn4000"),
        k=2,
        dz=0.005,
        z_slice=0.001,
        chunk_size=32,
        mad_scale=1.4826,
    )
    controls = SourceTable.from_records(
        [
            {
                "source_id": f"ext:control{i}",
                "role": "reference",
                "z": 0.05 + i / 5000,
                "flux_g": 120.0 + 2 * i,
                "flux_r": 155.0 + 6 * i,
                "flux_z": 186.0 + i**2,
                "fiber_flux_g": 20.0 + i,
                "fiber_flux_r": 30.0 + i,
                "fiber_flux_z": 36.0 + i,
                "dn4000": 1.42 + 0.04 * i,
                "flux_w1": 130.0 + i,
                "flux_w2": 95.0 + i**2,
                "ivar_w1": 1.0,
                "ivar_w2": 1.0,
            }
            for i in range(6)
        ]
    )
    agn = SourceTable.from_records(
        [
            {
                **controls.frame.iloc[2].to_dict(),
                "source_id": "ext:exampleAGN",
                "ha_flux": 9e-16,
                "ha_fwhm": 2100.0,
                "flux_w2": 115.0,
            }
        ]
    )
    agn = broad_line_properties(
        agn,
        cosmology=cosmo,
        luminosity_calibration="gh05_ha",
        mass_calibration="gh05_ha_virial",
    )
    agn = host_features(
        agn, cosmology=cosmo, config=optical, nuclear_log_l5100_key="log_l5100_ha"
    )
    reference = host_features(
        controls, cosmology=cosmo, config=optical, nuclear_log_l5100_key=None
    )
    prediction = predict_host(
        agn, reference, config=matching, bands=("w1", "w2"), return_neighbors=True
    )
    print(
        prediction.sources.frame[["source_id", "host_w2", "excess_w2", "sigma_tot_w2"]]
    )
    return prediction


if __name__ == "__main__":
    main()
