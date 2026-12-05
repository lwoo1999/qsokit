"""Per-band nuclear line flux in host features and injection recovery."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import FlatLambdaCDM

from qsokit.errors import ContractError
from qsokit.lowlum import validate
from qsokit.lowlum.twins import MatchConfig, OpticalConfig, host_features
from qsokit.table import SourceTable

COS = FlatLambdaCDM(H0=70, Om0=0.3)
OPTICAL = OpticalConfig(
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
MATCH = MatchConfig(
    features=("log_outer_r",),
    k=2,
    dz=0.01,
    z_slice=0.001,
    chunk_size=16,
    mad_scale=1.4826,
)
INJECTION = validate.InjectionConfig(
    amplitude_error_dex=0.20,
    forced_mask=0,
    w1_w2_color_dex=-0.05,
    w1_wavelength_micron=3.35,
    w2_wavelength_micron=4.6,
)
LINE_R = 1.5
LINE_Z = 2.5


def galaxy_table(role, number, seed):
    rng = np.random.default_rng(seed)
    total = rng.uniform(60, 100, (3, number))
    concentration = rng.uniform(0.1, 0.65, (3, number))
    wise = rng.normal(35, 15, (2, number))
    return SourceTable(
        pd.DataFrame(
            {
                "source_id": [f"ext:{role}{i:02}" for i in range(number)],
                "z": rng.uniform(0.045, 0.053, number),
                "dn4000": rng.uniform(1.1, 2.0, number),
                **{
                    f"flux_{band}": value
                    for band, value in zip("grz", total, strict=True)
                },
                **{
                    f"fiber_flux_{band}": value
                    for band, value in zip("grz", total * concentration, strict=True)
                },
                "flux_w1": wise[0],
                "flux_w2": wise[1],
                "ivar_w1": 0.25,
                "ivar_w2": 0.5,
            }
        )
    )


def with_lines(table):
    n = len(table)
    return table.assign(
        log_l=np.full(n, 41.5), line_r=np.full(n, LINE_R), line_z=np.full(n, LINE_Z)
    )


def prep(table, key=None, keys=None):
    return host_features(
        table,
        cosmology=COS,
        config=OPTICAL,
        nuclear_log_l5100_key=key,
        nuclear_line_flux_keys=keys,
    )


def test_host_features_without_lines_is_bitwise_identical():
    table = with_lines(galaxy_table("a", 6, 1))
    implicit = host_features(
        table, cosmology=COS, config=OPTICAL, nuclear_log_l5100_key="log_l"
    )
    explicit = prep(table, key="log_l", keys=None)
    pd.testing.assert_frame_equal(implicit.frame, explicit.frame, check_exact=True)
    pure_implicit = host_features(
        table, cosmology=COS, config=OPTICAL, nuclear_log_l5100_key=None
    )
    pure_explicit = prep(table, key=None, keys=None)
    pd.testing.assert_frame_equal(
        pure_implicit.frame, pure_explicit.frame, check_exact=True
    )


def test_line_flux_adds_to_continuum_and_spares_dn4000():
    table = with_lines(galaxy_table("a", 6, 1))
    cont = prep(table, key="log_l")
    both = prep(table, key="log_l", keys={"r": "line_r", "z": "line_z"})
    np.testing.assert_allclose(
        both.column("outer_r"), cont.column("outer_r") - 0.21 * LINE_R, rtol=1e-12
    )
    np.testing.assert_allclose(
        both.column("amplitude_r"), cont.column("amplitude_r") + LINE_R, rtol=1e-12
    )
    np.testing.assert_array_equal(both.column("dn4000"), cont.column("dn4000"))
    np.testing.assert_array_equal(both.column("dn_masked"), cont.column("dn_masked"))
    total_r = table.column("flux_r")
    fiber_r = table.column("fiber_flux_r")
    amp_r = cont.column("amplitude_r") + LINE_R
    expected_c = (fiber_r - 0.79 * amp_r) / (total_r - amp_r)
    np.testing.assert_allclose(both.column("concentration_r"), expected_c, rtol=1e-12)


def test_line_only_and_nuclear_scale_conventions():
    table = with_lines(galaxy_table("a", 6, 1))
    pure = prep(table)
    line_only = prep(table, keys={"r": "line_r", "z": "line_z"})
    np.testing.assert_array_equal(line_only.column("dn4000"), pure.column("dn4000"))
    np.testing.assert_allclose(
        line_only.column("amplitude_r"), np.full(6, LINE_R), rtol=1e-12
    )
    np.testing.assert_allclose(
        line_only.column("outer_r"),
        pure.column("outer_r") - 0.21 * LINE_R,
        rtol=1e-12,
    )
    scaled = replace(OPTICAL, nuclear_scale=2.0)
    cont2 = host_features(
        table, cosmology=COS, config=scaled, nuclear_log_l5100_key="log_l"
    )
    both2 = host_features(
        table,
        cosmology=COS,
        config=scaled,
        nuclear_log_l5100_key="log_l",
        nuclear_line_flux_keys={"r": "line_r", "z": "line_z"},
    )
    cont1 = prep(table, key="log_l")
    np.testing.assert_allclose(
        both2.column("amplitude_r"),
        2.0 * cont1.column("amplitude_r") + LINE_R,
        rtol=1e-12,
    )
    np.testing.assert_array_equal(both2.column("dn4000"), cont2.column("dn4000"))


def test_host_features_line_contracts():
    table = with_lines(galaxy_table("a", 4, 2))
    with pytest.raises(ContractError, match="Unknown nuclear line bands"):
        prep(table, key="log_l", keys={"w1": "line_r"})
    with pytest.raises(ContractError, match="Missing host-feature columns"):
        prep(table, key="log_l", keys={"r": "absent_column"})
    with pytest.raises(ContractError, match="map band names to columns"):
        prep(table, key="log_l", keys=["r"])
    bad = table.assign(line_r=np.full(len(table), -1.0))
    with pytest.raises(ContractError, match="finite and >= 0"):
        prep(bad, key="log_l", keys={"r": "line_r"})
    bad = table.assign(line_r=np.full(len(table), np.nan))
    with pytest.raises(ContractError, match="finite and >= 0"):
        prep(bad, key="log_l", keys={"r": "line_r"})


def inject(controls, reference, *, line_flux, seed=7, config=INJECTION):
    return validate.inject_nuclei(
        controls,
        reference,
        log_l5100=41.5,
        c_true=-np.inf,
        recovery_log_l5100=None,
        cosmology=COS,
        optical_config=OPTICAL,
        match_config=MATCH,
        config=config,
        rng=np.random.default_rng(seed),
        nuclear_line_flux=line_flux,
    ).sources


def test_inject_nuclei_without_lines_is_bitwise_identical():
    controls = galaxy_table("c", 6, 3)
    reference = prep(galaxy_table("r", 8, 4))
    implicit = validate.inject_nuclei(
        controls,
        reference,
        log_l5100=41.5,
        c_true=-np.inf,
        recovery_log_l5100=None,
        cosmology=COS,
        optical_config=OPTICAL,
        match_config=MATCH,
        config=INJECTION,
        rng=np.random.default_rng(7),
    ).sources
    explicit = inject(controls, reference, line_flux=None)
    pd.testing.assert_frame_equal(implicit.frame, explicit.frame, check_exact=True)


def test_inject_then_subtract_is_unbiased_and_matches_host_features():
    controls = galaxy_table("c", 6, 3)
    reference = prep(galaxy_table("r", 8, 4))
    line = {"r": LINE_R, "z": np.full(6, LINE_Z)}
    zero_error = replace(INJECTION, amplitude_error_dex=0.0)
    result = inject(controls, reference, line_flux=line, config=zero_error)
    cont = prep(controls.assign(log_l=np.full(len(controls), 41.5)), key="log_l")
    np.testing.assert_allclose(
        result.column("true_amplitude_r"),
        cont.column("amplitude_r") + LINE_R,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result.column("amplitude_r"), result.column("true_amplitude_r"), rtol=1e-12
    )
    outer_r = controls.column("flux_r") - controls.column("fiber_flux_r")
    np.testing.assert_allclose(result.column("outer_r"), outer_r, rtol=1e-12)
    pure = prep(controls)
    np.testing.assert_allclose(
        result.column("concentration_r"), pure.column("concentration_r"), rtol=1e-12
    )
    # The 4000 Å denominator interpolates the pseudo fiber flux in log space,
    # so the recovered D4000 keeps a second-order residual (also present
    # without lines); r-band line light shifts that interpolation slightly.
    np.testing.assert_allclose(
        result.column("dn4000"), controls.column("dn4000"), rtol=2e-2
    )
    again = host_features(
        result.assign(
            line_r=np.full(len(result), LINE_R), line_z=np.full(len(result), LINE_Z)
        ),
        cosmology=COS,
        config=OPTICAL,
        nuclear_log_l5100_key="log_l5100_ha",
        nuclear_line_flux_keys={"r": "line_r", "z": "line_z"},
    )
    shared = [
        "log_outer_g",
        "log_outer_r",
        "log_outer_z",
        "outer_r",
        "outer_g_r",
        "outer_r_z",
        "observed_concentration_r",
        "concentration_r",
        "c_masked",
        "amplitude_r",
        "nonpositive_host_outer",
        "nucleus_exceeds_total_r",
        "nonpositive_host_fiber_r",
    ]
    pd.testing.assert_frame_equal(
        result.frame[shared], again.frame[shared], check_exact=True
    )


def test_recovery_scatter_applies_to_continuum_only():
    controls = galaxy_table("c", 6, 3)
    reference = prep(galaxy_table("r", 8, 4))
    with_line = inject(controls, reference, line_flux={"r": LINE_R, "z": LINE_Z})
    without = inject(controls, reference, line_flux=None)
    np.testing.assert_allclose(
        with_line.column("amplitude_r") - LINE_R,
        without.column("amplitude_r"),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        with_line.column("true_amplitude_r") - LINE_R,
        without.column("true_amplitude_r"),
        rtol=1e-12,
    )


def test_inject_nuclei_line_contracts():
    controls = galaxy_table("c", 4, 5)
    reference = prep(galaxy_table("r", 8, 6))
    with pytest.raises(ContractError, match="Unknown nuclear line bands"):
        inject(controls, reference, line_flux={"i": 1.0})
    with pytest.raises(ContractError, match="map g/r/z bands"):
        inject(controls, reference, line_flux=[1.0])
    with pytest.raises(ContractError, match="finite and >= 0"):
        inject(controls, reference, line_flux={"r": -1.0})
    with pytest.raises(ContractError, match="finite and >= 0"):
        inject(controls, reference, line_flux={"z": np.nan})
