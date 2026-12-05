import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from qsokit.errors import ContractError
from qsokit.lowlum.twins import MatchConfig, OpticalConfig, host_features, predict_host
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
    dz=0.005,
    z_slice=0.001,
    chunk_size=2,
    mad_scale=1.4826,
)


def rows(names, outer, flux, z):
    return SourceTable.from_records(
        [
            {
                "source_id": f"ext:{name}",
                "z": redshift,
                "flux_g": r + 2,
                "flux_r": r + 1,
                "flux_z": r + 3,
                "fiber_flux_g": 1.0,
                "fiber_flux_r": 1.0,
                "fiber_flux_z": 1.0,
                "flux_w2": w2,
                "ivar_w2": 0.25,
            }
            for name, r, w2, redshift in zip(names, outer, flux, z, strict=True)
        ]
    )


def prepare(table, key=None):
    return host_features(
        table, cosmology=COS, config=OPTICAL, nuclear_log_l5100_key=key
    )


def test_frozen_match_preserves_negative_residual_and_ids():
    golden = json.loads(
        (Path(__file__).parent / "golden/lowlum_twins.json").read_text()
    )
    targets = prepare(rows(["target", "isolated"], [20, 20], [20, 10], [0.05, 0.09]))
    reference = prepare(
        rows(
            ["ref0", "ref1", "ref2", "too_far"],
            [2, 20, 40, 20],
            [3, 20, 80, 99],
            [0.05, 0.05, 0.05, 0.06],
        )
    )
    result = predict_host(
        targets, reference, config=MATCH, bands=("w2",), return_neighbors=True
    )
    assert result.sources.id_strings().tolist() == ["ext:target", "ext:isolated"]
    assert result.neighbors["source_id"].tolist() == [golden["source_id"]] * 2
    assert result.neighbors["neighbor_source_id"].tolist() == golden["neighbors"]
    assert result.neighbors["rank"].tolist() == [1, 2]
    for col in ("host_w2", "sigma_host_w2", "excess_w2"):
        assert result.sources.column(col)[0] == golden[col]
        assert np.isnan(result.sources.column(col)[1])
    assert result.sources.column("sigma_tot_w2")[0] == np.hypot(
        golden["sigma_host_w2"], 2.0
    )


def test_zero_amplitude_and_independent_masks():
    table = rows(["a", "b"], [20, 30], [30, 40], [0.05, 0.051]).assign(
        dn4000=[1.5, np.nan], log_l=[-np.inf, 44.0]
    )
    pure = prepare(table)
    with_nucleus = prepare(table, key="log_l")
    assert pure.column("dn_masked").tolist() == [False, True]
    assert with_nucleus.column("c_masked").tolist() == [False, True]
    assert with_nucleus.column("nonpositive_host_outer").tolist() == [False, True]
    for col in ("outer_r", "concentration_r", "dn4000"):
        assert pure.column(col)[0] == with_nucleus.column(col)[0]


def test_distance_only_and_invalid_configuration():
    targets = prepare(rows(["a"], [20], [20], [0.05]))
    reference = prepare(rows(["x", "y"], [12, 40], [10, 50], [0.05, 0.051]))
    fit = predict_host(
        targets, reference, config=MATCH, bands=(), return_neighbors=False
    )
    assert np.isfinite(fit.sources.column("distance_k")[0])
    assert fit.neighbors is None
    assert "host_w2" not in fit.sources.frame
    with pytest.raises(ContractError, match="share source IDs"):
        predict_host(
            reference, reference, config=MATCH, bands=(), return_neighbors=False
        )
    with pytest.raises(ContractError, match="positive"):
        replace(MATCH, dz=0)


def test_public_example_runs_offline():
    path = Path(__file__).parents[1] / "examples/lowlum_twins.py"
    result = runpy.run_path(str(path))["main"]()
    assert np.isfinite(result.sources.column("excess_w2")).all()
    assert len(result.neighbors) == 2


def test_predict_host_rejects_nonfinite_reference_band_flux():
    targets = prepare(rows(["a"], [20], [20], [0.05]))
    reference = prepare(
        rows(["x", "y", "z"], [12, 25, 40], [10, np.nan, 50], [0.05] * 3)
    )
    with pytest.raises(ContractError, match="flux_w2"):
        predict_host(
            targets, reference, config=MATCH, bands=("w2",), return_neighbors=False
        )
    # Distance-only mode does not use band fluxes and still succeeds.
    dist_only = predict_host(
        targets, reference, config=MATCH, bands=(), return_neighbors=False
    )
    assert np.isfinite(dist_only.sources.column("distance_k")[0])
