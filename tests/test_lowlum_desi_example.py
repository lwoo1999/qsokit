"""Offline tests of the DESI example against synthetic FITS products."""

import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "lowlum_desi"


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return importlib.import_module("quickstart")


def test_catalog_cli_corrects_aperture_once_and_builds_disjoint_roles(
    example, tmp_path
):
    vac, fastspec, bgs, pure = example.synthetic_catalogs(tmp_path)
    # A pure BGS candidate absent from the caller's vetted list stays out.
    allowlist = tmp_path / "vetted.csv"
    pd.DataFrame({"TARGETID": pure[pure != 2006]}).to_csv(allowlist, index=False)
    output = tmp_path / "prepared"
    result = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE / "prepare.py"),
            "--vac",
            str(vac),
            "--fastspec-dir",
            str(fastspec),
            "--bgs-dir",
            str(bgs),
            "--pure-ids",
            str(allowlist),
            "--fiber-convention",
            "observed",
            "--out",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    agn = pd.read_parquet(output / "agn.parquet").set_index("source_id")
    controls = pd.read_parquet(output / "controls.parquet").set_index("source_id")
    assert len(agn) == 12
    assert agn.index.is_unique and controls.index.is_unique
    assert agn.index.intersection(controls.index).empty
    assert set(controls.role) == {"reference", "kernel", "heldout"}
    assert {
        "desi:2000",
        "desi:2001",
        "desi:2002",
        "desi:2006",
        "desi:2008",
        "desi:2010",
        "desi:2012",
    }.isdisjoint(controls.index)
    assert controls.loc["desi:2004", "flux_w1"] == -2
    assert np.isnan(controls.loc["desi:2298", "fiber_flux_r"])
    assert np.isnan(controls.loc["desi:2296", "dn4000"])
    assert np.isfinite(controls.loc["desi:2298", "flux_r"])

    with fits.open(fastspec / "fastspec-iron-main-bright.fits") as hdus:
        original = hdus["METADATA"].data
        idx = np.flatnonzero(original["TARGETID"] == 2004)[0]
        loaded = controls.loc["desi:2004"]
        assert loaded.ivar_w2 == original["FLUX_IVAR_W2"][idx]
        assert loaded.flux_w2 == original["FLUX_W2"][idx]
        assert (
            loaded.fiber_flux_r
            == original["FIBERFLUX_R"][idx] / original["MW_TRANSMISSION_R"][idx]
        )
    with fits.open(vac) as hdus:
        assert (
            agn.loc["desi:1000", "ha_flux"]
            == hdus["AUXDATA"].data["HALPHA_BROAD_FLUX"][0] * 1e-17
        )

    _, corrected = example.build_tables(
        vac,
        fastspec,
        bgs,
        None,
        fiber_convention="corrected",
        selection=example.SELECTION,
    )
    assert corrected.frame.set_index("source_id").loc[
        "desi:2004", "fiber_flux_r"
    ] == pytest.approx(controls.loc["desi:2004", "fiber_flux_r"] * 0.9)


def test_spatial_dedup_and_role_stability(example):
    prepare = importlib.import_module("prepare")
    candidates = pd.DataFrame(
        {
            "TARGETID": [2001, 2002, 2004, 2006],
            "TSNR2_BGS": [20.0, 30.0, 20.0, 25.0],
            "ra": [359.9999, 0.0, 0.01, 0.03],
            "dec": [0.0] * 4,
        }
    )
    selected = prepare._deduplicate(candidates, 1.0)
    assert selected.TARGETID.tolist() == [2002, 2006, 2004]
    roles = prepare.role_split(selected).set_index("TARGETID").role.sort_index()
    shuffled = (
        prepare.role_split(selected.iloc[::-1]).set_index("TARGETID").role.sort_index()
    )
    pd.testing.assert_series_equal(roles, shuffled, check_exact=True)


def test_quickstart_runs_through_binning_and_withholds_failed_layer(example, tmp_path):
    agn, controls = example.build_tables(
        *example.synthetic_catalogs(tmp_path),
        selection=example.SELECTION,
        fiber_convention="observed",
    )
    passing = example.run_example(agn, controls, max_lr=100.0)
    assert passing["host_null"].passes
    assert passing["recovery"]["passes"]
    assert len(passing["recovery"]["cells"]) == 1
    assert passing["kernels"].kernels[example.LAYERS[0], 0].available
    run = passing["run"]
    sources = run.binned_sources
    assert sources.id_strings().tolist() == agn.id_strings().tolist()
    frame = sources.frame
    assert np.isfinite(frame[["c_hat", "c_sd", "lambda_info", "c_resid"]]).all().all()
    assert frame["eligible_bin"].all()
    assert frame["cell"].nunique() == 2
    assert frame["bin_fine"].dtype == pd.Int64Dtype()
    assert frame["bin_coarse"].equals((frame["bin_fine"] - 1) // 2 + 1)
    assert frame.groupby(["cell", "bin_coarse"]).size().tolist() == [3, 3, 3, 3]
    assert example.LAYERS[0] in run.residuals.groups
    assert "top_minus_bottom" in run.balance.by_bin_key["bin_coarse"]
    assert "ha_truth" in run.ppc.groups[example.LAYERS[0]]
    failing = example.run_example(agn, controls, max_lr=0.0)
    assert failing["host_null"].passes
    assert not failing["recovery"]["passes"]
    assert failing["run"] is None
