from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import Planck15, Planck18

from qsokit.errors import ContractError
from qsokit.sed.fit import fit_sources
from qsokit.sed.linear import BandMeasurement
from qsokit.sed.linear_fit import (
    derived_from_params,
    fit_source,
    model_fnu_jy,
    result_row,
)
from qsokit.sed.models import dust_models
from qsokit.sed.photon import nonir_kernel_map
from qsokit.sed.resume_hash import file_sha256
from qsokit.sed.sample_photometry import source_photometry_from_products
from qsokit.table import SourceTable


def synthetic_tables():
    names = [
        "sdss_u",
        "sdss_g",
        "sdss_r",
        "sdss_i",
        "sdss_z",
        "wise_w1",
        "wise_w2",
        "wise_w3",
        "wise_w4",
    ]
    kernel_map = nonir_kernel_map()
    kernels = tuple(kernel_map[name] for name in names)
    sources = pd.DataFrame(
        {
            "source_id": ["ext:recovery2", "ext:recovery0", "ext:recovery1"],
            "z": [0.65, 1.05, 1.45],
        }
    )
    rows, truth = [], []
    for i, (sid, z) in enumerate(zip(sources.source_id, sources.z, strict=True)):
        params = np.array(
            [
                45.6 + 0.1 * i,
                1350 + 200 * i,
                45.5 + 0.15 * i,
                -0.05 + 0.05 * i,
                45.2 + 0.1 * i,
            ]
        )
        flux = model_fnu_jy(params, z, kernels, dust_models[0], cosmo=Planck15)
        truth.append(derived_from_params(params, dust_models[0])["log_cf"])
        for name, fnu in zip(names, flux, strict=True):
            b = BandMeasurement(
                name,
                float(fnu),
                float(abs(fnu) * 0.01),
                "synthetic-v1",
                "model_fnu_jy",
                cal_frac=0.01,
            )
            rows.append({"source_id": sid, **asdict(b)})
    return sources, pd.DataFrame(rows), np.array(truth)


@pytest.fixture(scope="module")
def recovered(tmp_path_factory):
    sources, photometry, truth = synthetic_tables()
    out = tmp_path_factory.mktemp("fit-sources-recovery")
    fitted = fit_sources(
        SourceTable(sources), photometry, cosmo=Planck15, out_dir=out, n_workers=1
    )
    return sources, photometry, truth, out, fitted


def test_known_cf_recovery_and_all_direct_result_fields_are_bitwise_identical(
    recovered,
):
    sources, long, truth, out, got = recovered
    assert got.source_id.tolist() == sources.source_id.tolist()
    assert got.success.tolist() == [True, True, True]
    np.testing.assert_allclose(got.log_cf.to_numpy(), truth, rtol=0, atol=2e-3)
    records = source_photometry_from_products(long, sources)
    for i, phot in enumerate(records):
        direct = result_row(fit_source(phot, include_cal=True, cosmo=Planck15))
        for key, expected in direct.items():
            actual = got[key].iloc[i]
            if isinstance(expected, (float, np.floating)):
                np.testing.assert_array_equal(
                    np.float64(actual).view(np.uint64),
                    np.float64(expected).view(np.uint64),
                    err_msg=key,
                )
            else:
                assert actual == expected, (phot.source_id, key)
    pd.testing.assert_frame_equal(
        pd.read_parquet(out / "results.parquet"), got, check_exact=True
    )


def test_changed_cosmology_refuses_resume_without_touching_results(recovered):
    sources, long, _, out, _ = recovered
    protected = [
        out / "model_contract.json",
        out / "results.parquet",
        out / "chunks/chunk_00000.parquet",
    ]
    before = [file_sha256(p) for p in protected]
    with pytest.raises(ContractError, match="refusing resume"):
        fit_sources(sources, long, cosmo=Planck18, out_dir=out, n_workers=1)
    assert [file_sha256(p) for p in protected] == before


def test_changed_upper_limit_threshold_refuses_stale_resume_and_missing_bands_stay_rows(
    tmp_path,
):
    sources = pd.DataFrame(
        {"source_id": ["ext:weak", "ext:unmatched"], "z": [1.0, 1.2]}
    )
    band = BandMeasurement(
        "wise_w3", -0.01, 0.02, "own-v1", "own", kind="upper_limit", limit_nsigma=3
    )
    long = pd.DataFrame([{"source_id": "ext:weak", **asdict(band)}])
    got = fit_sources(
        sources, long, cosmo=Planck15, out_dir=tmp_path, n_workers=1, include_cal=False
    )
    assert got.source_id.tolist() == sources.source_id.tolist()
    assert got.success.tolist() == [False, False]
    assert got.nband.tolist() == [1, 0]
    assert got.log_cf.isna().all()
    before = file_sha256(tmp_path / "results.parquet")
    with pytest.raises(ContractError, match="refusing resume"):
        fit_sources(
            sources,
            long.assign(limit_nsigma=4),
            cosmo=Planck15,
            out_dir=tmp_path,
            n_workers=1,
            include_cal=False,
        )
    assert file_sha256(tmp_path / "results.parquet") == before


@pytest.mark.parametrize("workers", [0, -1, 1.5, True])
def test_invalid_worker_count_fails_before_output(tmp_path, workers):
    with pytest.raises(ContractError, match="n_workers"):
        fit_sources(
            pd.DataFrame({"source_id": ["ext:q"], "z": [1.0]}),
            pd.DataFrame(),
            cosmo=Planck15,
            out_dir=tmp_path / "unused",
            n_workers=workers,
        )
    assert not (tmp_path / "unused").exists()


def test_invalid_redshift_or_absent_cosmology_is_not_a_worker_failure(tmp_path):
    sources = pd.DataFrame({"source_id": ["ext:q"], "z": [0.0]})
    with pytest.raises(ContractError, match="z must"):
        fit_sources(
            sources, pd.DataFrame(), cosmo=Planck15, out_dir=tmp_path / "unused"
        )
    with pytest.raises(ContractError, match="missing required column: z"):
        fit_sources(
            sources.drop(columns="z"),
            pd.DataFrame(),
            cosmo=Planck15,
            out_dir=tmp_path / "unused",
        )
    with pytest.raises(ContractError, match="explicitly supplied"):
        fit_sources(sources, pd.DataFrame(), cosmo=None, out_dir=tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def test_spawn_two_workers_match_single_worker_bitwise(
    recovered, tmp_path, monkeypatch
):
    import qsokit.sed.parallel_fit as parallel

    sources, photometry, _, _, single = recovered
    monkeypatch.setattr(parallel, "start_method", lambda: "spawn")
    spawned = fit_sources(
        sources, photometry, cosmo=Planck15, out_dir=tmp_path, n_workers=2
    )
    columns = [
        "source_id",
        *parallel.EXACT_COMPARE,
        *parallel.FLOAT_COMPARE,
        "n_censored",
        "cens_deviance",
        "n_limit_exceeded",
        "error_policy",
    ]
    pd.testing.assert_frame_equal(spawned[columns], single[columns], check_exact=True)
    for col in (*parallel.FLOAT_COMPARE, "cens_deviance"):
        np.testing.assert_array_equal(
            spawned[col].to_numpy(float).view(np.uint64),
            single[col].to_numpy(float).view(np.uint64),
            err_msg=col,
        )
