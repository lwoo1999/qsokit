"""External identities must stay external across catalog and spectrum APIs."""

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from qsokit.catalogs import ls_dr9_w34, photometry_rows
from qsokit.errors import ContractError
from qsokit.ids import SourceId, as_source_id, parse_source_ids
from qsokit.sed.linear import BandMeasurement, SourcePhotometry
from qsokit.sed.resume_hash import photometry_chunk_input_hash
from qsokit.sed.sample_photometry import (
    build_sample_photometry,
    linear_sample_from_catalogs,
    photometry_products,
    source_photometry_from_products,
)
from qsokit.spectra import availability, build, coverage_audit
from qsokit.spectra.specm import SpecmBundle
from qsokit.table import FitTable, SourceTable, scatter_fit_columns
from qsokit.wise.stack_cal import bin_tests


@pytest.mark.parametrize("name", ["q", "0", "QSO-1.2+3_test", "a" * 64])
def test_external_roundtrip_and_table_alignment(name):
    sid = SourceId.ext(name)
    assert str(sid) == "ext:" + name
    assert SourceId.parse(str(sid)) == sid
    assert as_source_id(sid) is sid
    assert as_source_id(str(sid)) == sid
    assert parse_source_ids([str(sid)])[0] == sid
    table = SourceTable(pd.DataFrame({"source_id": [str(sid), "desi:00011"]}))
    assert table.id_strings().tolist() == [str(sid), "desi:11"]
    other = SourceTable(pd.DataFrame({"source_id": ["desi:11", str(sid)], "x": [2, 1]}))
    assert table.join_by_id(other).column("x").tolist() == [1, 2]


@pytest.mark.parametrize(
    "name",
    [
        "",
        "a" * 65,
        "_q",
        ".q",
        "+q",
        "-q",
        "q:1",
        "q/1",
        "q 1",
        "q\n",
        "é",
        "源",
        17,
        None,
    ],
)
def test_invalid_external_names(name):
    with pytest.raises(ValueError, match="external source name"):
        SourceId.ext(name)
    if isinstance(name, str) and name:
        with pytest.raises(ValueError):
            SourceId.parse("ext:" + name)


def test_external_case_and_legacy_sorting_are_not_normalized():
    ids = ["sdss:01-02-03", "desi:00011", "ext:q", "ext:Q", "desi:12"]
    canonical = [str(s) for s in parse_source_ids(ids)]
    assert sorted(canonical) == ["desi:11", "desi:12", "ext:Q", "ext:q", "sdss:1-2-3"]
    assert SourceId.ext("Q") != SourceId.ext("q")


def test_external_scatter_uses_only_explicit_survey_pair():
    sources = SourceTable(
        pd.DataFrame({"source_id": ["ext:q", "desi:11"], "survey": ["ext", "desi"]})
    )
    fits = FitTable(
        pd.DataFrame(
            {
                "source_id": ["ext:q", "desi:11"],
                "fit_id": ["own", "legacy"],
                "log_cf": [-0.3, -0.9],
            }
        )
    )
    got = scatter_fit_columns(sources, fits, [("ext", "own")], ["log_cf"])["log_cf"]
    assert np.array_equal(got, [-0.3, np.nan], equal_nan=True)


def _empty(cls):
    return cls(
        **{
            f.name: np.asarray([], dtype=object if f.name == "source_id" else float)
            for f in fields(cls)
        }
    )


def _catalog_inputs():
    return dict(
        sdss=_empty(photometry_rows.SdssRows),
        desi_opt=_empty(photometry_rows.DesiOpticalRows),
        desi_w12=_empty(photometry_rows.DesiW12Rows),
        allwise=pd.DataFrame({"source_id": ["ext:q"]}),
    )


def test_external_catalog_assembly_is_explicitly_unsupported(tmp_path):
    parent = SourceTable(
        pd.DataFrame({"source_id": ["ext:q"], "survey": ["ext"], "z": [1.0]})
    )
    with pytest.raises(ContractError, match="ext"):
        build_sample_photometry(parent, **_catalog_inputs())
    with pytest.raises(ContractError, match="ext"):
        linear_sample_from_catalogs(
            parent,
            allwise=pd.DataFrame(),
            lyke_path=tmp_path / "none",
            bl_optical_path=tmp_path / "none",
            bl_wise_path=tmp_path / "none",
        )


@pytest.mark.parametrize(
    "name",
    ["load_sdss_photometry_by_id", "load_desi_optical_by_id", "load_desi_bl_w12_by_id"],
)
def test_external_survey_rows_refuse_before_open(tmp_path, name):
    with pytest.raises(ContractError, match="requires"):
        getattr(photometry_rows, name)(tmp_path / "missing", ["ext:q"])


@pytest.mark.parametrize(
    "name",
    [
        "load_sdss_ls_w34_by_id",
        "load_sdss_ls_w12_by_id",
        "load_desi_ls_w34_by_id",
        "load_desi_ls_w12_by_id",
        "load_ls_w34_by_id",
    ],
)
def test_external_ls_catalog_rows_are_not_reinterpreted(tmp_path, name):
    if name.startswith("load_sdss"):
        args = (tmp_path / "missing",) * 3 + (["ext:q"],)
    elif name.startswith("load_desi"):
        args = (tmp_path / "missing",) * 2 + (["ext:q"],)
    else:
        args = ({}, ["ext:q"])
    with pytest.raises(ContractError):
        getattr(ls_dr9_w34, name)(*args)


def test_external_long_products_roundtrip_and_count():
    kwargs = _catalog_inputs()
    kwargs.pop("allwise")
    parent = SourceTable(
        pd.DataFrame({"source_id": ["ext:q"], "survey": ["ext"], "z": [1.0]})
    )
    record = SourcePhotometry(
        "ext:q", 1.0, (BandMeasurement("decam_g", -1.0, 0.5, "test", "own"),)
    )
    long, sources, summary = photometry_products([record], parents=parent, **kwargs)
    assert summary["n_ext"] == 1
    assert summary["n_sdss"] == summary["n_desi"] == 0
    assert source_photometry_from_products(long, sources) == [record]
    a = photometry_chunk_input_hash(
        source_ids=["ext:q"], z=[1.0], survey=["ext"], input_contract={"kind": "test"}
    )
    b = photometry_chunk_input_hash(
        source_ids=["ext:q"], z=[1.0], survey=["desi"], input_contract={"kind": "test"}
    )
    assert a != b


@pytest.mark.parametrize(
    "fn", [build.build_one_file, coverage_audit.audit_one_spectrum]
)
def test_external_native_spectrum_readers_are_unsupported(tmp_path, fn):
    with pytest.raises(ContractError, match="survey"):
        fn(tmp_path / "missing", survey="ext")


def test_external_spectrum_resolver_contract_and_builder_do_not_fall_into_sdss(
    tmp_path,
):
    with pytest.raises(ContractError, match="survey"):
        build.spectrum_path_for(
            "ext:q", survey="ext", spec_dir=tmp_path, sdss_rows={"ext:q": 7}
        )
    with pytest.raises(ContractError, match="survey"):
        build.input_contract(["ext:q"], survey="ext", spec_dir=tmp_path)
    out = tmp_path / "must_not_create"
    with pytest.raises(ContractError, match="survey"):
        build.build_specm_survey(["ext:q"], survey="ext", spec_dir=tmp_path, outdir=out)
    assert not out.exists()


def test_generic_spectral_bundle_supports_ext_but_survey_coverage_refuses_it(tmp_path):
    data = np.ones((1, 2, 5000))
    external = SpecmBundle(data, ["ext:q"])
    assert availability.specm_available_mask(
        ["ext:q", "ext:missing"], external
    ).tolist() == [True, False]
    sdss = SpecmBundle(data, ["sdss:1-2-3"])
    with pytest.raises(ContractError, match="ext"):
        availability.coverage_from_processed(["ext:q"], sdss=sdss)
    with pytest.raises(ContractError, match="ext"):
        availability.coverage_from_processed(["sdss:1-2-3"], sdss=external)
    npy, ids = tmp_path / "specm.npy", tmp_path / "ids.parquet"
    sdss.save(npy, ids)
    with pytest.raises(ContractError, match="ext"):
        availability.coverage_from_processed_files(
            ["ext:q"], sdss_npy=npy, sdss_ids=ids
        )


def test_generic_calibration_bins_keep_external_survey_label():
    result = bin_tests(pd.DataFrame({"survey": ["ext"] * 30}), np.zeros(30))
    assert result["bins"]["survey"]["ext"] == {"n": 30, "median_r": 0.0, "pass": True}
