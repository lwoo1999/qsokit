"""Frozen numerical contracts for equiv_data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from goldenutil import GoldenCase, checked_call, same
from qsokit.binning import bin_equal_n
from qsokit.catalogs.io import as_array, col, open_table
from qsokit.catalogs.match import match_source_ids
from qsokit.errors import ContractError
from qsokit.hashing import canonical_dumps, file_sha256, sha256_obj
from qsokit.ids import SourceId, as_source_id
from qsokit.table import FitTable, SourceTable, assert_aligned, scatter_fit_columns


class _PaperFit(FitTable):
    ALLOWED_FIT_IDS = frozenset(f"fit_{i}" for i in range(11))


def _same_ids(left, right):
    assert [(s.survey, s.key) for s in left] == [(s.survey, s.key) for s in right]


def test_source_id_parse_and_as_source_id_match():
    golden = GoldenCase("equiv_data__source_id_parse_and_as_source_id_match", "")
    samples = [
        "sdss:7167-56604-12",
        "desi:0007",
        "sdss:01-02-03",
        f"desi:{2**100 + 3}",
        "desi:1",
        "sdss:1-2-3",
    ]
    for text in samples:
        got = checked_call(lambda text=text: SourceId.parse(text), golden("line_92_19"))
        _same_ids([got], golden("line_96_25"))
        same(str(got), golden("line_97_27"))
        wrapped = checked_call(
            lambda text=text: as_source_id(text), golden("line_98_31")
        )
        _same_ids([wrapped], golden("line_102_29"))
    bad = [
        "7167-56604-12",
        "sdss:",
        "foo:1",
        "desi:abc",
        "sdss:1-2",
        "0",
        "",
        "desi:-1",
        "sdss:-1-2-3",
        " desi:1",
        "desi:1 ",
    ]
    for text in bad:
        checked_call(lambda text=text: SourceId.parse(text), golden("line_117_8"))
    own = SourceId("foo", "bar")
    assert as_source_id(own) is own
    golden.finish()


def _random_rows(rng, n):
    rows = []
    for i in range(n):
        if i % 2 == 0:
            sid = f"sdss:{1000 + i}-{55000 + i}-{10 + i}"
            survey = "sdss"
        else:
            sid = f"desi:{10**6 + i}"
            survey = "desi"
        rows.append(
            {
                "z": float(rng.normal()) if rng.random() > 0.05 else np.nan,
                "source_id": sid,
                "survey": survey,
                "flag": int(rng.integers(0, 2)),
            }
        )
    order = rng.permutation(n)
    frame = pd.DataFrame([rows[i] for i in order])
    return frame[["z", "source_id", "survey", "flag"]]


def test_source_table_matches_on_random_mixed_and_boundary_inputs():
    golden = GoldenCase(
        "equiv_data__source_table_matches_on_random_mixed_and_boundary_inputs", ""
    )
    rng = np.random.default_rng(20261022)
    frames = [
        _random_rows(rng, 40),
        _random_rows(rng, 1),
        pd.DataFrame(
            {"source_id": pd.Series(dtype=object), "z": pd.Series(dtype=float)}
        ),
        pd.DataFrame(
            {
                "source_id": ["desi:0007", "sdss:01-02-03"],
                "survey": ["desi", "sdss"],
                "z": [0.1, np.nan],
                "flag": [1, 0],
            }
        ),
    ]
    for frame in frames:
        got = SourceTable(frame)
        same(got.frame, golden("line_169_31"))
        _same_ids(got.ids(), golden("line_170_29"))
        same(got.id_strings(), golden("line_171_38"))
        same(
            got.bool_mask("flag")
            if "flag" in frame.columns
            else np.zeros(0, dtype=bool),
            golden("line_176_12"),
        )
        if len(got) > 1:
            q_shuf = got.shuffled(np.random.default_rng(3))
            same(q_shuf.frame, golden("line_183_38"))
            restored_q = q_shuf.reorder_to(got.id_strings())
            same(restored_q.frame, golden("line_186_42"))
    raw = pd.DataFrame({"source_id": ["desi:0007"], "z": [0.2]})
    q_table = SourceTable(raw, copy=False)
    same(q_table.frame, golden("line_191_31"))
    same(raw, golden("line_192_21"))
    for bad in (
        pd.DataFrame({"z": [1.0]}),
        pd.DataFrame({"source_id": ["desi:1", None]}),
        pd.DataFrame({"source_id": ["desi:7", "desi:0007"]}),
        pd.DataFrame({"source_id": [np.nan]}),
    ):
        checked_call(lambda bad=bad: SourceTable(bad), golden("line_199_8"))
    golden.finish()


def test_joins_overlay_assign_and_alignment_match(tmp_path):
    golden = GoldenCase(
        "equiv_data__joins_overlay_assign_and_alignment_match", "", tmp_path=tmp_path
    )
    rng = np.random.default_rng(11)
    frame = _random_rows(rng, 12)
    left = SourceTable(frame)
    right_ids = list(left.id_strings())
    rng.shuffle(right_ids)
    right = pd.DataFrame({"source_id": right_ids, "l_dust": rng.normal(size=len(left))})
    same(left.join_by_id(right).frame, golden("line_213_8"))
    overlap = frame[["source_id", "z"]].copy()
    checked_call(lambda: left.join_by_id(overlap), golden("line_216_4"))
    z_new = left.column("z") + 1.0
    overlay = pd.DataFrame(
        {"source_id": list(reversed(right_ids)), "z": list(reversed(z_new))}
    )
    same(left.overlay_by_source_id(overlay, ["z"]).frame, golden("line_229_8"))
    checked_call(
        lambda: left.overlay_by_source_id(overlay, ["missing"]), golden("line_231_4")
    )
    assigned = left.assign(extra=np.arange(len(left)))
    same(assigned.frame, golden("line_237_32"))
    checked_call(lambda: left.assign(extra=1.0), golden("line_238_4"))
    ids = list(left.id_strings())
    checked_call(
        lambda: assert_aligned(ids, list(reversed(ids)), name="members"),
        golden("line_243_4"),
    )
    checked_call(
        lambda: assert_aligned(ids[:1], ids, name="members"), golden("line_247_4")
    )
    checked_call(lambda: left.reorder_to(ids[:-1]), golden("line_251_4"))
    checked_call(lambda: left.reorder_to(["desi:999"] + ids[1:]), golden("line_255_4"))
    path_q = tmp_path / "q.parquet"
    left.to_parquet(path_q)
    same(SourceTable.from_parquet(path_q).frame, golden("line_265_8"))
    golden.finish()


def test_fit_table_whitelist_matches_reference_and_default_is_open():
    golden = GoldenCase(
        "equiv_data__fit_table_whitelist_matches_reference_and_default_is_open", ""
    )
    rows = []
    for i, fit_id in enumerate(golden("line_271_31")):
        rows.append(
            {
                "chi2": float(i),
                "source_id": f"desi:{i + 1}",
                "fit_id": fit_id,
                "nband": 7,
            }
        )
    frame = pd.DataFrame(rows).sample(frac=1, random_state=4).reset_index(drop=True)
    same(_PaperFit(frame).frame, golden("line_281_40"))
    for fit_id in golden("line_282_18"):
        same(_PaperFit(frame).for_fit(fit_id), golden("line_285_12"))
    unknown = pd.DataFrame(
        {"source_id": ["desi:1", "desi:2"], "fit_id": ["b", "a"], "chi2": [1.0, 2.0]}
    )
    checked_call(lambda: _PaperFit(unknown), golden("line_294_4"))
    kept = _PaperFit(frame)
    checked_call(lambda: kept.for_fit("not_a_fit"), golden("line_297_4"))
    known_dup = golden("line_299_16")
    checked_call(lambda: FitTable(known_dup), golden("line_302_4"))
    checked_call(lambda: _PaperFit(known_dup), golden("line_303_4"))
    duplicate = pd.DataFrame(
        {"source_id": ["desi:1", "desi:1"], "fit_id": ["custom", "custom"]}
    )
    with pytest.raises(ContractError, match="duplicate"):
        FitTable(duplicate)
    lone = pd.DataFrame(
        {"source_id": ["desi:1"], "fit_id": ["not_a_fit"], "chi2": [1.0]}
    )
    assert FitTable(lone).frame["fit_id"].tolist() == ["not_a_fit"]
    missing = pd.DataFrame({"source_id": ["desi:1"], "chi2": [1.0]})
    checked_call(lambda: FitTable(missing), golden("line_320_4"))
    golden.finish()


def test_scatter_matches_reference_after_shuffle():
    golden = GoldenCase("equiv_data__scatter_matches_reference_after_shuffle", "")
    rng = np.random.default_rng(19)
    rows = []
    fit_rows = []
    sdss_fit = "fit_0"
    desi_fit = "fit_2"
    for i in range(16):
        survey = "sdss" if i % 2 == 0 else "desi"
        sid = (
            f"sdss:{3000 + i}-56000-{i + 1}" if survey == "sdss" else f"desi:{900 + i}"
        )
        rows.append(
            {"source_id": sid, "survey": survey, "z": 0.2 + 0.01 * i, "flag": i % 2}
        )
        if i % 5 != 0:
            fit_rows.append(
                {
                    "source_id": sid,
                    "fit_id": sdss_fit if survey == "sdss" else desi_fit,
                    "log_cf": -0.2 + 0.05 * i,
                    "log_l5100_fit": 44.0 + 0.01 * i,
                }
            )
    parent_frame = pd.DataFrame(rows).sample(frac=1, random_state=1)
    fit_frame = pd.DataFrame(fit_rows).sample(frac=1, random_state=2)
    parent = SourceTable(parent_frame)
    fits = _PaperFit(fit_frame)
    mask = rng.random(len(parent)) > 0.3
    integer = mask.astype(int)
    pairs = (("sdss", sdss_fit), ("desi", desi_fit))
    columns = ("log_cf", "log_l5100_fit")
    for gate in (None, mask, integer):
        got = scatter_fit_columns(parent, fits, pairs, columns, mask=gate)
        same(list(got), golden("line_363_28"))
        for name in columns:
            same(got[name], golden("line_365_35"))
    joined = fits.join_onto(parent, fit_id=sdss_fit)
    same(joined.frame, golden("line_368_30"))
    golden.finish()


def test_bin_equal_n_matches_on_ties_nans_and_empty_tables():
    golden = GoldenCase(
        "equiv_data__bin_equal_n_matches_on_ties_nans_and_empty_tables", ""
    )
    rng = np.random.default_rng(20261022)
    n = 80
    values = rng.normal(size=n)
    values[2] = values[9]
    values[4] = values[4]
    values[7] = np.nan
    values[8] = np.inf
    rows = []
    for i, value in enumerate(values):
        survey = "sdss" if i % 3 == 0 else "desi"
        sid = f"sdss:{i + 1}-50000-1" if survey == "sdss" else f"desi:{i + 1}"
        rows.append({"source_id": sid, "survey": survey, "log_cf": value})
    order = rng.permutation(n)
    frame = pd.DataFrame([rows[i] for i in order])
    table = SourceTable(frame)
    mask = np.zeros(n, dtype=bool)
    mask[np.isfinite(table.column("log_cf"))] = True
    mask[::4] = False
    for n_bins in (1, 3, 7, n, n + 5):
        same(
            bin_equal_n(table, mask=mask, key="log_cf", n_bins=n_bins),
            golden("line_394_12"),
        )
    same(
        bin_equal_n(table, mask=np.zeros(n, dtype=bool), key="log_cf", n_bins=4),
        golden("line_398_8"),
    )
    finite = np.isfinite(table.column("log_cf"))
    checked_call(
        lambda: bin_equal_n(table, mask=np.ones(n, dtype=bool), key="log_cf", n_bins=4),
        golden("line_403_4"),
    )
    checked_call(
        lambda: bin_equal_n(table, mask=mask, key="log_cf", n_bins=0),
        golden("line_409_4"),
    )
    checked_call(
        lambda: bin_equal_n(table, mask=np.ones(n, dtype=int), key="log_cf", n_bins=2),
        golden("line_413_4"),
    )
    checked_call(lambda: bin_equal_n(table, mask, "log_cf", 4), golden("line_419_4"))
    assert finite.any()
    empty = pd.DataFrame(
        {"source_id": pd.Series(dtype=object), "log_cf": pd.Series(dtype=float)}
    )
    same(
        bin_equal_n(
            SourceTable(empty), mask=np.zeros(0, dtype=bool), key="log_cf", n_bins=3
        ),
        golden("line_431_8"),
    )
    golden.finish()


def test_catalog_readers_and_sky_match(tmp_path):
    golden = GoldenCase(
        "equiv_data__catalog_readers_and_sky_match", "", tmp_path=tmp_path
    )
    table = Table()
    table["Ra"] = [1.5, 2.5, 3.5]
    table["ID"] = np.array([3, 2, 1], dtype=np.int64)
    same(col(table, "RA"), golden("line_444_34"))
    same(as_array(table, "id", dtype=np.int64), golden("line_447_8"))
    checked_call(lambda: col(table, "DEC", "dec"), golden("line_449_4"))
    fits_path = tmp_path / "cat.fits"
    written = Table()
    written["RA"] = [180.0, 181.0, 10.0]
    written["DEC"] = [0.0, 0.5, -20.0]
    written["ID"] = np.array([11, 22, 33], dtype=np.int64)
    written.write(fits_path, overwrite=True)
    data_q, hdul_q = open_table(fits_path)
    try:
        same(list(data_q.dtype.names), golden("line_459_43"))
        for name in data_q.dtype.names:
            same(np.asarray(data_q[name]), golden("line_461_50"))
        same(as_array(data_q, "ra"), golden("line_462_44"))
    finally:
        hdul_q.close()
    csv_path = tmp_path / "cat.csv"
    written.write(csv_path, format="csv", overwrite=True)
    rec_q, handle_q = open_table(csv_path)
    assert handle_q is None and golden("line_470_32") is None
    same(list(rec_q.colnames), golden("line_471_35"))
    for name in rec_q.colnames:
        same(np.asarray(rec_q[name]), golden("line_473_45"))
    checked_call(lambda: open_table(tmp_path / "missing.fits"), golden("line_474_4"))
    cases = [
        ([180.0], [0.0], [180.0, 181.0], [0.0, 0.0], ["sdss:1-1-1", "sdss:1-1-2"], 1.0),
        (
            [181.0, 180.0],
            [0.0, 0.0],
            [180.0, 181.0],
            [0.0, 0.0],
            ["desi:1", "desi:2"],
            1.0,
        ),
        ([10.0], [20.0], [180.0], [0.0], ["sdss:1-1-1"], 0.05),
        ([0.0, 10.0], [0.0, 0.0], [0.0], [0.0], ["desi:1"], 1.0),
        ([], [], [0.0], [0.0], ["desi:1"], 1.0),
        ([np.nan], [0.0], [0.0], [0.0], ["desi:1"], 1.0),
        ([0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 1.0], ["desi:2", "desi:9"], 0.2),
    ]
    for src_ra, src_dec, cat_ra, cat_dec, cat_ids, radius in cases:
        bound = (src_ra, src_dec, cat_ra, cat_dec, cat_ids, radius)

        def _q(bound=bound):
            src_ra, src_dec, cat_ra, cat_dec, cat_ids, radius = bound
            return match_source_ids(
                src_ra, src_dec, cat_ra, cat_dec, cat_ids, radius_arcsec=radius
            )

        outcome = checked_call(_q, golden("line_509_18"))
        if outcome is not None:
            ids_q, ok_q = outcome
            same(ids_q, golden("line_512_31"))
            same(ok_q, golden("line_513_30"))
    checked_call(
        lambda: match_source_ids([0.0], [0.0], [0.0], [0.0], ["desi:1"], 1.0),
        golden("line_514_4"),
    )
    golden.finish()


def _dtype_sig(dtype: object) -> tuple:
    na = getattr(dtype, "na_value", None)
    if isinstance(na, (float, np.floating)) and np.isnan(na):
        na_token: object = ("float", "nan")
    elif na is None and (not hasattr(dtype, "na_value")):
        na_token = None
    else:
        na_token = (type(na).__name__, repr(na))
    return (type(dtype), str(dtype), getattr(dtype, "storage", None), na_token)


@pytest.mark.parametrize("dtype_name", ["str", "string", "string[pyarrow]", "object"])
def test_source_id_dtype_matches_reference_list_assignment(dtype_name: str, request):
    golden = GoldenCase(
        "equiv_data__source_id_dtype_matches_reference_list_assignment",
        request.node.callspec.id,
    )
    try:
        canonical = pd.Series(["desi:7", "sdss:1-2-3"], dtype=dtype_name)
        padded = pd.Series(["desi:0007", "sdss:01-02-03"], dtype=dtype_name)
    except (TypeError, ValueError) as exc:
        pytest.skip(f"{dtype_name} is not available: {exc}")
    for series in (canonical, padded):
        frame = pd.DataFrame({"source_id": series, "z": [0.2, 0.4]})
        caller = frame.copy()
        got = SourceTable(caller, copy=False)
        same(got.frame, golden("line_547_31"))
        same(caller, golden("line_548_28"))
        same(got.id_strings().tolist(), golden("line_549_44"))
        same(_dtype_sig(got.frame["source_id"].dtype), golden("line_551_59"))
        same(_dtype_sig(caller["source_id"].dtype), golden("line_554_56"))
    golden.finish()


def test_hashes_match_byte_for_byte(tmp_path):
    golden = GoldenCase("equiv_data__hashes_match_byte_for_byte", "", tmp_path=tmp_path)
    payloads = [b"", b"abc", b"\xff" * (1024 * 1024 + 7), "中文".encode()]
    for i, payload in enumerate(payloads):
        path = tmp_path / f"blob-{i}.bin"
        path.write_bytes(payload)
        same(file_sha256(path), golden("line_564_36"))
    checked_call(lambda: file_sha256(tmp_path), golden("line_565_4"))
    checked_call(lambda: file_sha256(tmp_path / "absent.bin"), golden("line_569_4"))
    objects = [
        {"b": 1, "a": [3, 2], "c": None},
        {"z": [1, {"b": 2, "a": None}], "m": {"k": True, "s": "中文"}},
        {"t": (1, {"b": 1, "a": 2})},
        {"a": {"b": {"c": [{"d": 1, "e": False}, {"f": "x"}]}}},
        {"n": 1, "f": 1.0, "ok": False, "empty": [], "nest": {"b": None, "a": [True]}},
        {"later": 1, "earlier": {"z": 2, "a": 3}},
    ]
    for obj in objects:
        same(canonical_dumps(obj), golden("line_582_39"))
        same(sha256_obj(obj), golden("line_583_34"))
    assert canonical_dumps({"b": 1, "a": 2}) == canonical_dumps({"a": 2, "b": 1})
    for value in (float("nan"), float("inf"), float("-inf")):
        checked_call(
            lambda value=value: canonical_dumps({"x": value}), golden("line_586_8")
        )
        checked_call(lambda value=value: sha256_obj({"x": value}), golden("line_590_8"))
    checked_call(lambda: sha256_obj({"s": {1, 2}}), golden("line_594_4"))
    checked_call(lambda: sha256_obj({"n": np.int64(3)}), golden("line_597_4"))
    golden.finish()
