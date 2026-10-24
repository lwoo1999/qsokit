"""Bitwise checks against the pre-optimization data-model code."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tests._legacy_ids import legacy_canonical_strings, legacy_parse, legacy_parse_many
from tests._legacy_table import (
    legacy_fit_frame,
    legacy_scatter,
    legacy_source_frame,
)

from qsokit.errors import ContractError
from qsokit.ids import (
    _CANONICAL_SOURCE_ID_RE,
    SourceId,
    as_source_id,
    parse_source_ids,
)
from qsokit.table import FitTable, SourceTable, scatter_fit_columns

PAIRS = (("sdss", "sdss_oii_nb2m"), ("desi", "desi_oii_nb2m"))


def _outcome(fn, *args, **kwargs):
    try:
        return ("ok", fn(*args, **kwargs))
    except Exception as exc:
        return ("err", type(exc), exc.args)


def _assert_scatter(new, old) -> None:
    assert new[0] == old[0]
    if new[0] == "err":
        assert new[1:] == old[1:]
        return
    got, expect = new[1], old[1]
    assert got.keys() == expect.keys()
    for key in got:
        assert got[key].dtype == expect[key].dtype
        assert np.array_equal(got[key], expect[key], equal_nan=True)


def _dtype_sig(dtype: object) -> tuple:
    na = getattr(dtype, "na_value", None)
    if isinstance(na, (float, np.floating)) and np.isnan(na):
        na_token: object = ("float", "nan")
    elif na is None and not hasattr(dtype, "na_value"):
        na_token = None
    else:
        na_token = (type(na).__name__, repr(na))
    return (type(dtype), str(dtype), getattr(dtype, "storage", None), na_token)


def _assert_frame(got: pd.DataFrame, expect: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        got,
        expect,
        check_dtype=True,
        check_exact=False,
        check_index_type=True,
        rtol=0,
        atol=0,
    )


def _strings() -> list[object]:
    values: list[object] = [
        "",
        "0",
        "desi:",
        ":1",
        "desi:0",
        "desi:7",
        "desi:0007",
        "desi:00",
        "desi:abc",
        "desi:+1",
        "desi:-1",
        "desi:1a",
        "desi: 1",
        "foo:1",
        "SDSS:1-2-3",
        "sdss:",
        "sdss:1-2",
        "sdss:1-2-3-4",
        "sdss:1--3",
        "sdss:01-02-03",
        "sdss:0-0-0",
        "sdss:10-010-3",
        "sdss:1-2-x",
        f"desi:{2**100 + 3}",
        "desi:" + format(2**100 + 3, "0200"),
        "desi:\u0661",
        "desi:\u00b2",
        "sdss:1-2-\u0663",
        np.str_("desi:7"),
        np.str_("desi:0007"),
        np.str_("sdss:01-02-03"),
        None,
        1,
        1.5,
        b"desi:1",
        pd.NA,
    ]
    rng = np.random.default_rng(20261022)
    alphabet = list("desi:sd-0123456789xyz \u0661")
    for _ in range(1500):
        length = int(rng.integers(0, 24))
        picks = rng.integers(0, len(alphabet), size=length)
        values.append("".join(alphabet[i] for i in picks))
    for i in range(400):
        values.append(f"sdss:{1000 + i}-{55000 + (i % 8000)}-{(i % 500) + 1}")
        values.append(f"desi:{i + 1}")
        values.append(f"desi:{i:04d}")
        values.append(f"sdss:{i:03d}-{50000 + i:05d}-{(i % 50) + 1:02d}")
    return values


def test_parse_matches_legacy_values_and_errors():
    for value in _strings():
        new = _outcome(SourceId.parse, value)
        old = _outcome(legacy_parse, value)
        assert new == old, value
        if new[0] == "ok":
            assert as_source_id(value) == old[1]
    valid = [v for v in _strings() if _outcome(legacy_parse, v)[0] == "ok"]
    assert parse_source_ids(valid) == legacy_parse_many(valid)
    bad = np.array(["desi:7", "sdss:01-02-03", "nope"], dtype=object)
    assert _outcome(parse_source_ids, bad) == _outcome(legacy_parse_many, bad)


def test_canonical_regex_is_exactly_the_identity_set():
    texts = [v for v in _strings() if isinstance(v, str)]
    mask = pd.Series(texts, dtype="str").str.fullmatch(_CANONICAL_SOURCE_ID_RE)
    assert bool(mask.notna().all())
    for text, matched in zip(texts, mask.tolist(), strict=True):
        parsed = _outcome(SourceId.parse, text)
        legacy = _outcome(legacy_parse, text)
        assert parsed == legacy
        if matched:
            assert parsed == ("ok", SourceId.parse(text))
            assert str(parsed[1]) == text
            assert str(legacy[1]) == text


def test_source_table_frames_match_legacy_on_mixed_ids():
    rng = np.random.default_rng(7)
    n = 4000
    sdss = np.array(
        [f"sdss:{i:04d}-{55000 + (i % 30)}-{(i % 20) + 1:02d}" for i in range(n // 2)]
    )
    desi = np.array([f"desi:{i + 1:05d}" for i in range(n - n // 2)])
    ids = np.concatenate([sdss, desi])
    order = rng.permutation(n)
    frame = pd.DataFrame(
        {
            "source_id": pd.Series(ids[order], dtype="str"),
            "survey": np.where(
                np.char.startswith(ids[order].astype(str), "sdss"), "sdss", "desi"
            ),
            "z": rng.normal(size=n),
            "note": pd.Series(["中文", None] * (n // 2), dtype=object),
        }
    )
    frame.index = np.arange(100, 100 + n)
    got = SourceTable(frame)
    expect = legacy_source_frame(frame)
    _assert_frame(got.frame, expect)
    assert got.ids() == legacy_parse_many(expect["source_id"])
    assert got.id_strings().tolist() == legacy_canonical_strings(frame["source_id"])


def test_object_dtype_and_copy_false_match_legacy():
    frame = pd.DataFrame(
        {
            "source_id": [np.str_("desi:0007"), "sdss:01-02-03", "desi:8"],
            "z": [0.1, np.nan, 0.3],
        }
    )
    frame["source_id"] = frame["source_id"].astype(object)
    frame.index = [4, 9, 1]
    caller = frame.copy()
    got = SourceTable(caller, copy=False)
    expect_caller = frame.copy()
    expect = legacy_source_frame(expect_caller, copy=False)
    _assert_frame(got.frame, expect)
    _assert_frame(caller, expect_caller)

    dup = pd.DataFrame({"source_id": pd.Series(["desi:7", "desi:0007"], dtype=object)})
    left = dup.copy()
    right = dup.copy()
    new = _outcome(SourceTable, left, copy=False)
    old = _outcome(legacy_source_frame, right, copy=False)
    assert new[0] == "err" and new[1:] == old[1:]
    _assert_frame(left, right)

    blank = pd.DataFrame({"source_id": ["desi:1", None]})
    assert _outcome(SourceTable, blank) == _outcome(legacy_source_frame, blank)
    bad = pd.DataFrame({"source_id": ["desi:1", "nope"]})
    snapshot = bad.copy()
    assert _outcome(SourceTable, bad, copy=False) == _outcome(
        legacy_source_frame, snapshot, copy=False
    )
    _assert_frame(bad, snapshot)
    arabic = pd.DataFrame({"source_id": ["desi:\u0661", "sdss:1-2-3"], "z": [1.0, 2.0]})
    _assert_frame(SourceTable(arabic).frame, legacy_source_frame(arabic))


def test_fit_table_and_join_match_legacy():
    frame = pd.DataFrame(
        {
            "source_id": pd.Series(["desi:0007", "desi:7", "sdss:1-2-3"], dtype="str"),
            "fit_id": ["a", "b", "a"],
            "chi2": [1, 2, 3],
        }
    )
    parent = SourceTable(
        pd.DataFrame({"source_id": ["desi:7", "sdss:01-02-03", "desi:9"]})
    )
    fits = FitTable(frame)
    _assert_frame(fits.frame, legacy_fit_frame(frame))
    joined = fits.join_onto(parent, fit_id="a")
    right = fits.for_fit("a")
    merged = parent.frame.merge(right, on="source_id", how="left", validate="1:1")
    _assert_frame(joined.frame, legacy_source_frame(merged, copy=False))

    other = pd.DataFrame({"source_id": ["desi:0008"], "v": [3]})
    got = parent.join_by_id(other, how="right")
    merged = parent.frame.merge(other, on="source_id", how="right", validate="1:1")
    _assert_frame(got.frame, legacy_source_frame(merged, copy=False))


def test_scatter_matches_legacy_including_mask_and_misses():
    rng = np.random.default_rng(11)
    n = 1500
    ids = []
    survey = []
    for i in range(n):
        if i % 2 == 0:
            ids.append(f"sdss:{1000 + i // 2}-{56000 + (i % 10)}-{(i % 40) + 1}")
            survey.append("sdss")
        else:
            ids.append(f"desi:{i:04d}")
            survey.append("desi")
    parent = SourceTable(
        pd.DataFrame(
            {
                "source_id": ids,
                "survey": survey,
                "z": rng.normal(size=n),
                "log_mbh": rng.normal(size=n),
            }
        )
    )
    pick = rng.choice(n, size=400, replace=False)
    sub = parent.frame.iloc[pick]
    fits = FitTable(
        pd.DataFrame(
            {
                "source_id": sub["source_id"].tolist(),
                "fit_id": np.where(
                    sub["survey"].to_numpy() == "sdss",
                    "sdss_oii_nb2m",
                    "desi_oii_nb2m",
                ),
                "chi2": rng.normal(size=pick.size),
                "nband": np.int32(7),
                "log_cf": rng.normal(size=pick.size),
            }
        )
    )
    mask = rng.random(n)
    mask[::17] = np.nan
    got = scatter_fit_columns(
        parent, fits, PAIRS, ("log_cf", "chi2", "nband"), mask=mask
    )
    old = legacy_scatter(parent, fits, PAIRS, ("log_cf", "chi2", "nband"), mask=mask)
    assert got.keys() == old.keys()
    for key in got:
        assert got[key].dtype == old[key].dtype
        assert np.array_equal(got[key], old[key], equal_nan=True)

    closed = np.zeros(n, dtype=bool)
    _assert_scatter(
        _outcome(
            scatter_fit_columns,
            parent,
            fits,
            (("sdss", "not-a-fit"),),
            ("log_cf",),
            mask=closed,
        ),
        _outcome(
            legacy_scatter,
            parent,
            fits,
            (("sdss", "not-a-fit"),),
            ("log_cf",),
            mask=closed,
        ),
    )


ID_DTYPES = ("str", "string", "string[pyarrow]", "object")


def _series_or_skip(values: list[str], dtype_name: str) -> pd.Series:
    try:
        return pd.Series(values, dtype=dtype_name)
    except (TypeError, ValueError) as exc:
        pytest.skip(f"{dtype_name} is not available: {exc}")


@pytest.mark.parametrize("dtype_name", ID_DTYPES)
def test_string_dtypes_match_list_assignment(dtype_name: str):
    canonical = _series_or_skip(["desi:7", "sdss:1-2-3"], dtype_name)
    frame = pd.DataFrame({"source_id": canonical, "z": [0.2, 0.4]})
    caller = frame.copy()
    expect_caller = frame.copy()
    got = SourceTable(caller, copy=False)
    expect = legacy_source_frame(expect_caller, copy=False)
    _assert_frame(got.frame, expect)
    _assert_frame(caller, expect_caller)
    assert _dtype_sig(got.frame["source_id"].dtype) == _dtype_sig(
        expect["source_id"].dtype
    )
    assert _dtype_sig(caller["source_id"].dtype) == _dtype_sig(
        expect_caller["source_id"].dtype
    )

    padded = _series_or_skip(["desi:0007", "sdss:01-02-03"], dtype_name)
    raw = pd.DataFrame({"source_id": padded, "z": [0.1, 0.2]})
    built = SourceTable(raw)
    old = legacy_source_frame(raw)
    _assert_frame(built.frame, old)
    assert built.id_strings().tolist() == ["desi:7", "sdss:1-2-3"]
    assert _dtype_sig(built.frame["source_id"].dtype) == _dtype_sig(
        old["source_id"].dtype
    )

    fits = pd.DataFrame(
        {
            "source_id": _series_or_skip(["desi:7", "sdss:1-2-3"], dtype_name),
            "fit_id": ["a", "b"],
            "chi2": [1.0, 2.0],
        }
    )
    _assert_frame(FitTable(fits).frame, legacy_fit_frame(fits))


def test_object_numpy_strings_match_list_assignment():
    frame = pd.DataFrame(
        {
            "source_id": pd.Series(
                [np.str_("desi:7"), np.str_("sdss:01-02-03")], dtype=object
            ),
            "z": [0.2, 0.4],
        }
    )
    got = SourceTable(frame)
    expect = legacy_source_frame(frame)
    _assert_frame(got.frame, expect)
    assert _dtype_sig(got.frame["source_id"].dtype) == _dtype_sig(
        expect["source_id"].dtype
    )
    assert [type(value) for value in got.frame["source_id"].tolist()] == [
        type(value) for value in expect["source_id"].tolist()
    ]


@pytest.mark.parametrize("dtype_name", ID_DTYPES)
def test_canonical_dtype_does_not_parse(monkeypatch, dtype_name: str):
    series = _series_or_skip(["desi:7", "sdss:1-2-3"], dtype_name)

    def boom(cls, value):
        raise AssertionError(f"parse called for {value!r}")

    monkeypatch.setattr(SourceId, "parse", classmethod(boom))
    table = SourceTable(pd.DataFrame({"source_id": series, "z": [0.2, 0.4]}))
    assert table.id_strings().tolist() == ["desi:7", "sdss:1-2-3"]


def test_canonical_columns_do_not_call_parse(monkeypatch):
    def boom(cls, value):
        raise AssertionError(f"parse called for {value!r}")

    frame = pd.DataFrame(
        {
            "source_id": pd.Series(["desi:7", "sdss:1-2-3"], dtype="str"),
            "survey": ["desi", "sdss"],
            "z": [0.2, 0.4],
        }
    )
    parent = SourceTable(frame)
    fits = FitTable(
        pd.DataFrame(
            {
                "source_id": pd.Series(["desi:7", "sdss:1-2-3"], dtype="str"),
                "fit_id": ["desi_oii_nb2m", "sdss_oii_nb2m"],
                "log_cf": [0.1, 0.2],
            }
        )
    )
    monkeypatch.setattr(SourceId, "parse", classmethod(boom))
    again = SourceTable(parent.frame)
    assert again.id_strings().tolist() == ["desi:7", "sdss:1-2-3"]
    assigned = parent.assign(extra=np.array([1.0, 2.0]))
    assert assigned.column("extra").tolist() == [1.0, 2.0]
    joined = fits.join_onto(parent, fit_id="desi_oii_nb2m")
    assert joined.column("log_cf")[0] == 0.1
    assert np.isnan(joined.column("log_cf")[1])
    scattered = scatter_fit_columns(
        parent,
        fits,
        PAIRS,
        ("log_cf",),
        mask=np.array([True, True]),
    )
    assert scattered["log_cf"].tolist() == [0.1, 0.2]


def test_empty_and_restricted_fit_id_errors_match_legacy():
    empty = pd.DataFrame(
        {"source_id": pd.Series(dtype="str"), "z": pd.Series(dtype=float)}
    )
    _assert_frame(SourceTable(empty).frame, legacy_source_frame(empty))
    empty_fit = pd.DataFrame(
        {
            "source_id": pd.Series(dtype="str"),
            "fit_id": pd.Series(dtype="str"),
        }
    )
    _assert_frame(FitTable(empty_fit).frame, legacy_fit_frame(empty_fit))

    class Restricted(FitTable):
        ALLOWED_FIT_IDS = frozenset({"keep"})

    bad = pd.DataFrame({"source_id": ["desi:1"], "fit_id": ["nope"]})
    assert _outcome(Restricted, bad) == _outcome(
        legacy_fit_frame, bad, allowed=Restricted.ALLOWED_FIT_IDS
    )
    good = pd.DataFrame({"source_id": ["desi:0004"], "fit_id": ["keep"], "chi2": [1]})
    _assert_frame(
        Restricted(good).frame,
        legacy_fit_frame(good, allowed=Restricted.ALLOWED_FIT_IDS),
    )


def test_overlap_and_missing_scatter_column_match():
    parent = SourceTable(pd.DataFrame({"source_id": ["desi:1"], "survey": ["desi"]}))
    fits = FitTable(
        pd.DataFrame(
            {"source_id": ["desi:1"], "fit_id": ["desi_oii_nb2m"], "chi2": [1.0]}
        )
    )
    overlap_parent = SourceTable(
        pd.DataFrame({"source_id": ["desi:1"], "survey": ["desi"], "chi2": [0.0]})
    )
    assert _outcome(
        scatter_fit_columns,
        overlap_parent,
        fits,
        (("desi", "desi_oii_nb2m"),),
        ("chi2",),
    ) == _outcome(
        legacy_scatter,
        overlap_parent,
        fits,
        (("desi", "desi_oii_nb2m"),),
        ("chi2",),
    )
    missing = _outcome(
        scatter_fit_columns,
        parent,
        fits,
        (("desi", "desi_oii_nb2m"),),
        ("log_cf",),
    )
    old = _outcome(
        legacy_scatter, parent, fits, (("desi", "desi_oii_nb2m"),), ("log_cf",)
    )
    assert missing == old
    assert missing[1] is KeyError


@pytest.mark.parametrize("dtype", ["str", object])
def test_duplicate_canonical_message_is_unchanged(dtype):
    frame = pd.DataFrame(
        {"source_id": pd.Series(["sdss:1-2-3", "sdss:1-2-3"], dtype=dtype)}
    )
    new = _outcome(SourceTable, frame)
    old = _outcome(legacy_source_frame, frame)
    assert new == old
    assert new[1] is ContractError
    assert new[2] == ("duplicate source_id: sdss:1-2-3",)
