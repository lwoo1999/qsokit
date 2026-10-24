"""Identity joins survive row shuffles; fit whitelists are caller-controlled."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qsokit.errors import AlignmentError, ContractError
from qsokit.ids import SourceId
from qsokit.table import (
    FIT_ID_COL,
    SOURCE_ID_COL,
    FitTable,
    SourceTable,
    assert_aligned,
)


def _sources(n: int = 6) -> SourceTable:
    rows = []
    for i in range(n):
        sid = SourceId.sdss(plate=7167, mjd=56604, fiber=i + 1)
        rows.append(
            {
                "source_id": str(sid),
                "survey": "sdss",
                "ra": 10.0 + i,
                "dec": -2.0,
                "z": 0.90 + 0.02 * i,
            }
        )
    return SourceTable.from_records(rows)


class _Restricted(FitTable):
    ALLOWED_FIT_IDS = frozenset({"sdss_oii_nb2m", "sdss_fir_nb2m"})


def test_column_names_and_open_fit_id_list():
    assert SOURCE_ID_COL == "source_id"
    assert FIT_ID_COL == "fit_id"
    assert FitTable.ALLOWED_FIT_IDS is None
    assert _Restricted.ALLOWED_FIT_IDS == frozenset({"sdss_oii_nb2m", "sdss_fir_nb2m"})


def test_duplicate_source_id_rejected():
    t = _sources(2)
    frame = pd.concat([t.frame, t.frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ContractError, match="duplicate"):
        SourceTable(frame)


def test_canonical_duplicates_and_null_source_id():
    frame = pd.DataFrame({"source_id": ["desi:7", "desi:0007"]})
    with pytest.raises(ContractError, match="duplicate source_id: desi:7"):
        SourceTable(frame)
    raw = pd.DataFrame({"source_id": ["desi:0007"], "z": [0.1]})
    copied = raw.copy()
    table = SourceTable(raw, copy=False)
    assert raw["source_id"].tolist() == ["desi:7"]
    assert copied["source_id"].tolist() == ["desi:0007"]
    assert table.id_strings().tolist() == ["desi:7"]
    blank = pd.DataFrame({"source_id": ["desi:1", None]})
    with pytest.raises(ContractError, match="null source_id"):
        SourceTable(blank)
    with pytest.raises(ContractError, match="missing column 'source_id'"):
        SourceTable(pd.DataFrame({"z": [1.0]}))


def test_join_by_id_after_shuffle():
    left = _sources()
    truth = {sid: float(i) for i, sid in enumerate(left.id_strings())}
    right = pd.DataFrame(
        {
            "source_id": left.id_strings(),
            "l_dust": [truth[s] for s in left.id_strings()],
        }
    )
    rng = np.random.default_rng(20260912)
    shuffled = left.shuffled(rng)
    assert list(shuffled.id_strings()) != list(left.id_strings())
    joined = shuffled.join_by_id(right)
    for sid, value in zip(joined.id_strings(), joined.column("l_dust"), strict=True):
        assert value == truth[sid]


def test_join_refuses_overlapping_columns():
    left = _sources()
    right = left.frame[["source_id", "z"]].copy()
    with pytest.raises(ContractError, match="overlapping"):
        left.join_by_id(right)


def test_join_does_not_canonicalize_a_raw_frame():
    left = SourceTable.from_records([{"source_id": "desi:7", "z": 0.2}])
    right = pd.DataFrame({"source_id": ["desi:0007"], "l_dust": [1.0]})
    joined = left.join_by_id(right)
    assert np.isnan(joined.column("l_dust")[0])
    over = left.overlay_by_source_id(right, ["l_dust"])
    assert over.column("l_dust")[0] == 1.0


def test_overlay_by_source_id_replaces_same_name():
    left = _sources()
    z_new = left.column("z") + 1.0
    right = pd.DataFrame(
        {
            "source_id": list(reversed(list(left.id_strings()))),
            "z": list(reversed(list(z_new))),
        }
    )
    over = left.overlay_by_source_id(right, ["z"])
    np.testing.assert_array_equal(over.column("z"), z_new)
    assert list(over.id_strings()) == list(left.id_strings())
    with pytest.raises(ContractError, match=r"overlay missing columns \['nope'\]"):
        left.overlay_by_source_id(right, ["nope"])


def test_reorder_to_and_assert_aligned():
    table = _sources()
    rng = np.random.default_rng(1)
    shuffled = table.shuffled(rng)
    restored = shuffled.reorder_to(table.id_strings())
    assert_aligned(restored.id_strings(), table.id_strings())
    np.testing.assert_array_equal(restored.column("ra"), table.column("ra"))


def test_assert_aligned_detects_permutation():
    table = _sources()
    shuffled = table.shuffled(np.random.default_rng(2))
    with pytest.raises(AlignmentError):
        assert_aligned(table.id_strings(), shuffled.id_strings())


def test_assert_aligned_reports_the_first_mismatch():
    with pytest.raises(AlignmentError, match="first mismatch at index 1"):
        assert_aligned(["desi:1", "desi:2"], ["desi:1", "desi:9"], name="members")
    with pytest.raises(
        AlignmentError,
        match="members not aligned: len 1 vs 2; first mismatch at index length",
    ):
        assert_aligned(["desi:1"], ["desi:1", "desi:2"], name="members")


def test_reorder_missing_and_short_lists():
    table = _sources(2)
    with pytest.raises(AlignmentError, match="reorder missing 1 ids, e.g. desi:9"):
        table.reorder_to(["desi:9", str(SourceId.sdss(7167, 56604, 1))])
    with pytest.raises(AlignmentError, match="reorder would drop 1 rows"):
        table.reorder_to([str(SourceId.sdss(7167, 56604, 1))])


def test_bool_mask_and_assign():
    table = _sources(3)
    flagged = table.assign(flag=np.array([1, 0, 1]))
    np.testing.assert_array_equal(flagged.bool_mask("flag"), [True, False, True])
    nullable = table.frame.copy()
    nullable["flag"] = pd.Series([True, pd.NA, False], dtype="boolean")
    np.testing.assert_array_equal(
        SourceTable(nullable).bool_mask("flag"), [True, False, False]
    )
    bad = table.assign(flag=np.array(["yes", "no", "maybe"]))
    with pytest.raises(ContractError, match="must be bool"):
        bad.bool_mask("flag")
    with pytest.raises(
        ContractError, match=r"'z' length \(\) does not match table \(3,\)"
    ):
        table.assign(z=1.0)


def test_fit_table_join_does_not_put_chi2_on_parent():
    sources = _sources(3)
    ids = list(sources.id_strings())
    fits = FitTable(
        pd.DataFrame(
            {
                "source_id": ids + ids,
                "fit_id": ["sdss_oii_nb2m"] * 3 + ["sdss_fir_nb2m"] * 3,
                "chi2": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
                "nband": [7] * 6,
            }
        )
    )
    assert "chi2" not in sources.frame.columns
    oii = fits.join_onto(sources, fit_id="sdss_oii_nb2m")
    np.testing.assert_array_equal(oii.column("chi2"), [1.0, 2.0, 3.0])
    fir = fits.join_onto(sources, fit_id="sdss_fir_nb2m")
    np.testing.assert_array_equal(fir.column("chi2"), [10.0, 20.0, 30.0])


def test_default_fit_table_accepts_any_fit_id():
    table = FitTable(
        pd.DataFrame(
            {
                "source_id": [str(SourceId.desi(1))],
                "fit_id": ["legacy_chi2_100"],
                "chi2": [1.0],
            }
        )
    )
    assert table.frame["fit_id"].tolist() == ["legacy_chi2_100"]
    assert table.for_fit("legacy_chi2_100")["chi2"].tolist() == [1.0]


def test_fit_table_subclass_rejects_unknown_fit_id():
    with pytest.raises(ContractError) as exc:
        _Restricted(
            pd.DataFrame(
                {
                    "source_id": [str(SourceId.desi(1)), str(SourceId.desi(2))],
                    "fit_id": ["b", "a"],
                    "chi2": [1.0, 2.0],
                }
            )
        )
    assert str(exc.value) == "unknown fit_id: ['a', 'b']"
    kept = _Restricted(
        pd.DataFrame(
            {
                "source_id": [str(SourceId.desi(1))],
                "fit_id": ["sdss_oii_nb2m"],
                "chi2": [1.0],
            }
        )
    )
    with pytest.raises(ContractError) as exc:
        kept.for_fit("legacy_chi2_100")
    assert str(exc.value) == "unknown fit_id: legacy_chi2_100"


def test_fit_table_duplicate_and_missing_columns():
    with pytest.raises(ContractError, match=r"FitTable missing columns \['fit_id'\]"):
        FitTable(pd.DataFrame({"source_id": ["desi:1"]}))
    with pytest.raises(ContractError, match="duplicate \\(source_id, fit_id\\)"):
        FitTable(
            pd.DataFrame(
                {
                    "source_id": ["desi:1", "desi:1"],
                    "fit_id": ["custom", "custom"],
                }
            )
        )


def test_left_join_success_nan_is_false():
    sources = _sources(3)
    ids = list(sources.id_strings())
    fits = FitTable(
        pd.DataFrame(
            {
                "source_id": ids[:2],
                "fit_id": ["sdss_oii_nb2m", "sdss_oii_nb2m"],
                "chi2": [1.0, 2.0],
                "nband": [7, 7],
                "success": [True, True],
            }
        )
    )
    joined = fits.join_onto(sources, fit_id="sdss_oii_nb2m")
    np.testing.assert_array_equal(joined.bool_mask("success"), [True, True, False])


def test_parquet_roundtrip(tmp_path):
    table = _sources()
    path = tmp_path / "nested" / "sources.parquet"
    table.to_parquet(path)
    loaded = SourceTable.from_parquet(path)
    assert_aligned(loaded.id_strings(), table.id_strings())
    fits = FitTable(
        pd.DataFrame(
            {
                "source_id": list(table.id_strings()),
                "fit_id": ["sdss_oii_nb2m"] * len(table),
                "chi2": np.arange(len(table), dtype=float),
            }
        )
    )
    fit_path = tmp_path / "fits.parquet"
    fits.to_parquet(fit_path)
    assert_aligned(
        FitTable.from_parquet(fit_path).frame["source_id"], table.id_strings()
    )
