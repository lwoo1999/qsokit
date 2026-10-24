import sqlite3

import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord

from qsokit.catalogs.ls_dr9_tap import TRACTOR_COLUMNS, query_ls_dr9
from qsokit.errors import ContractError


def candidate(ra=10.0, dec=0.0, offset=1, primary=1):
    row = dict.fromkeys(TRACTOR_COLUMNS, 1.0)
    row.update(
        ls_id=(9010 << 40) + offset,
        release=9010,
        ra=ra,
        dec=dec,
        type="PSF",
        ebv=0.02,
        brick_primary=primary,
    )
    return row


@pytest.fixture
def sql_tap(request):
    """Execute the actual emitted ADQL-compatible query against a tiny catalog."""

    def factory(records):
        conn = sqlite3.connect(":memory:")
        request.addfinalizer(conn.close)
        conn.execute("ATTACH DATABASE ':memory:' AS ls_dr9")
        types = {
            "ls_id": "INTEGER",
            "release": "INTEGER",
            "brick_primary": "INTEGER",
            "type": "TEXT",
        }
        schema = ", ".join(f"{c} {types.get(c, 'REAL')}" for c in TRACTOR_COLUMNS)
        conn.execute(f"CREATE TABLE ls_dr9.tractor ({schema})")
        placeholders = ", ".join("?" for _ in TRACTOR_COLUMNS)
        conn.executemany(
            f"INSERT INTO ls_dr9.tractor VALUES ({placeholders})",
            [[r[c] for c in TRACTOR_COLUMNS] for r in records],
        )

        def tap(query, *, first_column):
            # The response parser's declared first column must match its data.
            frame = pd.read_sql_query(query, conn)
            if frame.columns[0] != first_column:
                raise ValueError("TAP first-column mismatch")
            return frame

        return tap

    return factory


def sources(ra, dec):
    return pd.DataFrame(
        {"source_id": [f"ext:q{i}" for i in range(len(ra))], "ra": ra, "dec": dec}
    )


def test_nearest_primary_alignment_missing_and_integer_identity(sql_tap):
    rows = [
        candidate(10, offset=1, primary=0),
        candidate(10.0002, offset=3),
        candidate(10.00015, offset=5),
        candidate(10.0001, offset=4),
    ]
    result = query_ls_dr9(sources([20, 10, 10], [0, 0, 0]), tap=sql_tap(rows), chunk=2)
    assert result.source_id.tolist() == ["ext:q0", "ext:q1", "ext:q2"]
    assert result.matched.tolist() == [False, True, True]
    assert pd.isna(result.ls_id.iloc[0])
    assert result.ls_id.iloc[1:].tolist() == [(9010 << 40) + 4] * 2
    np.testing.assert_allclose(result.separation_arcsec.iloc[1:], 0.36, atol=1e-10)
    assert result.type.iloc[1:].tolist() == ["PSF", "PSF"]


@pytest.mark.parametrize(
    "ra,dec,cra,cdec",
    [
        (359.9999, 0, 0.0001, 0),
        (-0.0001, 0, 0.0001, 0),
        (0, 89.99995, 180, 89.99995),
        (0, -89.99995, 180, -89.99995),
        (0, 89.99, 1, 89.99),
        (360, 0, 0.0001, 0),
    ],
)
def test_wrap_and_polar_cones_find_real_spherical_neighbors(
    sql_tap, ra, dec, cra, cdec
):
    result = query_ls_dr9(sources([ra], [dec]), tap=sql_tap([candidate(cra, cdec)]))
    assert result.matched.tolist() == [True]
    separation = (
        SkyCoord(ra, dec, unit="deg").separation(SkyCoord(cra, cdec, unit="deg")).arcsec
    )
    assert result.separation_arcsec.iloc[0] == pytest.approx(separation, abs=1e-10)


def test_spherical_radius_not_box_is_final_match_cut(sql_tap):
    catalog = [candidate(10.0002, 0.0002)]  # in the square but outside 1 arcsec
    result = query_ls_dr9(sources([10], [0]), tap=sql_tap(catalog))
    assert not result.matched.iloc[0]
    assert pd.isna(result.ls_id.iloc[0])


def test_radius_boundary_and_empty_inputs(sql_tap):
    row = candidate(10.0001)
    separation = (
        SkyCoord(10, 0, unit="deg").separation(SkyCoord(10.0001, 0, unit="deg")).arcsec
    )
    tap = sql_tap([row])
    assert query_ls_dr9(
        sources([10], [0]), radius_arcsec=separation + 1e-8, tap=tap
    ).matched.iloc[0]
    assert not query_ls_dr9(
        sources([10], [0]), radius_arcsec=separation - 1e-8, tap=tap
    ).matched.iloc[0]
    assert query_ls_dr9(sources([], []), tap=tap).empty
    assert not query_ls_dr9(sources([10], [0]), tap=sql_tap([])).matched.iloc[0]


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"radius_arcsec": 0}, "radius_arcsec"),
        ({"radius_arcsec": np.nan}, "radius_arcsec"),
        ({"chunk": 0}, "chunk"),
        ({"chunk": 1.5}, "chunk"),
        ({"chunk": True}, "chunk"),
    ],
)
def test_invalid_query_controls_fail_before_network(kwargs, message):
    with pytest.raises(ContractError, match=message):
        query_ls_dr9(sources([10], [0]), **kwargs)


@pytest.mark.parametrize("ra,dec", [(np.nan, 0), (10, np.inf), (10, 91)])
def test_invalid_coordinates_fail_before_network(ra, dec):
    with pytest.raises(ContractError, match="ra/dec"):
        query_ls_dr9(sources([ra], [dec]))


def test_tap_schema_and_lossy_identity_are_rejected():
    with pytest.raises(ContractError, match="response missing columns"):
        query_ls_dr9(sources([10], [0]), tap=lambda *a, **k: pd.DataFrame())
    frame = pd.DataFrame([candidate()])
    frame["ls_id"] = frame.ls_id.astype(float)
    with pytest.raises(ContractError, match="never floating point"):
        query_ls_dr9(sources([10], [0]), tap=lambda *a, **k: frame)
