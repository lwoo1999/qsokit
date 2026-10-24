"""SDSS parent identity and row order."""

import numpy as np
from astropy.table import Table

from qsokit.catalogs.sdss import load_sdss_parent
from qsokit.ids import SourceId


def _write_sdss(tmp_path):
    n = 3
    lyke = Table()
    lyke["PLATE"] = [7167, 7167, 7167]
    lyke["MJD"] = [56604, 56604, 56604]
    lyke["FIBERID"] = [1, 2, 3]
    lyke["RA"] = [180.0, 181.0, 10.0]
    lyke["DEC"] = [0.0, 0.0, 0.0]
    lyke["z"] = [1.0, 1.05, 0.4]
    lyke["psfmag"] = np.ones((n, 5)) * 18.0
    lyke["W1_MAG"] = [15.0, 15.0, 15.0]
    lyke["W2_MAG"] = [14.0, 14.0, 14.0]
    lyke["FIRST_MATCHED"] = [0, 1, 0]
    ws = Table()
    ws["PLATE"] = list(lyke["PLATE"])
    ws["MJD"] = list(lyke["MJD"])
    ws["FIBERID"] = list(lyke["FIBERID"])
    ws["loglbol"] = [46.2, 46.2, 45.2]
    ws["LOGMBH_MGII"] = [9.0, 9.0, 9.0]
    lyke_path = tmp_path / "lyke.fits"
    ws_path = tmp_path / "ws22.fits"
    lyke.write(lyke_path, overwrite=True)
    ws.write(ws_path, overwrite=True)
    return lyke_path, ws_path


def test_lyke_ws22_identity_ok(tmp_path):
    sdss = load_sdss_parent(*_write_sdss(tmp_path))
    assert list(sdss.id_strings()) == [
        str(SourceId.sdss(7167, 56604, 1)),
        str(SourceId.sdss(7167, 56604, 2)),
        str(SourceId.sdss(7167, 56604, 3)),
    ]


def test_lyke_ws22_fiberid_mismatch(tmp_path):
    from qsokit.errors import ContractError

    lyke_path, ws_path = _write_sdss(tmp_path)
    ws = Table.read(ws_path)
    ws["FIBERID"][1] = 99
    ws.write(ws_path, overwrite=True)
    try:
        load_sdss_parent(lyke_path, ws_path)
    except ContractError as exc:
        assert "FIBERID" in str(exc)
        assert "row 1" in str(exc)
    else:
        raise AssertionError("expected ContractError")
