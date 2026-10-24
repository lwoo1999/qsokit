"""DESI loading preserves angular duplicate identity."""

import numpy as np
from astropy.table import Table

from qsokit.catalogs.desi import load_desi_parent, sdss_duplicate_mask


def _write_desi(tmp_path):
    t = Table()
    t["Target_ID"] = np.array([11, 22], dtype=np.int64)
    t["RA"] = [180.0, 50.0]
    t["DEC"] = [0.0, 10.0]
    t["Z_fit"] = [1.1, 1.5]
    t["LOGLBOL"] = [46.3, 46.4]
    t["LOGMBH"] = [8.9, 9.1]
    t["LOGL3000"] = [45.0, 45.1]
    t["SNR_conti"] = [5.0, 6.0]
    t["LOGLEDD_RATIO"] = [0.1, 0.2]
    path = tmp_path / "desi.fits"
    t.write(path, overwrite=True)
    return path


def test_desi_duplicate_of_sdss(tmp_path):
    desi = load_desi_parent(_write_desi(tmp_path), log_l3000_min=0.0)
    duplicate = sdss_duplicate_mask(
        desi.column("ra"),
        desi.column("dec"),
        [180.0, 181.0],
        [0.0, 0.0],
        radius_arcsec=2.0,
    )
    np.testing.assert_array_equal(duplicate, [True, False])
