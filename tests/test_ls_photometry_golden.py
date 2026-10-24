"""Frozen numerical contracts for ls_photometry."""

import numpy as np
import pandas as pd
import pytest

from goldenutil import GoldenCase
from qsokit.errors import ContractError
from qsokit.sed.ls_photometry import ls_dr9_photometry


def ls_row(release=9010, **kwargs):
    return {
        "source_id": "ext:oracle",
        "matched": True,
        "ls_id": (release << 40) + 17,
        "release": release,
        "ebv": 0.037,
        "flux_g": 9.123,
        "flux_r": 12.456,
        "flux_z": 17.89,
        "flux_ivar_g": 3.25,
        "flux_ivar_r": 1.75,
        "flux_ivar_z": 0.5,
        "flux_w1": 34.567,
        "flux_w2": -0.125,
        "flux_w3": -1.75,
        "flux_w4": 15.75,
        "flux_ivar_w1": 4.25,
        "flux_ivar_w2": 1.25,
        "flux_ivar_w3": 0.0625,
        "flux_ivar_w4": 0.125,
        **kwargs,
    }


@pytest.mark.parametrize("release", [9010, 9011, 9012])
@pytest.mark.parametrize("w3_flux", [-1.75, 11.999, 12.0, 12.001])
@pytest.mark.parametrize("include_w4", [False, True])
def test_same_ls_identity_is_bitwise_equal_to_production_converters(
    release, w3_flux, include_w4, request
):
    golden = GoldenCase(
        "ls_photometry__same_ls_identity_is_bitwise_equal_to_production_converters",
        request.node.callspec.id,
    )
    row = ls_row(release, flux_w3=w3_flux)
    got = ls_dr9_photometry(pd.DataFrame([row]), include_ls_w4=include_w4)
    pd.testing.assert_frame_equal(
        got, golden("line_81_39"), check_exact=True, check_dtype=False
    )
    for col in ("fnu_jy", "sigma_stat_jy", "cal_frac", "limit_nsigma"):
        np.testing.assert_array_equal(
            got[col].to_numpy(float).view(np.uint64), golden("line_85_12")
        )
    golden.finish()


def test_signed_weak_w3_invalid_bands_and_unmatched_sources():
    rows = pd.DataFrame(
        [
            ls_row(flux_ivar_w1=0, flux_ivar_w4=np.nan),
            ls_row(source_id="ext:missing", matched=False, ls_id=None),
        ]
    )
    rows["ls_id"] = pd.array([(9010 << 40) + 17, None], dtype="Int64")
    rows["release"] = pd.array([9010, None], dtype="Int64")
    result = ls_dr9_photometry(rows)
    assert result.source_id.unique().tolist() == ["ext:oracle"]
    assert "wise_w1" not in result.band.tolist()
    assert "wise_w4" not in result.band.tolist()
    w3 = result.loc[result.band == "wise_w3"].iloc[0]
    assert w3.fnu_jy < 0
    assert w3.kind == "upper_limit"
    assert w3.limit_nsigma == 3
    assert ls_dr9_photometry(rows.assign(matched=False)).empty


def test_camera_release_mismatch_and_bad_threshold_are_errors():
    with pytest.raises(ContractError, match="release disagrees"):
        ls_dr9_photometry(pd.DataFrame([ls_row(release=9011, ls_id=(9010 << 40) + 17)]))
    with pytest.raises(ContractError, match="w3_censor_nsigma"):
        ls_dr9_photometry(pd.DataFrame([ls_row()]), w3_censor_nsigma=0)
