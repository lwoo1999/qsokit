"""Frozen numerical contracts for constants."""

from __future__ import annotations

import numpy as np
import pytest

from goldenutil import GoldenCase, same
from qsokit import constants as Q

PUBLIC = sorted(
    k for k in dir(Q) if not k.startswith("_") and k not in {"np", "annotations"}
)
FUNCTIONS = {"calzetti_k", "log_mstar_from_mbh", "log_mstar_from_mbh_greene"}
FUNCTIONS |= {"smc_av_to_physical"}


def test_no_sample_choices():
    sample_only = {"COSMO_SED", "COSMO_MBB", "LOG_LBOL_MIN", "Z_OII_LO", "N_OII_BINS"}
    assert not sample_only & set(PUBLIC)


def test_derived_values():
    assert Q.AOII_TO_AV == Q.CALZETTI_RV / Q.calzetti_k(0.3727)
    assert Q.CAL_VERSION_SDSS.endswith(Q.PHOTOMETRY_CAL_VERSION)
    assert len(Q.WISE_CAL_FRAC) == 4


def test_log_mstar_requires_bt_ratio():
    with pytest.raises(TypeError):
        Q.log_mstar_from_mbh(8.9)
    with pytest.raises(ValueError):
        Q.log_mstar_from_mbh(8.9, bt_ratio=0.0)


@pytest.mark.parametrize("name", [k for k in PUBLIC if k not in FUNCTIONS])
def test_value_matches_reference(name, request):
    golden = GoldenCase("constants__value_matches_reference", request.node.callspec.id)
    same(getattr(Q, name), golden("line_1_23"))
    golden.finish()


def test_functions_match_reference():
    golden = GoldenCase("constants__functions_match_reference", "")
    for w in (0.15, 0.3727, 0.5, 0.63, 0.66, 1.2, 2.1):
        same(Q.calzetti_k(w), golden("line_45_34"))
        same(Q.calzetti_k(w, rv=3.1), golden("line_46_42"))
    av = np.array([0.0, 0.1, 0.5, 2.0])
    same(Q.smc_av_to_physical(av), golden("line_48_52"))
    for logmbh in (7.5, 8.9, 9.3):
        for bt in (1.0, 0.5):
            same(Q.log_mstar_from_mbh(logmbh, bt_ratio=bt), golden("line_51_64"))
        same(Q.log_mstar_from_mbh_greene(logmbh), golden("line_54_54"))
    golden.finish()
