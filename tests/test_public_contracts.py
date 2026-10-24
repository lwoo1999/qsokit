"""Frozen public signatures and numerical constants, independent of other projects."""

import importlib
import inspect

import pytest

from goldenutil import load_golden, same


@pytest.mark.parametrize(
    "module_name,case",
    [
        ("qsokit.sed.censoring", "sed_censoring"),
        ("qsokit.cf", "covering"),
        ("qsokit.sed.linear", "sed_linear"),
        ("qsokit.catalogs.photometry_rows", "photometry_rows"),
        ("qsokit.catalogs.sdss", "sdss"),
        ("qsokit.catalogs.allwise", "allwise"),
        ("qsokit.catalogs.ls_dr9", "ls_dr9"),
        ("qsokit.wise.w34_nbsupp", "w34_nbsupp"),
        ("qsokit.wise.w34_forced", "w34_forced"),
        ("qsokit.wise.w34_assign", "w34_assign"),
        ("qsokit.catalogs.photometry", "photometry"),
        ("qsokit.sed.resume_hash", "resume_hash"),
        ("qsokit.sed.ukidss", "ukidss"),
    ],
)
def test_public_signatures_and_values(module_name, case):
    module = importlib.import_module(module_name)
    contract = load_golden(f"public_contracts__{case}")[""]["contract"][0]
    for name, signature in contract["functions"].items():
        value = getattr(module, name)
        if not value.__module__.startswith("qsokit"):
            continue
        assert str(inspect.signature(value)) == signature, name
    for name, signature in contract["classes"].items():
        value = getattr(module, name)
        if not value.__module__.startswith("qsokit"):
            continue
        assert str(inspect.signature(value.__init__)) == signature, name
    for name, expected in contract["values"].items():
        same(getattr(module, name), expected)
