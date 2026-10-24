"""Packaged model, response, and spectral-template bytes have frozen SHA256 locks."""

from __future__ import annotations

import hashlib
from importlib.resources import files
from pathlib import Path

import pytest

# Package-relative asset paths and their frozen SHA256 values.
ASSETS = (
    ("model/disk", "a4ab43164f3489c2a43e836ee58ddc21fd2759f97f26188c0f7ba3bb69f1d270"),
    (
        "model/dust/model1.csv",
        "f787b31911c007aa5e45edefab21f86f224fb42afbe57e3a1b6bcecbef44f923",
    ),
    (
        "model/dust/model2.csv",
        "a547d159ee2bb14eefdf1105720dd189eb0edc4497793a0205a5dc74dfaa13e3",
    ),
    (
        "model/dust/model3.csv",
        "fb42871aa254da790c69c3316c758bbd0ad5f5f63fd4248518a1a645bf1ebf1d",
    ),
    (
        "model/dust/wavelength.csv",
        "99e73c51adbf0cc22d5771ddac3c8a5016a4b201e35bee2bc55c8e3d9da98c9c",
    ),
    ("model/smc", "136d8e863d3f0971bdd32f6d029c32ecaae75e0359ebd95fc6fc3d0a66f31282"),
    (
        "rsr/bass-g.txt",
        "6e42218fac15b94b9797d0fdb299f86cf3207362b341b782a1aa15a4cd75b8e0",
    ),
    (
        "rsr/bass-r.txt",
        "6794fcb4d14b69a493f54e5717f5fc1a82c16e755ce2b1706b98e5b8d1e4d2f0",
    ),
    (
        "rsr/kpzdccdcorr3.txt",
        "28bc8dcbd37ebe03a1dfd761679efe89e6556dc715852bfdb177b3db56c27c3e",
    ),
    (
        "rsr/provenance.json",
        "10cc153b215c21e57565d87ef5416c2ecdfb00b000379495f7d259fb16eae91c",
    ),
    (
        "survey_rsr/G",
        "327b6609ae8739088e065ad520ca5e916366d68c71ea3a3683e9ab37c60e79d3",
    ),
    (
        "survey_rsr/I",
        "ad24041ec8564b65f3b884b9fb49c7dff0b2bb917155bdeb061c3a018b36f1fc",
    ),
    (
        "survey_rsr/R",
        "9597f19e6d11eded08c3f941a20d0d7a90e910de86065eb09bd06c8b3fe5949c",
    ),
    (
        "survey_rsr/U",
        "22969750e6b9503f2d0ea6b574aab320adae83dfb77da2c080a501c98bebf7f4",
    ),
    (
        "survey_rsr/W1",
        "871b97c5e9b063d5f1fccf24fa19445148e3b070ec779a05b70ea68fc57bf06b",
    ),
    (
        "survey_rsr/W2",
        "9838f5f35fe19d51161bd8dc6bcecbf981c520069c0cb030408307f9a90c0a65",
    ),
    (
        "survey_rsr/W3",
        "366926ac3833a5fe4edd016dabe59c71c9595d39636878a334160f75c306caf9",
    ),
    (
        "survey_rsr/W4",
        "10c33b865a0a23371e0bd137653af1fc42c85844f43d56faf1fa875b5b317b54",
    ),
    (
        "survey_rsr/Z",
        "d85113719e69095e4197e8534c5e17ad7963474904b36c099b062045d1e6f957",
    ),
    (
        "survey_rsr/decam/g",
        "35936fc027e8e88576c863ac9fe329fb13d0422c57552120dcee0543bf9bca3f",
    ),
    (
        "survey_rsr/decam/i",
        "f975476f14a3ef227a351b481576bd0d2d713dc9c113080e992a7a525c2bc97f",
    ),
    (
        "survey_rsr/decam/r",
        "15c0d56823563a9829233a70d19a229593d7eb516560177dabbfd8a93d083956",
    ),
    (
        "survey_rsr/decam/z",
        "c5e6ab3c3806b0a058bfb97bd4758a4b30ade19096e3085231edf1a2ddbba96e",
    ),
    (
        "survey_rsr/ukidss/H",
        "709e769eacd6a7287d1c59e3b67c8d411f1fe67ce6d6a4de3e9be2049fa8443d",
    ),
    (
        "survey_rsr/ukidss/J",
        "6cbcd396b4f1df2dcbb31a2456ec0cdc0ee9b7947615a3dcdb723fe5d09960ac",
    ),
    (
        "survey_rsr/ukidss/K",
        "c127bf54a9fd789b83407f4f127bd932cb374303786258b51f7c11b964382cb9",
    ),
    (
        "survey_rsr/ukidss/Y",
        "534ff59415c70e8d7e5d081b2095714e8f577ed2eb9a75b2c63357a27ecd6a81",
    ),
    (
        "templates/iwz1.fit",
        "4df4c0daff24ad450fa908c833563abb03aeacd0b928f5bf9d618d566016e22a",
    ),
    (
        "templates/p0s_highl.npy",
        "2c38ecea71051877b745a23b9ef11d60b0f2f12832bff35aaa78d127bc3cc451",
    ),
    (
        "templates/uvtemp.tab",
        "0d5797aa1769d9ed0b64203895c6cb46852f8de4e7262429fd3f70c11581b4e7",
    ),
)


def _packaged(rel: str) -> bytes:
    return files("qsokit.assets").joinpath(*rel.split("/")).read_bytes()


# W3/W4 assets have their own integrity locks in the imaging pipeline tests.
W34_ASSET_NAMES = (
    "w34/README.md",
    "w34/allsky-atlas.fits",
    "w34/core_pooled_w4.json",
    "w34/core_pooled_w4.npy",
    "w34/psf_model_w3.fits",
    "w34/psf_model_w4.fits",
    "w34/w4_transfer_k.json",
)


def test_asset_tree_is_exactly_the_locked_set():
    root = Path(__file__).resolve().parents[1] / "src" / "qsokit" / "assets"
    found = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "__init__.py"
    )
    assert found == sorted([item[0] for item in ASSETS] + list(W34_ASSET_NAMES))


@pytest.mark.parametrize(
    "rel,digest",
    ASSETS,
    ids=[item[0] for item in ASSETS],
)
def test_packaged_sha256(rel, digest):
    assert hashlib.sha256(_packaged(rel)).hexdigest() == digest
