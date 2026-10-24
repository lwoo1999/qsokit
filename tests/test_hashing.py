from __future__ import annotations

import hashlib

import pytest

from qsokit.errors import ContractError
from qsokit.hashing import canonical_dumps, file_sha256, sha256_obj

_FLAT = b'{"a":[3,2],"b":1,"c":null}'
_NESTED = b'{"m":{"k":true,"s":"\\u4e2d\\u6587"},"z":[1,{"a":null,"b":2}]}'
_TUPLE = b'{"t":[1,{"a":2,"b":1}]}'
_DEEP = b'{"a":{"b":{"c":[{"d":1,"e":false},{"f":"x"}]}}}'


def test_file_sha256_of_empty_and_chunk_boundary(tmp_path):
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert file_sha256(empty) == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    payload = b"\xff" * (1024 * 1024 + 3)
    path = tmp_path / "chunk.bin"
    path.write_bytes(payload)
    assert file_sha256(path) == hashlib.sha256(payload).hexdigest()


def test_file_sha256_follows_symlink_and_refuses_missing(tmp_path):
    target = tmp_path / "a.bin"
    target.write_bytes(b"abc")
    link = tmp_path / "b.bin"
    link.symlink_to(target)
    assert file_sha256(link) == file_sha256(target)
    broken = tmp_path / "missing-link"
    broken.symlink_to(tmp_path / "nope")
    with pytest.raises(ContractError, match="missing hash target"):
        file_sha256(tmp_path)
    with pytest.raises(ContractError, match="missing hash target"):
        file_sha256(broken)
    with pytest.raises(ContractError, match="missing hash target"):
        file_sha256(tmp_path / "absent.bin")


def test_canonical_dumps_and_sha256_obj_are_byte_stable():
    assert canonical_dumps({"b": 1, "a": [3, 2], "c": None}) == _FLAT
    assert canonical_dumps({"a": [3, 2], "c": None, "b": 1}) == _FLAT
    nested = {"z": [1, {"b": 2, "a": None}], "m": {"k": True, "s": "中文"}}
    assert canonical_dumps(nested) == _NESTED
    assert canonical_dumps({"t": (1, {"b": 1, "a": 2})}) == _TUPLE
    deep = {"a": {"b": {"c": [{"d": 1, "e": False}, {"f": "x"}]}}}
    assert canonical_dumps(deep) == _DEEP
    assert sha256_obj(nested) == (
        "56eca6ed1dc5bf0d87b48943014e4e4285c270e15b017fee55433fa9ade00fd9"
    )
    assert sha256_obj(deep) == (
        "8fc1a5ee1163e69c0fdb5bde1180c3b7ba8830277f4dedbb1dae77a099b8e965"
    )
    assert sha256_obj({"t": (1, {"b": 1, "a": 2})}) == sha256_obj(
        {"t": [1, {"a": 2, "b": 1}]}
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_canonical_dumps_rejects_non_finite(value):
    with pytest.raises(ValueError):
        canonical_dumps({"x": value})


def test_sed_contract_helpers_stay_out():
    import qsokit.hashing as hashing

    for name in (
        "build_sed_model_contract",
        "num_token",
        "reuse_or_refuse_model_contract",
        "admit_prior_contract",
        "photometry_chunk_input_hash",
    ):
        assert not hasattr(hashing, name)
