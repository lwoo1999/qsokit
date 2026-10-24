"""SourceId parsing preserves survey-qualified identity."""

from __future__ import annotations

import pytest

from qsokit.ids import SourceId, as_source_id


def test_source_id_roundtrip():
    s = SourceId.sdss(7167, 56604, 12)
    d = SourceId.desi(123456789)
    assert SourceId.parse(str(s)) == s
    assert SourceId.parse(str(d)) == d
    assert SourceId.parse("desi:0007") == SourceId.desi(7)


def test_source_id_canonicalizes_leading_zeros_and_large_desi_ids():
    assert str(SourceId.parse("sdss:01-02-03")) == "sdss:1-2-3"
    huge = 2**100 + 3
    assert SourceId.parse(str(SourceId.desi(huge))) == SourceId.desi(huge)
    assert SourceId.desi(huge).key == str(huge)


@pytest.mark.parametrize(
    "bad",
    ["7167-56604-12", "sdss:", "foo:1", "desi:abc", "sdss:1-2", "0", ""],
)
def test_source_id_rejects_garbage(bad: str):
    with pytest.raises(ValueError):
        SourceId.parse(bad)


def test_as_source_id_accepts_instance_or_text():
    sid = SourceId.desi(7)
    assert as_source_id(sid) is sid
    assert as_source_id("desi:0007") == SourceId.desi(7)
    assert as_source_id("sdss:01-02-03") == SourceId.sdss(1, 2, 3)


def test_constructor_does_not_validate_but_hash_follows_equality():
    odd = SourceId("foo", "bar")
    assert as_source_id(odd) is odd
    assert hash(SourceId.parse("desi:3")) == hash(SourceId.desi(3))
