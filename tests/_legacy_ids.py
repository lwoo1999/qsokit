"""Source-id parsing from before the survey-scale fast path.

``SourceId.parse`` still has this behavior. These copies stay here so the
tests can tell a real change in values or errors from a faster code path.
"""

from __future__ import annotations

from qsokit.ids import SourceId


def legacy_parse(s: str) -> SourceId:
    survey, sep, key = s.partition(":")
    if sep != ":" or not key:
        raise ValueError(f"invalid SourceId: {s!r}")
    if survey == "sdss":
        parts = key.split("-")
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            raise ValueError(f"invalid SDSS SourceId: {s!r}")
        return SourceId.sdss(int(parts[0]), int(parts[1]), int(parts[2]))
    if survey == "desi":
        if not key.isdigit():
            raise ValueError(f"invalid DESI SourceId: {s!r}")
        return SourceId.desi(int(key))
    raise ValueError(f"invalid SourceId survey: {s!r}")


def legacy_canonical_strings(values) -> list[str]:
    return [str(legacy_parse(value)) for value in values]


def legacy_parse_many(values) -> list[SourceId]:
    return [legacy_parse(value) for value in values]
