"""Stable source identity. Integer row indices are not identities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Survey = Literal["sdss", "desi", "ext"]

_EXT_NAME_RE = r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}"
# Whole-string form of an id that SourceId.parse would leave unchanged.
_CANONICAL_SOURCE_ID_RE = (
    r"(?:desi:(?:0|[1-9][0-9]*)|"
    r"sdss:(?:0|[1-9][0-9]*)-(?:0|[1-9][0-9]*)-(?:0|[1-9][0-9]*)|"
    rf"ext:{_EXT_NAME_RE})"
)


def _ascii_canonical_int(token: str) -> bool:
    """True when ``int(token)`` prints back as ``token`` and the token is ASCII."""
    if not token.isascii():
        return False
    if token == "0":
        return True
    return bool(token) and token[0] != "0" and token.isdecimal()


def _canonical_sdss_key(key: str) -> bool:
    plate, sep1, rest = key.partition("-")
    mjd, sep2, fiber = rest.partition("-")
    return (
        sep1 == "-"
        and sep2 == "-"
        and "-" not in fiber
        and _ascii_canonical_int(plate)
        and _ascii_canonical_int(mjd)
        and _ascii_canonical_int(fiber)
    )


@dataclass(frozen=True, slots=True)
class SourceId:
    survey: Survey
    key: str

    def __post_init__(self) -> None:
        if self.survey == "ext" and (
            not isinstance(self.key, str)
            or re.fullmatch(_EXT_NAME_RE, self.key) is None
        ):
            raise ValueError(
                "external source name must match "
                f"[A-Za-z0-9][A-Za-z0-9._+-]{{0,63}}: {self.key!r}"
            )

    def __str__(self) -> str:
        return f"{self.survey}:{self.key}"

    @classmethod
    def sdss(cls, plate: int, mjd: int, fiber: int) -> SourceId:
        return cls("sdss", f"{int(plate)}-{int(mjd)}-{int(fiber)}")

    @classmethod
    def desi(cls, targetid: int) -> SourceId:
        return cls("desi", str(int(targetid)))

    @classmethod
    def ext(cls, name: str) -> SourceId:
        """A caller-owned, case-sensitive name (1–64 ASCII characters)."""
        return cls("ext", name)

    @classmethod
    def parse(cls, s: str) -> SourceId:
        if type(s) is str:
            survey, sep, key = s.partition(":")
            if (
                sep == ":"
                and key
                and (
                    (survey == "desi" and _ascii_canonical_int(key))
                    or (survey == "sdss" and _canonical_sdss_key(key))
                )
            ):
                return cls(survey, key)
        survey, sep, key = s.partition(":")
        if sep != ":" or not key:
            raise ValueError(f"invalid SourceId: {s!r}")
        if survey == "sdss":
            parts = key.split("-")
            if len(parts) != 3 or not all(p.isdigit() for p in parts):
                raise ValueError(f"invalid SDSS SourceId: {s!r}")
            return cls.sdss(int(parts[0]), int(parts[1]), int(parts[2]))
        if survey == "desi":
            if not key.isdigit():
                raise ValueError(f"invalid DESI SourceId: {s!r}")
            return cls.desi(int(key))
        if survey == "ext":
            return cls.ext(key)
        raise ValueError(f"invalid SourceId survey: {s!r}")


def as_source_id(value: SourceId | str) -> SourceId:
    return value if isinstance(value, SourceId) else SourceId.parse(value)


def parse_source_ids(values) -> list[SourceId]:
    """Parse many ids. Same values and errors as ``SourceId.parse`` on each one."""
    return [SourceId.parse(value) for value in values]
