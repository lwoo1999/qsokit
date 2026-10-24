"""NOIRLab Astro Data Lab TAP queries (Legacy Surveys DR9 tractor).

The one place in qsokit that talks to Data Lab. Callers that query take a
``tap=`` callable so tests and offline runs can inject recorded responses.

``TapFn`` is ``tap(query: str) -> pandas.DataFrame``. ``invoke_tap`` is the
adapter used by LS DR9 matching and by W3/W4 neighbour queries, so one user
function serves both. A callable that declares ``first_column`` (the default
``tap_csv``) is called as ``tap(query, first_column="ls_id")``.

Forced-photometry downloads use ``fetch(url, dest) -> bool``
(``qsokit.wise.w34_fetch.Download``). ``True`` means ``dest`` is ready.
"""

from __future__ import annotations

import inspect
import io
import time
import urllib.parse
import urllib.request
from collections.abc import Callable

import numpy as np
import pandas as pd

TapFn = Callable[[str], pd.DataFrame]

TAP = "https://datalab.noirlab.edu/tap/sync"
TIMEOUT_S = 120
RETRIES = 4


def invoke_tap(tap: TapFn, query: str) -> pd.DataFrame:
    """Call ``tap(query)``.

    When the callable's signature declares ``first_column``, that argument is
    ``ls_id`` so the default CSV client keeps its current check. Any other
    callable is invoked as ``tap(query)``. A ``TypeError`` from the call itself
    is not swallowed.
    """
    try:
        parameters = inspect.signature(tap).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "first_column" in parameters:
        return tap(query, first_column="ls_id")
    return tap(query)


def ra_clauses(ra_lo: float, ra_hi: float) -> list[str]:
    """ADQL RA range, split in two when it wraps through 0/360."""
    if ra_hi - ra_lo >= 360:
        return ["1=1"]
    lo, hi = ra_lo % 360, ra_hi % 360
    if lo <= hi:
        return [f"ra BETWEEN {lo:.6f} AND {hi:.6f}"]
    return [f"ra BETWEEN {lo:.6f} AND 360", f"ra BETWEEN 0 AND {hi:.6f}"]


def box_clause(ra: float, dec: float, half: float) -> str:
    """ADQL box of half-width ``half`` degrees (RA widened by 1/cos dec)."""
    cosd = max(np.cos(np.radians(min(abs(dec) + half, 89.9))), 1e-3)
    dra = half / cosd
    ras = ra_clauses(ra - dra, ra + dra)
    rpart = "(" + " OR ".join(ras) + ")"
    return f"(dec BETWEEN {dec - half:.6f} AND {dec + half:.6f} AND {rpart})"


def tap_csv(
    query: str,
    *,
    url: str = TAP,
    timeout_s: float = TIMEOUT_S,
    retries: int = RETRIES,
    first_column: str = "ls_id",
) -> pd.DataFrame:
    """Run a synchronous ADQL query; return the CSV result.

    A response counts as a result only when it starts with ``first_column``
    (the first selected column); anything else is an error page and is
    retried. Raises RuntimeError with the last error after ``retries``.
    """
    body = urllib.parse.urlencode(
        {"QUERY": query, "LANG": "ADQL", "REQUEST": "doQuery", "FORMAT": "csv"}
    ).encode()
    last = None
    for attempt in range(retries):
        try:
            txt = (
                urllib.request.urlopen(
                    urllib.request.Request(url, data=body), timeout=timeout_s
                )
                .read()
                .decode()
            )
            if txt.startswith(first_column):
                return pd.read_csv(io.StringIO(txt))
            last = txt[:300]
        except Exception as exc:  # network / timeout
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(last)
