"""Per-source audit of native-pixel coverage inside every specm fitting window.

Wavelength mapping (verified against ``spectra/build.py``): the processed
native files are already rest-frame Angstrom. ``resample_and_normalize``
compares the native axis directly against the rest-grid bounds —
``if w[0] > WW_A[0] or w[-1] < WW_A[-1]`` — and resamples onto the grid with
``np.interp(WW_A, w, fl, left=np.nan, right=np.nan)``; no ``(1+z)`` division
appears anywhere in the build, so redshift never enters the mapping. This
auditor applies the identical (identity) mapping: the native wavelength
column from ``load_sdss_txt`` / ``load_desi_fits`` is used as rest-frame
Angstrom as-is, so "native pixels inside window X" means exactly what the
specm build and the [O II] / [Ne V] continuum fits see. There is therefore
no ``z`` argument: supplying one would imply a mapping that does not exist.

Window definitions are imported, never duplicated: the 3000 Å normalization
window from ``spectra/composite.py`` (inclusive bounds, matching
``SPECM_NORM_MASK``), and the [O II] / [Ne V] line windows plus continuum /
Fe II sidebands from ``spectra/continuum.py`` (strict bounds, matching the
fit masks there).

Validity mirrors ``resample_and_normalize``: raw valid is
``finite(w) & finite(f) & finite(e) & (e > 0)``; the clipped set additionally
requires ``e < SPECM_ERR_CLIP * median(e[raw])`` — the same 100× median clip,
applied in the same order. Endpoints and the largest internal gap (rest Å
between consecutive valid native pixels) are reported for both the raw and
the clipped sets; the clipped set is what ``np.interp`` actually sees.

This is an audit, not a gate: nothing here rejects a source. ``build_reason``
records what ``resample_and_normalize`` would return for the same file.

Schema ``spectral_coverage_v2`` adds center-straddling statistics for the
three core windows (norm, oii_line, nev_line; centers in ``CORE_CENTER_A``,
raw-valid pixel set): ``<win>_n_left``/``<win>_n_right`` count valid pixels
strictly below/above the center, and ``<win>_center_gap_a`` is the separation
between the nearest valid pixel <= center and the nearest >= center (NaN when
the center is not bracketed — that is the gap interpolation would span at the
line center). Suggestion flags (never used as gates here): ``<win>_pass5`` =
``n_raw >= 5 and n_left >= 1 and n_right >= 1``; ``core_pass`` = pass5 on all
three core windows AND every combined continuum/Fe II window
(``SIDEBAND_COMBINED_WINDOWS``) non-empty (``n_raw >= 1``).
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np

from qsokit.errors import ContractError
from qsokit.spectra.build import (
    REASON_UNREADABLE,
    load_desi_fits,
    load_sdss_txt,
    resample_and_normalize,
)
from qsokit.spectra.composite import (
    SPECM_ERR_CLIP,
    SPECM_NORM_HI_A,
    SPECM_NORM_LO_A,
)
from qsokit.spectra.continuum import (
    NEV_CONT_BANDS,
    NEV_FE2_UV0_BANDS,
    NEV_FE2_UV1_BANDS,
    NEV_HI,
    NEV_LO,
    OII_CONT_BANDS,
    OII_FE2_BANDS,
    OII_HI,
    OII_LO,
)
from qsokit.spectra.lines import NEV_CENTER_A, OII_CENTER_A

STATUS_OK = "ok"
STATUS_ERROR = "error"

# Core-window centers (rest Å) for center-straddling statistics. The line
# centers are the repo's reference values from spectra/lines.py (the same
# numbers figures/s3.py marks); the norm center is the window midpoint.
CORE_CENTER_A: dict[str, float] = {
    "norm": 0.5 * (SPECM_NORM_LO_A + SPECM_NORM_HI_A),
    "oii_line": OII_CENTER_A,
    "nev_line": NEV_CENTER_A,
}
CORE_WINDOWS: tuple[str, ...] = tuple(CORE_CENTER_A)
# Combined continuum / Fe II windows that must be non-empty for core_pass.
SIDEBAND_COMBINED_WINDOWS: tuple[str, ...] = (
    "oii_cont",
    "oii_fe2",
    "nev_cont",
    "nev_fe2",
)
CORE_MIN_PIXELS = 5
SCHEMA = "spectral_coverage_v2"


class Window(NamedTuple):
    """One audit window. ``bands`` are (lo, hi) rest-Å tuples."""

    name: str
    bands: tuple[tuple[float, float], ...]
    inclusive: bool  # True: lo <= w <= hi (norm); False: lo < w < hi (fits)


def _um(bands) -> tuple[tuple[float, float], ...]:
    return tuple((float(lo) * 1e4, float(hi) * 1e4) for lo, hi in bands)


def _build_windows() -> tuple[Window, ...]:
    specs: list[Window] = [
        Window("norm", ((SPECM_NORM_LO_A, SPECM_NORM_HI_A),), True),
        Window("oii_line", _um(((OII_LO, OII_HI),)), False),
    ]
    for group, bands in (
        ("oii_cont", _um(OII_CONT_BANDS)),
        ("oii_fe2", _um(OII_FE2_BANDS)),
    ):
        for i, band in enumerate(bands):
            specs.append(Window(f"{group}_{i}", (band,), False))
        specs.append(Window(group, bands, False))
    specs.append(Window("nev_line", _um(((NEV_LO, NEV_HI),)), False))
    for group, bands in (
        ("nev_cont", _um(NEV_CONT_BANDS)),
        ("nev_fe2_uv0", _um(NEV_FE2_UV0_BANDS)),
        ("nev_fe2_uv1", _um(NEV_FE2_UV1_BANDS)),
    ):
        for i, band in enumerate(bands):
            specs.append(Window(f"{group}_{i}", (band,), False))
        specs.append(Window(group, bands, False))
    specs.append(Window("nev_fe2", _um(NEV_FE2_UV0_BANDS + NEV_FE2_UV1_BANDS), False))
    return tuple(specs)


WINDOWS: tuple[Window, ...] = _build_windows()
WINDOW_NAMES: tuple[str, ...] = tuple(w.name for w in WINDOWS)

COUNT_FIELDS: tuple[str, ...] = tuple(
    f"{name}_n_{kind}" for name in WINDOW_NAMES for kind in ("raw", "clip")
) + ("n_valid_raw", "n_valid_clip")
STRADDLE_COUNT_FIELDS: tuple[str, ...] = tuple(
    f"{name}_n_{side}" for name in CORE_WINDOWS for side in ("left", "right")
)
CENTER_GAP_FIELDS: tuple[str, ...] = tuple(
    f"{name}_center_gap_a" for name in CORE_WINDOWS
)
PASS_FIELDS: tuple[str, ...] = tuple(f"{name}_pass5" for name in CORE_WINDOWS) + (
    "core_pass",
)
FLOAT_FIELDS: tuple[str, ...] = (
    "err_median",
    "wave_min_raw_a",
    "wave_max_raw_a",
    "wave_min_clip_a",
    "wave_max_clip_a",
    "largest_gap_raw_a",
    "largest_gap_clip_a",
) + CENTER_GAP_FIELDS
ROW_FIELDS: tuple[str, ...] = (
    (
        "status",
        "build_reason",
        "error",
        "path",
        "n_native",
    )
    + COUNT_FIELDS
    + FLOAT_FIELDS
    + STRADDLE_COUNT_FIELDS
    + PASS_FIELDS
)


def _window_mask(wave: np.ndarray, win: Window) -> np.ndarray:
    mask = np.zeros(wave.shape, dtype=bool)
    for lo, hi in win.bands:
        if win.inclusive:
            mask |= (wave >= lo) & (wave <= hi)
        else:
            mask |= (wave > lo) & (wave < hi)
    return mask


def _empty_row(path: Path) -> dict:
    row: dict = {field: float("nan") for field in FLOAT_FIELDS}
    row.update({field: None for field in COUNT_FIELDS + STRADDLE_COUNT_FIELDS})
    row.update({field: None for field in PASS_FIELDS})
    row.update(
        {
            "status": "",
            "build_reason": "",
            "error": "",
            "path": str(path),
            "n_native": None,
        }
    )
    return row


def _fill_mask_stats(row: dict, wave: np.ndarray, kind: str, mask: np.ndarray) -> None:
    row[f"n_valid_{kind}"] = int(mask.sum())
    if not mask.any():
        return
    wv = wave[mask]
    row[f"wave_min_{kind}_a"] = float(np.min(wv))
    row[f"wave_max_{kind}_a"] = float(np.max(wv))
    if wv.size >= 2:
        row[f"largest_gap_{kind}_a"] = float(np.max(np.diff(np.sort(wv))))
    else:
        row[f"largest_gap_{kind}_a"] = 0.0


def _fill_straddle_stats(
    row: dict, wave: np.ndarray, win: Window, mask: np.ndarray
) -> None:
    """Center-straddling stats over the raw-valid pixels inside ``win``."""
    center = CORE_CENTER_A[win.name]
    wv = wave[mask & _window_mask(wave, win)]
    n_left = int((wv < center).sum())
    n_right = int((wv > center).sum())
    row[f"{win.name}_n_left"] = n_left
    row[f"{win.name}_n_right"] = n_right
    below = wv[wv <= center]
    above = wv[wv >= center]
    if below.size and above.size:
        row[f"{win.name}_center_gap_a"] = float(np.min(above) - np.max(below))
    pass5 = (
        int(row[f"{win.name}_n_raw"]) >= CORE_MIN_PIXELS
        and n_left >= 1
        and n_right >= 1
    )
    row[f"{win.name}_pass5"] = bool(pass5)


def audit_arrays(wave, flux, err, *, path: Path | str = "") -> dict:
    """Audit native (wave, flux, err) rest-Å arrays. Identity mapping to the grid."""
    path = Path(path) if str(path) else Path("")
    row = _empty_row(path)
    w = np.asarray(wave, dtype=float)
    f = np.asarray(flux, dtype=float)
    e = np.asarray(err, dtype=float)
    if w.ndim != 1 or f.shape != w.shape or e.shape != w.shape:
        row["status"] = REASON_UNREADABLE
        return row
    row["n_native"] = int(w.size)
    _fl, _er, build_reason = resample_and_normalize(w, f, e)
    row["build_reason"] = build_reason
    m_raw = np.isfinite(w) & np.isfinite(f) & np.isfinite(e) & (e > 0)
    med_e = float(np.median(e[m_raw])) if m_raw.any() else float("nan")
    row["err_median"] = med_e
    if np.isfinite(med_e) and med_e > 0:
        m_clip = m_raw & (e < SPECM_ERR_CLIP * med_e)
    else:
        m_clip = np.zeros(w.shape, dtype=bool)
    row["status"] = STATUS_OK
    _fill_mask_stats(row, w, "raw", m_raw)
    _fill_mask_stats(row, w, "clip", m_clip)
    for win in WINDOWS:
        wm = _window_mask(w, win)
        row[f"{win.name}_n_raw"] = int((m_raw & wm).sum())
        row[f"{win.name}_n_clip"] = int((m_clip & wm).sum())
    windows_by_name = {win.name: win for win in WINDOWS}
    for name in CORE_WINDOWS:
        _fill_straddle_stats(row, w, windows_by_name[name], m_raw)
    row["core_pass"] = bool(
        all(bool(row[f"{name}_pass5"]) for name in CORE_WINDOWS)
        and all(int(row[f"{name}_n_raw"]) >= 1 for name in SIDEBAND_COMBINED_WINDOWS)
    )
    return row


def audit_one_spectrum(path: Path, *, survey: str) -> dict:
    """Audit one processed native file. ``status`` is ok/missing_file/unreadable."""
    path = Path(path)
    if survey == "sdss":
        loaded, reason = load_sdss_txt(path)
    elif survey == "desi":
        loaded, reason = load_desi_fits(path)
    else:
        raise ContractError(f"unknown specm survey {survey!r}")
    if loaded is None:
        row = _empty_row(path)
        row["status"] = str(reason)
        return row
    return audit_arrays(*loaded, path=path)
