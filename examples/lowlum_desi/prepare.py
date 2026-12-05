"""Build local DESI DR1 AGN and control tables in the single-correction convention."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from reference_config import OPTICAL, SELECTION
from scipy.spatial import cKDTree

from qsokit.table import SourceTable

OPTICAL_BANDS = ("G", "R", "Z")
WISE_BANDS = ("W1", "W2")
BANDS = (*OPTICAL_BANDS, *WISE_BANDS)
BGS_BRIGHT_BITS = (1 << 1) | (1 << 17)
# AGN/Galaxy VAC AGN_MASKBITS: Redrock QSO, Mg II, QuasarNet, BPT, broad-line.
VAC_AGN_VETO = sum(1 << bit for bit in (1, 2, 3, 5, 6, 7, 11, 12))
VAC_NEV_AGN = 1 << 37  # OPT_UV_TYPE
LINE_FLUX_UNIT = 1e-17  # erg s^-1 cm^-2 per catalog unit
SIGMA_TO_FWHM = 2.355
WISE_VEGA_COLOR_OFFSET = 0.64  # W2 minus W1 AB-to-Vega offsets
LINE_COLUMNS = tuple(
    f"{line}_BROAD_{field}"
    for line in ("HALPHA", "HBETA")
    for field in ("FLUX", "FLUX_IVAR", "SIGMA")
)
METADATA = (
    "TARGETID",
    "TSNR2_BGS",
    "BGS_TARGET",
    *(f"FLUX_{band}" for band in BANDS),
    *(f"FLUX_IVAR_{band}" for band in BANDS),
    *(f"FIBERFLUX_{band}" for band in OPTICAL_BANDS),
    *(f"MW_TRANSMISSION_{band}" for band in OPTICAL_BANDS),
)


def redshift_cut(z, selection):
    lo, hi = selection.redshift
    return (z > lo) & (z < hi)


def _coordinate_cut(ra, dec):
    return (
        np.isfinite(ra)
        & (ra >= 0)
        & (ra < 360)
        & np.isfinite(dec)
        & (np.abs(dec) <= 90)
    )


def _columns(hdu, names, where=slice(None)):
    missing = set(names) - set(hdu.columns.names)
    if missing:
        raise ValueError(f"{hdu.name}: missing FITS columns {sorted(missing)}")
    frame = {}
    for name in names:
        arr = np.asarray(hdu.data[name][where])
        frame[name] = arr.astype(arr.dtype.newbyteorder("="))
    return pd.DataFrame(frame)


def _aligned(first, second):
    if not np.array_equal(first.data["TARGETID"], second.data["TARGETID"]):
        raise ValueError(f"{first.name} and {second.name} TARGETID order differs")


def _snr(flux, ivar):
    good = np.isfinite(ivar) & (ivar > 0) & np.isfinite(flux)
    return flux * np.sqrt(np.where(good, ivar, np.nan))


def read_wide_lines(path, selection):
    with fits.open(path, memmap=True) as hdus:
        agn, aux = hdus["AGNCAT"], hdus["AUXDATA"]
        _aligned(agn, aux)
        z = agn.data["Z"]
        keep = redshift_cut(z, selection) & (agn.data["ZWARN"] == 0)
        meta = _columns(
            agn,
            (
                "TARGETID",
                "TARGET_RA",
                "TARGET_DEC",
                "Z",
                "SPECTYPE",
                "AGN_MASKBITS",
                "OPT_UV_TYPE",
            ),
            keep,
        )
        lines = _columns(aux, LINE_COLUMNS, keep)
    flux = lines.HALPHA_BROAD_FLUX.to_numpy(float)
    ivar = lines.HALPHA_BROAD_FLUX_IVAR.to_numpy(float)
    snr = _snr(flux, ivar)
    width = SIGMA_TO_FWHM * lines.HALPHA_BROAD_SIGMA.to_numpy(float)
    vetted_out = (
        (snr > selection.control_vac_ha_snr)
        & (width > selection.ha_fwhm_kms)
        & np.isfinite(width)
    )
    columns = meta.rename(columns={"TARGET_RA": "ra", "TARGET_DEC": "dec", "Z": "z"})
    columns["ha_flux"] = flux * LINE_FLUX_UNIT
    columns["ha_flux_ivar"] = ivar / LINE_FLUX_UNIT**2
    columns["ha_snr"] = snr
    columns["ha_fwhm"] = width
    columns["hb_flux"] = lines.HBETA_BROAD_FLUX * LINE_FLUX_UNIT
    columns["hb_snr"] = _snr(lines.HBETA_BROAD_FLUX, lines.HBETA_BROAD_FLUX_IVAR)
    classified = (
        (meta.SPECTYPE.astype(str) == "QSO")
        | ((meta.AGN_MASKBITS.astype(np.int64) & VAC_AGN_VETO) != 0)
        | ((meta.OPT_UV_TYPE.astype(np.int64) & VAC_NEV_AGN) != 0)
    )
    veto = columns.loc[vetted_out | classified, ["TARGETID", "ra", "dec"]]
    galaxy_ids = meta.loc[
        (meta.SPECTYPE.astype(str) == "GALAXY") & ~classified, "TARGETID"
    ]
    good = (
        vetted_out & (snr > selection.ha_snr) & _coordinate_cut(columns.ra, columns.dec)
    )
    strong = columns.loc[good].sort_values("ha_snr", ascending=False, kind="stable")
    return strong.drop_duplicates("TARGETID"), veto, galaxy_ids


def read_bgs(directory, selection):
    chunks = []
    for region in ("NGC", "SGC"):
        file = directory / f"BGS_BRIGHT_{region}_clustering.dat.fits"
        with fits.open(file, memmap=True) as hdus:
            keep = redshift_cut(hdus[1].data["Z"], selection)
            chunks.append(_columns(hdus[1], ("TARGETID", "RA", "DEC", "Z"), keep))
    frame = pd.concat(chunks, ignore_index=True).rename(
        columns={"RA": "ra", "DEC": "dec", "Z": "z"}
    )
    frame = frame.loc[_coordinate_cut(frame.ra, frame.dec)]
    return frame.drop_duplicates("TARGETID")


def read_fastspec(directory, ids, selection):
    paths = sorted(
        {*directory.glob("fastspec-*.fits"), *directory.glob("fastspec-*.fits.gz")}
    )
    if not paths:
        raise ValueError(f"No fastspec-*.fits catalogs in {directory}")
    blocks = []
    for path in paths:
        with fits.open(path, memmap=True) as hdus:
            metadata, fastspec = hdus["METADATA"], hdus["FASTSPEC"]
            try:
                specphot = hdus["SPECPHOT"]
            except KeyError:
                specphot = fastspec
            use = np.isin(metadata.data["TARGETID"], ids)
            if not use.any():
                continue
            for hdu in (fastspec,) if specphot is fastspec else (specphot, fastspec):
                if len(hdu.data) != len(metadata.data):
                    raise ValueError(f"{path}: {hdu.name} length differs from METADATA")
                if "TARGETID" in hdu.columns.names:
                    _aligned(metadata, hdu)
            frame = _columns(metadata, METADATA, use)
            frame["dn4000"] = _columns(specphot, ("DN4000",), use)["DN4000"]
            lines = _columns(fastspec, LINE_COLUMNS, use)
            broad = np.zeros(len(frame), dtype=bool)
            for line in ("HALPHA_BROAD", "HBETA_BROAD"):
                snr = _snr(lines[f"{line}_FLUX"], lines[f"{line}_FLUX_IVAR"])
                broad |= (snr > selection.control_fsf_snr) & (
                    lines[f"{line}_SIGMA"] > selection.control_fsf_sigma_kms
                )
            frame["broad_fsf"] = broad
            blocks.append(frame)
    if not blocks:
        raise ValueError("No requested IDs in FastSpecFit")
    frame = pd.concat(blocks, ignore_index=True)
    veto = frame.loc[frame.broad_fsf, "TARGETID"]
    frame = frame.sort_values(
        "TSNR2_BGS", ascending=False, kind="stable"
    ).drop_duplicates("TARGETID")
    return frame.assign(broad_fsf=frame.TARGETID.isin(veto))


def _vectors(frame):
    ra, dec = np.deg2rad(frame.ra), np.deg2rad(frame.dec)
    return np.column_stack(
        (np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec))
    )


def _chord(arcsec):
    return 2 * np.sin(np.deg2rad(arcsec / 3600) / 2)


def _deduplicate(frame, radius):
    """Greedy sky deduplication, with stable TARGETID tie breaking."""
    ordered = frame.sort_values(
        ["TSNR2_BGS", "TARGETID"], ascending=[False, True]
    ).reset_index(drop=True)
    if len(ordered) < 2:
        return ordered
    tree = cKDTree(_vectors(ordered))
    peers = {}
    for left, right in tree.query_pairs(_chord(radius), output_type="ndarray"):
        peers.setdefault(left, []).append(right)
    keep = np.ones(len(ordered), dtype=bool)
    for i, others in sorted(peers.items()):
        if keep[i]:
            keep[others] = False
    return ordered.loc[keep]


def _exclude_near_veto(controls, veto, radius):
    if controls.empty or veto.empty:
        return controls
    positioned = veto.loc[_coordinate_cut(veto.ra, veto.dec)]
    if positioned.empty:
        return controls
    distance, _ = cKDTree(_vectors(positioned)).query(
        _vectors(controls),
        k=1,
        distance_upper_bound=_chord(radius),
    )
    return controls.loc[~np.isfinite(distance)]


def role_split(frame):
    """Split deduplicated galaxies by numeric TARGETID and hash bits."""
    ids = frame.TARGETID.astype(np.int64)
    hashed = pd.util.hash_pandas_object(ids, index=False).to_numpy(np.uint64)
    reference = (ids.to_numpy() % 2) == 0
    keep = reference | ((hashed & 1) != 0)
    role = np.where(
        reference, "reference", np.where((hashed & 2) == 0, "kernel", "heldout")
    )
    return frame.loc[keep].assign(role=role[keep])


def _wise_veto(frame, selection):
    w1, w2 = frame.FLUX_W1.to_numpy(float), frame.FLUX_W2.to_numpy(float)
    good = (_snr(w1, frame.FLUX_IVAR_W1) > selection.wise_snr) & (
        _snr(w2, frame.FLUX_IVAR_W2) > selection.wise_snr
    )
    color = np.full(len(frame), np.nan)
    color[good] = -2.5 * np.log10(w1[good] / w2[good]) + WISE_VEGA_COLOR_OFFSET
    return color > selection.wise_vega_color


def corrected_sources(frame, *, fiber_convention):
    """Use corrected FastSpecFit totals and ivar unchanged; correct aperture once."""
    if fiber_convention not in {"observed", "corrected"}:
        raise ValueError("fiber_convention must be observed or corrected")
    src = frame[["ra", "dec", "z", "dn4000"]].copy()
    src["source_id"] = "desi:" + frame.TARGETID.astype(str)
    src["is_bgs_bright"] = (frame.BGS_TARGET.astype(np.int64) & BGS_BRIGHT_BITS) != 0
    src["dn4000"] = src.dn4000.where(src.dn4000.between(*OPTICAL.dn4000_range))
    for band in BANDS:
        lower = band.lower()
        src[f"flux_{lower}"] = frame[f"FLUX_{band}"].astype(float)
        src[f"ivar_{lower}"] = frame[f"FLUX_IVAR_{band}"].astype(float)
    for band in OPTICAL_BANDS:
        transmission = frame[f"MW_TRANSMISSION_{band}"].to_numpy(float)
        fiber = frame[f"FIBERFLUX_{band}"].to_numpy(float)
        src[f"fiber_flux_{band.lower()}"] = (
            fiber
            if fiber_convention == "corrected"
            else np.divide(
                fiber,
                transmission,
                out=np.full(len(src), np.nan),
                where=np.isfinite(transmission) & (transmission > 0),
            )
        )
    for key in (
        "role",
        "ha_flux",
        "ha_flux_ivar",
        "ha_snr",
        "ha_fwhm",
        "hb_flux",
        "hb_snr",
    ):
        if key in frame:
            src[key] = frame[key]
    return SourceTable(src)


def build_tables(vac, fastspec_dir, bgs_dir, pure_ids, *, selection, fiber_convention):
    """Build AGN and controls from local DR1 files with optional galaxy vetting."""
    strong, veto, galaxy_ids = read_wide_lines(vac, selection)
    bgs = read_bgs(bgs_dir, selection)
    admitted = bgs.TARGETID.isin(galaxy_ids) & ~bgs.TARGETID.isin(veto.TARGETID)
    if pure_ids is not None:
        admitted &= bgs.TARGETID.isin(pure_ids)
    bgs = bgs.loc[admitted]
    bgs = _exclude_near_veto(bgs, veto, selection.dedup_arcsec)
    ids = pd.concat((strong.TARGETID, bgs.TARGETID)).unique()
    phot = read_fastspec(fastspec_dir, ids, selection)
    agn = strong.merge(phot, on="TARGETID", validate="1:1")
    candidates = bgs.merge(phot, on="TARGETID", validate="1:1")
    flagged = candidates.broad_fsf | _wise_veto(candidates, selection)
    pure = _exclude_near_veto(
        candidates.loc[~flagged], candidates.loc[flagged], selection.dedup_arcsec
    )
    agn = _deduplicate(agn, selection.dedup_arcsec).sort_values("TARGETID")
    pure = _deduplicate(pure, selection.dedup_arcsec).sort_values("TARGETID")
    controls = role_split(pure)
    if agn.empty or set(controls.role) != {"reference", "kernel", "heldout"}:
        raise ValueError(
            "Selection requires AGN and a nonempty control pool for each role"
        )
    return (
        corrected_sources(agn, fiber_convention=fiber_convention),
        corrected_sources(controls, fiber_convention=fiber_convention),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vac", required=True, type=Path, help="DR1 AGN/Galaxy classification FITS"
    )
    parser.add_argument("--fastspec-dir", required=True, type=Path)
    parser.add_argument("--bgs-dir", required=True, type=Path)
    parser.add_argument(
        "--pure-ids",
        type=Path,
        help="Optional CSV with an additional vetted set of BGS TARGETID",
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="New directory for two Parquet tables"
    )
    parser.add_argument(
        "--fiber-convention",
        choices=("observed", "corrected"),
        required=True,
        help="Input aperture flux convention",
    )
    args = parser.parse_args()
    pure_ids = None
    if args.pure_ids is not None:
        pure_ids = pd.read_csv(
            args.pure_ids, usecols=["TARGETID"], dtype={"TARGETID": np.int64}
        ).TARGETID
    agn, controls = build_tables(
        args.vac,
        args.fastspec_dir,
        args.bgs_dir,
        pure_ids,
        selection=SELECTION,
        fiber_convention=args.fiber_convention,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    agn.frame.to_parquet(args.out / "agn.parquet", index=False)
    controls.frame.to_parquet(args.out / "controls.parquet", index=False)
    print(f"AGN: {len(agn)}; controls: {controls.frame.role.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
