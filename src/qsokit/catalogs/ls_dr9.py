"""Pull LS DR9 tractor WISE photometry for a fixed ls_id list via Data Lab TAP.

Chunked `WHERE ls_id IN (...)` sync queries (no TAP_UPLOAD — Data Lab rejects
uploaded VOTables from this client). One CSV per chunk for checkpoint/resume;
merge writes a single parquet. ls_id is indexed server-side (~4 s per 1000).

Encoding verified 2026-09-23 pilot (100/100, position sep <=0.014 arcsec):
ls_id = release*2^40 + brickid*2^16 + objid, release in {9010,9011,9012}.
"""

from __future__ import annotations

import argparse
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

TAP_SYNC = "https://datalab.noirlab.edu/tap/sync"

COLUMNS = (
    "t.ls_id, t.release, t.brickid, t.objid, t.ra, t.dec, t.type, t.brick_primary, "
    "t.flux_w1, t.flux_w2, t.flux_w3, t.flux_w4, "
    "t.flux_ivar_w1, t.flux_ivar_w2, t.flux_ivar_w3, t.flux_ivar_w4, "
    "t.mw_transmission_w1, t.mw_transmission_w2, t.mw_transmission_w3, t.mw_transmission_w4, "
    "t.nobs_w1, t.nobs_w2, t.nobs_w3, t.nobs_w4, "
    "t.rchisq_w1, t.rchisq_w2, t.rchisq_w3, t.rchisq_w4, "
    "t.wisemask_w1, t.wisemask_w2, t.maskbits, t.ebv"
)

MAX_RETRIES = 4
RETRY_BACKOFF_S = 20.0


def build_query(lsids: list[int]) -> str:
    joined = ",".join(str(int(x)) for x in lsids)
    return f"SELECT {COLUMNS} FROM ls_dr9.tractor AS t WHERE t.ls_id IN ({joined})"


def fetch_chunk(lsids: list[int], *, timeout_s: float = 600.0) -> bytes:
    params = {
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "csv",
        "QUERY": build_query(lsids),
        "MAXREC": str(2 * len(lsids)),
    }
    body = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(TAP_SYNC, data=body, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    req.add_header("User-Agent", "qsokit/ls_dr9_pull")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = resp.read()
    head = payload[:64].lstrip()
    if head.startswith(b"<"):
        raise RuntimeError(f"XML error payload: {payload[:400]!r}")
    return payload


def pull_chunks(
    lsids: list[int],
    chunk_dir: Path,
    *,
    chunk_size: int = 1000,
    log_fn=print,
) -> None:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted({int(x) for x in lsids})
    chunks = [ids[i : i + chunk_size] for i in range(0, len(ids), chunk_size)]
    log_fn(f"total unique ls_id={len(ids)}, chunks={len(chunks)}")
    n_done = 0
    for ci, chunk in enumerate(chunks):
        out = chunk_dir / f"chunk_{ci:05d}.csv"
        if out.exists() and out.stat().st_size > 0:
            n_done += 1
            continue
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                payload = fetch_chunk(chunk)
                tmp = out.with_suffix(".csv.tmp")
                tmp.write_bytes(payload)
                tmp.rename(out)
                break
            except Exception as exc:  # noqa: BLE001
                log_fn(f"chunk {ci} attempt {attempt} failed: {exc}")
                if attempt == MAX_RETRIES:
                    raise
                time.sleep(RETRY_BACKOFF_S * attempt)
        n_done += 1
        if n_done % 25 == 0 or n_done == len(chunks):
            log_fn(f"progress {n_done}/{len(chunks)} chunks")


def merge_chunks(chunk_dir: Path, out_parquet: Path) -> pd.DataFrame:
    files = sorted(chunk_dir.glob("chunk_*.csv"))
    if not files:
        raise RuntimeError(f"no chunks in {chunk_dir}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    dup = df.duplicated(subset=["ls_id"]).sum()
    if dup:
        raise RuntimeError(f"duplicate ls_id rows in merged table: {dup}")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lsid-file", required=True, help="text file, one ls_id per line")
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--out-parquet", default="")
    ap.add_argument("--chunk-size", type=int, default=1000)
    args = ap.parse_args()
    lsids = [
        int(line.strip())
        for line in Path(args.lsid_file).read_text().splitlines()
        if line.strip()
    ]
    pull_chunks(lsids, Path(args.chunk_dir), chunk_size=args.chunk_size)
    if args.out_parquet:
        df = merge_chunks(Path(args.chunk_dir), Path(args.out_parquet))
        print(f"merged {len(df)} rows -> {args.out_parquet}")


if __name__ == "__main__":
    main()
