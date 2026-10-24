"""AllWISE TAP helpers: identity, ADQL, hash, VOTable status, match tables."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table

from qsokit.errors import ContractError
from qsokit.ids import SourceId

ALLWISE_TABLE = "allwise_p3as_psd"
UPLOAD_NAME = "parents"
DEFAULT_RADIUS_ARCSEC = 2.0
SOURCE_ID_COL = "source_id"
WISE_RA_COL = "wise_ra"
WISE_DEC_COL = "wise_dec"
PHOT_STEMS = ("flux", "sigflux", "mpro", "sigmpro", "snr")


def photometry_columns() -> tuple[str, ...]:
    cols = ["designation", "ra", "dec"]
    for band in (1, 2, 3, 4):
        cols.extend(f"w{band}{stem}" for stem in PHOT_STEMS)
    cols.extend(["ph_qual", "cc_flags"])
    return tuple(cols)


RESULT_COLUMNS = (
    SOURCE_ID_COL,
    "designation",
    WISE_RA_COL,
    WISE_DEC_COL,
    *(f"w{band}{stem}" for band in (1, 2, 3, 4) for stem in PHOT_STEMS),
    "ph_qual",
    "cc_flags",
)


def parse_source_id(value) -> str:
    """Require a SourceId string. Reject integer row indices."""
    return str(SourceId.parse(str(value)))


def parse_source_ids(source_ids) -> list[str]:
    """Unique parent identities. Hits may repeat an id; parents may not."""
    out = [parse_source_id(s) for s in source_ids]
    if len(out) != len(set(out)):
        raise ContractError("duplicate source_id")
    return out


def adql_xmatch(
    *,
    radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
    table: str = ALLWISE_TABLE,
    upload_name: str = UPLOAD_NAME,
) -> str:
    radius_deg = float(radius_arcsec) / 3600.0
    select = [
        f"u.{SOURCE_ID_COL} AS {SOURCE_ID_COL}",
        "w.designation AS designation",
        f"w.ra AS {WISE_RA_COL}",
        f"w.dec AS {WISE_DEC_COL}",
    ]
    for band in (1, 2, 3, 4):
        for stem in PHOT_STEMS:
            name = f"w{band}{stem}"
            select.append(f"w.{name} AS {name}")
    select.extend(["w.ph_qual AS ph_qual", "w.cc_flags AS cc_flags"])
    return (
        "SELECT "
        + ", ".join(select)
        + f" FROM TAP_UPLOAD.{upload_name} AS u, {table} AS w"
        + " WHERE CONTAINS(POINT(w.ra, w.dec), "
        + f"CIRCLE(u.ra, u.dec, {radius_deg:.12f}))=1"
    )


def chunk_input_hash(
    source_ids,
    ra,
    dec,
    *,
    radius_arcsec: float,
    query: str,
) -> str:
    ids = parse_source_ids(source_ids)
    digest = hashlib.sha256()
    digest.update(f"{float(radius_arcsec):.12f}\n{query}\n".encode())
    for sid, a, d in zip(ids, ra, dec, strict=True):
        digest.update(f"{sid}\t{float(a):.10f}\t{float(d):.10f}\n".encode())
    return digest.hexdigest()


def parent_input_hash(
    source_ids,
    ra,
    dec,
    *,
    radius_arcsec: float,
    query: str,
    chunk_size: int,
) -> str:
    ids = parse_source_ids(source_ids)
    digest = hashlib.sha256()
    digest.update(
        f"chunk_size={int(chunk_size)}\n{float(radius_arcsec):.12f}\n{query}\n".encode()
    )
    for sid, a, d in zip(ids, ra, dec, strict=True):
        digest.update(f"{sid}\t{float(a):.10f}\t{float(d):.10f}\n".encode())
    return digest.hexdigest()


def chunk_bounds(n: int, chunk_size: int) -> list[tuple[int, int]]:
    n = int(n)
    chunk_size = int(chunk_size)
    if chunk_size < 1:
        raise ContractError("chunk_size must be >= 1")
    if n < 0:
        raise ContractError("n must be >= 0")
    return [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]


def write_json_atomic(path: Path, rec: dict) -> None:
    """Temp file in the same directory, fsync, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rec, indent=2, default=str) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _xml_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def votable_query_statuses(xml: bytes) -> list[str]:
    """Every QUERY_STATUS, any VOTable namespace. Trailing OVERFLOW is included."""
    root = ET.fromstring(xml)
    found: list[str] = []
    for el in root.iter():
        if _xml_local(el.tag) != "INFO":
            continue
        attrib = {str(k).lower(): v for k, v in el.attrib.items()}
        name = attrib.get("name") or (el.text or "")
        if str(name).strip().upper() != "QUERY_STATUS":
            continue
        value = attrib.get("value") or ""
        if not value and el.text and str(el.text).strip().upper() != "QUERY_STATUS":
            value = el.text
        status = str(value).strip().upper()
        if status:
            found.append(status)
    return found


def refuse_truncated(xml: bytes) -> str | None:
    statuses = votable_query_statuses(xml)
    if "ERROR" in statuses:
        raise ContractError("TAP QUERY_STATUS=ERROR")
    if "OVERFLOW" in statuses:
        raise ContractError("TAP OVERFLOW: result truncated; refusing")
    return statuses[-1] if statuses else None


def _separations_arcsec(qra, qdec, wise_ra, wise_dec):
    return (
        SkyCoord(qra, qdec, unit="deg")
        .separation(SkyCoord(wise_ra, wise_dec, unit="deg"))
        .arcsec
    )


def assemble_matches(
    parent_ids,
    parent_ra,
    parent_dec,
    hits: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep every parent. Candidates are raw WISE rows; nearest is 1:1 with parents."""
    ids = parse_source_ids(parent_ids)
    ra = np.asarray(parent_ra, dtype=float)
    dec = np.asarray(parent_dec, dtype=float)
    if hits is None or len(hits) == 0:
        work = pd.DataFrame(
            columns=[
                *RESULT_COLUMNS,
                "sep_arcsec",
                "is_nearest",
                "n_matches",
                "multiple",
            ]
        )
    else:
        work = hits.copy()
        work.columns = [str(c).lower() for c in work.columns]
        missing = [c for c in RESULT_COLUMNS if c not in work.columns]
        if missing:
            raise ContractError(f"AllWISE matches missing columns {missing}")
        work[SOURCE_ID_COL] = [parse_source_id(s) for s in work[SOURCE_ID_COL]]
        unknown = sorted(set(work[SOURCE_ID_COL]) - set(ids))
        if unknown:
            raise ContractError(f"match source_id not in parents, e.g. {unknown[0]}")
        pos = {
            sid: (float(a), float(d)) for sid, a, d in zip(ids, ra, dec, strict=True)
        }
        qra = np.array([pos[s][0] for s in work[SOURCE_ID_COL]], dtype=float)
        qdec = np.array([pos[s][1] for s in work[SOURCE_ID_COL]], dtype=float)
        work["sep_arcsec"] = np.asarray(
            _separations_arcsec(
                qra, qdec, work[WISE_RA_COL].to_numpy(), work[WISE_DEC_COL].to_numpy()
            ),
            dtype=float,
        )
        work = work.sort_values(
            [SOURCE_ID_COL, "sep_arcsec", "designation"], kind="mergesort"
        ).reset_index(drop=True)
        work["is_nearest"] = ~work[SOURCE_ID_COL].duplicated(keep="first")
        n_by_id = work.groupby(SOURCE_ID_COL, sort=False).size()
        work["n_matches"] = work[SOURCE_ID_COL].map(n_by_id).astype(int)
        work["multiple"] = work["n_matches"] > 1
    candidates = work.reset_index(drop=True)

    nearest_hits = (
        candidates.loc[candidates["is_nearest"]].set_index(SOURCE_ID_COL)
        if len(candidates)
        else pd.DataFrame()
    )
    rows = []
    nan_phot = {f"w{b}{stem}": np.nan for b in (1, 2, 3, 4) for stem in PHOT_STEMS}
    for sid, a, d in zip(ids, ra, dec, strict=True):
        row = {
            SOURCE_ID_COL: sid,
            "ra": float(a),
            "dec": float(d),
            "n_matches": 0,
            "multiple": False,
            "is_nearest": False,
            "designation": "",
            WISE_RA_COL: np.nan,
            WISE_DEC_COL: np.nan,
            "sep_arcsec": np.nan,
            "ph_qual": "",
            "cc_flags": "",
            **nan_phot,
        }
        if sid in nearest_hits.index:
            hit = nearest_hits.loc[sid]
            if isinstance(hit, pd.DataFrame):
                hit = hit.iloc[0]
            row["n_matches"] = int(hit["n_matches"])
            row["multiple"] = bool(hit["multiple"])
            row["is_nearest"] = True
            row["designation"] = (
                "" if pd.isna(hit["designation"]) else str(hit["designation"])
            )
            row[WISE_RA_COL] = float(hit[WISE_RA_COL])
            row[WISE_DEC_COL] = float(hit[WISE_DEC_COL])
            row["sep_arcsec"] = float(hit["sep_arcsec"])
            row["ph_qual"] = "" if pd.isna(hit["ph_qual"]) else str(hit["ph_qual"])
            row["cc_flags"] = "" if pd.isna(hit["cc_flags"]) else str(hit["cc_flags"])
            for band in (1, 2, 3, 4):
                for stem in PHOT_STEMS:
                    name = f"w{band}{stem}"
                    row[name] = hit[name]
        rows.append(row)
    nearest = pd.DataFrame.from_records(rows)
    return candidates, nearest


IRSA_TAP_ASYNC = "https://irsa.ipac.caltech.edu/TAP/async"
FAIL_STATUSES = frozenset({"ERROR", "ABORTED", "ABORT", "OVERFLOW"})
JOB_FAIL_PHASES = frozenset({"ERROR", "ABORTED", "ABORT"})


def _xml_text(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def sources_votable(source_ids, ra, dec) -> bytes:
    """IRSA TAP_UPLOAD rejects unicodeChar; emit char + double TABLEDATA."""
    ids = parse_source_ids(source_ids)
    ra_a = np.asarray(ra, dtype=float)
    dec_a = np.asarray(dec, dtype=float)
    rows = []
    for sid, a, d in zip(ids, ra_a, dec_a, strict=True):
        rows.append(
            "<TR>"
            f"<TD>{_xml_text(sid)}</TD>"
            f"<TD>{float(a):.10f}</TD>"
            f"<TD>{float(d):.10f}</TD>"
            "</TR>"
        )
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        "<RESOURCE><TABLE>"
        '<FIELD name="source_id" datatype="char" arraysize="128"/>'
        '<FIELD name="ra" datatype="double" unit="deg"/>'
        '<FIELD name="dec" datatype="double" unit="deg"/>'
        "<DATA><TABLEDATA>"
        + "".join(rows)
        + "</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"
    )
    return xml.encode("utf-8")


def votable_field_names(xml: bytes) -> list[str]:
    """FIELD name attributes, not ID=col_*."""
    root = ET.fromstring(xml)
    names: list[str] = []
    for el in root.iter():
        if _xml_local(el.tag) != "FIELD":
            continue
        attrib = {str(k).lower(): v for k, v in el.attrib.items()}
        name = attrib.get("name") or attrib.get("id")
        if name:
            names.append(str(name))
    return names


def _field_id_to_name(xml: bytes) -> dict[str, str]:
    mapping: dict[str, str] = {}
    root = ET.fromstring(xml)
    for el in root.iter():
        if _xml_local(el.tag) != "FIELD":
            continue
        attrib = {str(k).lower(): v for k, v in el.attrib.items()}
        name = attrib.get("name")
        fid = attrib.get("id")
        if name:
            mapping[str(name).lower()] = str(name).lower()
            if fid:
                mapping[str(fid).lower()] = str(name).lower()
    return mapping


def _read_votable(xml: bytes) -> Table:
    try:
        return Table.read(BytesIO(xml), format="votable", use_names_over_ids=True)
    except TypeError:
        return Table.read(BytesIO(xml), format="votable")


def hits_from_votable(xml: bytes) -> pd.DataFrame:
    refuse_truncated(xml)
    table = _read_votable(xml)
    if len(table) == 0:
        return pd.DataFrame(columns=list(RESULT_COLUMNS))
    frame = table.to_pandas()
    frame.columns = [str(c).lower() for c in frame.columns]
    mapping = _field_id_to_name(xml)
    if mapping:
        frame = frame.rename(columns=lambda c: mapping.get(str(c).lower(), c))
    missing = [c for c in RESULT_COLUMNS if c not in frame.columns]
    if missing:
        raise ContractError(
            f"AllWISE TAP missing columns {missing}; got {list(frame.columns)}"
        )
    frame[SOURCE_ID_COL] = [parse_source_id(s) for s in frame[SOURCE_ID_COL]]
    return frame


def default_maxrec(n_sources: int) -> int:
    return max(5000, 50 * int(n_sources))


@dataclass
class TapJob:
    url: str
    phase: str = "UNKNOWN"


class TapClient:
    def submit(
        self,
        *,
        query: str,
        upload_name: str,
        votable: bytes,
        maxrec: int,
        timeout_s: float = 120.0,
    ) -> TapJob:
        raise NotImplementedError

    def phase(self, job: TapJob, *, timeout_s: float = 60.0) -> str:
        raise NotImplementedError

    def ensure_running(self, job: TapJob, *, timeout_s: float = 60.0) -> None:
        return None

    def wait(
        self,
        job: TapJob,
        *,
        timeout_s: float = 600.0,
        poll_s: float = 2.0,
    ) -> str:
        raise NotImplementedError

    def fetch_result(self, job: TapJob, *, timeout_s: float = 120.0) -> bytes:
        raise NotImplementedError

    def fetch_error(self, job: TapJob, *, timeout_s: float = 60.0) -> bytes:
        return b""


class IrsaTapClient(TapClient):
    def __init__(self, *, async_url: str = IRSA_TAP_ASYNC):
        self.async_url = async_url.rstrip("/")

    def submit(
        self,
        *,
        query: str,
        upload_name: str,
        votable: bytes,
        maxrec: int,
        timeout_s: float = 120.0,
    ) -> TapJob:
        body, content_type = _multipart(
            {
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "VOTABLE",
                "QUERY": query,
                "MAXREC": str(int(maxrec)),
                "UPLOAD": f"{upload_name},param:table",
            },
            {
                "table": (
                    "parents.votable",
                    votable,
                    "application/x-votable+xml",
                )
            },
        )
        req = urllib.request.Request(self.async_url, data=body, method="POST")
        req.add_header("Content-Type", content_type)
        req.add_header("User-Agent", "qsokit/allwise_tap")
        resp, payload = _open_noredir(req, timeout_s)
        url = resp.headers.get("Location") or _job_url_from_xml(payload, self.async_url)
        if not url:
            statuses = votable_query_statuses(payload)
            snippet = payload[:400]
            if "ERROR" in statuses:
                raise ContractError(f"TAP submit ERROR: {snippet!r}")
            raise ContractError(
                f"TAP async submit returned no job Location: {snippet!r}"
            )
        return TapJob(url=url.rstrip("/"), phase="PENDING")

    def phase(self, job: TapJob, *, timeout_s: float = 60.0) -> str:
        text = _http_get(job.url + "/phase", timeout_s=timeout_s)
        return text.decode().strip().upper()

    def ensure_running(self, job: TapJob, *, timeout_s: float = 60.0) -> None:
        current = self.phase(job, timeout_s=timeout_s)
        if current != "PENDING":
            return
        req = urllib.request.Request(
            job.url + "/phase", data=b"PHASE=RUN", method="POST"
        )
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        req.add_header("User-Agent", "qsokit/allwise_tap")
        _open_noredir(req, timeout_s)

    def wait(
        self,
        job: TapJob,
        *,
        timeout_s: float = 600.0,
        poll_s: float = 2.0,
    ) -> str:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.ensure_running(job)
            current = self.phase(job)
            job.phase = current
            if current in {"COMPLETED", *JOB_FAIL_PHASES}:
                return current
            time.sleep(poll_s)
        raise ContractError(f"TAP job timeout: {job.url}")

    def fetch_result(self, job: TapJob, *, timeout_s: float = 120.0) -> bytes:
        return _http_get(job.url + "/results/result", timeout_s=timeout_s)

    def fetch_error(self, job: TapJob, *, timeout_s: float = 60.0) -> bytes:
        try:
            return _http_get(job.url + "/error", timeout_s=timeout_s)
        except ContractError:
            return b""


def _multipart(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = "----qsokit" + uuid.uuid4().hex
    crlf = b"\r\n"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}"
            ).encode()
        )
    for name, (filename, data, ctype) in files.items():
        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode()
        parts.append(header + data)
    body = crlf.join(parts) + crlf + f"--{boundary}--".encode() + crlf
    return body, f"multipart/form-data; boundary={boundary}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open_noredir(req: urllib.request.Request, timeout_s: float):
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        resp = opener.open(req, timeout=timeout_s)
        return resp, resp.read()
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        if exc.code in {301, 302, 303, 307, 308} and exc.headers.get("Location"):
            return exc, payload
        raise ContractError(f"TAP HTTP {exc.code}: {payload[:300]!r}") from exc


def _http_get(url: str, *, timeout_s: float) -> bytes:
    req = urllib.request.Request(url, method="GET")
    req.add_header("User-Agent", "qsokit/allwise_tap")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        raise ContractError(f"TAP HTTP {exc.code}: {payload[:300]!r}") from exc


def _job_url_from_xml(xml: bytes, async_url: str) -> str | None:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None
    for el in root.iter():
        if _xml_local(el.tag) == "jobId" and el.text:
            return f"{async_url.rstrip('/')}/{el.text.strip()}"
    return None


def _dump_json(path: Path, rec: dict) -> None:
    write_json_atomic(path, rec)


def chunk_paths(chunk_dir: Path, index: int) -> dict[str, Path]:
    stem = f"chunk_{index:05d}"
    return {
        "json": chunk_dir / f"{stem}.json",
        "upload": chunk_dir / f"{stem}.upload.votable",
        "result": chunk_dir / f"{stem}.votable",
        "error": chunk_dir / f"{stem}.error.txt",
        "nearest": chunk_dir / f"{stem}.nearest.parquet",
        "candidates": chunk_dir / f"{stem}.candidates.parquet",
    }


def run_or_resume_chunk(
    chunk_dir: Path,
    index: int,
    source_ids,
    ra,
    dec,
    *,
    client: TapClient,
    radius_arcsec: float = DEFAULT_RADIUS_ARCSEC,
    maxrec: int | None = None,
    wait_timeout_s: float = 600.0,
    poll_s: float = 2.0,
) -> dict:
    """Submit once. Later calls resume the same job or completed VOTable."""
    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ids = parse_source_ids(source_ids)
    query = adql_xmatch(radius_arcsec=radius_arcsec)
    digest = chunk_input_hash(ids, ra, dec, radius_arcsec=radius_arcsec, query=query)
    paths = chunk_paths(chunk_dir, index)
    rec = None
    if paths["json"].is_file():
        rec = json.loads(paths["json"].read_text())
        stored = rec.get("input_hash")
        if stored != digest:
            raise ContractError(
                f"chunk {index} hash mismatch; refusing to overwrite TAP evidence"
            )
        status = str(rec.get("status") or "")
        if status == "COMPLETED" and paths["result"].is_file():
            refuse_truncated(paths["result"].read_bytes())
            rec["resumed"] = True
            rec["submitted"] = False
            return rec
        if status in FAIL_STATUSES:
            if paths["result"].is_file():
                refuse_truncated(paths["result"].read_bytes())
            raise ContractError(
                f"TAP chunk {index} {status}; not resubmitting {rec.get('job_url')}"
            )
        job_url = rec.get("job_url")
        if job_url:
            rec["resumed"] = True
            rec["submitted"] = False
            job = TapJob(url=str(job_url))
            return _finish_job(
                client,
                job,
                rec,
                paths,
                wait_timeout_s=wait_timeout_s,
                poll_s=poll_s,
            )
    maxrec_n = default_maxrec(len(ids)) if maxrec is None else int(maxrec)
    upload = sources_votable(ids, ra, dec)
    paths["upload"].write_bytes(upload)
    rec = {
        "index": index,
        "query": query,
        "input_hash": digest,
        "status": "SUBMITTED",
        "phase": None,
        "n_in": len(ids),
        "maxrec": maxrec_n,
        "radius_arcsec": float(radius_arcsec),
        "job_url": None,
        "n_rows": None,
        "source_ids": list(ids),
        "started_utc": datetime.now(UTC).isoformat(),
        "submitted": True,
        "resumed": False,
    }
    _dump_json(paths["json"], rec)
    job = client.submit(
        query=query,
        upload_name=UPLOAD_NAME,
        votable=upload,
        maxrec=maxrec_n,
    )
    rec["job_url"] = job.url
    rec["status"] = "RUNNING"
    rec["phase"] = job.phase
    _dump_json(paths["json"], rec)
    return _finish_job(
        client,
        job,
        rec,
        paths,
        wait_timeout_s=wait_timeout_s,
        poll_s=poll_s,
    )


def _finish_job(
    client: TapClient,
    job: TapJob,
    rec: dict,
    paths: dict[str, Path],
    *,
    wait_timeout_s: float = 600.0,
    poll_s: float = 2.0,
) -> dict:
    t0 = time.monotonic()
    phase = client.wait(job, timeout_s=wait_timeout_s, poll_s=poll_s)
    rec["tap_elapsed_s"] = float(time.monotonic() - t0)
    rec["phase"] = phase
    rec["job_url"] = job.url
    if phase != "COMPLETED":
        rec["status"] = phase
        err = client.fetch_error(job)
        if err:
            paths["error"].write_bytes(err)
        _dump_json(paths["json"], rec)
        raise ContractError(f"TAP job {phase}: {job.url}")
    xml = client.fetch_result(job)
    paths["result"].write_bytes(xml)
    try:
        refuse_truncated(xml)
    except ContractError as exc:
        rec["status"] = "OVERFLOW" if "OVERFLOW" in str(exc) else "ERROR"
        rec["query_status"] = votable_query_statuses(xml)
        _dump_json(paths["json"], rec)
        raise
    table = _read_votable(xml)
    rec["n_rows"] = int(len(table))
    rec["columns"] = votable_field_names(xml)
    rec["status"] = "COMPLETED"
    rec["query_status"] = votable_query_statuses(xml)
    rec["finished_utc"] = datetime.now(UTC).isoformat()
    _dump_json(paths["json"], rec)
    return rec


def load_or_build_chunk_tables(
    chunk_dir: Path,
    index: int,
    source_ids,
    ra,
    dec,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nearest/candidates from local VOTable. Never resubmits TAP."""
    ids = parse_source_ids(source_ids)
    paths = chunk_paths(chunk_dir, index)
    if not paths["result"].is_file():
        raise ContractError(f"chunk {index} missing raw VOTable")
    if paths["nearest"].is_file() and paths["candidates"].is_file():
        nearest = pd.read_parquet(paths["nearest"])
        candidates = pd.read_parquet(paths["candidates"])
        got = [parse_source_id(s) for s in nearest[SOURCE_ID_COL]]
        if got != ids:
            raise ContractError(f"chunk {index} nearest source_id mismatch")
        return candidates, nearest
    xml = paths["result"].read_bytes()
    hits = hits_from_votable(xml)
    candidates, nearest = assemble_matches(ids, ra, dec, hits)
    candidates.to_parquet(paths["candidates"], index=False)
    nearest.to_parquet(paths["nearest"], index=False)
    return candidates, nearest


def merge_chunk_tables(
    chunk_dir: Path,
    parent_ids,
    *,
    n_chunks: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate completed chunks; require SourceId order == parents."""
    ids = parse_source_ids(parent_ids)
    n_chunks = int(n_chunks)
    if n_chunks < 1:
        raise ContractError("no chunks to merge")
    nearest_parts = []
    cand_parts = []
    seen: list[str] = []
    for index in range(n_chunks):
        paths = chunk_paths(chunk_dir, index)
        if not paths["json"].is_file():
            raise ContractError(f"merge missing chunk {index} json")
        rec = json.loads(paths["json"].read_text())
        if str(rec.get("status")) != "COMPLETED":
            raise ContractError(f"merge chunk {index} status={rec.get('status')}")
        if not paths["nearest"].is_file() or not paths["candidates"].is_file():
            raise ContractError(f"merge chunk {index} missing tables")
        nearest = pd.read_parquet(paths["nearest"])
        candidates = pd.read_parquet(paths["candidates"])
        chunk_ids = [parse_source_id(s) for s in nearest[SOURCE_ID_COL]]
        stored = rec.get("source_ids") or []
        if stored:
            expected = [parse_source_id(s) for s in stored]
            if chunk_ids != expected:
                raise ContractError(f"chunk {index} nearest != json source_ids")
        seen.extend(chunk_ids)
        nearest_parts.append(nearest)
        cand_parts.append(candidates)
    if seen != ids:
        raise ContractError(f"merged source_id != parents ({len(seen)} vs {len(ids)})")
    nearest = pd.concat(nearest_parts, ignore_index=True)
    candidates = pd.concat(cand_parts, ignore_index=True)
    if len(candidates):
        extra = sorted(
            {parse_source_id(s) for s in candidates[SOURCE_ID_COL]} - set(ids)
        )
        if extra:
            raise ContractError(f"candidate source_id not in parents, e.g. {extra[0]}")
    return candidates, nearest
