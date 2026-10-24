"""Per-source multiprocess SED fits with resumable chunks.

Uses the same fit_source physical model, starts, and convergence. Worker
exceptions become explicit fail rows; they never become ok or silent NaN
success. Temperature-bound flags stay diagnostics, not sample gates.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import qsokit.parallel as _qparallel
from qsokit.catalogs.allwise import write_json_atomic
from qsokit.errors import ContractError, QsoKitError
from qsokit.ids import as_source_id
from qsokit.io import chunk_bounds, write_parquet_atomic
from qsokit.parallel import (
    BLAS_ENV,  # noqa: F401
    affinity_snapshot,
    capture_cpu_affinity,
    format_affinity,
    limit_blas_threads,
    restore_cpu_affinity,  # noqa: F401
    start_method,
)
from qsokit.parallel import (
    init_worker as _init_worker,
)
from qsokit.sed.linear import SourcePhotometry
from qsokit.sed.linear_fit import (
    FIT_ERROR_POLICY,
    IR_BANDS,
    result_row,
)
from qsokit.sed.linear_fit import (
    fit_source as _fit_source,
)
from qsokit.sed.resume_hash import (
    build_sed_model_contract,
    file_sha256,
    reuse_or_refuse_model_contract,
    sed_chunk_input_hash,
    sha256_obj,
    verify_result_hash,
)

STATUS_WORKER_ERROR = "worker_error"


class WorkerPoolError(QsoKitError):
    """The process pool died before the in-progress chunk was checkpointed.

    On macOS the pool is spawned, so a script must protect its entry point
    with ``if __name__ == "__main__":`` and pass a module-level ``fit_fn``.
    Per-source exceptions from the fit function are not this error: those
    stay ``worker_error`` rows and are checkpointed.
    """


def _refuse_broken_pool(exc: BaseException) -> WorkerPoolError:
    return WorkerPoolError(
        "SED worker pool failed and the unfinished chunk was not written. "
        'Protect the script entry point with if __name__ == "__main__": '
        f"({type(exc).__name__}: {exc})"
    )


EXACT_COMPARE = (
    "status",
    "success",
    "nband",
    "n_optical",
    "n_ir",
    "ndof",
    "include_cal",
    "dust_model",
    "optimizer_status",
    "temp_at_lo_bound",
    "temp_at_hi_bound",
    "jac_rank",
    "n_trial_error",
    "n_trial_accepted",
)
FLOAT_COMPARE = (
    "z",
    "chi2",
    "chi2_stat",
    "jac_condition",
    "disk_amp",
    "dust_temp",
    "dust_lbol",
    "av_smc",
    "av_physical",
    "cold_dust",
    "log_l5100",
    "l_dust_1to3",
    "log_cf",
)


def chunk_paths(chunk_dir: Path, index: int) -> dict[str, Path]:
    stem = f"chunk_{index:05d}"
    return {
        "json": chunk_dir / f"{stem}.json",
        "parquet": chunk_dir / f"{stem}.parquet",
    }


def worker_fail_row(
    phot: SourcePhotometry,
    *,
    include_cal: bool,
    error: str,
    elapsed_s: float,
    worker_pid: int | None = None,
) -> dict:
    as_source_id(phot.source_id)
    n_optical = sum(1 for b in phot.bands if b.band not in IR_BANDS)
    n_ir = sum(1 for b in phot.bands if b.band in IR_BANDS)
    return {
        "source_id": phot.source_id,
        "z": phot.z,
        "status": STATUS_WORKER_ERROR,
        "success": False,
        "nband": len(phot.bands),
        "n_optical": n_optical,
        "n_ir": n_ir,
        "ndof": int(len(phot.bands) - 5),
        "include_cal": bool(include_cal),
        "chi2": float("nan"),
        "chi2_stat": float("nan"),
        "dust_model": -1,
        "optimizer_status": -1,
        "temp_at_lo_bound": False,
        "temp_at_hi_bound": False,
        "jac_rank": -1,
        "jac_condition": float("nan"),
        "n_trial_error": 0,
        "n_trial_accepted": 0,
        "disk_amp": float("nan"),
        "dust_temp": float("nan"),
        "dust_lbol": float("nan"),
        "av_smc": float("nan"),
        "av_physical": float("nan"),
        "cold_dust": float("nan"),
        "log_l5100": float("nan"),
        "l_dust_1to3": float("nan"),
        "log_cf": float("nan"),
        "error_policy": FIT_ERROR_POLICY,
        "elapsed_s": float(elapsed_s),
        "cpu_time_s": float("nan"),
        "worker_ok": False,
        "worker_error": str(error),
        "worker_pid": int(os.getpid() if worker_pid is None else worker_pid),
        "affinity_before": "",
        "affinity_after_limit": str(
            _qparallel._WORKER_AFFINITY_INIT.get("affinity_after_limit") or ""
        ),
        "affinity_after": format_affinity(capture_cpu_affinity()),
        "n_affinity_before": -1,
        "n_affinity_after_limit": int(
            _qparallel._WORKER_AFFINITY_INIT.get("n_affinity_after_limit") or -1
        ),
        "n_affinity_after": int(affinity_snapshot()["n_affinity"]),
        "n_affinity_allowed": (
            0
            if _qparallel._WORKER_ALLOWED_CPUS is None
            else len(_qparallel._WORKER_ALLOWED_CPUS)
        ),
    }


def _floats_match(pv, sv, *, rtol: float, atol: float) -> bool:
    if pd.isna(pv) and pd.isna(sv):
        return True
    try:
        a = float(pv)
        b = float(sv)
    except (TypeError, ValueError):
        return pv == sv
    if np.isnan(a) and np.isnan(b):
        return True
    if np.isinf(a) and np.isinf(b):
        return bool(np.sign(a) == np.sign(b))
    if not np.isfinite(a) or not np.isfinite(b):
        return False
    return bool(np.isclose(a, b, rtol=rtol, atol=atol))


def _attach_runtime(
    row: dict, *, elapsed_s: float, cpu_time_s: float, before: dict
) -> dict:
    after = affinity_snapshot()
    init = _qparallel._WORKER_AFFINITY_INIT
    row["elapsed_s"] = float(elapsed_s)
    row["cpu_time_s"] = float(cpu_time_s)
    row["worker_pid"] = int(os.getpid())
    row["affinity_before"] = str(before.get("affinity") or "")
    row["affinity_after_limit"] = str(init.get("affinity_after_limit") or "")
    row["affinity_after"] = str(after["affinity"])
    row["n_affinity_before"] = int(before.get("n_affinity") or 0)
    row["n_affinity_after_limit"] = int(init.get("n_affinity_after_limit") or -1)
    row["n_affinity_after"] = int(after["n_affinity"])
    row["n_affinity_allowed"] = (
        0
        if _qparallel._WORKER_ALLOWED_CPUS is None
        else len(_qparallel._WORKER_ALLOWED_CPUS)
    )
    return row


def fit_one_record(
    phot: SourcePhotometry, include_cal: bool, fit_fn=None, *, cosmo
) -> dict:
    """Fit one source. Exceptions are fail rows, not ok/NaN success.

    Do not call limit_blas_threads here: MKL would re-bind to CPU 0.
    ``fit_fn`` defaults to ``linear_fit.fit_source`` and receives ``cosmo``.
    Extensions (e.g. the S10 UKIDSS pilot fitter) inject a function called as
    ``fit_fn(phot, include_cal=include_cal)``.
    """
    before = affinity_snapshot()
    t0 = time.monotonic()
    cpu0 = time.process_time()
    try:
        if fit_fn is None:
            result = _fit_source(phot, include_cal=include_cal, cosmo=cosmo)
        else:
            result = fit_fn(phot, include_cal=include_cal)
        row = result_row(result)
        row["worker_ok"] = True
        row["worker_error"] = None
        if row["success"] and row["status"] == STATUS_WORKER_ERROR:
            raise ContractError("fit_source must not return worker_error success")
        return _attach_runtime(
            row,
            elapsed_s=time.monotonic() - t0,
            cpu_time_s=time.process_time() - cpu0,
            before=before,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        row = worker_fail_row(
            phot,
            include_cal=include_cal,
            error=f"{type(exc).__name__}: {exc}\n{tb}",
            elapsed_s=time.monotonic() - t0,
        )
        return _attach_runtime(
            row,
            elapsed_s=time.monotonic() - t0,
            cpu_time_s=time.process_time() - cpu0,
            before=before,
        )


def _fit_payload(payload: tuple) -> dict:
    phot, include_cal, fit_fn, cosmo = payload
    return fit_one_record(phot, include_cal, fit_fn=fit_fn, cosmo=cosmo)


def _load_chunk_meta(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def load_completed_chunk(
    records: list[SourcePhotometry],
    *,
    chunk_dir: Path,
    index: int,
    include_cal: bool,
    model_contract: dict,
) -> tuple[pd.DataFrame, dict] | None:
    if not records:
        raise ContractError("empty SED chunk")
    ids = [rec.source_id for rec in records]
    if len(ids) != len(set(ids)):
        raise ContractError("duplicate source_id in SED chunk")
    paths = chunk_paths(chunk_dir, index)
    if not paths["json"].is_file() or not paths["parquet"].is_file():
        return None
    meta = _load_chunk_meta(paths["json"])
    if str(meta.get("status")) != "COMPLETED":
        return None
    stored = [str(s) for s in meta.get("source_ids") or []]
    if stored != ids:
        raise ContractError(f"SED chunk {index} source_id mismatch; refusing overwrite")
    expect_in = sed_chunk_input_hash(records, model_contract=model_contract)
    got_in = meta.get("input_hash")
    if not got_in:
        raise ContractError(
            f"SED chunk {index} missing input_hash; refusing unverified resume"
        )
    if got_in != expect_in:
        raise ContractError(
            f"SED chunk {index} input_hash mismatch; refusing stale chunk. "
            "The photometry or source table changed since the chunk was written."
        )
    stored_model = meta.get("model_contract_hash")
    expect_model = sha256_obj(model_contract)
    if stored_model != expect_model:
        raise ContractError(
            f"SED chunk {index} model_contract_hash mismatch; refusing stale chunk"
        )
    verify_result_hash(paths["parquet"], meta.get("result_hash"))
    frame = pd.read_parquet(paths["parquet"])
    if list(frame["source_id"]) != ids:
        raise ContractError(
            f"SED chunk {index} parquet order mismatch; refusing overwrite"
        )
    meta["resumed"] = True
    return frame, meta


def write_completed_chunk(
    rows: list[dict],
    *,
    chunk_dir: Path,
    index: int,
    source_ids: list[str],
    n_workers: int,
    blas_threads: int,
    include_cal: bool,
    elapsed_s: float,
    input_hash: str,
    model_contract_hash: str,
) -> tuple[pd.DataFrame, dict]:
    if any(r is None for r in rows):
        raise ContractError(f"SED chunk {index} dropped a source")
    frame = pd.DataFrame(list(rows))
    if list(frame["source_id"]) != source_ids:
        raise ContractError(f"SED chunk {index} lost SourceId order")
    n_worker_error = int((~frame["worker_ok"].astype(bool)).sum())
    paths = chunk_paths(chunk_dir, index)
    write_parquet_atomic(paths["parquet"], frame)
    meta = {
        "index": int(index),
        "status": "COMPLETED",
        "n_in": len(source_ids),
        "source_ids": list(source_ids),
        "n_workers": int(n_workers),
        "blas_threads": int(blas_threads),
        "include_cal": bool(include_cal),
        "n_worker_error": n_worker_error,
        "elapsed_s": float(elapsed_s),
        "input_hash": str(input_hash),
        "model_contract_hash": str(model_contract_hash),
        "result_hash": file_sha256(paths["parquet"]),
        "resumed": False,
    }
    write_json_atomic(paths["json"], meta)
    return frame, meta


def _coerce_worker_row(row: dict) -> dict:
    if row.get("success") and not row.get("worker_ok"):
        row = dict(row)
        row["success"] = False
        row["status"] = STATUS_WORKER_ERROR
    return row


def run_parallel_records(
    records: list[SourcePhotometry],
    *,
    out_dir: Path,
    n_workers: int = 16,
    chunk_size: int = 25,
    blas_threads: int = 1,
    include_cal: bool = True,
    fit_fn=None,
    model_contract: dict | None = None,
    prior: tuple[Path, dict] | None = None,
    cosmo,
) -> tuple[pd.DataFrame, dict]:
    """``prior=(dir, contract)``: chunks missing here but COMPLETED in ``dir``
    are reused read-only, verified against the prior contract (admitted by the
    caller via ``admit_prior_contract``). Only the rest is fitted here.

    Uses ``start_method()``: spawn on macOS, fork elsewhere. With spawn,
    ``fit_fn`` must be a pickleable module-level callable (not a lambda or
    local closure), ``cosmo`` must be pickleable, and script callers must
    protect their entry point with ``if __name__ == "__main__":``.
    """
    if not records:
        raise ContractError("no sources to fit")
    ids = [rec.source_id for rec in records]
    if len(ids) != len(set(ids)):
        raise ContractError("duplicate source_id in SED records")
    out_dir = Path(out_dir)
    chunk_dir = out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    bounds = chunk_bounds(len(records), chunk_size)
    if model_contract is None:
        model_contract = build_sed_model_contract(include_cal=include_cal)
    model_contract = reuse_or_refuse_model_contract(
        out_dir / "model_contract.json", model_contract
    )
    model_contract_hash = sha256_obj(model_contract)
    allowed = capture_cpu_affinity()
    limit_blas_threads(blas_threads, allowed_cpus=allowed)
    t0 = time.monotonic()
    frames: dict[int, pd.DataFrame] = {}
    n_resumed = 0
    prior_indices: list[int] = []
    n_worker_error = 0
    pending: dict[int, dict] = {}
    todo: list[tuple[int, int, SourcePhotometry]] = []
    for index, (start, stop) in enumerate(bounds):
        chunk_records = records[start:stop]
        loaded = load_completed_chunk(
            chunk_records,
            chunk_dir=chunk_dir,
            index=index,
            include_cal=include_cal,
            model_contract=model_contract,
        )
        if loaded is None and prior is not None:
            loaded = load_completed_chunk(
                chunk_records,
                chunk_dir=Path(prior[0]) / "chunks",
                index=index,
                include_cal=include_cal,
                model_contract=prior[1],
            )
            if loaded is not None:
                prior_indices.append(index)
        if loaded is not None:
            frame, meta = loaded
            frames[index] = frame
            n_resumed += 1
            n_worker_error += int(meta.get("n_worker_error") or 0)
            continue
        pending[index] = {
            "ids": [rec.source_id for rec in chunk_records],
            "records": chunk_records,
            "rows": [None] * len(chunk_records),
            "t0": time.monotonic(),
            "input_hash": sed_chunk_input_hash(
                chunk_records, model_contract=model_contract
            ),
        }
        for local_i, phot in enumerate(chunk_records):
            todo.append((index, local_i, phot))

    n_ran = len(pending)
    if todo:
        workers = max(1, min(int(n_workers), len(todo)))
        ctx = get_context(start_method())
        allowed_tuple = None if allowed is None else tuple(sorted(allowed))
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(int(blas_threads), allowed_tuple),
            ) as pool:
                futures = {
                    pool.submit(_fit_payload, (phot, include_cal, fit_fn, cosmo)): (
                        index,
                        local_i,
                    )
                    for index, local_i, phot in todo
                }
                for fut in as_completed(futures):
                    index, local_i = futures[fut]
                    phot = pending[index]["records"][local_i]
                    try:
                        row = fut.result()
                    except BrokenProcessPool as exc:
                        raise _refuse_broken_pool(exc) from exc
                    except Exception as exc:
                        tb = traceback.format_exc()
                        row = worker_fail_row(
                            phot,
                            include_cal=include_cal,
                            error=f"{type(exc).__name__}: {exc}\n{tb}",
                            elapsed_s=time.monotonic() - pending[index]["t0"],
                        )
                    pending[index]["rows"][local_i] = _coerce_worker_row(row)
                    if all(r is not None for r in pending[index]["rows"]):
                        frame, meta = write_completed_chunk(
                            pending[index]["rows"],
                            chunk_dir=chunk_dir,
                            index=index,
                            source_ids=pending[index]["ids"],
                            n_workers=workers,
                            blas_threads=blas_threads,
                            include_cal=include_cal,
                            elapsed_s=time.monotonic() - pending[index]["t0"],
                            input_hash=pending[index]["input_hash"],
                            model_contract_hash=model_contract_hash,
                        )
                        frames[index] = frame
                        n_worker_error += int(meta.get("n_worker_error") or 0)
        except BrokenProcessPool as exc:
            raise _refuse_broken_pool(exc) from exc

    missing = [i for i in range(len(bounds)) if i not in frames]
    if missing:
        raise ContractError(f"SED chunks not written: {missing[:10]}")
    merged = pd.concat([frames[i] for i in range(len(bounds))], ignore_index=True)
    if list(merged["source_id"]) != ids:
        raise ContractError("merged SED results lost SourceId order")
    write_parquet_atomic(out_dir / "results.parquet", merged)
    stats = {
        "n_source": len(ids),
        "n_chunks": len(bounds),
        "chunk_size": int(chunk_size),
        "n_workers": int(n_workers),
        "blas_threads": int(blas_threads),
        "include_cal": bool(include_cal),
        "n_resumed_chunks": n_resumed,
        "n_prior_chunks": len(prior_indices),
        "prior_chunk_dir": None if prior is None else str(prior[0]),
        "prior_model_contract_hash": None if prior is None else sha256_obj(prior[1]),
        "prior_chunk_indices": prior_indices,
        "n_ran_chunks": n_ran,
        "n_worker_error": n_worker_error,
        "elapsed_s": float(time.monotonic() - t0),
        "n_affinity_captured": 0 if allowed is None else len(allowed),
        "model_contract_hash": model_contract_hash,
        "error_policy": FIT_ERROR_POLICY,
    }
    return merged, stats


def compare_result_frames(
    parallel: pd.DataFrame,
    sequential: pd.DataFrame,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> dict:
    """Compare by SourceId order. elapsed_s and worker_* are excluded."""
    if "source_id" not in parallel.columns or "source_id" not in sequential.columns:
        raise ContractError("results missing source_id")
    par_ids = [str(as_source_id(s)) for s in parallel["source_id"]]
    seq_ids = [str(as_source_id(s)) for s in sequential["source_id"]]
    order_ok = par_ids == seq_ids
    mismatches: list[dict] = []
    if not order_ok:
        mismatches.append(
            {
                "source_id": None,
                "field": "source_id_order",
                "parallel": par_ids[:5],
                "sequential": seq_ids[:5],
            }
        )
        par = parallel.set_index(pd.Index(par_ids, name="source_id"), drop=False)
        seq = sequential.set_index(pd.Index(seq_ids, name="source_id"), drop=False)
        missing = [s for s in seq_ids if s not in par.index]
        extra = [s for s in par_ids if s not in seq.index]
        if missing:
            mismatches.append(
                {
                    "source_id": missing[0],
                    "field": "missing_in_parallel",
                    "parallel": None,
                    "sequential": missing[:10],
                }
            )
        if extra:
            mismatches.append(
                {
                    "source_id": extra[0],
                    "field": "extra_in_parallel",
                    "parallel": extra[:10],
                    "sequential": None,
                }
            )
        common = [s for s in seq_ids if s in par.index]
        par = par.loc[common]
        seq = seq.loc[common]
    else:
        par = parallel
        seq = sequential
        common = seq_ids
    for i, sid in enumerate(common):
        prow = par.iloc[i] if order_ok else par.loc[sid]
        srow = seq.iloc[i] if order_ok else seq.loc[sid]
        for col in EXACT_COMPARE:
            if col not in par.columns or col not in seq.columns:
                continue
            pv, sv = prow[col], srow[col]
            if pd.isna(pv) and pd.isna(sv):
                continue
            if pv != sv:
                mismatches.append(
                    {
                        "source_id": sid,
                        "field": col,
                        "parallel": pv if not pd.isna(pv) else None,
                        "sequential": sv if not pd.isna(sv) else None,
                    }
                )
        for col in FLOAT_COMPARE:
            if col not in par.columns or col not in seq.columns:
                continue
            pv = prow[col]
            sv = srow[col]
            if _floats_match(pv, sv, rtol=rtol, atol=atol):
                continue
            mismatches.append(
                {
                    "source_id": sid,
                    "field": col,
                    "parallel": None if pd.isna(pv) else float(pv),
                    "sequential": None if pd.isna(sv) else float(sv),
                }
            )
    return {
        "n_source": int(len(sequential)),
        "n_compared": int(len(common)),
        "order_match": bool(order_ok),
        "n_mismatch": len(mismatches),
        "mismatches": mismatches[:50],
        "rtol": float(rtol),
        "atol": float(atol),
    }
