"""A broken process pool must not checkpoint the unfinished SED chunk."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from astropy.cosmology import Planck15

from qsokit.sed.linear import BandMeasurement, SourcePhotometry
from qsokit.sed.parallel_fit import WorkerPoolError, run_parallel_records


def _phot(source_id: str) -> SourcePhotometry:
    return SourcePhotometry(
        source_id=source_id,
        z=1.0,
        bands=(
            BandMeasurement(
                band="sdss_r",
                fnu_jy=1.0,
                sigma_stat_jy=0.1,
                cal_version="test",
                source="test",
            ),
        ),
    )


def _workers():
    worker_dir = str(Path(__file__).resolve().parent)
    previous = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = worker_dir + os.pathsep + previous
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)
    import sed_pool_workers

    return sed_pool_workers


def test_broken_pool_is_not_checkpointed_and_a_later_run_fits(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "PYTHONPATH",
        str(Path(__file__).resolve().parent)
        + os.pathsep
        + os.environ.get("PYTHONPATH", ""),
    )
    workers = _workers()
    records = [_phot("ext:a"), _phot("ext:b")]
    out = tmp_path / "sed"
    with pytest.raises(WorkerPoolError, match="__main__"):
        run_parallel_records(
            records,
            out_dir=out,
            n_workers=2,
            fit_fn=workers.exit_fit,
            cosmo=Planck15,
        )
    assert list((out / "chunks").glob("*.parquet")) == []
    frame, _stats = run_parallel_records(
        records,
        out_dir=out,
        n_workers=2,
        fit_fn=workers.raise_fit,
        cosmo=Planck15,
    )
    assert frame["status"].tolist() == ["worker_error", "worker_error"]
    assert frame["worker_error"].str.contains("fit blew up").all()
    assert list((out / "chunks").glob("chunk_*.parquet"))
