"""Frozen numerical contracts for parallel."""

from __future__ import annotations

import ast
import inspect
import os
import sys

import pytest

from goldenutil import GoldenCase, same
from qsokit import parallel as par
from qsokit.parallel import (
    BLAS_ENV,
    affinity_snapshot,
    capture_cpu_affinity,
    close_pool,
    fork_pool,
    format_affinity,
    init_worker,
    limit_blas_threads,
    open_pool,
    pdeathsig,
    pin_blas_threads,
    restore_cpu_affinity,
    stop_pool,
    worker_affinity_report,
)

_AFFINITY_KEYS = (*BLAS_ENV, "KMP_AFFINITY", "OMP_PROC_BIND", "OMP_PLACES")


def _env_view() -> dict[str, str | None]:
    return {key: os.environ.get(key) for key in _AFFINITY_KEYS}


def _restore_env(saved: dict[str, str | None]) -> None:
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _add_one(value: int) -> int:
    return value + 1


def _capture(_index: int):
    return capture_cpu_affinity()


def _kmp_view(_index: int) -> dict[str, str | None]:
    return {
        "KMP_AFFINITY": os.environ.get("KMP_AFFINITY"),
        "OMP_PROC_BIND": os.environ.get("OMP_PROC_BIND"),
        "OMP_PLACES": os.environ.get("OMP_PLACES"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


_USER_SEEN: dict[str, object] = {}


def _user_init(token: str) -> None:
    _USER_SEEN["token"] = token
    _USER_SEEN["omp"] = os.environ.get("OMP_NUM_THREADS")
    _USER_SEEN["kmp"] = os.environ.get("KMP_AFFINITY")


def _read_user_seen(_index: int) -> dict[str, object]:
    return dict(_USER_SEEN)


def _parse_cpu_list(spec: str) -> frozenset[int]:
    found: set[int] = set()
    if not spec:
        return frozenset()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            found.update(range(int(start), int(end) + 1))
        else:
            found.add(int(part))
    return frozenset(found)


def test_format_affinity_sorts_and_empty():
    assert format_affinity(None) == ""
    assert format_affinity(frozenset()) == ""
    assert format_affinity(frozenset({3, 1, 2})) == "1,2,3"


def test_affinity_snapshot_on_this_platform():
    snap = affinity_snapshot()
    mask = capture_cpu_affinity()
    assert snap["affinity"] == format_affinity(mask)
    assert snap["n_affinity"] == (0 if mask is None else len(mask))
    if sys.platform != "linux":
        assert mask is None
        assert snap["n_affinity"] == 0


def test_restore_cpu_affinity_is_a_noop_without_a_setter(monkeypatch):
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    restore_cpu_affinity(frozenset({0, 1}))
    restore_cpu_affinity(None)


def test_limit_blas_threads_sets_reference_env_and_restores_mask(monkeypatch):
    calls: list[set[int]] = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {2, 0}, raising=False)
    monkeypatch.setattr(
        os,
        "sched_setaffinity",
        lambda _pid, mask: calls.append(set(mask)),
        raising=False,
    )
    saved = _env_view()
    os.environ["OMP_PLACES"] = "cores"
    try:
        info = limit_blas_threads(2, allowed_cpus=frozenset({0, 2}))
        assert info["affinity_before"] == "0,2"
        assert info["affinity_after"] == "0,2"
        assert info["n_affinity_before"] == 2
        assert info["n_affinity_after"] == 2
        assert calls[-1] == {0, 2}
        assert os.environ["KMP_AFFINITY"] == "disabled"
        assert os.environ["OMP_PROC_BIND"] == "false"
        assert "OMP_PLACES" not in os.environ
        for key in BLAS_ENV:
            assert os.environ[key] == "2"
    finally:
        _restore_env(saved)


def test_limit_blas_threads_rejects_zero():
    with pytest.raises(Exception, match="blas_threads must be >= 1") as exc:
        limit_blas_threads(0)
    assert type(exc.value).__name__ == "ContractError"


def test_blas_helpers_share_behavior_except_kmp(monkeypatch):
    """The fork-safe cap is the public cap without the KMP / OMP bind writes."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {1, 4}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_args: None, raising=False)
    saved = _env_view()
    try:
        os.environ["OMP_PLACES"] = "cores"
        os.environ["KMP_AFFINITY"] = "scatter"
        os.environ["OMP_PROC_BIND"] = "true"
        full = limit_blas_threads(3, allowed_cpus=frozenset({1, 4}))
        full_env = _env_view()
        _restore_env(saved)
        os.environ["OMP_PLACES"] = "cores"
        os.environ["KMP_AFFINITY"] = "scatter"
        os.environ["OMP_PROC_BIND"] = "true"
        fork_safe = par._limit_blas_fork_safe(3, frozenset({1, 4}))
        fork_env = _env_view()
    finally:
        _restore_env(saved)
    assert full == fork_safe
    assert full["affinity_before"] == "1,4"
    assert full["affinity_after"] == "1,4"
    assert full_env["KMP_AFFINITY"] == "disabled"
    assert full_env["OMP_PROC_BIND"] == "false"
    assert full_env["OMP_PLACES"] is None
    assert fork_env["KMP_AFFINITY"] == "scatter"
    assert fork_env["OMP_PROC_BIND"] == "true"
    assert fork_env["OMP_PLACES"] == "cores"
    for key in BLAS_ENV:
        assert full_env[key] == fork_env[key] == "3"


def _called_names(fn) -> set[str]:
    """Attribute and subscript names used in executable code, not docstrings."""
    tree = ast.parse(inspect.getsource(fn))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            found.add(node.attr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.add(node.value)
    return found


def test_affinity_functions_do_not_call_cpu_count():
    for fn in (
        capture_cpu_affinity,
        restore_cpu_affinity,
        limit_blas_threads,
        par._limit_blas_threads,
        par._limit_blas_fork_safe,
        fork_pool,
        par._fork_worker_init,
        init_worker,
    ):
        assert "cpu_count" not in _called_names(fn)


def test_init_worker_records_mask_and_uses_limit_blas(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {1}, raising=False)
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda _pid, _mask: None, raising=False
    )
    saved = _env_view()
    try:
        init_worker(1, (4, 1))
        assert par._WORKER_ALLOWED_CPUS == frozenset({1, 4})
        assert os.environ["KMP_AFFINITY"] == "disabled"
        assert os.environ["OMP_NUM_THREADS"] == "1"
        assert par._WORKER_AFFINITY_INIT["n_affinity_after"] == 1
    finally:
        _restore_env(saved)


@pytest.mark.filterwarnings(
    "ignore:This process \\(.*\\) is multi-threaded:DeprecationWarning"
)
def test_fork_pool_runs_and_does_not_set_kmp(monkeypatch):
    monkeypatch.delenv("KMP_AFFINITY", raising=False)
    monkeypatch.delenv("OMP_PROC_BIND", raising=False)
    monkeypatch.delenv("OMP_PLACES", raising=False)
    parent = capture_cpu_affinity()
    for fn in (fork_pool, par._limit_blas_fork_safe, par._fork_worker_init):
        assert "KMP_AFFINITY" not in _called_names(fn)
        assert "cpu_count" not in _called_names(fn)
    with fork_pool(
        2, blas_threads=1, initializer=_user_init, initargs=("tok",)
    ) as pool:
        assert pool.map(_add_one, [1, 2, 3]) == [2, 3, 4]
        seen = pool.apply(_kmp_view, (0,))
        user = pool.apply(_read_user_seen, (0,))
        masks = pool.map(_capture, [0, 1])
        report = worker_affinity_report(pool)
        assert par._ACTIVE_POOL is None
        if sys.platform == "linux":
            assert parent is not None
            assert masks == [parent, parent]
            assert len(report) == 2
            for row in report:
                assert isinstance(row["pid"], int) and row["pid"] > 0
                assert _parse_cpu_list(str(row["cpus_allowed_list"])) == parent
                assert row["psr"] is None or isinstance(row["psr"], int)
        else:
            assert report == []
            assert masks == [None, None]
    assert seen["KMP_AFFINITY"] is None
    assert seen["OMP_PROC_BIND"] is None
    assert seen["OMP_PLACES"] is None
    assert seen["OMP_NUM_THREADS"] == "1"
    assert seen["MKL_NUM_THREADS"] == "1"
    assert user == {"token": "tok", "omp": "1", "kmp": None}
    assert os.environ.get("KMP_AFFINITY") is None
    assert os.environ.get("OMP_NUM_THREADS") == "1"


def test_fork_pool_rejects_bad_sizes():
    with pytest.raises(Exception, match="n_proc must be >= 1") as exc:
        fork_pool(0)
    assert type(exc.value).__name__ == "ContractError"
    with pytest.raises(Exception, match="blas_threads must be >= 1"):
        fork_pool(1, blas_threads=0)


def test_worker_affinity_report_is_empty_off_linux():
    if sys.platform == "linux":
        pytest.skip("linux reports real worker rows")

    class _Proc:
        pid = 1

    class _Pool:
        _pool = [_Proc()]

    assert worker_affinity_report(_Pool()) == []
    assert worker_affinity_report(None) == []


def test_pdeathsig_does_not_raise():
    pdeathsig()


def test_pin_blas_threads_does_not_override():
    saved = _env_view()
    try:
        os.environ.pop("OPENBLAS_NUM_THREADS", None)
        os.environ["OMP_NUM_THREADS"] = "4"
        pin_blas_threads()
        assert os.environ["OMP_NUM_THREADS"] == "4"
        assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
        assert os.environ["MKL_NUM_THREADS"] == "1"
        assert os.environ["NUMEXPR_NUM_THREADS"] == "1"
    finally:
        _restore_env(saved)


def test_open_pool_one_is_none_and_spawn_runs():
    assert open_pool(1) is None
    assert open_pool(0) is None
    pool = open_pool(2)
    try:
        assert pool is not None
        assert pool.apply(os.getpid) > 0
    finally:
        close_pool(pool)
    assert par._ACTIVE_POOL is None


def test_stop_pool_exit_status_without_a_live_pool():
    assert par._ACTIVE_POOL is None
    with pytest.raises(SystemExit) as exc:
        stop_pool(15)
    assert exc.value.code == 143


def test_reference_parallel_equivalence(monkeypatch):
    golden = GoldenCase("parallel__reference_parallel_equivalence", "")
    for key in BLAS_ENV:
        monkeypatch.setenv(key, "1")
    for key in ("KMP_AFFINITY", "OMP_PROC_BIND", "OMP_PLACES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {5, 1, 3}, raising=False)
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda _pid, _mask: None, raising=False
    )
    same(capture_cpu_affinity(), golden("line_358_37"))
    mask = frozenset({8, 1, 3})
    same(format_affinity(mask), golden("line_360_36"))
    same(format_affinity(None), golden("line_361_36"))
    same(affinity_snapshot(), golden("line_362_34"))
    saved = _env_view()
    try:
        os.environ["OMP_PLACES"] = "cores"
        os.environ["OMP_NUM_THREADS"] = "9"
        ours = limit_blas_threads(1, allowed_cpus=frozenset({1, 3, 5}))
        ours_env = _env_view()
        _restore_env(saved)
        os.environ["OMP_PLACES"] = "cores"
        os.environ["OMP_NUM_THREADS"] = "9"
        same(ours, golden("line_375_23"))
        same(ours_env, golden("line_376_27"))
    finally:
        _restore_env(saved)
    for bad in (0, -3):
        with pytest.raises(Exception) as ours_exc:
            limit_blas_threads(bad)
        same(type(ours_exc.value).__name__, golden("line_385_48"))
        same(str(ours_exc.value), golden("line_386_38"))
    saved = _env_view()
    try:
        init_worker(2, (3, 1))
        ours_state = (
            par._WORKER_ALLOWED_CPUS,
            dict(par._WORKER_AFFINITY_INIT),
            _env_view(),
        )
        _restore_env(saved)
        same(ours_state, golden("line_403_29"))
    finally:
        _restore_env(saved)
    saved = _env_view()
    try:
        os.environ.pop("NUMEXPR_NUM_THREADS", None)
        os.environ["MKL_NUM_THREADS"] = "6"
        pin_blas_threads()
        ours_env = _env_view()
        _restore_env(saved)
        os.environ.pop("NUMEXPR_NUM_THREADS", None)
        os.environ["MKL_NUM_THREADS"] = "6"
        same(ours_env, golden("line_417_27"))
    finally:
        _restore_env(saved)
    pdeathsig()
    assert open_pool(1) is None
    assert open_pool(-4) is None
    golden.finish()


def test_start_method_is_spawn_only_on_macos(monkeypatch):
    import qsokit.parallel as P

    monkeypatch.setattr(P.sys, "platform", "darwin")
    assert P.start_method() == "spawn"
    monkeypatch.setattr(P.sys, "platform", "linux")
    assert P.start_method() == "fork"


def test_worker_pool_spawn_path_runs(monkeypatch):
    import qsokit.parallel as P

    monkeypatch.setattr(P, "start_method", lambda: "spawn")
    with P.worker_pool(2) as pool:
        assert pool.map(abs, [-1, -2, 3]) == [1, 2, 3]
