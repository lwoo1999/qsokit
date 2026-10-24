"""CPU affinity, BLAS thread caps, and process pools.

``limit_blas_threads`` and ``init_worker`` cap BLAS threads and set
``KMP_AFFINITY`` in the worker. ``spawn_pool`` starts workers with
PDEATHSIG so they die with the parent.

``fork_pool`` is the fork-context entry point. It does not set
``KMP_AFFINITY``: doing so in the parent before fork makes libiomp abort
in the child. It also does not call ``os.cpu_count``.

``start_method`` and ``worker_pool`` pick the start method by platform: fork
on Linux (the cluster path above), spawn on macOS, where forking a process
that has loaded the system BLAS or Objective-C runtime is unsafe.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import subprocess
import sys
import weakref
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

from qsokit.errors import ContractError

BLAS_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
_WORKER_ALLOWED_CPUS: frozenset[int] | None = None
_WORKER_AFFINITY_INIT: dict[str, object] = {}
_ACTIVE_POOL = None


def capture_cpu_affinity() -> frozenset[int] | None:
    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:
        return None
    return frozenset(int(x) for x in getter(0))


def format_affinity(mask: frozenset[int] | None) -> str:
    if mask is None:
        return ""
    return ",".join(str(i) for i in sorted(mask))


def restore_cpu_affinity(allowed: frozenset[int] | None) -> None:
    """Restore the captured scheduler mask. Never expand to os.cpu_count()."""
    setter = getattr(os, "sched_setaffinity", None)
    if setter is None or allowed is None:
        return
    setter(0, set(allowed))


def affinity_snapshot() -> dict[str, object]:
    now = capture_cpu_affinity()
    return {
        "affinity": format_affinity(now),
        "n_affinity": 0 if now is None else len(now),
    }


def _limit_blas_threads(
    n: int, allowed_cpus: frozenset[int] | None, *, set_kmp: bool
) -> dict[str, object]:
    """Shared body of the public cap and the fork-safe cap.

    ``set_kmp`` is true only for ``limit_blas_threads``. Fork workers must
    not assign ``KMP_AFFINITY`` in the parent before ``fork``.
    """
    n = int(n)
    if n < 1:
        raise ContractError("blas_threads must be >= 1")
    before = capture_cpu_affinity()
    if set_kmp:
        os.environ["KMP_AFFINITY"] = "disabled"
        os.environ["OMP_PROC_BIND"] = "false"
        os.environ.pop("OMP_PLACES", None)
    for key in BLAS_ENV:
        os.environ[key] = str(n)
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=n)
    except Exception:
        pass
    after_limit = capture_cpu_affinity()
    restore_cpu_affinity(allowed_cpus if allowed_cpus is not None else before)
    after = capture_cpu_affinity()
    return {
        "affinity_before": format_affinity(before),
        "affinity_after_limit": format_affinity(after_limit),
        "affinity_after": format_affinity(after),
        "n_affinity_before": 0 if before is None else len(before),
        "n_affinity_after_limit": 0 if after_limit is None else len(after_limit),
        "n_affinity_after": 0 if after is None else len(after),
    }


def limit_blas_threads(
    n: int = 1, *, allowed_cpus: frozenset[int] | None = None
) -> dict[str, object]:
    """Cap BLAS to n threads, then restore the pre-pool scheduler CPU mask.

    Intel MKL/libiomp5 threadpool_limits(1) binds the process to CPU 0.
    Restore the mask captured before the pool; do not use os.cpu_count().
    """
    return _limit_blas_threads(n, allowed_cpus, set_kmp=True)


def _limit_blas_fork_safe(
    n: int, allowed_cpus: frozenset[int] | None
) -> dict[str, object]:
    """BLAS cap for fork_pool. Does not touch KMP_AFFINITY or OMP_PROC_BIND."""
    return _limit_blas_threads(n, allowed_cpus, set_kmp=False)


def init_worker(blas_threads: int, allowed_cpus: tuple[int, ...] | None) -> None:
    """Pool initializer: cap BLAS threads, then restore the CPU mask."""
    global _WORKER_ALLOWED_CPUS, _WORKER_AFFINITY_INIT
    allowed = (
        frozenset(int(x) for x in allowed_cpus)
        if allowed_cpus is not None
        else capture_cpu_affinity()
    )
    _WORKER_ALLOWED_CPUS = allowed
    _WORKER_AFFINITY_INIT = limit_blas_threads(blas_threads, allowed_cpus=allowed)


def _fork_worker_init(
    blas_threads: int,
    allowed_cpus: tuple[int, ...] | None,
    user_initializer,
    user_initargs: tuple,
) -> None:
    global _WORKER_ALLOWED_CPUS, _WORKER_AFFINITY_INIT
    allowed = (
        frozenset(int(x) for x in allowed_cpus)
        if allowed_cpus is not None
        else capture_cpu_affinity()
    )
    _WORKER_ALLOWED_CPUS = allowed
    _WORKER_AFFINITY_INIT = _limit_blas_fork_safe(blas_threads, allowed)
    if user_initializer is not None:
        user_initializer(*user_initargs)


def start_method() -> str:
    """``"spawn"`` on macOS, ``"fork"`` elsewhere.

    Per-source and per-tile work is seeded and independent, so the start
    method does not change results. Spawned workers re-import their task
    function, so it must be defined at module level.
    """
    return "spawn" if sys.platform == "darwin" else "fork"


def worker_pool(
    n_proc: int,
    *,
    blas_threads: int = 1,
    initializer=None,
    initargs: tuple = (),
):
    """``fork_pool`` where fork is safe; else a spawn pool with the same setup."""
    if start_method() == "fork":
        return fork_pool(
            n_proc,
            blas_threads=blas_threads,
            initializer=initializer,
            initargs=initargs,
        )
    n_proc = int(n_proc)
    if n_proc < 1:
        raise ContractError("n_proc must be >= 1")
    blas_threads = int(blas_threads)
    if blas_threads < 1:
        raise ContractError("blas_threads must be >= 1")
    allowed = capture_cpu_affinity()
    allowed_arg = None if allowed is None else tuple(sorted(allowed))
    return mp.get_context("spawn").Pool(
        n_proc,
        initializer=_fork_worker_init,
        initargs=(blas_threads, allowed_arg, initializer, tuple(initargs)),
    )


def fork_pool(
    n_proc: int,
    *,
    blas_threads: int = 1,
    initializer=None,
    initargs: tuple = (),
):
    """Fork a pool whose workers keep the parent's CPU mask.

    The parent records ``sched_getaffinity`` and caps BLAS before the fork.
    Each worker caps BLAS again, then restores that same mask. ``KMP_AFFINITY``
    is left untouched. The mask is never replaced with ``os.cpu_count()``.

    ``initializer`` runs after the BLAS cap and the affinity restore.
    The returned pool is not registered with ``open_pool`` / ``stop_pool``.
    """
    n_proc = int(n_proc)
    if n_proc < 1:
        raise ContractError("n_proc must be >= 1")
    blas_threads = int(blas_threads)
    if blas_threads < 1:
        raise ContractError("blas_threads must be >= 1")
    allowed = capture_cpu_affinity()
    _limit_blas_fork_safe(blas_threads, allowed)
    allowed_arg = None if allowed is None else tuple(sorted(allowed))
    ctx = mp.get_context("fork")
    return ctx.Pool(
        n_proc,
        initializer=_fork_worker_init,
        initargs=(blas_threads, allowed_arg, initializer, tuple(initargs)),
    )


def _cpus_allowed_list(pid: int) -> str:
    path = Path(f"/proc/{pid}/status")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return line.split(":", 1)[1].strip()
    return ""


def _psr(pid: int) -> int | None:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "psr=", "-p", str(pid)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    text = out.strip()
    if not text:
        return None
    try:
        return int(text.split()[0])
    except ValueError:
        return None


def worker_affinity_report(pool) -> list[dict[str, object]]:
    """Pid, Cpus_allowed_list and psr for each worker of a fork/spawn pool.

    Empty off Linux. The parent reads ``/proc/<pid>/status`` and ``ps``,
    so the check does not need a worker task and does not raise when
    ``/proc`` is absent.
    """
    if sys.platform != "linux":
        return []
    processes = getattr(pool, "_pool", None) or []
    rows: list[dict[str, object]] = []
    for proc in processes:
        pid = getattr(proc, "pid", None)
        if not pid:
            continue
        pid = int(pid)
        rows.append(
            {
                "pid": pid,
                "cpus_allowed_list": _cpus_allowed_list(pid),
                "psr": _psr(pid),
            }
        )
    return rows


def _attach_shared_memory(name: str) -> SharedMemory:
    """Attach without registering the segment for unlink-on-exit.

    The creator owns cleanup. A worker that attached, or a forked copy of
    the creator, must not unlink the segment when it exits. ``track`` exists
    on Python 3.13; 3.11 registers every attach and has to be undone.
    """
    try:
        return SharedMemory(name=name, track=False)
    except TypeError:
        shm = SharedMemory(name=name)
        from multiprocessing import resource_tracker

        resource_tracker.unregister(shm._name, "shared_memory")
        return shm


def _release_shared_memory(shm: SharedMemory, flag: dict, owner_pid: int) -> None:
    """Unlink only in the creating process.

    ``close`` raises ``BufferError`` while a numpy view still exports the
    buffer. Unlink still runs, so the name dies with the owner even when the
    mapping stays until that view is dropped.
    """
    if os.getpid() != owner_pid:
        try:
            shm.close()
        except (OSError, BufferError):
            pass
        return
    if flag["done"]:
        return
    # Set before unlink. A second unlink can remove a name that was reused.
    flag["done"] = True
    try:
        shm.unlink()
    except FileNotFoundError:
        pass
    try:
        shm.close()
    except (OSError, BufferError):
        pass


_LIVE_SHARED: weakref.WeakSet = weakref.WeakSet()


def _shared_arrays_after_fork_child() -> None:
    """A forked worker inherits the owner's objects. It must not unlink them."""
    for obj in list(_LIVE_SHARED):
        obj._owner = False
        finalizer = obj._finalizer
        if finalizer is not None and finalizer.alive:
            finalizer.detach()
        obj._finalizer = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_shared_arrays_after_fork_child)


class SharedArray:
    """Read-only numpy array in a named shared-memory segment.

    Forked workers and unpickled handles see the same bytes without copying
    the buffer into each task. The creating process unlinks the segment on
    ``close``, on garbage collection, and, if it is killed, via the
    multiprocessing resource tracker. Non-owning handles only detach.
    """

    def __init__(self, array) -> None:
        import numpy as np

        source = np.asarray(array)
        if source.dtype.hasobject:
            raise ContractError("SharedArray does not support object dtype")
        if not source.flags.c_contiguous:
            source = np.ascontiguousarray(source)
        self._shape = source.shape
        self._dtype = np.dtype(source.dtype)
        self._owner = True
        self._name: str | None = None
        self._shm: SharedMemory | None = None
        self._finalizer: weakref.finalize | None = None
        self._flag = {"done": False}
        if source.nbytes == 0:
            self._owner = False
            self._flag["done"] = True
            self._view = np.empty(self._shape, dtype=self._dtype)
            self._view.setflags(write=False)
            return
        self._shm = SharedMemory(create=True, size=int(source.nbytes))
        try:
            view = np.ndarray(self._shape, dtype=self._dtype, buffer=self._shm.buf)
            view[:] = source
            view.setflags(write=False)
            self._view = view
            self._name = self._shm.name
            self._finalizer = weakref.finalize(
                self,
                _release_shared_memory,
                self._shm,
                self._flag,
                os.getpid(),
            )
            _LIVE_SHARED.add(self)
        except Exception:
            self._view = None
            _release_shared_memory(self._shm, self._flag, os.getpid())
            raise

    def __getstate__(self) -> dict:
        return {
            "name": self._name,
            "shape": self._shape,
            "dtype": self._dtype,
            "empty": self._shm is None,
        }

    def __setstate__(self, state: dict) -> None:
        import numpy as np

        self._shape = state["shape"]
        self._dtype = np.dtype(state["dtype"])
        self._owner = False
        self._finalizer = None
        self._flag = {"done": True}
        self._name = state["name"]
        if state["empty"]:
            self._shm = None
            self._view = np.empty(self._shape, dtype=self._dtype)
            self._view.setflags(write=False)
            return
        self._shm = _attach_shared_memory(state["name"])
        self._view = np.ndarray(self._shape, dtype=self._dtype, buffer=self._shm.buf)
        self._view.setflags(write=False)

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def shape(self) -> tuple:
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    def array(self):
        """Read-only view of the shared buffer."""
        view = self._view
        if view is None:
            raise ContractError("SharedArray is closed")
        return view

    def close(self) -> None:
        """Drop this handle. The creating process also unlinks the name."""
        self._view = None
        if self._owner:
            finalizer = self._finalizer
            if finalizer is not None and finalizer.alive:
                finalizer()
            elif self._shm is not None:
                _release_shared_memory(self._shm, self._flag, os.getpid())
            self._finalizer = None
            return
        if self._shm is not None:
            try:
                self._shm.close()
            except (OSError, BufferError):
                pass
            self._shm = None

    def __enter__(self) -> SharedArray:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def pin_blas_threads() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, "1")


def pdeathsig() -> None:
    """Ask the kernel to SIGTERM this worker if the parent exits."""
    if os.name != "posix":
        return
    try:
        import ctypes
        import ctypes.util

        libc_name = ctypes.util.find_library("c")
        if not libc_name:
            return
        libc = ctypes.CDLL(libc_name, use_errno=True)
        libc.prctl(1, int(signal.SIGTERM))
        if os.getppid() == 1:
            os._exit(1)
    except Exception:
        return


def stop_pool(signum=None, _frame=None) -> None:
    pool = _ACTIVE_POOL
    if pool is not None:
        try:
            pool.terminate()
            pool.join()
        except Exception:
            pass
    if signum is not None:
        raise SystemExit(128 + int(signum))


def install_exit_handlers() -> None:
    signal.signal(signal.SIGTERM, stop_pool)
    signal.signal(signal.SIGINT, stop_pool)
    try:
        os.setpgrp()
    except OSError:
        pass


def open_pool(n_proc: int):
    global _ACTIVE_POOL
    n_proc = max(1, int(n_proc))
    if n_proc <= 1:
        return None
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(n_proc, initializer=pdeathsig)
    _ACTIVE_POOL = pool
    return pool


def close_pool(pool) -> None:
    global _ACTIVE_POOL
    if pool is None:
        return
    try:
        pool.terminate()
        pool.join()
    except Exception:
        pass
    if _ACTIVE_POOL is pool:
        _ACTIVE_POOL = None


__all__ = [
    "BLAS_ENV",
    "affinity_snapshot",
    "capture_cpu_affinity",
    "close_pool",
    "fork_pool",
    "format_affinity",
    "init_worker",
    "install_exit_handlers",
    "limit_blas_threads",
    "open_pool",
    "pdeathsig",
    "pin_blas_threads",
    "restore_cpu_affinity",
    "SharedArray",
    "start_method",
    "stop_pool",
    "worker_affinity_report",
    "worker_pool",
]
