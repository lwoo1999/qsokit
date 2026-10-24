"""SharedArray: values, cleanup, and fork-pool handles.

Workers are module-level functions so a fork pool can call them. Spawn is
not used: a spawn child would not import this test module.
"""

from __future__ import annotations

import gc
import pickle
import subprocess
import sys
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import pytest

from qsokit.parallel import SharedArray, fork_pool

_INHERITED: dict[str, SharedArray] = {}


def _segment_exists(name: str) -> bool:
    try:
        try:
            shm = SharedMemory(name=name, track=False)
        except TypeError:
            shm = SharedMemory(name=name)
            from multiprocessing import resource_tracker

            resource_tracker.unregister(shm._name, "shared_memory")
    except FileNotFoundError:
        return False
    shm.close()
    return True


def _force_unlink(name: str | None) -> None:
    if not name:
        return
    try:
        shm = SharedMemory(name=name)
    except FileNotFoundError:
        return
    try:
        shm.unlink()
    except FileNotFoundError:
        pass
    shm.close()


def _wait_until_gone(name: str, seconds: float = 5) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _segment_exists(name):
            return
        time.sleep(0.05)
    raise AssertionError(f"{name} was still attached after {seconds:.0f}s")


def _dev_shm_has(name: str) -> bool:
    root = Path("/dev/shm")
    if not root.is_dir():
        return False
    return any(name in path.name for path in root.iterdir())


def _copy_array(handle: SharedArray) -> np.ndarray:
    return np.copy(handle.array())


def _write_flag(handle: SharedArray) -> str:
    try:
        handle.array()[0] = 0
    except ValueError:
        return "ValueError"
    return "wrote"


def _close_and_copy(handle: SharedArray) -> np.ndarray:
    copied = np.copy(handle.array())
    handle.close()
    return copied


def _close_inherited(_index: int) -> tuple:
    obj = _INHERITED["sa"]
    copied = np.copy(obj.array())
    obj.close()
    return (copied.shape, str(copied.dtype), float(np.nansum(copied)))


def test_values_dtype_shape_and_nans():
    samples = [
        np.array([np.nan, 1.0, np.nan, 2.5], dtype=np.float64),
        np.array([np.nan, 1.0], dtype=np.float32),
        np.array([1, 2, 3], dtype=np.int32),
        np.array([True, False, True]),
        np.array(["α", "β"]),
    ]
    for source in samples:
        shared = SharedArray(source)
        try:
            got = shared.array()
            assert got.shape == source.shape
            assert got.dtype == source.dtype
            assert shared.shape == source.shape
            assert shared.dtype == source.dtype
            np.testing.assert_array_equal(got, source)
            if source.dtype.kind == "f":
                assert np.isnan(got).tolist() == np.isnan(source).tolist()
        finally:
            shared.close()


def test_read_only_assignment_raises():
    shared = SharedArray(np.arange(4))
    try:
        assert shared.array().flags.writeable is False
        with pytest.raises(ValueError):
            shared.array()[0] = 9
        assert shared.array()[0] == 0
    finally:
        shared.close()


def test_object_dtype_is_rejected():
    with pytest.raises(
        Exception, match="SharedArray does not support object dtype"
    ) as exc:
        SharedArray(np.array([{"a": 1}], dtype=object))
    assert type(exc.value).__name__ == "ContractError"


def test_empty_shapes_have_no_segment():
    for shape in ((0,), (0, 4)):
        shared = SharedArray(np.zeros(shape, dtype=np.float64))
        assert shared.name is None
        assert shared.shape == shape
        assert shared.array().shape == shape
        assert shared.array().dtype == np.dtype(np.float64)
        assert shared.array().flags.writeable is False
        assert shared.__getstate__()["empty"] is True
        shared.close()
        shared.close()
        with pytest.raises(Exception, match="SharedArray is closed") as exc:
            shared.array()
        assert type(exc.value).__name__ == "ContractError"


def test_noncontiguous_input_matches_values():
    base = np.arange(12, dtype=np.int32).reshape(3, 4)
    view = base[:, ::2]
    assert view.flags.c_contiguous is False
    shared = SharedArray(view)
    try:
        got = shared.array()
        np.testing.assert_array_equal(got, view)
        assert got.shape == view.shape
        assert got.dtype == view.dtype
        assert got.flags.c_contiguous is True
    finally:
        shared.close()


def test_pickle_roundtrip_is_a_handle():
    source = np.arange(200_000, dtype=np.float64)
    source[::1000] = np.nan
    shared = SharedArray(source)
    try:
        payload = pickle.dumps(shared)
        assert len(payload) < 2000
        assert len(pickle.dumps(source)) > source.nbytes
        cloned = pickle.loads(payload)
        try:
            np.testing.assert_array_equal(cloned.array(), source)
            assert cloned.array().dtype == source.dtype
            cloned.close()
            np.testing.assert_array_equal(shared.array(), source)
            assert _segment_exists(shared.name)
        finally:
            cloned.close()
    finally:
        name = shared.name
        shared.close()
        assert not _segment_exists(name)
        _force_unlink(name)


def test_close_is_idempotent_and_unlinks():
    shared = SharedArray(np.arange(8))
    name = shared.name
    assert name is not None
    assert _segment_exists(name)
    shared.close()
    shared.close()
    try:
        assert not _segment_exists(name)
        if Path("/dev/shm").is_dir():
            assert _dev_shm_has(name) is False
        with pytest.raises(Exception, match="SharedArray is closed"):
            shared.array()
    finally:
        _force_unlink(name)


def test_context_manager_unlinks_on_error():
    name = None
    with pytest.raises(RuntimeError, match="boom"):
        with SharedArray(np.arange(4)) as shared:
            name = shared.name
            assert _segment_exists(name)
            raise RuntimeError("boom")
    try:
        assert name is not None
        assert not _segment_exists(name)
    finally:
        _force_unlink(name)


def test_gc_unlinks():
    shared = SharedArray(np.arange(8, dtype=np.int64))
    name = shared.name
    del shared
    gc.collect()
    try:
        assert name is not None
        assert not _segment_exists(name)
    finally:
        _force_unlink(name)


def test_process_exit_unlinks_without_close():
    script = """
import numpy as np
from qsokit.parallel import SharedArray
sa = SharedArray(np.arange(4))
print(sa.name, flush=True)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "leaked shared_memory" not in proc.stderr
    name = proc.stdout.strip()
    try:
        assert name
        _wait_until_gone(name)
    finally:
        _force_unlink(name)


def test_sigkill_unlinks_the_segment():
    script = """
import os
import signal
import numpy as np
from qsokit.parallel import SharedArray
arr = np.arange(32, dtype="float64")
arr[1] = np.nan
sa = SharedArray(arr)
print(sa.name, flush=True)
os.kill(os.getpid(), signal.SIGKILL)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    name = proc.stdout.strip()
    try:
        assert name, proc.stderr
        assert proc.returncode != 0
        _wait_until_gone(name)
        if Path("/dev/shm").is_dir():
            assert _dev_shm_has(name) is False
    finally:
        _force_unlink(name)


@pytest.mark.filterwarnings(
    "ignore:This process \\(.*\\) is multi-threaded:DeprecationWarning"
)
def test_fork_pool_handle_matches_parent():
    source = np.arange(5000, dtype=np.float64).reshape(100, 50)
    source[::10, 0] = np.nan
    shared = SharedArray(source)
    name = shared.name
    try:
        with fork_pool(2) as pool:
            copies = pool.map(_copy_array, [shared, shared])
            flag = pool.apply(_write_flag, (shared,))
            after_close = pool.apply(_close_and_copy, (shared,))
        assert flag == "ValueError"
        for got in (*copies, after_close):
            np.testing.assert_array_equal(got, source)
            assert got.dtype == source.dtype
            assert got.shape == source.shape
            assert np.isnan(got).tolist() == np.isnan(source).tolist()
        np.testing.assert_array_equal(shared.array(), source)
        assert _segment_exists(name)
    finally:
        try:
            shared.close()
            assert not _segment_exists(name)
        finally:
            _force_unlink(name)


@pytest.mark.filterwarnings(
    "ignore:This process \\(.*\\) is multi-threaded:DeprecationWarning"
)
def test_fork_inherited_close_does_not_unlink():
    source = np.arange(1000, dtype=np.float64)
    source[3] = np.nan
    shared = SharedArray(source)
    _INHERITED["sa"] = shared
    name = shared.name
    try:
        # A second task in the same worker would see that worker's closed
        # copy. Each pool forks a new child from the still-open parent.
        rows = []
        for index in (0, 1):
            with fork_pool(1) as pool:
                rows.append(pool.apply(_close_inherited, (index,)))
        expected = float(np.nansum(source))
        for shape, dtype, total in rows:
            assert shape == source.shape
            assert dtype == str(source.dtype)
            assert total == expected
        np.testing.assert_array_equal(shared.array(), source)
        assert np.isnan(shared.array()).tolist() == np.isnan(source).tolist()
        assert _segment_exists(name)
        if Path("/dev/shm").is_dir():
            assert _dev_shm_has(name) is True
    finally:
        _INHERITED.pop("sa", None)
        try:
            shared.close()
            assert not _segment_exists(name)
            if Path("/dev/shm").is_dir():
                assert _dev_shm_has(name) is False
        finally:
            _force_unlink(name)
