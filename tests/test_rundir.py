"""Run directory layout, assertion state, logging, and metadata hooks."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from qsokit.rundir import RunDir, evaluate


class _FrozenDateTime:
    @staticmethod
    def now(tz=None):
        return datetime(2026, 10, 22, 3, 4, 5, 6, tzinfo=tz)


def test_layout_log_and_assertions(tmp_path, capsys):
    run = RunDir(tmp_path / "run")
    assert (run.root / "logs").is_dir()
    assert (run.root / "tables").is_dir()
    assert (run.root / "figures").is_dir()
    assert run.sources() == run.root / "tables" / "sources.parquet"
    assert not (run.root / "logs" / "pipeline.log").exists()

    run.log("hello")
    line = (run.root / "logs" / "pipeline.log").read_text(encoding="utf-8")
    assert line.endswith(" hello\n")
    assert "T" in line.split()[0]
    printed = capsys.readouterr().out
    assert printed == line

    run.record_assertion("n_ok", 3, 3, 0)
    run.record_assertion("n_wide", 10, 12, 3)
    run.record_assertion("n_bad", 10, 14, 3)
    payload = json.loads((run.root / "assertions.json").read_text())
    assert payload == [
        {"name": "n_ok", "expected": 3, "got": 3, "tol": 0, "ok": True},
        {"name": "n_wide", "expected": 10, "got": 12, "tol": 3, "ok": True},
        {"name": "n_bad", "expected": 10, "got": 14, "tol": 3, "ok": False},
    ]
    assert evaluate("n_bad", 10, 14, 3)["ok"] is False
    assert evaluate("n_eq", 1, 1, 0)["ok"] is True

    run.require_counts(strict=False)
    log = (run.root / "logs" / "pipeline.log").read_text(encoding="utf-8")
    assert log.splitlines()[-1].endswith("count delta vs paper: n_bad 14!=10")
    with pytest.raises(SystemExit, match="count assertions failed: n_bad"):
        run.require_counts(strict=True)


def test_require_counts_strict_none_uses_the_hook(tmp_path):
    class Strict(RunDir):
        def strict_counts_default(self) -> bool:
            return True

    run = Strict(tmp_path / "strict")
    run.record_assertion("n", 1, 2, 0)
    with pytest.raises(SystemExit, match="count assertions failed: n"):
        run.require_counts()

    loose = RunDir(tmp_path / "loose")
    loose.record_assertion("n", 1, 2, 0)
    loose.require_counts()
    assert (
        (loose.root / "logs" / "pipeline.log")
        .read_text()
        .endswith("count delta vs paper: n 2!=1\n")
    )


def test_base_config_has_no_paper_fields(tmp_path, monkeypatch):
    monkeypatch.setattr("qsokit.rundir.datetime", _FrozenDateTime)
    run = RunDir(tmp_path / "run")
    run.write_config({"step": "sample"}, extra={"note": "x"})
    payload = json.loads((run.root / "config.json").read_text())
    assert list(payload) == ["hostname", "utc", "cwd", "python", "step", "note"]
    assert payload["utc"] == "2026-10-22T03:04:05.000006+00:00"
    assert "paper_tag" not in payload
    assert "target" not in payload


def test_passing_require_counts_does_not_log(tmp_path):
    run = RunDir(tmp_path / "run")
    run.record_assertion("n", 1, 1, 0)
    run.require_counts(strict=True)
    assert not (run.root / "logs" / "pipeline.log").exists()


def test_log_matches_open_each_time_legacy(tmp_path, monkeypatch, capsys):
    from tests._oracle_rundir import log_open_each_time

    monkeypatch.setattr("qsokit.rundir.datetime", _FrozenDateTime)
    monkeypatch.setattr("tests._oracle_rundir.datetime", _FrozenDateTime)
    run = RunDir(tmp_path / "new")
    oracle = tmp_path / "old" / "pipeline.log"
    oracle.parent.mkdir()
    messages = ["hello", "α", "count delta vs paper: n_bad 14!=10"]
    for msg in messages:
        run.log(msg)
    new_out = capsys.readouterr().out
    for msg in messages:
        log_open_each_time(oracle, msg)
    old_out = capsys.readouterr().out
    assert (run.root / "logs" / "pipeline.log").read_bytes() == oracle.read_bytes()
    assert new_out == old_out == oracle.read_text(encoding="utf-8")


def test_log_reopens_a_closed_handle(tmp_path, monkeypatch):
    monkeypatch.setattr("qsokit.rundir.datetime", _FrozenDateTime)
    run = RunDir(tmp_path / "run")
    run.log("one")
    assert run._log_fh is not None
    run._log_fh.close()
    run.log("two")
    assert (run.root / "logs" / "pipeline.log").read_text(
        encoding="utf-8"
    ) == "2026-10-22T03:04:05.000006+00:00 one\n2026-10-22T03:04:05.000006+00:00 two\n"


def test_replaced_log_is_not_followed_until_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr("qsokit.rundir.datetime", _FrozenDateTime)
    run = RunDir(tmp_path / "run")
    run.log("first")
    path = run._log_path
    moved = path.with_name("pipeline.log.bak")
    path.rename(moved)
    path.write_text("replaced\n", encoding="utf-8")
    run.log("second")
    assert moved.read_text(encoding="utf-8").endswith(" second\n")
    assert path.read_text(encoding="utf-8") == "replaced\n"
    assert run._log_fh is not None
    run._log_fh.close()
    run.log("third")
    assert path.read_text(encoding="utf-8").endswith(" third\n")
    assert "third" not in moved.read_text(encoding="utf-8")


def test_log_handle_closes_when_the_run_is_collected(tmp_path):
    import gc

    run = RunDir(tmp_path / "run")
    run.log("x")
    fh = run._log_fh
    assert fh is not None and not fh.closed
    del run
    gc.collect()
    assert fh.closed
