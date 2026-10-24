"""Portable configuration, count-state and safe resume contracts."""

import importlib
import inspect

import pytest

from goldenutil import GoldenCase, load_golden, same
from qsokit.errors import ContractError
from qsokit.paths import ProjectPaths
from qsokit.rundir import RunDir
from qsokit.sed import resume_hash


def _outcome(fn, *args, **kwargs):
    try:
        return "ok", fn(*args, **kwargs)
    except (Exception, SystemExit) as exc:
        return "err", type(exc).__name__


def test_synthetic_yaml_matches_frozen(tmp_path):
    golden = GoldenCase("paths__synthetic_yaml")
    expected = golden("state")
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "analysis.yaml").write_text(
        "alpha: 1\nnested:\n  threshold: 0.1\n  active: true\n"
    )
    (configs / "data_paths.example.yaml").write_text(
        "catalogue: public.csv\nmode: example\n"
    )
    paths = ProjectPaths(tmp_path)
    same(paths.load_yaml("analysis.yaml"), expected["analysis"])
    same(
        paths.load_yaml("data_paths.yaml", example="data_paths.example.yaml"),
        expected["fallback"],
    )
    data = configs / "data_paths.yaml"
    data.write_text("catalogue: local.csv\nmode: primary\n")
    same(
        paths.load_yaml("data_paths.yaml", example="data_paths.example.yaml"),
        expected["primary"],
    )
    data.write_text("")
    same(paths.load_yaml("data_paths.yaml"), expected["empty"])
    golden.finish()


def test_count_states_match_frozen(tmp_path):
    golden = GoldenCase("rundir__synthetic_counts")
    expected = golden("state")
    run = RunDir(tmp_path)
    for row in [("n_equal", 10, 10, 0), ("n_bad", 10, 12, 0), ("n_soft", 10, 12, 3)]:
        run.record_assertion(*row)
    same((tmp_path / "assertions.json").read_bytes(), expected["assertions"])
    same(_outcome(run.require_counts, strict=None), expected["loose"])
    same(_outcome(run.require_counts, strict=True), expected["strict"])
    golden.finish()


def test_resume_reuse_and_admission_match_frozen(tmp_path):
    golden = GoldenCase("resume_hash__reuse_admission")
    expected = golden("state")
    payload = {"kind": "sed_model_v1", "include_cal": True, "n": 1}
    path = tmp_path / "contract.json"
    same(resume_hash.reuse_or_refuse_model_contract(path, payload), expected["created"])
    same(path.read_bytes(), expected["manifest"])
    same(resume_hash.reuse_or_refuse_model_contract(path, payload), expected["reused"])
    before = path.read_bytes()
    with pytest.raises(ContractError) as caught:
        resume_hash.reuse_or_refuse_model_contract(path, {"kind": "other"})
    assert "refusing resume" in str(caught.value)
    assert "leaving the existing manifest" in str(caught.value)
    same(("err", type(caught.value).__name__), expected["refusal"])
    assert path.read_bytes() == before
    prior = {
        "kind": "sed_model_v1",
        "include_cal": True,
        "code_files": {"sed/linear_fit.py": "old", "sed/hc.py": "h"},
    }
    current = {
        "kind": "sed_model_v1",
        "include_cal": True,
        "code_files": {"sed/linear_fit.py": "new", "sed/hc.py": "h"},
    }
    equivalence = {
        "kind": "sed_code_equivalence_v1",
        "bitwise_equal": True,
        "baseline_sha256": "old",
        "optimized_sha256": "new",
    }
    same(
        _outcome(resume_hash.admit_prior_contract, prior, current, equivalence),
        expected["admitted"],
    )
    same(
        _outcome(
            resume_hash.admit_prior_contract,
            prior,
            current,
            {**equivalence, "bitwise_equal": False},
        ),
        expected["denied"],
    )
    golden.finish()


def test_explicit_runtime_method_signatures():
    expected = load_golden("public_contracts__runtime_methods")[""]["contract"][0]
    for qualified, signature in expected.items():
        module, path = qualified.split(":")
        value = importlib.import_module(module)
        for name in path.split("."):
            value = getattr(value, name)
        assert str(inspect.signature(value)) == signature
