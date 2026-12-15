from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from fedcore.experiments import heterogeneous_qonly_local as qonly
from fedcore.experiments.heterogeneous_local import MODEL_SHA, PILOT_SEQUENCE, append, pilot_gate, publish, sha
from fedcore.experiments.heterogeneous_runtime import RecoveryConfig, recovery_tape


def saved_pilot(root):
    original = root / "first" / "work"
    continued = root / "second" / "work"
    failed = original / "Q_only" / "receipt.json"
    failed.parent.mkdir(parents=True)
    continued.mkdir(parents=True)
    publish(original.parent / "plan.json", {"stage": "pilot"})
    publish(failed, dict(
        status="failed", sgd_attempted=200, sgd_completed=200,
        failure={"message": "FileNotFoundError: float-inferred.onnx"},
    ))
    rows = {name: dict(seconds=20., bytes=100, quality={"cross_entropy": .2, "accuracy": .95})
            for name, _ in PILOT_SEQUENCE if name != "Q_only"}
    for index, (name, row) in enumerate(rows.items()):
        work = original if index < 4 else continued
        append(work / "pilot.jsonl", name=name, **row)
    for path, state in ((original, "failed"), (continued, "completed")):
        publish(path / "supervisor.json", dict(status=state, owned_gone=True))
    dependencies = dict(prior_plan=original.parent / "plan.json",
                        prior_failure=failed, prior_log=original / "pilot.jsonl")
    publish(continued.parent / "plan.json", dict(
        stage="pilot", inputs={k: sha(path) for k, path in dependencies.items()},
        **{k: str(path) for k, path in dependencies.items()},
    ))
    path = continued / "pilot.json"
    publish(path, dict(status="partial", rows=rows, model_sha=MODEL_SHA, gate=pilot_gate(rows)))
    return path, failed


def test_q_only_requires_unchanged_failure_and_closed_previous_workers(tmp_path):
    pilot, failure = saved_pilot(tmp_path)
    assert qonly._prior_context(pilot)[0]["gate"]["missing_cycles"] == ["Q_only"]
    failure.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="differ from their seal"):
        qonly._prior_context(pilot)


def test_q_only_rejects_recovery_if_previously_materialized_weights_appear(tmp_path):
    pilot, failure = saved_pilot(tmp_path)
    (failure.parent / "recovered.pt").write_bytes(b"unsealed")
    with pytest.raises(ValueError, match="no sealed Q-only weights"):
        qonly._prior_context(pilot)


def test_q_only_rejects_a_changed_cycle_duration_even_with_a_recomputed_gate(tmp_path):
    pilot, _ = saved_pilot(tmp_path)
    result = json.loads(pilot.read_text(encoding="utf-8"))
    result["rows"]["uniform_P"]["seconds"] = 19.
    result["gate"] = pilot_gate(result["rows"])
    pilot.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="cycle duration differs"):
        qonly._prior_context(pilot)


def test_q_only_rejects_a_changed_augmentation_seed(tmp_path):
    fit = tuple(range(128))
    config = RecoveryConfig(updates=200)
    tape = recovery_tape(fit, model_seed=20261124, config=config)
    cv = SimpleNamespace(config=config, tape=tape, data=SimpleNamespace(roles=SimpleNamespace(fit=fit)))
    work = tmp_path / "work"
    work.mkdir()
    sources = {f"fedcore/experiments/{name}": sha(Path(qonly.__file__).with_name(name))
               for name in ("heterogeneous_data.py", "heterogeneous_runtime.py")}
    publish(tmp_path / "plan.json", {"source_files": sources})
    qonly._verify_recovery_tape(cv, work)
    cv.tape = (replace(tape[0], augmentation_seed=tape[0].augmentation_seed + 1), *tape[1:])
    with pytest.raises(ValueError, match="current recovery tape differs"):
        qonly._verify_recovery_tape(cv, work)


def test_copy_preserves_deployment_and_anchors_it_to_new_root(tmp_path, monkeypatch):
    original = tmp_path / "previous"
    cycle = original / "S0"
    package = cycle / "artifact"
    package.mkdir(parents=True)
    (package / "model.onnx").write_bytes(b"sealed-onnx")
    manifest = package / "manifest.json"
    publish(manifest, {"required_files": ["model.onnx", "manifest.json"]})
    row = dict(manifest=str(manifest), manifest_sha=sha(manifest), bytes=100,
               quality={"rows": 4000}, workflow="source")
    publish(cycle / "receipt.json", dict(status="succeeded", **row))

    def verify(data, *, pilot_root):
        path = Path(data["manifest"])
        assert path.is_relative_to(pilot_root) and sha(path) == data["manifest_sha"]
        return path

    monkeypatch.setattr(qonly, "_check_artifact", verify)
    new = tmp_path / "output"
    copied = qonly._copy_prior_packages({"S0": row}, original, original, new, time.perf_counter() + 10)
    path = Path(copied["S0"]["manifest"])
    assert path.is_relative_to(new) and path.read_bytes() == manifest.read_bytes()
    assert (path.parent / "model.onnx").read_bytes() == (package / "model.onnx").read_bytes()
    assert copied["S0"]["prior_receipt_sha"] == sha(cycle / "receipt.json")


@pytest.mark.parametrize(("limit", "free_gib", "compute", "accepted"), [
    (10, 14, {}, False),
    (None, 14, {}, True),
    (None, 11, {}, False),
    (None, 14, {"pid_17_compute": 1.0}, False),
])
def test_gpu_utilization_override_preserves_memory_and_compute_admission(
        tmp_path, monkeypatch, limit, free_gib, compute, accepted):
    import psutil
    from scripts import run_heterogeneous_local as runner

    def resources(*args):
        return dict(ram_free=16 * runner.GIB, system_free=25 * runner.GIB, data_free=180 * runner.GIB,
                    gpu=dict(utilization=42, free_bytes=free_gib * runner.GIB, compute=compute))

    monkeypatch.setattr(psutil, "cpu_percent", lambda **kwargs: 5)
    monkeypatch.setattr(runner, "_resources", resources)
    monkeypatch.setattr(runner.time, "sleep", lambda duration: None)
    options = dict(samples=3, gpu_utilization_limit_pct=limit)
    if accepted:
        assert len(runner.preflight(tmp_path, "gpu", None, time.perf_counter() + 1, **options)) == 3
    else:
        with pytest.raises(RuntimeError, match="three consecutive"):
            runner.preflight(tmp_path, "gpu", None, time.perf_counter() + 1, **options)
    samples = [json.loads(row) for row in (tmp_path / "preflight.jsonl").read_text().splitlines()]
    assert [row["quiet_count"] for row in samples] == ([1, 2, 3] if accepted else [0, 0, 0])
    assert all(row["gpu"]["utilization"] == 42 for row in samples)
