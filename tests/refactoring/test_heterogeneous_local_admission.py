import json

import pytest

from fedcore.experiments import heterogeneous_local as cv
from fedcore.experiments.compression_search_local3_evaluation import Local3Ledger, PackageFatal
from fedcore.experiments.heterogeneous_local_timing import _artifact_runners, interval_report
from scripts.run_heterogeneous_local import _admission_evidence


def monitored(work, result, *, status="completed"):
    work.mkdir(parents=True, exist_ok=True)
    (work / "supervisor.json").write_text(json.dumps(dict(status=status, owned_gone=True, returncode=0)), encoding="utf-8")
    (work / "result.json").write_text(json.dumps(result), encoding="utf-8")


def test_search_requires_an_accepted_pilot_producer(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "pilot_gate", lambda _: {"ready_for_search": True})
    work = tmp_path / "work"
    pilot = dict(status="completed", model_sha=cv.MODEL_SHA, rows={})
    filenames = {"pilot": str(work / "pilot.json")}
    monitored(work, pilot, status="failed")
    cv.publish(work / "pilot.json", pilot)
    cv.publish(tmp_path / "plan.json", {"stage": "pilot", "uuid": "GPU-1"})
    with pytest.raises(ValueError, match="External observer"):
        _admission_evidence("search", filenames, "GPU-1")
    monitored(work, pilot)
    assert len(_admission_evidence("search", filenames, "GPU-1")) == 3
    (work / "pilot.json").write_text(json.dumps(dict(pilot, rows={"forged": {}})), encoding="utf-8")
    with pytest.raises(ValueError, match="must admit search"):
        _admission_evidence("search", filenames, "GPU-1")


def test_gpu_timing_requires_four_matching_preliminary_control_windows(tmp_path):
    rows = []
    for window in (1, 2):
        for batch in ((1, 128) if window == 1 else (128, 1)):
            row = dict(metadata=dict(batch=batch, window=window, stage="noise", model_sha=cv.MODEL_SHA,
                                    gpu={"actual_uuid": "GPU-1"}), controls={"wall": True}, speedups=None)
            rows.append(row)
            monitored(tmp_path / f"w{window}-b{batch}", row)
    path = tmp_path / "summary.json"
    receipt = dict(stage="noise", sessions=rows, by_batch_metric=interval_report(rows))
    cv.publish(path, receipt)
    assert len(_admission_evidence("gpu_timing", {"noise": str(path)}, "GPU-1")) == 8
    with pytest.raises(ValueError, match="different provenance"):
        _admission_evidence("gpu_timing", {"noise": str(path)}, "GPU-2")
    path.write_text(json.dumps(dict(receipt, stage="gpu_timing")), encoding="utf-8")
    with pytest.raises(ValueError, match="preliminary A/A control stage"):
        _admission_evidence("gpu_timing", {"noise": str(path)}, "GPU-1")


def test_cpu_timing_refuses_substituted_e2_finalist(tmp_path):
    pilot = tmp_path / "pilot.json"
    panel = tmp_path / "panel.json"
    cv.publish(pilot, {"rows": {}})
    cv.publish(panel, {"status": "completed", "searches": [{"seed": 101, "arm": "E2", "selection": {"workflow": "a"}}]})
    cv.publish(tmp_path / "selection.json", {"101-E2": {"workflow": "b"}})
    with pytest.raises(ValueError, match="selected finalist"):
        _artifact_runners(pilot, panel)


def test_resume_rejects_changed_quality_even_with_the_same_deployment(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "_check_artifact", lambda *args, **kwargs: None)
    row = dict(manifest_sha="package", bytes=30, quality={"accuracy": .8}, workflow="workflow")
    (tmp_path / "S0").mkdir()
    cv.publish(tmp_path / "S0/receipt.json", dict(row, status="succeeded"))
    changed = dict(row, name="S0", quality={"accuracy": .9})
    (tmp_path / "pilot.jsonl").write_text(json.dumps(changed) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="saved pilot cycle receipt differs"):
        cv.pilot_resume_prefix(tmp_path)


@pytest.mark.parametrize("limit", [True, float("nan"), 2701])
def test_matrix_statistics_allowance_cannot_raise_the_absolute_limit(tmp_path, limit):
    with pytest.raises(PackageFatal, match="outside the frozen absolute limit"):
        Local3Ledger(tmp_path / "ledger.jsonl", {"mlp_attempt_limit": limit})
    assert Local3Ledger(tmp_path / "ledger.jsonl", {"mlp_attempt_limit": 1506}).limit == 1506
