import hashlib
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from fedcore.experiments import compression_search_digits_worker as worker


def test_archived_cnn_reads_the_named_git_object_and_validates_bytes(monkeypatch, tmp_path):
    raw = b'{"data":{"roles":{}}}'
    digest = hashlib.sha256(raw).hexdigest()
    monkeypatch.setitem(worker._HISTORICAL_CNN_SHA256, 41, digest)

    def cat_file(command, *, cwd, stderr, timeout):
        assert command[:3] == ("git", "cat-file", "blob") and cwd == tmp_path
        assert command[3].startswith(worker._HISTORICAL_CNN_REVISION + ":")
        assert command[3].endswith("runs/cnn-seed-41.json")
        return raw

    monkeypatch.setattr(subprocess, "check_output", cat_file)
    _, checked, data = worker._historical_cnn(tmp_path, 41)
    assert checked == digest and data == {"roles": {}}
    monkeypatch.setitem(worker._HISTORICAL_CNN_SHA256, 41, "0" * 64)
    with pytest.raises(ValueError, match="evidence changed"):
        worker._historical_cnn(tmp_path, 41)


def test_local2_parent_import_stays_outside_ml_runtime():
    repo = Path(__file__).resolve().parents[2]
    code = ("import sys; import fedcore.experiments.compression_search_local2; "
            "assert not {'torch', 'numpy', 'sklearn', 'golem', 'fedot'}.intersection(sys.modules)")
    subprocess.run([sys.executable, "-c", code], cwd=repo, check=True, timeout=30)


@pytest.mark.parametrize("interrupted", [False, True])
def test_direct_admission_reports_partial_only_when_interrupted(tmp_path, monkeypatch, interrupted):
    from fedcore.algorithm.low_rank import grammar_search
    from fedcore.experiments import compression_search_digits_evaluation as evaluate
    from fedcore.experiments import compression_search_evaluation as common

    def expire(_job):
        if interrupted:
            raise evaluate.DigitsDeadline("expired before direct admission")

    class Evaluator:
        rows = []
        context_sha256 = "context"

        def __call__(self, _):
            self.rows.append({"status": "finite"})

    source = SimpleNamespace(seed=19901, manifest={})
    evaluator = Evaluator()
    monkeypatch.setattr(evaluate, "source_evaluator", lambda *_: (source, None, evaluator))
    monkeypatch.setattr(evaluate, "check_deadline", expire)
    monkeypatch.setattr(common, "compile_checked", lambda genotype, *_: genotype)
    monkeypatch.setattr(grammar_search, "run_grammar_search", lambda *args, **kwargs: {
        "status": "succeeded", "stop_reason": "time_budget", "charged_evaluations": 6,
        "trace": [{"event": "population", "generation": 2, "size": 4}],
    })
    manifest = tmp_path / "sources/19901/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}", encoding="utf-8")
    deadline = time.perf_counter() + 30
    result = worker._evaluate_job(dict(kind="admission", directory=str(tmp_path), output=str(tmp_path),
        split_seed=19901, package_deadline=deadline, admission_deadline=deadline, compute_admission_deadline=deadline))
    assert result["partial"] is interrupted and result["stop_reason"] == "time_budget"
    assert bool(result["evaluations"]) is not interrupted


def test_prepare_checks_all_three_archives_before_initialization(tmp_path, monkeypatch):
    import numpy as np
    import sklearn.datasets
    from fedcore.experiments import compression_search_digits_evaluation as evaluate

    x, y = np.zeros((1797, 64)), np.arange(1797, dtype=np.int64) % 10
    data = SimpleNamespace(images=x, data=x, target=y)
    monkeypatch.setattr(sklearn.datasets, "load_digits", lambda: data)
    seen = []

    def archive(repo, seed):
        seen.append(seed)
        return "record", str(seed), {"metadata": {"data_sha256": hashlib.sha256(x).hexdigest(),
            "target_sha256": hashlib.sha256(y).hexdigest()}, "roles": {}}

    def stop(job):
        raise evaluate.DigitsDeadline

    monkeypatch.setattr(worker, "_historical_cnn", archive)
    monkeypatch.setattr(evaluate, "fresh_model", stop)
    with pytest.raises(evaluate.DigitsDeadline):
        worker._prepare(dict(repo=tmp_path, admission_deadline=time.perf_counter()+30))
    assert seen == [41, 42, 43]


def test_partial_admission_never_opens_main_search(tmp_path, monkeypatch):
    from fedcore.experiments import compression_search_local2 as parent
    import psutil

    def fake_job(output, job, *_):
        assert job["kind"] not in ("search", "oracle", "finalize")
        path = output / (job["job"] + ".json")
        parent.write_json(path, {"baseline_validation": {"accuracy": .95}})
        status = "partial" if job["kind"] in ("admission", "matrix_admission") else "succeeded"
        return dict(job=job["job"], status=status, result_path=path.as_posix())

    monkeypatch.setattr(parent, "run_job", fake_job)
    monkeypatch.setattr(parent.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=""))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=8*1024**3))
    ledger = parent.run_package(tmp_path / "run")
    assert ledger["status"] == "partial" and ledger["digits_skipped"]
