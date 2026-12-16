import json
import time
from types import SimpleNamespace

import pytest

from fedcore.algorithm.heterogeneous.backend import LEGACY_SCHEMA
from fedcore.algorithm.heterogeneous.contracts import DeploymentFiles, fingerprint
from fedcore.algorithm.heterogeneous.selection import CandidateMeasurement, ObjectiveProfile
from fedcore.experiments import heterogeneous_h1_vreport as report
from fedcore.experiments.heterogeneous_local import publish, sha


def test_matched_prefix_uses_paid_order_and_requires_every_terminal_record(tmp_path):
    journal = tmp_path / "search.jsonl"
    rows = [dict(attempt_id=k, canonical_attempt_key=fingerprint({"sample": k}), genotype={"sample": k})
            for k in range(1, report.COUNT + 2)]

    def write(events):
        journal.write_text("\n".join(json.dumps(row) for row in events), encoding="utf-8")

    starts = [dict(row, event="evaluation_started") for row in rows]
    results = [dict(row, event="evaluated") for row in rows]
    write(starts + results)
    assert report._matched_prefix(journal) == results[:report.COUNT]
    write(starts + results[1:])
    with pytest.raises(ValueError, match="incomplete or inconsistent"):
        report._matched_prefix(journal)
    write(starts + [dict(results[0], genotype={"sample": -1}), *results[1:]])
    with pytest.raises(ValueError, match="incomplete or inconsistent"):
        report._matched_prefix(journal)
    starts[8]["genotype"] = results[8]["genotype"] = {"sample": -1}
    write(starts + results)
    with pytest.raises(ValueError, match="incomplete or inconsistent"):
        report._matched_prefix(journal)


def test_extra_vreport_point_must_be_mixed_and_on_the_joint_eligible_front():
    profile = ObjectiveProfile("cpu", "onnxruntime", "split", .9, .3)

    def candidate(key, size, ce):
        files = DeploymentFiles(key, "onnxruntime", key, key, size, size - 1)
        return CandidateMeasurement(key, files, "cpu", "Vsearch", "split", True, True, ce, .95)

    uniform = [candidate("shared-start", 90, .15), candidate("uniform-small", 50, .2)]
    mixed = [candidate("shared-start", 90, .15), candidate("quality-rejected", 30, .32),
             candidate("dominated", 55, .25), candidate("compact-mixed", 48, .24)]
    extra = report._smallest_mixed(uniform, mixed, profile, {"quality-rejected", "dominated", "compact-mixed"})
    assert extra.identity == "compact-mixed"


def test_vreport_validates_seal_and_only_scores_unique_cpu_packages(tmp_path, monkeypatch):
    from fedcore.experiments import heterogeneous_data, heterogeneous_local

    packages = {}
    for number in range(report.PACKAGES):
        folder = tmp_path / str(number)
        folder.mkdir()
        model = folder / "model.onnx"
        model.write_bytes(bytes([number]))
        manifest = folder / "manifest.json"
        publish(manifest, dict(schema=LEGACY_SCHEMA, backend="onnxruntime", model_sha256=sha(model),
                               required_files=["model.onnx", "manifest.json"]))
        packages[sha(manifest)] = dict(manifest=str(manifest), manifest_sha=sha(manifest), model_sha=sha(model),
                                      bytes=manifest.stat().st_size + 1, quality={"cross_entropy": .2})
    slots = {str(index): key for index, key in enumerate(packages)}
    slots["repeated-cap"] = slots["0"]
    seal = tmp_path / "selection.json"
    publish(seal, dict(schema=report.SCHEMA, count=report.COUNT, rows_per_package=report.ROWS, slots=slots,
                       packages=packages, data_sha256="data", roles_sha256="roles"))
    reads = []

    def load_data(root, *, split_seed, train_integrity_only):
        assert split_seed == 20261102 and train_integrity_only
        reads.append(root)
        return SimpleNamespace(fingerprint="data", roles=SimpleNamespace(sha256="roles", report=range(report.ROWS)))

    def evaluate(data, selected, output, deadline, *, max_finalists):
        assert len(selected) == max_finalists == report.PACKAGES
        return {key: {"rows": len(data.roles.report)} for key in selected}

    monkeypatch.setattr(heterogeneous_data, "CifarTrainingData", load_data)
    monkeypatch.setattr(heterogeneous_local, "report_deployments", evaluate)
    deadline = time.perf_counter() + 10
    with pytest.raises(ValueError, match="seal changed"):
        report.evaluate_h1_report(seal, "different", tmp_path, tmp_path, deadline)
    assert reads == []
    report.evaluate_h1_report(seal, sha(seal), tmp_path, tmp_path, deadline)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert reads == [tmp_path]
    assert len(result["packages"]) == report.PACKAGES and result["slots"]["repeated-cap"] == slots["0"]


def test_h2_vreport_deduplicates_distinct_paths_and_keeps_empty_slots(tmp_path, monkeypatch):
    from fedcore.experiments import heterogeneous_h2_vreport as h2

    seen = []

    def open_package(row, root):
        seen.append((row["manifest"], root))
        return DeploymentFiles(row["manifest"], "onnxruntime", row["manifest_sha"], "onnx-sha", 100, 99)

    monkeypatch.setattr(h2, "_package", open_package)
    item = dict(manifest="copy-a", manifest_sha="manifest-sha", bytes=100, quality={"cross_entropy": .2})
    slots = {"fixed-16": item, "101-E0-16": dict(item, manifest="copy-b"), "211-E2-16": None}
    packages, aliases = h2._canonical_packages(slots, tmp_path / "search", tmp_path / "pilot", time.perf_counter() + 10)
    assert h2.MAX_PACKAGES == 21
    assert len(packages) == 1 and aliases == {"fixed-16": "manifest-sha", "101-E0-16": "manifest-sha", "211-E2-16": None}
    assert seen == [("copy-a", tmp_path / "pilot"), ("copy-b", tmp_path / "search")]
