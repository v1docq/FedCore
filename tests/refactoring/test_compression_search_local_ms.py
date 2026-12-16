"""Checks for M/S scheduling and byte-exact archival evidence."""

import json
from collections import Counter
import subprocess

import pytest

from fedcore.experiments import compression_search_local_ms as ms
from fedcore.experiments.compression_search_local3_protocol import schedule
from fedcore.experiments.compression_search_local_ms_audit import bitwise_records


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "source-checkout"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "executor.py").write_text("# pinned source\n", encoding="utf-8")
    subprocess.run(["git", "add", "executor.py"], cwd=repo, check=True)
    monkeypatch.setattr(ms, "REPO", repo)
    commit(repo)
    return repo, ms.checkout_revision()


def commit(repo):
    subprocess.run(["git", "-c", "user.name=FedCore test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "test revision", "--allow-empty"],
                   cwd=repo, check=True)


def test_current_approved_checkout_is_usable_but_a_different_or_dirty_revision_is_refused(checkout):
    repo, head = checkout
    assert ms.require_launch_revision(head) == head
    with pytest.raises(ValueError, match="full source commit"):
        ms.require_launch_revision(head[:8])
    with pytest.raises(ValueError, match="approved revision"):
        ms.require_launch_revision("0" * 40)
    (repo / "extra.py").write_text("# untracked\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Clean source checkout"):
        ms.require_launch_revision(head)


def test_admission_pins_original_inventory_and_executable_revision(checkout, monkeypatch, tmp_path):
    repo, head = checkout
    source = tmp_path / "digits"
    observation = tmp_path / "observation"
    inventory = tmp_path / "artifact-manifest.json"
    approved = tmp_path / "План локальных экспериментов FedCore — 2026-12-02.md"
    auditor = tmp_path / "audit.py"
    source_protocol = tmp_path / "protocol.json"
    original = json.dumps({"environment": {"packages": []}}).encode()
    source_protocol.write_bytes(original)
    inventory.write_text(json.dumps([{"path": "protocol.json", "sha256": ms.sha(source_protocol)}]))
    for item in (approved, auditor):
        item.write_bytes(b"fixture")
    expected = ms.sha(inventory)
    monkeypatch.setattr(ms, "PUBLISHED_INVENTORY_SHA256", expected)
    monkeypatch.setattr(ms, "AUDITOR_SHA256", ms.sha(auditor))
    monkeypatch.setattr(ms, "PLAN", approved)
    monkeypatch.setattr(ms, "supported_environment", lambda: {})
    monkeypatch.setattr(ms, "check_observation", lambda *_: {})
    monkeypatch.setattr(ms.importlib.metadata, "distributions", lambda: ())
    monkeypatch.setattr(ms, "source_hashes", lambda: {"fedcore/executor.py": "fixture"})
    monkeypatch.setattr(ms, "get_auditor", lambda _path: {})
    witness_calls = []

    def witnesses(_source, _matrix, *, published_inventory):
        witness_calls.append(published_inventory)
        return {}, {}

    monkeypatch.setattr(ms, "source_witnesses", witnesses)
    protocol = ms.build_protocol(1., source, tmp_path, observation, approved, auditor,
                                 source_revision=head, published_inventory=inventory)
    assert protocol["git_revision"] == head
    assert protocol["pinned_files"][str(inventory)] == expected
    assert witness_calls == [inventory]
    ms.verify_frozen(protocol)
    source_protocol.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="Published local-2 protocol"):
        ms.build_protocol(1., source, tmp_path, observation, approved, auditor,
                          source_revision=head, published_inventory=inventory)
    with pytest.raises(ValueError, match="Frozen file changed"):
        ms.verify_frozen(protocol)
    source_protocol.write_bytes(original)
    previous_inventory = inventory.read_bytes()
    inventory.write_bytes(b"modified")
    with pytest.raises(ValueError, match="published Git blob"):
        ms.build_protocol(1., source, tmp_path, observation, approved, auditor,
                          source_revision=head, published_inventory=inventory)
    with pytest.raises(ValueError, match="Frozen file changed"):
        ms.verify_frozen(protocol)
    inventory.write_bytes(previous_inventory)
    commit(repo)
    with pytest.raises(ValueError, match="Frozen checkout revision"):
        ms.verify_frozen(protocol)


def test_m_s_schedule_preserves_historical_order_and_conserves_budgets():
    jobs = ms.ms_schedule()
    assert len(jobs) == len({row["job"] for row in jobs}) == 12
    assert Counter(row["kind"] for row in jobs) == {
        "statistics_admission": 3, "matrix_admission": 1, "matrix": 5, "statistics_streams": 3}
    assert [row["job"] for row in jobs] == [row["job"] for row in schedule() if row["stage"] != "search"]
    assert sum(ms.ACTIONS_PER_WORKER[row["kind"]] for row in jobs if row["stage"] == "matrix") == ms.PLANNED_MATRIX == 4301
    assert sum(ms.ACTIONS_PER_WORKER[row["kind"]] for row in jobs if row["stage"] != "matrix") == ms.MLP_LIMIT == 1506
    assert ms.MATRIX_LIMIT == 4350
    assert ms.PACKAGE_SECONDS - sum(ms.STAGES.values()) == 1500


def test_file_evidence_rejects_distinct_bit_patterns(tmp_path):
    def index(name, digest):
        row = dict(status="finite", solution_id="one", logits={"raw_sha256": digest}, operators={})
        (tmp_path / name).write_text(json.dumps({"records": [row]}), encoding="utf-8")
        return {"tensor_artifacts": {"index_file": name}}

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    first = index("C0.json", "positive-zero-bytes")
    second = index("C1.json", "positive-zero-bytes")
    assert bitwise_records(tmp_path, [first, second], read_json) == 1
    changed = index("C1.json", "negative-zero-bytes")
    with pytest.raises(ValueError, match="bitwise"):
        bitwise_records(tmp_path, [first, changed], read_json)
