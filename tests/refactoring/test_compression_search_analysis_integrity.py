"""Synthetic witnesses for the frozen issue-99 analysis and archive contracts."""
import hashlib
import json

import pytest

from fedcore.experiments.compression_search_analysis import build_analysis
from fedcore.experiments.compression_search_protocol import catalog_by_id


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _evaluation(solution, attempt, quality=.5):
    return dict(event="evaluation", global_attempt=attempt, solution_id=solution,
                started_at=attempt, completed_at=attempt + .1, status="finite",
                quality=quality, cost=.5, tensor_bytes=24_708, quality_accepted=True)


def _job(root, name, kind, rows, **metadata):
    directory = root/"jobs"/name
    _json(directory/"job.json", dict(job=name, kind=kind, **metadata))
    _json(directory/"result.json", dict(status="succeeded", evaluations=rows))
    return directory


def test_oracle_completeness_requires_the_actual_tuned_catalog(tmp_path):
    catalog = list(catalog_by_id())
    rows = [_evaluation(solution, index) for index, solution in enumerate(catalog, 1)]
    oracle = _job(tmp_path, "oracle", "oracle", rows, model_seed=41)
    _job(tmp_path, "search", "search", [rows[0]], model_seed=41, search_seed=11,
         budget="attempts", mode="T")
    first = build_analysis(tmp_path)
    assert first["oracle_runs"][0]["complete"] and first["search_runs"][0]["oracle_complete"]
    rows[-1] = dict(rows[-1], solution_id="foreign-solution")
    _json(oracle/"result.json", dict(status="succeeded", evaluations=rows))
    changed = build_analysis(tmp_path)
    assert not changed["oracle_runs"][0]["complete"]
    assert not changed["search_runs"][0]["oracle_complete"]
    assert changed["search_runs"][0]["gap_to_oracle"] is None


def test_conflicting_duplicate_evaluation_is_visible_and_not_used(tmp_path):
    row = _evaluation("solution", 1)
    directory = _job(tmp_path, "search", "search", [row], model_seed=41, search_seed=11,
                     budget="attempts", mode="T")
    path = directory/"events.jsonl"
    path.write_text(json.dumps(row)+"\n", encoding="utf-8")
    before = build_analysis(tmp_path)
    assert before["search_runs"][0]["finite_completed"] == 1
    changed = dict(row, quality=.1)
    path.write_text(json.dumps(changed)+"\n", encoding="utf-8")
    after = build_analysis(tmp_path)
    assert after["status"] == "inconsistent"
    assert after["search_runs"][0]["finite_completed"] == 0
    assert any(issue["code"] == "conflicting_evaluation" and issue["first"] == row
               and issue["second"] == changed for issue in after["issues"])


def test_cache_analysis_rejects_two_enabled_branches(tmp_path):
    for branch in ("A", "B"):
        directory = _job(tmp_path, branch, "cache", [], model_seed=41,
                         stream_seed=9921, branch=branch)
        requests = [dict(solution_id=str(index % 12), status="finite", quality=.5,
                         tensor_bytes=24_708, cache_hit=index >= 12) for index in range(48)]
        rows = [_evaluation(str(index), index) for index in range(12)]
        _json(directory/"result.json", dict(status="succeeded", requests=requests,
                                             evaluations=rows, cache_enabled=True))
    analysis = build_analysis(tmp_path)
    assert analysis["cache_pairs"][0]["valid"] is False
    assert analysis["status"] == "inconsistent"


def test_analysis_catalog_matches_the_runtime_catalog_exactly():
    from fedcore.experiments.compression_search_analysis import TUNED_SOLUTION_IDS

    assert len(TUNED_SOLUTION_IDS) == 80
    assert TUNED_SOLUTION_IDS == set(catalog_by_id())


def test_historical_mlp_reads_verified_checkout_or_named_git_object(tmp_path, monkeypatch):
    import subprocess
    from fedcore.experiments import compression_search_archive as archive

    raw = b'{"archived":true}'
    digest = hashlib.sha256(raw).hexdigest()
    monkeypatch.setitem(archive.HISTORICAL_MLP_SHA256, 41, digest)
    relative = "docs/svd_compression/results/local-2026-10-13/runs/mlp-seed-41.json"

    def cat_file(command, **options):
        assert command == ("git", "cat-file", "blob", f"{archive.ARCHIVE_REVISION}:{relative}")
        assert options["cwd"] == tmp_path
        return raw

    monkeypatch.setattr(subprocess, "check_output", cat_file)
    assert archive.historical_record(tmp_path, 41) == ({"archived": True}, digest)
    local = tmp_path/relative
    local.parent.mkdir(parents=True)
    local.write_bytes(raw)
    assert archive.historical_record(tmp_path, 41) == ({"archived": True}, digest)
    local.write_bytes(raw + b" ")
    with pytest.raises(RuntimeError, match="Archived evidence changed"):
        archive.historical_record(tmp_path, 41)
