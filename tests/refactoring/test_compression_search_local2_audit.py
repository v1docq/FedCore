"""Synthetic file replay for the independent local2 audit and exporter."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random

import pytest

from fedcore.experiments.compression_search_matrix import stream_schedule


def module(name):
    folder = Path(__file__).resolve().parents[2] / "docs/svd_compression/issue99-local2-report-source"
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


export, verify = module("export"), module("verify_run")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in data) if path.suffix == ".jsonl" else json.dumps(data)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def run(tmp_path):
    protocol = dict(package_started_at=0, source_sha256="source", git_revision="fixture",
                    matrix_schedule=stream_schedule(8), utc="fixture")
    protocol["protocol_sha256"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    save(tmp_path / "protocol.json", protocol)
    save(tmp_path / "resource-ledger.json", dict(started_at=0, jobs=[], mlp_attempts=0, matrix_attempts=0))
    return tmp_path


def make_job(run, name, kind, **kwargs):
    path = run / "jobs" / name
    protocol = verify.read(run / "protocol.json")
    save(path / "job.json", dict(job=name, kind=kind, source_sha256="source",
        protocol_sha256=protocol["protocol_sha256"], **kwargs))
    save(path / "resources.json", dict(status="succeeded", resources=dict(peak_tree_rss_bytes=1)))
    return path


def replay(run):
    analysis = export.build_analysis(run)
    save(run / "analysis.json", analysis)
    return analysis, verify.audit(run)


def matrix(run):
    path = make_job(run, "matrix-8", "matrix")
    streams, events = [], []
    for item in stream_schedule(8):
        if item["invalid_count"] != 4:
            continue
        duration = .08 if item["arm"] == "A" else .1
        streams.append(dict(item, request_count=8, primary_seconds=duration))
        order = list(range(8))
        random.Random(item["tape_seed"]).shuffle(order)
        for i, index in enumerate(order):
            events.append(dict(item, request_index=i, tape_id=index, word="LL" if index < 4 else "LD",
                accepted=index >= 4, observed_svd_starts=int(item["arm"] == "B" or index >= 4),
                global_attempt=len(events)+1, call_seconds=duration/8))
    save(path / "matrix-streams.jsonl", streams)
    save(path / "matrix-events.jsonl", events)
    return path


def test_reordered_tape_with_unchanged_counts_and_total_time_fails(run):
    path = matrix(run)
    assert replay(run)[1]["findings"] == []
    events = verify.lines(path / "matrix-events.jsonl")
    pair = [row for row in events if row["group"] == "timed" and row["block"] == 2
            and row["arm"] == "B" and row["word"] == "LL"][:2]
    pair[0]["tape_id"], pair[1]["tape_id"] = pair[1]["tape_id"], pair[0]["tape_id"]
    save(path / "matrix-events.jsonl", events)
    assert "matrix_tape_order" in {row["code"] for row in verify.audit(run)["findings"]}


@pytest.mark.parametrize("source", ["job", "ledger"])
def test_interrupted_monitoring_disqualifies_even_with_rss_peak(run, source):
    path = matrix(run)
    def cell(rows):
        return next(row for row in rows if row["n"] == 8 and row["arm"] == "A" and row["invalid_count"] == 4)

    assert cell(replay(run)[0]["matrix_summary"])["observed_win"]
    resource = dict(verify.read(path / "resources.json"), monitoring_complete=False, job="matrix-8")
    if source == "job":
        save(path / "resources.json", resource)
    else:
        ledger = run / "resource-ledger.json"
        save(ledger, dict(verify.read(ledger), jobs=[resource]))
    analysis, audit = replay(run)
    for row in (cell(analysis["matrix_summary"]), cell(audit["matrix"])):
        assert row["timing_controls_eligible"]
        assert not row["resource_eligible"] and not row["eligible"] and not row["observed_win"]
    assert audit["findings"] == []


def search(run):
    path = make_job(run, "search", "search", split_seed=19901, admission_deadline=30.,
                    worker_started_at=0., search_seed=11, budget="time", mode="T")
    save(path / "result.json", dict(status="succeeded", deadline=30., stop_reason="time_budget"))
    return path


def evaluate(run, path):
    catalog, events = [], []
    charges = verify.lines(run / "mlp-attempts.jsonl")
    for identity, rank, quality in (("small", 4, .4), ("large", 16, .2)):
        catalog.append(dict(solution_id=identity, genotype=dict(genes=[dict(choice=dict(rank=rank))]*2)))
        size = 9512 if rank == 4 else 27944
        start = 1 if path.name == "search" else 45
        charges.append(dict(job=path.name, purpose="full_validation", attempt=len(charges)+1,
            solution_id=identity, started_at=start))
        events.append(dict(event="evaluation", job=path.name, model_seed=19901, global_attempt=len(charges),
            solution_id=identity, completed_at=start+1, started_at=start, status="finite",
            quality=quality, quality_accepted=True, tensor_bytes=size, expected_tensor_bytes=size,
            inventory_verified_after_reload=True, cost=size/68904,
            metrics=dict(cross_entropy=quality*math.log(10), accuracy=.9)))
    save(path / "catalog.json", catalog)
    save(path / "events.jsonl", events)
    save(run / "mlp-attempts.jsonl", charges)
    ledger = run / "resource-ledger.json"
    save(ledger, dict(verify.read(ledger), mlp_attempts=len(charges)))
    return events


@pytest.mark.parametrize("elapsed,ended,deadline,expected", [
    (5, 5, 30, False), (31, 5, 30, False), (31, 30, 5, False), (31, 30, 30, True)])
def test_full_window_needs_observed_time(run, elapsed, ended, deadline, expected):
    path = search(run)
    evaluate(run, path)
    save(path / "result.json", dict(status="succeeded", deadline=deadline, stop_reason="time_budget",
        search=dict(ended_at=ended)))
    save(path / "resources.json", dict(status="succeeded",
        resources=dict(elapsed_seconds=elapsed, completed_at=elapsed)))
    analysis, audit = replay(run)
    assert analysis["search_runs"][0]["main_complete"] is expected
    assert audit["trajectories"][0]["main_complete"] is expected
    assert audit["findings"] == []


@pytest.mark.parametrize("replace", [False, True])
def test_short_window_requires_exact_ready_catalog(run, replace):
    path = search(run)
    save(path / "job.json", dict(verify.read(path / "job.json"), mode="R"))
    save(path / "resources.json", dict(status="succeeded", resources=dict(elapsed_seconds=5)))
    save(path / "result.json", dict(status="succeeded", stop_reason="catalog_exhausted"))
    catalog = [dict(solution_id=f"candidate-{i}", genotype=dict(genes=[dict(choice=dict(rank=4))]*2))
               for i in range(15)]
    save(path / "catalog.json", catalog)
    events, charges = [], []
    for attempt, item in enumerate(catalog, 1):
        identity = "unlisted" if replace and attempt == 15 else item["solution_id"]
        events.append(dict(event="evaluation", global_attempt=attempt, status="finite",
            solution_id=identity, completed_at=attempt/10, tensor_bytes=9512, expected_tensor_bytes=9512,
            quality=.4, cost=9512/68904, inventory_verified_after_reload=True, quality_accepted=True,
            metrics=dict(cross_entropy=.4*math.log(10), accuracy=.9)))
        charges.append(dict(attempt=attempt, job="search", purpose="full_validation",
                            solution_id=identity, started_at=attempt/10))
    save(path / "events.jsonl", events)
    save(run / "mlp-attempts.jsonl", charges)
    ledger = run / "resource-ledger.json"
    save(ledger, dict(verify.read(ledger), mlp_attempts=15))
    analysis, audit = replay(run)
    assert analysis["search_runs"][0]["main_complete"] is (not replace)
    assert audit["trajectories"][0]["main_complete"] is (not replace)
    assert [row["code"] for row in audit["findings"]] == (["unknown_solution"] if replace else [])


def finalize(run):
    rows = evaluate(run, search(run))
    choices = [dict(job="search", split_seed=19901, model_seed=19901, byte_cap=cap,
                    solution_id=row["solution_id"], validation_quality=row["quality"],
                    validation_cross_entropy=row["metrics"]["cross_entropy"], tensor_bytes=row["tensor_bytes"])
               for cap, row in zip((20671, 41342, 58568), [rows[0], rows[1], rows[1]])]
    save(run / "selected.json", dict(frozen_at=35, selected=choices, eligible_jobs=["search"]))
    digest = verify.sha(run / "selected.json")
    path = make_job(run, "finalize", "finalize", split_seed=19901, model_seed=19901,
                    selections_sha256=digest, worker_started_at=40)
    actions = [dict(event="selected_action_completed", job="finalize", solution_id=row["solution_id"],
        global_attempt=row["global_attempt"], started_at=45, completed_at=47, selections_sha256=digest,
        test=dict(cross_entropy=row["quality"], accuracy=.9, macro_f1=.8)) for row in evaluate(run, path)]
    save(path / "selected-actions.jsonl", actions)
    selected = [dict(choice, global_attempt=action["global_attempt"], test=action["test"],
                     full_action_completed_at=47)
                for choice, action in zip(choices, [actions[0], actions[1], actions[1]])]
    save(path / "result.json", dict(job="finalize", status="succeeded", model_seed=19901, split_seed=19901,
        selected=selected, selections_sha256=digest, logical_selections=3, physical_reconstructions=2))
    return path


@pytest.mark.parametrize("mutation", ["byte_cap", "global_attempt", "test", "split_seed", "analysis", "action"])
def test_final_metrics_require_the_frozen_choice_and_physical_receipt(run, mutation):
    path = finalize(run)
    analysis, audit = replay(run)
    assert audit["findings"] == []
    if mutation == "analysis":
        analysis["test_selected"][0]["test_CE"] = .001
        save(run / "analysis.json", analysis)
    elif mutation == "action":
        actions = verify.lines(path / "selected-actions.jsonl")
        actions[0]["global_attempt"] = actions[1]["global_attempt"]
        save(path / "selected-actions.jsonl", actions)
    else:
        result = verify.read(path / "result.json")
        a, b = result["selected"][:2]
        if mutation == "split_seed":
            a[mutation] = 19911
        else:
            a[mutation], b[mutation] = b[mutation], a[mutation]
        save(path / "result.json", result)
    assert verify.audit(run)["status"] == "failed"
