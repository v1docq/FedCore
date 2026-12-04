import json
import time

import pytest

from fedcore.experiments.heterogeneous_local import ATTEMPTS, RECIPES, _select, pilot_gate
from fedcore.experiments.heterogeneous_local_timing import aa_pass, interval_report


def evaluation(workflow, attempt, *, late=False, accepted=True):
    return dict(event="evaluated", outcome="GrammarFitness", workflow_fingerprint=workflow,
                canonical_attempt_key=attempt, completed_within_deadline=not late,
                quality_accepted=accepted, fitness=[.4, 450])


def test_selection_filters_quality_and_late_results_before_canonical_tiebreak():
    trace = [evaluation("z", "first"), evaluation("a", "second"),
             evaluation("b", "late", late=True), evaluation("c", "rejected", accepted=False)]
    observations = {name: dict(workflow=name, bytes=450, quality={"cross_entropy": loss})
                    for name, loss in (("z", .4), ("a", .4), ("b", .1), ("c", .1))}
    result = dict(status="succeeded", stop_reason="evaluation_budget", charged_evaluations=ATTEMPTS, trace=trace)
    assert _select(result, observations, 1000)[0]["workflow"] == "z"
    assert _select(result, observations, 800) == (None, "infeasible")
    assert _select(dict(result, status="no_valid_fitness", trace=[]), {}, 1000) == (None, "infeasible")
    assert _select(result, observations, 1000, failure=["StaleSourceContext"]) == (None, "incomplete")


def test_pilot_gate_counts_the_slowest_standard_cycle_and_both_repeats():
    rows = {name: dict(seconds=95., bytes=450, quality={"accuracy": .8, "cross_entropy": .4})
            for name in RECIPES + ("S0", "dense_repeat", "hybrid_repeat")}
    assert pilot_gate(rows)["ready_for_search"]
    rows["Q_only"]["seconds"] = 100.1
    assert not pilot_gate(rows)["ready_for_search"]
    rows["Q_only"]["seconds"] = 80.
    rows["hybrid_repeat"]["bytes"] += 1
    assert not pilot_gate(rows)["ready_for_search"]
    rows["hybrid_repeat"]["bytes"] -= 1
    rows.pop("Q_only")
    result = pilot_gate(rows)
    assert result["repeats_match"] and not result["ready_for_search"] and result["missing_cycles"] == ["Q_only"]


def test_timing_control_requires_independent_windows_and_an_admitted_metric():
    speed = dict(median_speedup=1.2, pairs_faster=20)
    first, second = [dict(metadata={"batch": 1, "window": window}, controls={"events": True, "wall": False},
                          speedups={"events": speed, "wall": speed}) for window in (1, 2)]
    rows = interval_report([first, second])
    assert rows["1:events"]["speedup_confirmed"]
    assert not rows["1:wall"]["speedup_confirmed"]
    assert not interval_report([first, first])["1:events"]["controls_passed"]
    balanced = [dict(order=order, ratio=1.0) for order in ("AB", "BA") * 4]
    assert aa_pass(balanced)
    assert not aa_pass([dict(row, ratio=1.12 if row["order"] == "AB" else .9) for row in balanced])


def test_recovery_charges_failed_forward_without_marking_an_update_complete():
    import torch
    from fedcore.experiments.heterogeneous_runtime import RecoveryConfig, recover_owned, recovery_tape

    class FailedForward(torch.nn.Linear):
        def forward(self, _):
            raise RuntimeError("forward failed")

    config = RecoveryConfig(updates=1, batch_size=2)
    tape = recovery_tape((0, 1), model_seed=1, config=config)
    events = []
    with pytest.raises(RuntimeError, match="forward failed"):
        recover_owned(FailedForward(2, 2), tape, lambda *_: (torch.zeros(2, 2), torch.zeros(2, dtype=torch.long)),
                      config=config, deadline=time.perf_counter() + 10,
                      progress=lambda event, updates: events.append((event, updates)))
    assert events == [("sgd_attempted", 1)]


def test_h1_continues_only_before_worker_start_and_keeps_original_deadline(tmp_path):
    from scripts import run_heterogeneous_local as runner

    stage = "pareto_search_h1"
    start = time.perf_counter()
    original = dict(stage=stage, started_at=start, hard_deadline=start + runner.WINDOWS[stage],
                    uuid="gpu", checkpoint="m0", pilot="pilot", data_root="data", exact_table="table",
                    inputs={"pilot": "pilot-sha", "exact_table": "table-sha"})
    (tmp_path / "plan.json").write_text(json.dumps(original), encoding="utf-8")
    (tmp_path / "failure.json").write_text(json.dumps({
        "reason": "Local window did not get three consecutive quiet resource samples"}), encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    (work / "preflight.jsonl").write_text('{"quiet_count":0}\n' * 30, encoding="utf-8")

    next_plan = dict(original, started_at=start + 40, hard_deadline=original["hard_deadline"] + 40,
                     inputs=original["inputs"].copy())
    assert runner._continue_admission(next_plan, tmp_path) == original["hard_deadline"]
    assert next_plan["started_at"] == start
    assert "admission_samples" in next_plan["inputs"]

    (work / "worker.log").touch()
    with pytest.raises(ValueError, match="zero worker activity"):
        runner._continue_admission(dict(original, started_at=start + 40), tmp_path)


def _write_interrupted_h1_run(path, plan, paid):
    arm = path / "work" / "101-homogeneous"
    arm.mkdir(parents=True)
    (path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    failure = ("RuntimeError('Resource observation gap exceeded two seconds')"
               if plan.get("allow_background_gpu_contexts") else
               "RuntimeError('Insufficient GPU memory or unexpected GPU process')")
    (arm.parent / "supervisor.json").write_text(json.dumps(dict(status="failed", owned_gone=True,
        failure=failure)), encoding="utf-8")
    journal = arm / "search.jsonl"
    journal.write_text("".join(json.dumps(dict(event="evaluation_started", attempt_id=attempt)) + "\n"
                               for attempt in range(1, paid + 1)), encoding="utf-8")
    return journal


def test_h1_retries_debit_both_interrupted_launches_from_equal_budgets(tmp_path):
    from scripts import run_heterogeneous_local as runner

    stage = "pareto_search_h1"
    start = time.perf_counter()
    original = dict(stage=stage, started_at=start, hard_deadline=start + runner.WINDOWS[stage],
                    uuid="gpu", checkpoint="m0", pilot="pilot", data_root="data", exact_table="table",
                    gpu_utilization_limit_pct=None, inputs={"pilot": "pilot-sha", "exact_table": "table-sha"})
    first = tmp_path / "first"
    journal = _write_interrupted_h1_run(first, original, 2)

    next_plan = dict(original, started_at=start + 100, inputs=original["inputs"].copy())
    assert runner._prepare_h1_retry(next_plan, first) == original["hard_deadline"]
    assert next_plan["started_at"] == start
    assert next_plan["prior_paid_attempts"] == 2 and next_plan["paid_attempts_per_arm"] == 23
    assert next_plan["inputs"]["retry_journal"] == runner.sha(journal)

    second = tmp_path / "second"
    second_journal = _write_interrupted_h1_run(second, next_plan, 7)
    proposed = dict(original, started_at=start + 200, allow_background_gpu_contexts=True)
    final = dict(proposed, inputs=original["inputs"].copy())
    assert runner._prepare_h1_retry(final, second) == original["hard_deadline"]
    assert final["started_at"] == start
    assert final["prior_paid_attempts"] == 9 and final["paid_attempts_per_arm"] == 21
    assert final["inputs"]["retry_journal"] == runner.sha(second_journal)
    assert final["inputs"]["earlier_retry_journal"] == runner.sha(journal)

    third = tmp_path / "third"
    third_journal = _write_interrupted_h1_run(third, final, 7)
    with_nvml = dict(proposed, gpu_observer="nvml", inputs=original["inputs"].copy())
    assert runner._prepare_h1_retry(with_nvml, third) == original["hard_deadline"]
    assert with_nvml["prior_paid_attempts"] == 16 and with_nvml["paid_attempts_per_arm"] == 20
    assert with_nvml["inputs"]["retry_journal"] == runner.sha(third_journal)
    assert with_nvml["inputs"]["earliest_retry_journal"] == runner.sha(journal)

    with pytest.raises(ValueError, match="requires the background context policy"):
        runner._prepare_h1_retry(original, second)
    with journal.open("a", encoding="utf-8") as stream:
        stream.write('{"event":"completed"}\n')
    with pytest.raises(ValueError, match="preserve their sealed charges"):
        runner._prepare_h1_retry(proposed, second)


@pytest.mark.parametrize(("tolerant", "free_gib", "context", "compute", "blocked"), [
    (False, 12, {9: 2}, {}, True),
    (False, 12, {2: 3}, {}, True),
    (True, 12, {9: 2}, {}, False),
    (True, 12, {2: 3}, {}, False),
    (True, 12, {9: 2}, {"pid_9_engtype_Compute": 1}, True),
    (True, 12, {9: 2}, {"pid_10_engtype_Cuda": 1}, False),
    (True, 1, {9: 2}, {}, True),
])
def test_h1_tolerates_new_contexts_without_skipping_active_compute_or_memory(
        tolerant, free_gib, context, compute, blocked):
    from scripts import run_heterogeneous_local as runner

    gpu = {"free_bytes": free_gib * runner.GIB, "pid_births": context, "compute": compute}
    assert runner._gpu_blocked(gpu, {2: 2}, {10}, allow_background_contexts=tolerant) is blocked


def test_h1_nvml_timeout_cannot_block_the_supervisor_on_driver_cleanup(monkeypatch):
    from threading import Event
    from types import SimpleNamespace

    from scripts import run_heterogeneous_local as runner

    release = Event()
    shutdown = []
    sensor = object.__new__(runner.NvmlSnapshot)
    sensor.identity = {"uuid": "GPU-test"}
    sensor.nvml = SimpleNamespace(nvmlShutdown=lambda: shutdown.append(True))
    monkeypatch.setattr(sensor, "_read", release.wait)
    try:
        with pytest.raises(RuntimeError, match="NVML observation timed out"):
            sensor.sample("gpu-test")
        sensor.close()
        assert shutdown == []
    finally:
        release.set()
        sensor.pending.join(timeout=1.)
    sensor.close()
    assert shutdown == [True]


def test_h2_retry_preserves_original_window_and_debits_twenty_three_charges(tmp_path):
    from scripts import run_heterogeneous_local as runner

    stage = "pareto_search_h2"
    start = time.perf_counter()
    original = dict(stage=stage, started_at=start, hard_deadline=start + runner.WINDOWS[stage],
                    uuid="gpu", checkpoint="m0", pilot="pilot", data_root="data", exact_table="table",
                    gpu_utilization_limit_pct=None, allow_background_gpu_contexts=True, gpu_observer="nvml",
                    inputs={"pilot": "pilot-sha", "exact_table": "table-sha"})
    journal = tmp_path / "work" / "101-E0" / "search.jsonl"
    journal.parent.mkdir(parents=True)
    (tmp_path / "plan.json").write_text(json.dumps(original), encoding="utf-8")
    (journal.parent.parent / "supervisor.json").write_text(json.dumps(dict(status="failed", owned_gone=True,
        failure="RuntimeError('Resource observation gap exceeded two seconds')", observation_gap_seconds=4.9)),
        encoding="utf-8")
    events = [dict(event="evaluation_started", attempt_id=id) for id in range(1, 24)]
    events.extend(dict(event="evaluated", attempt_id=id) for id in range(1, 23))
    journal.write_text("\n".join(json.dumps(item) for item in events), encoding="utf-8")

    plan = dict(original, started_at=start + 100, inputs=original["inputs"].copy())
    assert runner._prepare_h2_retry(plan, tmp_path) == original["hard_deadline"]
    assert plan["started_at"] == start and plan["prior_paid_attempts"] == 23 and plan["paid_attempts_per_arm"] == 20
    assert plan["inputs"]["retry_journal"] == runner.sha(journal)

    with pytest.raises(ValueError, match="deadline and hardware policy"):
        runner._prepare_h2_retry(dict(original, allow_background_gpu_contexts=False), tmp_path)


def test_deadline_marker_retries_windows_file_contention_without_ignoring_the_deadline(monkeypatch):
    from scripts import run_heterogeneous_local as runner

    class Marker:
        reads = 0

        def read_text(self, *, encoding):
            self.reads += 1
            if self.reads < 2:
                raise PermissionError("temporary lock")
            return '{"deadline": 0}'

        def is_file(self):
            return True

    marker = Marker()
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    with pytest.raises(TimeoutError):
        runner._check_deadline_marker(marker)
    assert marker.reads == 2
