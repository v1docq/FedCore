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


def test_h1_retry_debits_interrupted_attempts_from_four_equal_budgets(tmp_path):
    from scripts import run_heterogeneous_local as runner

    stage = "pareto_search_h1"
    start = time.perf_counter()
    original = dict(stage=stage, started_at=start, hard_deadline=start + runner.WINDOWS[stage],
                    uuid="gpu", checkpoint="m0", pilot="pilot", data_root="data", exact_table="table",
                    gpu_utilization_limit_pct=None, inputs={"pilot": "pilot-sha", "exact_table": "table-sha"})
    (tmp_path / "plan.json").write_text(json.dumps(original), encoding="utf-8")
    arm = tmp_path / "work" / "101-homogeneous"
    arm.mkdir(parents=True)
    (arm.parent / "supervisor.json").write_text(json.dumps(dict(status="failed", owned_gone=True,
        failure="RuntimeError('Insufficient GPU memory or unexpected GPU process')")), encoding="utf-8")
    journal = arm / "search.jsonl"

    def charge(attempt):
        return json.dumps(dict(event="evaluation_started", attempt_id=attempt)) + "\n"

    journal.write_text(charge(1) + charge(2), encoding="utf-8")

    next_plan = dict(original, started_at=start + 100, inputs=original["inputs"].copy())
    assert runner._prepare_h1_retry(next_plan, tmp_path) == original["hard_deadline"]
    assert next_plan["started_at"] == start
    assert next_plan["prior_paid_attempts"] == 2 and next_plan["paid_attempts_per_arm"] == 23
    assert next_plan["inputs"]["retry_journal"] == runner.sha(journal)

    journal.write_text(charge(1) + charge(2) + charge(3), encoding="utf-8")
    with pytest.raises(ValueError, match="two prior paid attempts"):
        runner._prepare_h1_retry(original, tmp_path)
