from dataclasses import replace

import pytest

from fedcore.algorithm.heterogeneous.contracts import DeploymentFiles
from fedcore.algorithm.heterogeneous.selection import (
    CandidateMeasurement, IncompleteSearch, Measurement, MeasurementStatus, NoFeasibleFinalist,
    Objective, ObjectiveProfile, SelectedFinalist, compare_report_pair, report_front,
    seal_storage_finalists, select_finalist, selection_archive, verify_sealed_packages)


def test_selection_uses_real_deploy_cost_and_excludes_partial_searches():
    result = dict(status='succeeded',charged_evaluations=64,report_archive=[
        dict(quality=.1,cost=60.,canonical_attempt_key='large',workflow_fingerprint='large',quality_accepted=True,genotype={}),
        dict(quality=.2,cost=40.,canonical_attempt_key='fit',workflow_fingerprint='fit',quality_accepted=True,genotype={})])
    selected = select_finalist(result,baseline_bytes=100)
    assert type(selected) is SelectedFinalist and selected.identity == 'fit'
    assert type(select_finalist(result,baseline_bytes=50)) is NoFeasibleFinalist
    result['charged_evaluations'] = 63
    assert type(select_finalist(result,baseline_bytes=100)) is IncompleteSearch


def test_primary_contrast_preserves_absent_and_incomplete_outcomes():
    selected = SelectedFinalist('a',.1,40,{})
    assert compare_report_pair(NoFeasibleFinalist(),selected)['e2_win'] == 1
    assert compare_report_pair(selected,NoFeasibleFinalist())['e2_win'] == 0
    assert compare_report_pair(NoFeasibleFinalist(),NoFeasibleFinalist())['e2_win'] == .5
    assert compare_report_pair(selected,IncompleteSearch(60,64,'time'))['status'] == 'incomplete_pair'
    result = compare_report_pair(selected,selected,e0_report_ce=.2,e2_report_ce=.3)
    assert result['e2_win'] == 0 and result['ce_difference'] > 0


def _package(name, size):
    return DeploymentFiles(name, "onnxruntime", f"{name}-manifest", f"{name}-model", size, size - 1)


def _candidate(name, ce, size, p95=2., throughput=32., **changes):
    return replace(CandidateMeasurement(
        name, _package(name, size), "cpu", "Vsearch", "split", True, True, ce, .91,
        Measurement(MeasurementStatus.ACCEPTED, p95), Measurement(MeasurementStatus.ACCEPTED, throughput)),
        **changes)


@pytest.mark.parametrize("extra", [(), (Objective.P95,), (Objective.THROUGHPUT,),
                                  (Objective.P95, Objective.THROUGHPUT)])
def test_report_front_agrees_with_independent_enumeration(extra):
    objectives = (Objective.CE, Objective.SIZE, *extra)
    profile = ObjectiveProfile("cpu", "onnxruntime", "split", .90, .5, objectives)
    points = [_candidate("a", .2, 60), _candidate("equal", .2, 60), _candidate("small", .3, 25),
              _candidate("fast", .25, 50, p95=1, throughput=60),
              _candidate("slow", .25, 50, p95=4, throughput=10)]
    rejected = [_candidate("low-top1", .01, 2, 1, 200, top1=.80),
                _candidate("late", .01, 2, 1, 200, completed_within_deadline=False),
                _candidate("rtx", .01, 2, 1, 200, hardware="cuda"),
                _candidate("report", .01, 2, 1, 200, quality_split="Vreport"),
                _candidate("backend", .01, 2, 1, 200, backend_accepted=False)]
    independent = {}
    for row in points:
        coordinates = [row.cross_entropy, row.package.package_bytes]
        if Objective.P95 in extra:
            coordinates.append(row.p95.value)
        if Objective.THROUGHPUT in extra:
            coordinates.append(-row.throughput.value)
        independent[row.identity] = coordinates
    front, excluded = report_front([*rejected, *points[::-1]], profile)
    expected = {identity for identity, value in independent.items()
                if all(value == other or any(a < b for a, b in zip(value, other))
                       for other in independent.values())}
    assert {row.identity for row in front} == expected
    assert {"a", "equal", "small"} <= expected
    assert set(excluded) == {row.identity for row in rejected}


def test_missing_rejected_and_nonfinite_observations_do_not_enter_a_timing_front():
    rows = [_candidate("observed", .21, 100),
            _candidate("missing", .01, 2, p95=None),
            _candidate("failed", .01, 2, throughput=float("nan")),
            _candidate("rejected", .01, 2, throughput=1,
                       p95=1, backend_accepted=False),
            replace(_candidate("usable_in_2d", .01, 4), p95=Measurement(MeasurementStatus.REJECTED, .01))]
    profile = ObjectiveProfile("cpu", "onnxruntime", "split", .9, .5, tuple(Objective))
    front, excluded = report_front(rows, profile)
    assert [row.identity for row in front] == ["observed"]
    assert excluded["failed"] == excluded["missing"] == excluded["usable_in_2d"] == "incomplete_objectives"
    front, _ = report_front(rows, replace(profile, objectives=(Objective.CE, Objective.SIZE)))
    assert {row.identity for row in front} == {"failed", "missing"}


def test_storage_caps_pick_by_ce_and_seal_the_original_artifact(monkeypatch):
    from fedcore.algorithm.heterogeneous import backend

    baseline, control = _package("s0", 100), _package("dense", 80)
    rows = [_candidate("small", .3, 30), _candidate("quality", .2, 60), _candidate("equal", .3, 30)]
    files = {item.manifest_path: item for item in (baseline, control, *(row.package for row in rows))}
    monkeypatch.setattr(backend, "inspect_deployment_files", files.__getitem__)
    profile = ObjectiveProfile("cpu", "onnxruntime", "split", .90, .50)
    seal = seal_storage_finalists(rows, profile, storage_limits=(20, 30, 59, 60), baseline=baseline, control=control)
    assert [row["identity"] for row in seal["finalists"]] == [None, "equal", "equal", "quality"]
    assert seal["front"][0]["storage_ratio"] == .3
    assert seal["finalists"][3]["package"]["onnx_bytes"] == 59
    assert seal["control"]["manifest_sha256"] == control.manifest_sha256
    files["quality"] = replace(files["quality"], model_sha256="changed")
    with pytest.raises(ValueError, match="Sealed Vsearch package changed"):
        verify_sealed_packages([rows[1].package])


def test_legacy_trace_recovers_a_feasible_point_previously_dominated_by_rejected_quality():
    good = dict(quality=.2, cost=40, workflow_fingerprint="good", quality_accepted=True, genotype={})
    bad = dict(quality=.1, cost=20, workflow_fingerprint="bad", quality_accepted=False, genotype={})
    late = dict(quality=.05, cost=10, workflow_fingerprint="late", quality_accepted=True, genotype={})
    trace = [dict(row, event="evaluated", attempt_id=index, outcome="GrammarFitness", fitness=[row["quality"], row["cost"]],
                  completed_within_deadline=row is not late)
             for index, row in enumerate((good, bad, late), 1)]
    old = dict(status="succeeded", charged_evaluations=3, finite_archive=[bad], trace=trace)
    assert select_finalist(old, baseline_bytes=100, attempt_limit=3).identity == "good"
    assert selection_archive(old).source == "recovered_from_complete_trace"
    assert selection_archive(dict(old, trace=[])).source == "legacy_front_missing_eligible_points_possible"
    missing_outcome = {key: value for key, value in trace[1].items() if key != "outcome"}
    for incomplete in ([], [trace[0], missing_outcome, trace[2]], [trace[0], trace[0], trace[2]]):
        selection = select_finalist(dict(old, trace=incomplete), baseline_bytes=100, attempt_limit=3)
        assert isinstance(selection, IncompleteSearch)
        assert compare_report_pair(NoFeasibleFinalist(), selection)["e2_win"] is None
    assert isinstance(select_finalist(dict(old, report_archive=[]), baseline_bytes=100, attempt_limit=3),
                      NoFeasibleFinalist)
