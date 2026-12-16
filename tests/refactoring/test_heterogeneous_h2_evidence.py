import json
from types import SimpleNamespace

import pytest

from fedcore.algorithm.heterogeneous.policy import Action, SearchArm, paid_phase_boundaries, policy_for
from fedcore.experiments import heterogeneous_h2_resume as resume, heterogeneous_h2_vreport as report
from fedcore.experiments.heterogeneous_local import sha
from fedcore.experiments.heterogeneous_search_comparison import Comparison, _comparison_pairs, _search_config


@pytest.mark.parametrize("maximum,boundaries", [
    (9, ()), (10, (9,)), (11, (9,)), (12, (10, 11)), (20, (12, 17)), (24, (13, 20)),
])
def test_short_phases_keep_e1_equal_to_the_average_e2_mix(maximum, boundaries):
    assert paid_phase_boundaries(maximum, 8) == boundaries
    assert _search_config(Comparison.H2, 101, 8, maximum).paid_batch_boundaries == boundaries
    fixed = dict(policy_for(SearchArm.EXTENDED, charged=8, maximum=maximum).weights)
    staged = [dict(policy_for(SearchArm.STAGED, charged=i, maximum=maximum).weights)
              for i in range(8, maximum)]
    for action in Action:
        assert fixed[action] == pytest.approx(sum(row[action] for row in staged) / len(staged))


def test_resumed_h2_pair_keeps_its_equal_paid_cut_without_a_time_claim():
    rows = []
    for seed in (101, 211):
        for arm in ("E0", "E1", "E2"):
            point = dict(hypervolume=.4, best_ce=[.2])
            rows.append(dict(seed=seed, name=arm, status="complete", charged_attempts=1,
                             progress=dict(curve=[point], at_deadline=point)))
    rows[0]["resumed_timing"] = {"archived_seconds": 10., "continuation_seconds": 5.}
    resumed, *fresh = _comparison_pairs(Comparison.H2, rows)
    assert resumed["attempt_comparison"] == "complete" and resumed["attempts"] == 1
    assert resumed["time_comparison"] == "not_comparable_resumed_arm"
    assert "hypervolume_difference_at_deadline" not in resumed
    assert all(row["time_comparison"] == "complete" for row in fresh)


def test_worker_rechecks_archived_receipt_identity(tmp_path, monkeypatch):
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({"archive": {"receipt_sha256": ["old"]}, "source_files": {}}), encoding="utf-8")
    plan = dict(resume_proof=str(proof), resume_source_plan=str(tmp_path / "plan.json"),
                inputs={"resume_proof": sha(proof)}, source_files={})
    replay = SimpleNamespace(archive_identity=lambda: {"receipt_sha256": ["old"]})
    monkeypatch.setattr(resume, "H2Replay", lambda root: replay)
    assert resume.verified_h2_replay(plan) is replay
    replay.archive_identity = lambda: {"receipt_sha256": ["substituted"]}
    with pytest.raises(ValueError, match="archive changed"):
        resume.verified_h2_replay(plan)


def test_missing_resume_proof_cannot_bypass_vreport_before_input_access(tmp_path):
    report._verify_resume_payments(tmp_path, {}, {"prior_paid_attempts": 23, "inputs": {}})
    with pytest.raises(ValueError, match="Incomplete H2 resume evidence"):
        report._verify_resume_payments(tmp_path, {"resume": {}}, {"inputs": {}})
    with pytest.raises(ValueError, match="Incomplete H2 resume evidence"):
        report._verify_resume_payments(tmp_path, {}, {"inputs": {"resume_proof": "old"}})
