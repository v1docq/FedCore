"""Independent arithmetic laws for the published comparison analysis."""
import pytest
import json

from scripts.analyze_svd_comparison import analytical_macs, describe, paired_delta, analyze, validate_timing


def test_analytical_macs_counts_spatial_applications_and_untouched_operators():
    assert analytical_macs("mlp") == 12160
    assert analytical_macs("mlp", {"2": 8}) == 3840 + 8 * 192 + 128
    assert analytical_macs("cnn") == 64 * (16 * 9 + 16 * 144) + 64 * 1024 + 10 * 64
    assert analytical_macs("cnn", {"classifier.0": 8}) == 166016
    assert analytical_macs("cnn", {"features.0": 1, "features.2": 4, "classifier.0": 8}) == 51904


def test_equal_ranks_have_identical_declared_arithmetic_independent_of_algorithm():
    for rank in (8, 16, 32):
        expected = 156672 + 1088 * rank + 640
        assert analytical_macs("cnn", {"classifier.0": rank}) == expected
    with pytest.raises(ValueError):
        analytical_macs("cnn", {"features.0": 10})
    with pytest.raises(ValueError):
        analytical_macs("cnn", {"missing": 1})


def test_pairing_requires_same_architecture_and_seed():
    baseline = {"architecture": "cnn", "seed": 41, "accuracy": .9}
    candidate = {"architecture": "cnn", "seed": 41, "accuracy": .85}
    assert paired_delta(candidate, baseline) == pytest.approx(-.05)
    for field, replacement in (("seed", 42), ("architecture", "mlp")):
        with pytest.raises(ValueError):
            paired_delta(dict(candidate, **{field: replacement}), baseline)


def test_descriptive_spread_retains_missingness_and_does_not_label_confidence():
    assert describe([]) == {"n": 0, "mean": None, "sample_sd": None, "min": None, "max": None}
    assert describe([2])["sample_sd"] is None
    summary = describe([-1, 0, 1])
    assert summary == {"n": 3, "mean": 0, "sample_sd": 1, "min": -1, "max": 1}
    with pytest.raises(ValueError):
        describe([float("nan")])


def test_worker_failure_rows_remain_inspectable_without_quality_or_baseline_hash(tmp_path):
    source = tmp_path / "input"
    run_dir = source / "mlp-seed-41"
    run_dir.mkdir(parents=True)
    (source / "protocol.json").write_text(json.dumps({"study": "failure fixture", "timing": {"repeats": 200}}), encoding="utf-8")
    run = {"architecture": "mlp", "seed": 41, "baseline_hash": None, "gate": {"passed": False},
           "baseline": {"case_id": "baseline", "method": "baseline", "cohort": "baseline", "status": "worker_failed"},
           "records": [{"case_id": "not-completed", "method": "svd", "cohort": "common_linear", "level": 0,
                        "status": "not_completed_worker_failure", "reason": "resource guard stopped worker"}]}
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    result = analyze(source, tmp_path / "output")
    assert result["counts"] == {"baselines": 1, "candidates": 1, "succeeded_candidates": 0, "timing_sessions": 0}
    assert result["paired_summaries"][0]["failed_seeds"] == [41]
    assert result["paired_summaries"][0]["accuracy_delta_pp"]["mean"] is None
    assert result["rows"][1]["reason"] == "resource guard stopped worker"


def test_partial_baseline_export_and_duplicate_seed(tmp_path):
    source = tmp_path / "input"
    directory = source / "mlp-seed-41"
    directory.mkdir(parents=True)
    (source / "protocol.json").write_text(json.dumps({"study": "partial"}), encoding="utf-8")
    qualities = dict.fromkeys(("train", "calibration", "validation", "test"),
        {"value": .8, "macro_f1": .7, "cross_entropy": .6,
         "logit_error": {"relative_mse": .1}, "teacher_to_student_kl": .1})
    base = {"case_id": "baseline", "method": "baseline", "cohort": "baseline", "status": "failed",
            "source_baseline_hash": "baseline-model", "quality": qualities, "storage": {"tensor_bytes": 100}}
    candidate = dict(base, method="svd", case_id="candidate", cohort="matched", level=1, status="succeeded",
        storage={"tensor_bytes": 50, "artifact_file_bytes": 42}, budget={"whole_model_tensor_byte_budget": 50},
        isolated_layer_errors={})
    run = {"architecture": "mlp", "seed": 41, "baseline_hash": "baseline-model", "gate": {"passed": True},
           "baseline": base, "records": [candidate]}
    (directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
    rows = analyze(source, tmp_path / "output")["rows"]
    assert rows[0]["status"] == "failed"
    assert rows[1]["tensor_retained_fraction"] == .5
    assert rows[1]["accuracy_delta_pp"] == 0
    assert rows[1]["artifact_retained_fraction"] is None
    for repeated in (candidate, base):
        invalid = dict(run, records=[candidate, repeated])
        (directory / "run.json").write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate case"):
            analyze(source, tmp_path / "duplicate-case-output")
    (directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
    duplicate = source / "copy-seed-41"
    duplicate.mkdir()
    (duplicate / "run.json").write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate run"):
        analyze(source, tmp_path / "duplicate-output")


@pytest.mark.parametrize("published", [False, True])
def test_comparison_replays_both_layouts_and_links_layers_to_candidate(tmp_path, published):
    source = tmp_path / "input"
    stem = "mlp-seed-41"
    run_path = source / "runs" / f"{stem}.json" if published else source / stem / "run.json"
    run_path.parent.mkdir(parents=True)
    timing_plan = {"dtype": "float32", "batch_size": 1, "repeats": 2, "threads": 1, "warmup": 2}
    (source / "protocol.json").write_text(json.dumps({"study": "two cases", "timing": timing_plan}), encoding="utf-8")
    quality = dict.fromkeys(("train", "calibration", "validation", "test"),
        {"value": .8, "macro_f1": .7, "cross_entropy": .6,
         "logit_error": {"relative_mse": .1}, "teacher_to_student_kl": .1})
    baseline = {"case_id": "baseline", "method": "baseline", "cohort": "baseline", "status": "succeeded",
                "source_baseline_hash": "checkpoint", "quality": quality, "storage": {"tensor_bytes": 100}}
    records = []
    for case in ("first", "second"):
        artifact = {"sha256": case}
        records.append(dict(baseline, method="svd", case_id=case, cohort="matched", level=1,
                            budget={"whole_model_tensor_byte_budget": 100},
                            isolated_layer_errors={"test": {"2": {"relative_mse": .1}}},
                            export={"artifact": artifact}, timing_job=True))
        timing_path = (source / "timing" / stem / f"{case}.json" if published
                       else source / stem / case / "timing.json")
        timing_path.parent.mkdir(parents=True, exist_ok=True)
        timing = {"status": "succeeded", "artifact": artifact, "raw_inference_ms": [1., 3.],
                  "profile": dict(timing_plan, dtype="torch.float32", runtime="torch.jit",
                                  fresh_process=True, concurrency=1),
                  "metrics": {"latency_p50_ms": 2., "latency_p95_ms": 2.9, "throughput_samples_s": 500.}}
        timing_path.write_text(json.dumps(timing), encoding="utf-8")
    run = {"architecture": "mlp", "seed": 41, "baseline_hash": "checkpoint", "gate": {"passed": True},
           "baseline": baseline, "records": records}
    run_path.write_text(json.dumps(run), encoding="utf-8")
    observation = {"tree_rss_bytes": [100, 120]}
    resources = [{"architecture": "mlp", "seed": 41, "resource_observations": observation}]
    if published:
        (source / "resource-observations.json").write_text(json.dumps(resources), encoding="utf-8")
    else:
        (run_path.parent / "resources.json").write_text(json.dumps(observation), encoding="utf-8")

    result = analyze(source, tmp_path / "output")
    assert result["counts"] == {"baselines": 1, "candidates": 2, "succeeded_candidates": 2, "timing_sessions": 2}
    assert [row["row_id"] for row in result["layers"]] == ["mlp-s41-first", "mlp-s41-second"]
    assert [row["row_id"] for row in result["rows"] if row["method"] != "baseline"] == [
        row["row_id"] for row in result["layers"]]
    assert json.loads((tmp_path / "output" / "resource-observations.json").read_text(encoding="utf-8")) == resources


def test_comparison_rejects_an_input_without_any_runs(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps({"study": "missing runs"}), encoding="utf-8")
    with pytest.raises(ValueError, match="No comparison runs"):
        analyze(tmp_path, tmp_path / "output")


def test_timing_validates_artifact_and_profile_before_aggregating():
    plan = {"dtype": "float32", "batch_size": 1, "repeats": 2, "threads": 1, "warmup": 2}
    artifact = {"sha256": "candidate-script"}
    record = {"export": {"artifact": artifact}}
    profile = dict(plan, dtype="torch.float32", runtime="torch.jit", fresh_process=True, concurrency=1)
    timing = {"status": "succeeded", "artifact": artifact, "profile": profile, "raw_inference_ms": [1., 3.],
              "metrics": {"latency_p50_ms": 2., "latency_p95_ms": 2.9, "throughput_samples_s": 500.}}
    assert validate_timing(plan, record, timing) == 2
    with pytest.raises(ValueError, match="exported candidate"):
        validate_timing(plan, record, dict(timing, artifact={"sha256": "unrelated"}))
    with pytest.raises(ValueError, match="profile"):
        validate_timing(plan, record, dict(timing, profile=dict(profile, warmup=0)))
    with pytest.raises(ValueError, match="raw observations"):
        validate_timing(plan, record, dict(timing, metrics=dict(timing["metrics"], latency_p95_ms=3.)))
