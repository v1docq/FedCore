from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json

import pytest

from fedcore.algorithm.heterogeneous.contracts import DeploymentFiles, fingerprint
from fedcore.algorithm.heterogeneous.selection import MeasurementStatus
from fedcore.experiments import heterogeneous_ort_timing as timing
from fedcore.experiments.measurement import measure_inference_block, request_quantiles_ms


class Clock:
    now = 0

    def __call__(self):
        return self.now


class Session:
    def __init__(self, clock, duration):
        self.clock = clock
        self.duration = duration

    def run(self, _outputs, inputs):
        self.clock.now += self.duration[inputs["images"]]


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _window(config, index, metrics):
    profile = dict(input_sha256=config["input_sha256"], protocol=config["protocol"], provider=timing.CPU)
    profile["id"] = fingerprint(profile)
    admission = dict(window=index, worker_id=f"worker-{index}", config_id=fingerprint(config),
                     profile_id=profile["id"], packages=config["packages"])
    return dict(admission=admission, profile=profile, metrics=metrics, completed=True)


@pytest.mark.parametrize("batch128_calls", [50, 4])
def test_timing_keeps_separate_samples_and_exact_call_charges(tmp_path, monkeypatch, batch128_calls):
    monkeypatch.setattr(timing, "require_time", lambda deadline: None)
    clock = Clock()
    groups = {"dense": (Session(clock, {1: 2_000_000, 128: 4_000_000}),) * 2,
              "hybrid": (Session(clock, {1: 1_000_000, 128: 2_000_000}),) * 2}
    metrics = timing.measure_window(groups, {1: {"images": 1}, 128: {"images": 128}}, tmp_path,
                                    deadline=1, clock_ns=clock, batch128_calls=batch128_calls)
    charges = _jsonl(tmp_path / "charges.jsonl")
    assert sum(row["calls"] for row in charges if row["phase"] == "warmup") == 400
    assert sum(row["calls"] for row in charges if row["phase"] != "warmup") == 152 * (10 + batch128_calls)
    assert len(_jsonl(tmp_path / "pairs.jsonl")) == 152
    requests, blocks = metrics["p95_b1_ms"]["samples"], metrics["throughput_b128"]["samples"]
    assert requests == {"dense": [2.] * 200, "hybrid": [1.] * 200}
    assert blocks["hybrid"] == [dict(calls=batch128_calls, batch_size=128, seconds=.002 * batch128_calls,
                                     samples_per_second=64000.)] * 20
    config = dict(input_sha256="input", packages={"dense": "D", "hybrid": "H"},
                  protocol=timing.protocol(batch128_calls=batch128_calls))
    windows = [_window(config, 1, metrics), _window(config, 2, deepcopy(metrics))]
    receipt = timing.combine_windows(windows[::-1], config=config)
    assert receipt["metrics"]["p95_b1_ms"]["arms"]["dense"] == dict(p50=2., p95=2., calls=400)
    assert receipt["metrics"]["throughput_b128"]["status"] == "accepted"
    windows[1]["completed"] = False
    stopped = timing.combine_windows(windows, config=config)["metrics"]
    assert stopped["p95_b1_ms"]["status"] == "unavailable"
    assert stopped["p95_b1_ms"]["arms"]["dense"]["calls"] == 400
    windows[1]["completed"] = True
    windows[1]["metrics"]["p95_b1_ms"]["aa_final_anchor"]["hybrid"] *= 1.2
    rejected = timing.combine_windows(windows, config=config)["metrics"]
    assert rejected["p95_b1_ms"]["reasons"] == ["window_repeatability_failed"]
    assert rejected["p95_b1_ms"]["status"] == "rejected"
    assert rejected["throughput_b128"]["practical_speedup_confirmed"]
    from scripts.run_heterogeneous_ort_timing import _verified_timing

    def write(path, value):
        raw = json.dumps(value).encode()
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    sealed_config = dict(config, pilot_sha256="pilot")
    digest = write(tmp_path / "config.json", sealed_config)
    for index, row in enumerate(windows, 1):
        prepared = _window(sealed_config, index, row["metrics"])
        directory = tmp_path / f"window-{index}"
        directory.mkdir()
        admission = dict(prepared["admission"], pid=index)
        write(directory / "admission.json", admission)
        write(directory / "profile.json", prepared["profile"])
        for batch, metric in timing.MODES.items():
            write(directory / f"batch-{batch}.json", prepared["metrics"][metric])
        write(directory / "window.json", dict(profile_id=prepared["profile"]["id"], pid=index,
                                              metrics=prepared["metrics"]))
    forged = dict(config_sha256=digest, packages=config["packages"], pilot_sha256="pilot",
                  windows={"1": "completed", "2": "completed"}, metrics=deepcopy(rejected))
    forged["metrics"]["p95_b1_ms"]["status"] = "accepted"
    recovered = _verified_timing(tmp_path / "timing.json", forged)["metrics"]
    assert recovered["p95_b1_ms"]["status"] == "rejected"
    assert recovered["p95_b1_ms"]["arms"]["dense"]["p95"] == 2.
    assert recovered["throughput_b128"]["status"] == "accepted"
    (tmp_path / "window-2" / "window.json").unlink()
    assert _verified_timing(tmp_path / "timing.json", forged)["metrics"]["throughput_b128"]["status"] == "unavailable"
    windows[1]["metrics"]["throughput_b128"]["samples"]["hybrid"].pop()
    incomplete = timing.combine_windows(windows, config=config)["metrics"]
    assert incomplete["throughput_b128"]["reasons"] == ["incomplete_observations"]


def test_profile_identity_input_and_package_evidence_are_required():
    config = dict(input_sha256="input", packages={"dense": "D", "hybrid": "H"}, protocol=timing.protocol())
    first, second = _window(config, 1, {}), _window(config, 2, {})
    assert timing.combine_windows([first], config=config)["metrics"]["p95_b1_ms"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="independently identified"):
        timing.combine_windows([first, first], config=config)
    for field in ("input_sha256", "provider"):
        wrong = deepcopy(second)
        wrong["profile"][field] = "different"
        with pytest.raises(ValueError, match="frozen hardware"):
            timing.combine_windows([first, wrong], config=config)
    wrong = deepcopy(second)
    wrong["admission"]["packages"]["hybrid"] = "substitute"
    with pytest.raises(ValueError, match="frozen hardware"):
        timing.combine_windows([first, wrong], config=config)
    short = {**config, "protocol": timing.protocol(batch128_calls=4)}
    with pytest.raises(ValueError, match="frozen hardware"):
        timing.combine_windows([first, _window(short, 2, {})], config=config)
    with pytest.raises(ValueError, match="supported runtime"):
        timing.combine_windows([], config={**short, "gpu_uuid": "cuda"})


def test_a_failed_metric_keeps_raw_values_but_cannot_be_an_objective():
    package = DeploymentFiles("manifest.json", "onnxruntime", "manifest", "model", 100, 92)
    receipt = dict(profile={"id": "cpu"}, packages={"dense": asdict(package)}, metrics={
        "p95_b1_ms": dict(status="rejected", arms={"dense": {"p95": 7.}}),
        "throughput_b128": dict(status="accepted", arms={"dense": {"samples_per_second": 60.}})})
    p95, throughput = timing.package_timing(receipt, package, "cpu")
    assert p95.value == 7. and not p95.admitted()
    assert throughput.value == 60. and throughput.admitted()
    copied = replace(package, manifest_path="copied/manifest.json")
    assert timing.package_timing(receipt, copied, "cpu", arm="dense") == (p95, throughput)
    assert all(value.status is MeasurementStatus.UNAVAILABLE for value in timing.package_timing(receipt, copied, "cpu"))
    assert all(value.status is MeasurementStatus.UNAVAILABLE for value in timing.package_timing(receipt, package, "rtx"))


def test_clock_units_block_scope_and_node_fallback():
    assert request_quantiles_ms(list(range(1, 101))) == pytest.approx(dict(p50=50.5, p95=95.05))
    clock = Clock()
    order = []

    def synchronize():
        order.append("sync")
        clock.now += 100_000_000

    def call():
        order.append("call")
        clock.now += 50_000_000

    block = measure_inference_block(call, calls=2, batch_size=128, clock_ns=clock, synchronize=synchronize)
    assert order == ["sync", "call", "call", "sync"]
    assert block == dict(calls=2, batch_size=128, seconds=.2, samples_per_second=1280.)
    cuda = dict(cat="Node", name="conv_kernel_time", args={"provider": timing.CUDA})
    cpu = dict(cat="Node", name="pool_kernel_time", args={"provider": timing.CPU})
    assert timing._check_placement([cuda], timing.CUDA) == {timing.CUDA: 1}
    for trace in ([cuda, cpu], []):
        with pytest.raises(ValueError, match="exclusive execution"):
            timing._check_placement(trace, timing.CUDA)


def test_partial_request_side_preserves_charged_and_attempted_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "require_time", lambda deadline: None)
    clock = Clock()

    def interrupted():
        clock.now += 1_000_000
        if clock.now == 3_000_000:
            raise TimeoutError("interrupted")

    with pytest.raises(TimeoutError, match="interrupted"):
        timing._measure_side(interrupted, output=tmp_path, batch=1, clock_ns=clock, deadline=1,
                             label=dict(phase="AB", arm="dense", pair=0))
    assert _jsonl(tmp_path / "charges.jsonl")[0]["calls"] == 10
    row, = _jsonl(tmp_path / "observations.jsonl")
    assert row["attempted_calls"] == 3 and row["elapsed_ns"] == [1_000_000, 1_000_000]


def test_pilot_report_requires_a_successful_timely_independent_receipt(tmp_path):
    from scripts.run_heterogeneous_ort_timing import _pilot_attempt

    cycle = tmp_path / "hybrid"
    cycle.mkdir()
    row = dict(manifest=str(cycle / "artifact" / "manifest.json"), manifest_sha="manifest",
               quality=dict(rows=4000, cross_entropy=.2, accuracy=.91), bytes=10, workflow="workflow")
    receipt = dict(row, status="succeeded", validation_rows=4000, validation_identity="known:Vsearch",
                   sgd_attempted=200, sgd_completed=200)
    evidence = cycle / "receipt.json"
    evidence.write_text(json.dumps(receipt), encoding="utf-8")
    assert _pilot_attempt("hybrid", row, "known:Vsearch", []) is None
    assert _pilot_attempt("S0", row, "known:Vsearch", []) == "late_or_incomplete"
    evidence.write_text(json.dumps(dict(receipt, sgd_completed=199)), encoding="utf-8")
    assert _pilot_attempt("hybrid", row, "known:Vsearch", []) == "late_or_incomplete"
    expected_rejections = {"failed": "late_or_incomplete", "late": "late_or_incomplete",
                           "backend": "backend_not_admitted", "wrong_split": "late_or_incomplete"}
    for kind, change in (("failed", dict(status="failed")), ("late", dict(completed_within_deadline=False)),
                         ("backend", dict(backend_accepted=False)), ("wrong_split", dict(validation_identity="Vreport"))):
        evidence.write_text(json.dumps(dict(receipt, **change)), encoding="utf-8")
        assert _pilot_attempt("hybrid", row, "known:Vsearch", []) == expected_rejections[kind]
