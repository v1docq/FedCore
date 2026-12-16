"""Paired ORT measurements on independently loaded, content-checked packages."""
from __future__ import annotations

from collections import Counter
import hashlib
import io
from itertools import chain
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import time
from uuid import uuid4

from .heterogeneous_local import append, publish, require_time
from .heterogeneous_local_timing import aa_pass
from .measurement import _percentile, measure_inference_block, request_quantiles_ms


ARMS = ("dense", "hybrid")
MODES = {1: "p95_b1_ms", 128: "throughput_b128"}
WARMUP = 50
CALLS_PER_SIDE = {1: 10, 128: 50}
CPU_BATCH128_CALLS = (4, CALLS_PER_SIDE[128])
AA_INITIAL = 8
AB_PAIRS = 20
AA_FINAL = 20
WINDOW_REPEATABILITY = (.90, 1.10)
PRACTICAL_SPEEDUP = 1.05
PAIRS_FASTER = 16
CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


def protocol(*, batch128_calls=CALLS_PER_SIDE[128]):
    if type(batch128_calls) is not int or batch128_calls not in CPU_BATCH128_CALLS:
        raise ValueError("Batch 128 requires a supported count of calls per side")
    return dict(windows=2, batches=[1, 128], warmup_calls_per_reload=WARMUP,
                calls_per_side={"1": CALLS_PER_SIDE[1], "128": batch128_calls},
                aa_initial_pairs=AA_INITIAL, ab_pairs=AB_PAIRS, aa_final_pairs=AA_FINAL,
                aa_median_ratio=[.95, 1.05], aa_order_ratio=[.9, 1.1],
                aa_pair_ratio=[.85, 1.15], aa_pairs_in_band=[7, 18],
                repeatability_ratio=list(WINDOW_REPEATABILITY), practical_speedup=PRACTICAL_SPEEDUP,
                practical_faster_pairs=PAIRS_FASTER, p95_method="inclusive linear interpolation")


def _configured_calls(config):
    profile = config["protocol"]
    calls = profile["calls_per_side"]["128"]
    if (profile != protocol(batch128_calls=calls)
            or config.get("gpu_uuid") and calls != CALLS_PER_SIDE[128]):
        raise ValueError("The frozen timing protocol differs from the supported runtime profile")
    return profile["calls_per_side"]


def _placement(events):
    kernels = [event for event in events
               if event.get("cat") == "Node" and event.get("name", "").endswith("_kernel_time")]
    return dict(Counter(event.get("args", {}).get("provider", "unassigned") for event in kernels))


def _check_placement(events, provider):
    counts = _placement(events)
    if set(counts) != {provider}:
        raise ValueError(f"Expected exclusive execution by {provider}, observed {counts}")
    return counts


def _probe(session, inputs, charge):
    import numpy as np

    charge()
    output = session.run(None, inputs)
    batch = next(iter(inputs.values())).shape[0]
    if (len(output) != 1 or output[0].shape != (batch, 10)
            or output[0].dtype != np.float32 or not np.isfinite(output[0]).all()):
        raise ValueError("Expected finite float32 CIFAR-10 logits from the reloaded package")
    return output[0]


def _session(ort, path, provider, *, trace=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    options.enable_profiling = trace is not None
    if trace is not None:
        options.profile_file_prefix = str(trace)
    if provider == CUDA:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    providers = [(provider, {"device_id": "0"})] if provider == CUDA else [provider]
    session = ort.InferenceSession(str(path), options, providers=providers)
    session.disable_fallback()
    actual = session.get_providers()
    correctly_bound = actual == [CPU] if provider == CPU else bool(actual and actual[0] == CUDA)
    if not correctly_bound:
        raise ValueError(f"ONNX Runtime fell back during session initialization: {actual}")
    if provider == CUDA and session.get_provider_options().get(CUDA, {}).get("device_id") != "0":
        raise ValueError("ONNX Runtime CUDA device disagrees with the verified logical device")
    return session


def prepare_package(ort, package, provider, inputs, output, *, arm, deadline):
    """Profile separate reloads for placement and validate host-visible logits."""
    import numpy as np
    from fedcore.algorithm.heterogeneous.backend import _load_onnx_graph

    path = Path(package.manifest_path).with_name("model.onnx")
    manifest = json.loads(Path(package.manifest_path).read_text(encoding="utf-8"))
    if manifest["backend_spec"]["max_batch_size"] < max(MODES):
        raise ValueError("The package does not declare support for batch 128")
    if provider == CPU and manifest["versions"]["onnxruntime"] != ort.__version__:
        raise ValueError("ORT CPU timing must use the runtime version of the deployed quality receipt")
    _load_onnx_graph(path, manifest)
    for batch in MODES:
        require_time(deadline)
        reference = None

        def charge(kind):
            require_time(deadline)
            append(output / "charges.jsonl", phase="probe", arm=arm, batch=batch, kind=kind, calls=1)

        profiling = _session(ort, path, provider, trace=output / f"ort-{arm}-{batch}")
        try:
            actual = _probe(profiling, inputs[batch], lambda: charge("profile"))
        finally:
            trace = Path(profiling.end_profiling())
        counts = _check_placement(json.loads(trace.read_text(encoding="utf-8")), provider)
        if provider == CUDA:
            cpu = _session(ort, path, CPU)
            reference = _probe(cpu, inputs[batch], lambda: charge("cpu_reference"))
            spec = manifest["backend_spec"]
            if not np.allclose(reference, actual, rtol=spec["backend_rtol"], atol=spec["backend_atol"]):
                raise ValueError("ORT CUDA logits differ from the reloaded ORT CPU logits")
        append(output / "placement.jsonl", arm=arm, batch=batch, execution_provider=provider,
               kernels_by_provider=counts, trace=trace.name, manifest_sha256=package.manifest_sha256,
               providers=profiling.get_providers(), logits_shape=list(actual.shape),
               max_abs_difference_from_cpu=(float(np.max(np.abs(actual.astype(np.float64) - reference)))
                                            if reference is not None else None))
    require_time(deadline)
    return tuple(_session(ort, path, provider) for _ in range(2))


def _measure_side(run, *, output, batch, clock_ns, deadline, label, calls=None):
    count = CALLS_PER_SIDE[batch] if calls is None else calls
    elapsed = []
    attempted = 0
    block = None

    def invoke():
        nonlocal attempted
        attempted += 1
        return run()

    require_time(deadline)
    append(output / "charges.jsonl", **label, batch=batch, calls=count)
    try:
        if batch == 1:
            for _ in range(count):
                require_time(deadline)
                start = clock_ns()
                invoke()
                elapsed.append(clock_ns() - start)
                if elapsed[-1] <= 0:
                    raise ValueError("A request requires a positive elapsed interval")
            return _percentile(elapsed, .95) / 1e6
        block = measure_inference_block(invoke, calls=count, batch_size=batch, clock_ns=clock_ns)
        return block["seconds"]
    finally:
        append(output / "observations.jsonl", **label, batch=batch, attempted_calls=attempted,
               elapsed_ns=elapsed if batch == 1 else None, block=block)


def _evidence_summary(output, batch, *, ab, post):
    raw = [json.loads(line) for line in (output / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    comparisons = [row for row in raw if row["batch"] == batch and row["phase"] == "AB"]
    controls = [row for row in raw if row["batch"] == batch and row["phase"] == "AA_final"]
    samples, anchors = {}, {}
    for arm in ARMS:
        rows = [row for row in comparisons if row["arm"] == arm]
        checks = [row for row in controls if row["arm"] == arm]
        if not rows or not checks:
            continue
        if batch == 1:
            samples[arm] = [value / 1e6 for row in rows for value in row["elapsed_ns"]]
            anchors[arm] = _percentile([value / 1e6 for row in checks for value in row["elapsed_ns"]], .95)
        else:
            samples[arm] = [row["block"] for row in rows]
            anchors[arm] = median(row["block"]["seconds"] for row in checks)
    speedups = [1 / row["ratio"] for row in ab]
    return dict(samples=samples, aa_final_anchor=anchors, final_aa_passed=all(aa_pass(rows) for rows in post),
                speedup=dict(median=median(speedups), p05=_percentile(speedups, .05),
                             p95=_percentile(speedups, .95), faster_pairs=sum(value > 1 for value in speedups)))


def measure_window(groups, inputs, output, *, deadline, clock_ns=time.perf_counter_ns, verify=None,
                   batch128_calls=CALLS_PER_SIDE[128]):
    """Each batch has its own warmed A/A→AB/BA→A/A sequence and admission."""
    results = {}
    calls = protocol(batch128_calls=batch128_calls)["calls_per_side"]
    for batch, metric in MODES.items():
        runners = {arm: tuple(lambda session=session: session.run(None, inputs[batch]) for session in groups[arm])
                   for arm in ARMS}

        def pairing(arms, count, phase):
            ratios = []
            for index in range(count):
                require_time(deadline)
                order = "AB" if index % 2 == 0 else "BA"
                times = {}
                for side in order:
                    arm, reload = arms[side]
                    times[side] = _measure_side(runners[arm][reload], output=output, batch=batch,
                        clock_ns=clock_ns, deadline=deadline, calls=calls[str(batch)],
                        label=dict(phase=phase, pair=index, order=order, side=side, arm=arm, reload=reload))
                row = dict(order=order, ratio=times["B"] / times["A"])
                ratios.append(row)
                append(output / "pairs.jsonl", phase=phase, batch=batch, pair=index, **row)
            return ratios

        controls = tuple({side: (arm, index) for index, side in enumerate("AB")} for arm in ARMS)
        for arm, reload in chain.from_iterable(control.values() for control in controls):
            for index in range(WARMUP):
                require_time(deadline)
                append(output / "charges.jsonl", phase="warmup", batch=batch, arm=arm, reload=reload, index=index,
                       calls=1)
                runners[arm][reload]()
        initial = [pairing(arms, AA_INITIAL, "AA_initial") for arms in controls]
        passed = all(aa_pass(rows) for rows in initial)
        results[metric] = dict(initial_aa_passed=passed)
        if passed:
            ab = pairing({side: (arm, 0) for side, arm in zip("AB", ARMS)}, AB_PAIRS, "AB")
            post = [pairing(arms, AA_FINAL, "AA_final") for arms in controls]
            results[metric].update(_evidence_summary(output, batch, ab=ab, post=post))
        if verify is not None:
            verify()
        require_time(deadline)
        publish(output / f"batch-{batch}.json", results[metric])
    return results


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _complete_observations(row, batch, calls):
    anchors = row.get("aa_final_anchor", {})
    samples = row.get("samples", {})
    effects = row.get("speedup", {})
    if (set(anchors) != set(ARMS) or not all(_positive(value) for value in anchors.values())
            or set(samples) != set(ARMS) or any(not _positive(effects.get(key)) for key in ("median", "p05", "p95"))
            or type(effects.get("faster_pairs")) is not int or not 0 <= effects["faster_pairs"] <= AB_PAIRS):
        return False
    for arm in ARMS:
        if batch == 1:
            if len(samples[arm]) != AB_PAIRS * calls or not all(map(_positive, samples[arm])):
                return False
        elif len(samples[arm]) != AB_PAIRS or any(
                block["calls"] != calls or block["batch_size"] != batch
                or not _positive(block["seconds"]) or not _positive(block["samples_per_second"])
                for block in samples[arm]):
            return False
    return True


def combine_windows(windows, *, config):
    """One pair/window is the uncertainty unit. Never admit across profiles."""
    from fedcore.algorithm.heterogeneous.contracts import fingerprint

    calls = _configured_calls(config)
    ordered = sorted(windows, key=lambda row: row["admission"]["window"])
    profiles = [row["profile"] for row in ordered]
    profile = profiles[0] if profiles else None
    indices = [row["admission"]["window"] for row in ordered]
    identities = [row["admission"]["worker_id"] for row in ordered]
    if (len(indices) != len(set(indices)) or any(index not in (1, 2) for index in indices)
            or len(identities) != len(set(identities))):
        raise ValueError("Timing windows must be independently identified")
    for row in ordered:
        admission = row["admission"]
        row_profile = row["profile"]
        profile_id = fingerprint({name: value for name, value in row_profile.items() if name != "id"})
        if (row_profile != profile or row_profile["id"] != profile_id or admission["profile_id"] != profile_id
                or admission["config_id"] != fingerprint(config) or admission["packages"] != config["packages"]
                or row_profile["input_sha256"] != config["input_sha256"] or row_profile["protocol"] != config["protocol"]):
            raise ValueError("The timing windows do not share the frozen hardware, inputs and packages")
    output = {}
    complete = indices == [1, 2] and all(row.get("completed") is True for row in ordered)
    for batch, metric in MODES.items():
        observations = [row["metrics"][metric] for row in ordered if metric in row["metrics"]]
        started = [row for row in observations if row["initial_aa_passed"]]
        summaries = [row for row in started if _complete_observations(row, batch, calls[str(batch)])]
        reasons = []
        if not complete or len(observations) != 2:
            reasons.append("incomplete_windows")
        if len(started) != len(observations):
            reasons.append("initial_AA_failed")
        if len(summaries) != len(started):
            reasons.append("incomplete_observations")
        if any(not row["final_aa_passed"] for row in summaries):
            reasons.append("final_AA_failed")
        if len(summaries) == 2 and any(
                not WINDOW_REPEATABILITY[0] <= (summaries[1]["aa_final_anchor"][arm]
                                                / summaries[0]["aa_final_anchor"][arm]) <= WINDOW_REPEATABILITY[1]
                for arm in ARMS):
            reasons.append("window_repeatability_failed")
        accepted = len(summaries) == 2 and not reasons
        arms = {}
        for arm in ARMS:
            samples = [sample for row in summaries for sample in row["samples"][arm]]
            if samples and batch == 1:
                arms[arm] = dict(request_quantiles_ms(samples), calls=len(samples))
            elif samples:
                calls = sum(row["calls"] for row in samples)
                seconds = sum(row["seconds"] for row in samples)
                arms[arm] = dict(samples_per_second=batch * calls / seconds, calls=calls, seconds=seconds)
        status = "accepted" if accepted else "rejected" if any(reason != "incomplete_windows" for reason in reasons) else "unavailable"
        output[metric] = dict(
            status=status, reasons=reasons, arms=arms, windows=[row.get("speedup") for row in observations],
            practical_speedup_confirmed=accepted and all(
                row["speedup"]["median"] >= PRACTICAL_SPEEDUP and row["speedup"]["faster_pairs"] >= PAIRS_FASTER
                for row in summaries))
    return dict(profile=profile, metrics=output)


def _device_profile(uuid):
    if uuid is None:
        return dict(kind="cpu", host=platform.node(), processor=platform.processor(), machine=platform.machine())
    from .heterogeneous_device import require_cuda_binding
    import torch

    evidence = require_cuda_binding(uuid)
    name = torch.cuda.get_device_name(0)
    if "RTX 4080" not in name:
        raise ValueError(f"Declared GPU is not an RTX 4080: {name}")
    return dict(kind="cuda", device_uuid=evidence["actual_uuid"], name=name, torch_cuda_version=torch.version.cuda,
                device_binding=evidence["evidence"])


def run_worker(config, directory, *, window, deadline):
    import numpy as np
    import onnxruntime as ort
    from fedcore.algorithm.heterogeneous.backend import inspect_deployment_files
    from fedcore.algorithm.heterogeneous.contracts import DeploymentFiles, fingerprint
    require_time(deadline)
    calls = _configured_calls(config)
    provider = CUDA if config["gpu_uuid"] else CPU
    if provider not in ort.get_available_providers():
        raise ValueError(f"ONNX Runtime does not advertise {provider}")
    device = _device_profile(config["gpu_uuid"])
    input_bytes = Path(config["input_path"]).read_bytes()
    if hashlib.sha256(input_bytes).hexdigest() != config["input_sha256"]:
        raise ValueError("The frozen timing input changed")
    data = np.load(io.BytesIO(input_bytes), allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.shape != (128, 3, 32, 32) or data.dtype != np.float32 or not np.isfinite(data).all():
        raise ValueError("Expected 128 finite float32 CIFAR NCHW inputs as a .npy file")
    data = np.ascontiguousarray(data)
    data.setflags(write=False)
    inputs = {batch: {"images": data[:batch]} for batch in MODES}
    profile = dict(runtime="onnxruntime", runtime_version=ort.__version__, provider=provider, device=device,
                   os=platform.platform(), intra_op_threads=1, inter_op_threads=1, concurrency=1,
                   graph_optimization="ORT_ENABLE_ALL", execution_mode="ORT_SEQUENTIAL",
                   inputs="prevalidated contiguous CPU float32 NCHW", input_sha256=config["input_sha256"],
                   outputs="synchronous CPU float32 logits", wall_clock="monotonic perf_counter_ns",
                   transfer_scope="CPU array to CPU logits; includes host/device transfers on CUDA",
                   measurement_scope="InferenceSession.run; excludes validation, loading and warmup",
                   kernel_events_are_timing_objectives=False, protocol=config["protocol"])
    profile["id"] = fingerprint(profile)
    publish(directory / "profile.json", profile)

    packages = {arm: DeploymentFiles(**config["packages"][arm]) for arm in ARMS}

    def verify():
        for package in packages.values():
            if package.backend != "onnxruntime" or inspect_deployment_files(package.manifest_path) != package:
                raise ValueError("The frozen ORT deployment changed or belongs to another backend")

    verify()
    groups = {arm: prepare_package(ort, packages[arm], provider, inputs, directory,
                                   arm=arm, deadline=deadline) for arm in ARMS}
    verify()
    publish(directory / "admission.json",
            dict(window=window, worker_id=uuid4().hex, pid=os.getpid(), config_id=fingerprint(config),
                 profile_id=profile["id"], packages=config["packages"]))
    results = measure_window(groups, inputs, directory, deadline=deadline, verify=verify,
                             batch128_calls=calls["128"])
    require_time(deadline)
    publish(directory / "window.json", dict(profile_id=profile["id"], pid=os.getpid(), metrics=results))
    return results


def package_timing(receipt, package, hardware, *, arm=None):
    """Map a measured package to typed archive metrics, retaining rejected values."""
    from dataclasses import asdict
    from fedcore.algorithm.heterogeneous.selection import Measurement, MeasurementStatus

    unavailable = Measurement(MeasurementStatus.UNAVAILABLE)
    profile = receipt.get("profile")
    if not profile or profile.get("id") != hardware:
        return unavailable, unavailable
    identity = asdict(package)
    if arm is None:
        matched = [name for name, item in receipt["packages"].items() if item == identity]
    else:
        item = receipt["packages"].get(arm, {})
        del identity["manifest_path"]
        matched = [arm] if {key: value for key, value in item.items() if key != "manifest_path"} == identity else []
    if len(matched) != 1:
        return unavailable, unavailable
    arm, = matched
    metrics = receipt["metrics"]
    return tuple(Measurement(MeasurementStatus(metrics[metric]["status"]),
                             metrics[metric]["arms"].get(arm, {}).get(field))
                 for metric, field in ((MODES[1], "p95"), (MODES[128], "samples_per_second")))
