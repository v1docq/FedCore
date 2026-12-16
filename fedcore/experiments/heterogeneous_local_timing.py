"""Paired timing for an owned local CV session, with explicit A/A eligibility."""
import json
import math
from pathlib import Path
from statistics import median, quantiles
import time

from .heterogeneous_local import append, publish, require_time, sha, TORCH_VRAM_LIMIT


def aa_pass(rows):
    if len(rows) not in (8, 20):
        return False
    ratios = [row["ratio"] for row in rows]
    ab = [row["ratio"] for row in rows if row["order"] == "AB"]
    ba = [row["ratio"] for row in rows if row["order"] == "BA"]
    return (len(ab) == len(ba) == len(rows) // 2 and
            all(math.isfinite(value) and value > 0 for value in ratios)
            and .95 <= median(ratios) <= 1.05 and .9 <= median(ab) / median(ba) <= 1.1
            and sum(.85 <= r <= 1.15 for r in ratios) >= (7 if len(rows) == 8 else 18))


def _individual_call(runner, value, gpu_timer):
    if gpu_timer is None:
        before = time.perf_counter()
        runner(value)
        return dict(wall=(time.perf_counter() - before) * 1000)
    torch, start, end = gpu_timer
    before = time.perf_counter()
    start.record()
    runner(value)
    end.record()
    end.synchronize()
    return dict(wall=(time.perf_counter() - before) * 1000, events=start.elapsed_time(end))


def run_timing_session(groups, value, *, output, deadline, timer=None, metadata=None, allowed=None):
    """groups are independent reloads: [(dense_first, dense_second), ...]."""
    from itertools import chain
    import torch

    metrics = ("wall", "events") if timer else ("wall",)
    allowed = set(metrics) if allowed is None else set(allowed)
    output.mkdir()

    def memory():
        if timer is not None and torch.cuda.max_memory_reserved(0) > TORCH_VRAM_LIMIT:
            raise MemoryError("Local PyTorch reserved VRAM exceeded 10 GiB")

    def measure(runner):
        rows = []
        for _ in range(10):
            require_time(deadline)
            rows.append(_individual_call(runner, value, timer))
        memory()
        return rows

    def pairing(arms, count, phase):
        results = {metric: [] for metric in metrics}
        for index in range(count):
            order = "AB" if index % 2 == 0 else "BA"
            append(output / "charges.jsonl", phase=phase, pair=index, order=order, calls=20)
            samples = {}
            for name in order:
                samples[name] = measure(arms[0 if name == "A" else 1])
            row = {}
            for metric in metrics:
                a = median(item[metric] for item in samples["A"])
                b = median(item[metric] for item in samples["B"])
                if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
                    raise ValueError("Nonpositive timing observation")
                row[metric] = dict(order=order, ratio=b / a)
                results[metric].append(row[metric])
            append(output / "pairs.jsonl", phase=phase, pair=index, order=order, bins=samples)
        return results

    warmup = 0
    with torch.inference_mode():
        append(output / "charges.jsonl", phase="warmup", calls=50 * 2 * len(groups))
        for arm in chain.from_iterable(groups):
            for _ in range(50):
                require_time(deadline)
                _individual_call(arm, value, timer)
                warmup += 1
        memory()
        pre = [pairing(arms, 8, f"pre-{index}") for index, arms in enumerate(groups)]
        pass_pre = {m: m in allowed and all(aa_pass(r[m]) for r in pre) for m in metrics}
        ab = pairing((groups[0][0], groups[1][0]), 20, "AB") if len(groups) == 2 and any(pass_pre.values()) else None
        post = ([pairing(arms, 20, f"post-{index}") for index, arms in enumerate(groups)]
                if any(pass_pre.values()) else [])
    controls = {m: pass_pre[m] and bool(post) and all(aa_pass(r[m]) for r in post) for m in metrics}
    evidence = dict(controls=controls, pre_passed=pass_pre, warmup_calls=warmup, metadata=metadata,
                    speedups=({m: _ab_summary(output / "pairs.jsonl", m, ab[m]) for m in metrics}
                              if ab is not None else None))
    publish(output / "session.json", evidence)
    return evidence


def _ab_summary(path, metric, pairs):
    arms = {"A": [], "B": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["phase"] == "AB":
            for label, individual in row["bins"].items():
                arms[label].extend(item[metric] for item in individual)
    speeds = [1 / pair["ratio"] for pair in pairs]
    return dict(median_speedup=median(speeds), pairs_faster=sum(speed > 1 for speed in speeds),
                latency_ms={label: dict(p50=median(values), p95=quantiles(values, n=100, method="inclusive")[94])
                            for label, values in arms.items()})


def _artifact_runners(pilot_path, search_path):
    from fedcore.algorithm.heterogeneous.backend import load_deployment
    from .heterogeneous_local import _check_artifact

    rows = json.loads(Path(pilot_path).read_text(encoding="utf-8"))["rows"]
    panel_file = Path(search_path)
    panel = json.loads(panel_file.read_text(encoding="utf-8"))
    if panel["status"] != "completed":
        raise ValueError("CPU timing requires a complete panel")
    seal = json.loads((panel_file.parent / "selection.json").read_text(encoding="utf-8"))
    finalists = [row for row in panel["searches"] if (row["seed"], row["arm"]) == (101, "E2")]
    if len(finalists) != 1 or finalists[0]["selection"] != seal.get("101-E2"):
        raise ValueError("CPU timing requires the selected finalist from the seed 101 E2 search")
    if "101-E2" not in seal:
        return None
    if seal["dense"] != rows["dense_recovery"]:
        raise ValueError("The CPU timing Dense differs from the frozen selection")
    dense = _check_artifact(seal["dense"], pilot_root=Path(pilot_path).parent)
    selected = _check_artifact(seal["101-E2"], pilot_root=panel_file.parent)
    paths = (dense, selected)
    return tuple(tuple(load_deployment(path) for _ in range(2)) for path in paths)


def interval_report(rows):
    """Use complete sessions for each device, batch and individual metric."""
    results = {}
    for batch in (1, 128):
        group = [row for row in rows if row["metadata"]["batch"] == batch]
        for metric in ("wall", "events"):
            if not group or metric not in group[0]["controls"]:
                continue
            passed = (len(group) == 2 and {row["metadata"]["window"] for row in group} == {1, 2}
                      and all(row["controls"][metric] for row in group))
            values = [row["speedups"][metric] for row in group if row["speedups"] is not None]
            results[f"{batch}:{metric}"] = dict(controls_passed=passed, values=values,
                speedup_confirmed=passed and len(values) == 2 and
                all(row["median_speedup"] >= 1.05 and row["pairs_faster"] >= 16 for row in values))
    return results


def timing_worker(stage, checkpoint, cv, output, deadline, batch, window, pilot_path=None, search_path=None,
                  noise_path=None, provenance=None):
    import torch
    from fedcore.tools.registry.checkpoint_manager import CheckpointManager
    from .heterogeneous_local import load_source

    timer = None
    allowed = None
    metadata = dict(batch=batch, window=window, stage=stage, **(provenance or {}))
    if stage == "cpu_timing":
        groups = _artifact_runners(pilot_path, search_path)
        if groups is None:
            return dict(metadata=metadata, controls={"wall": False}, status="no_eligible_101_E2", speedups=None)
        value = cv.calibration[:batch].numpy()
    else:
        torch.cuda.reset_peak_memory_stats(0)
        value = cv.calibration[:batch].to("cuda:0")
        timer = torch, torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if stage == "noise":
            groups = (tuple(load_source(checkpoint).to("cuda:0") for _ in range(2)),)
        else:
            permitted = json.loads(Path(noise_path).read_text(encoding="utf-8"))["by_batch_metric"]
            allowed = {metric for metric in ("wall", "events") if permitted[f"{batch}:{metric}"]["controls_passed"]}
            metadata["admitted_metrics"] = sorted(allowed)
            if not allowed:
                return dict(metadata=metadata, controls={"wall": False, "events": False},
                            status="RTX_AA_not_accepted", speedups=None)
            root = Path(pilot_path).parent
            pilot = json.loads(Path(pilot_path).read_text(encoding="utf-8"))
            paths = tuple(root / name / "recovered.pt" for name in ("dense_recovery", "uniform_P_SVD"))
            for path in paths:
                if sha(path) != pilot["rows"][path.parent.name]["recovered_sha"]:
                    raise ValueError("Profiled recovered weights changed")
            groups = tuple(tuple(CheckpointManager(None).load_from_file(path, device="cpu").eval().to("cuda:0")
                                 for _ in range(2)) for path in paths)
    return run_timing_session(groups, value, output=output, deadline=deadline, timer=timer,
                              metadata=metadata, allowed=allowed)
