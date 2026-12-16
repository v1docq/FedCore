"""Time a frozen local ORT pilot and seal Vsearch finalists under byte limits."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedcore.experiments.heterogeneous_local import RECOVERY_UPDATES, publish, sha  # noqa: E402


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_receipt(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _package(row):
    from fedcore.algorithm.heterogeneous.backend import inspect_deployment_files

    package = inspect_deployment_files(row["manifest"])
    if package.manifest_sha256 != row["manifest_sha"] or package.package_bytes != row["bytes"]:
        raise ValueError(f"Package differs from its fixed Vsearch receipt: {package.manifest_path}")
    return package


def _pilot_attempt(name, row, quality_context, receipt_roots):
    """Validate successful, timely independent deployment scoring from the attempt receipt."""
    manifest = row.get("manifest")
    if not manifest or row.get("status", "succeeded") not in ("succeeded", "completed"):
        return "late_or_incomplete"
    candidates = [Path(manifest).parent.parent / "receipt.json", *(root / name / "receipt.json" for root in receipt_roots)]
    prior = row.get("prior_receipt_sha")
    expected_updates = 0 if name == "S0" else RECOVERY_UPDATES
    for path in dict.fromkeys(candidates):
        if path.parent.name != name or not path.is_file():
            continue
        receipt, digest = _read_receipt(path)
        if prior is not None and digest != prior:
            continue
        if (receipt.get("status") != "succeeded" or receipt.get("validation_identity") != quality_context
                or any(type(receipt.get(key)) is not int or receipt[key] != expected_updates
                       for key in ("sgd_attempted", "sgd_completed"))
                or receipt.get("validation_rows") != 4000 or row.get("quality", {}).get("rows") != 4000
                or any(key not in row or receipt.get(key) != row[key]
                       for key in ("manifest_sha", "bytes", "quality", "workflow"))):
            continue
        if any(record.get("completed_within_deadline", True) is not True or record.get("late", False)
               for record in (row, receipt)):
            return "late_or_incomplete"
        if any(record.get("backend_accepted", True) is not True for record in (row, receipt)):
            return "backend_not_admitted"
        return None
    return "late_or_incomplete"


def _admitted_package(pilot, name, receipt_roots):
    row = pilot["rows"][name]
    if _pilot_attempt(name, row, pilot["roles_sha"] + ":Vsearch", receipt_roots) is not None:
        raise ValueError(f"No matching successful and timely Vsearch attempt receipt for {name}")
    return _package(row)


def _window_receipt(directory, window, completed):
    from fedcore.experiments.heterogeneous_ort_timing import MODES

    admission_path = directory / "admission.json"
    if not admission_path.is_file():
        return None
    admission, profile = _read(admission_path), _read(directory / "profile.json")
    if admission["window"] != window:
        raise ValueError("The timing receipt belongs to a different window")
    metrics = {metric: _read(directory / f"batch-{batch}.json") for batch, metric in MODES.items()
               if (directory / f"batch-{batch}.json").is_file()}
    final = directory / "window.json"
    completed = completed and final.is_file() and _read(final) == dict(
        profile_id=profile["id"], pid=admission["pid"], metrics=metrics)
    return dict(admission=admission, profile=profile, metrics=metrics, completed=completed)


def _verified_timing(path, timing):
    from fedcore.experiments.heterogeneous_ort_timing import combine_windows

    config_path = path.parent / "config.json"
    if not config_path.is_file():
        return dict(timing, profile=None)
    config, digest = _read_receipt(config_path)
    if (digest != timing["config_sha256"] or config["packages"] != timing["packages"]
            or config["pilot_sha256"] != timing["pilot_sha256"]):
        raise ValueError("The timing configuration differs from its sealed summary")
    windows = []
    for index in (1, 2):
        evidence = _window_receipt(path.parent / f"window-{index}", index,
                                   timing["windows"].get(str(index)) == "completed")
        if evidence is not None:
            windows.append(evidence)
    return dict(timing, **combine_windows(windows, config=config))


def _run(args):
    from fedcore.experiments.heterogeneous_ort_timing import CALLS_PER_SIDE, combine_windows, protocol

    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 2700:
        raise ValueError("One timing profile requires a positive deadline of at most 2700 seconds")
    if args.gpu_uuid:
        from fedcore.experiments.heterogeneous_device import validate_gpu_uuid

        validate_gpu_uuid(args.gpu_uuid)
        if args.batch128_calls != CALLS_PER_SIDE[128]:
            raise ValueError("The short block profile applies to ORT CPU only")
    deadline = time.perf_counter() + args.seconds
    inputs = args.inputs.resolve(strict=True)
    pilot, pilot_sha = _read_receipt(args.pilot)
    frozen = dict(dense=_admitted_package(pilot, "dense_recovery", args.receipt_root),
                  hybrid=_admitted_package(pilot, "uniform_P_SVD_Q", args.receipt_root))
    if frozen["dense"].model_sha256 == frozen["hybrid"].model_sha256:
        raise ValueError("Expected distinct frozen Dense and hybrid packages")
    config = dict(schema="heterogeneous_ort_timing_job_v1", input_path=str(inputs), input_sha256=sha(inputs),
                  gpu_uuid=args.gpu_uuid, packages={arm: asdict(package) for arm, package in frozen.items()},
                  pilot_sha256=pilot_sha, deadline_seconds=args.seconds,
                  protocol=protocol(batch128_calls=args.batch128_calls))
    output = args.output.resolve()
    output.mkdir()
    config_path = output / "config.json"
    publish(config_path, config)
    windows, statuses, failures, raw_logs = [], {}, {}, {}
    for window in (1, 2):
        directory = output / f"window-{window}"
        directory.mkdir()
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            statuses[window] = "deadline_before_start"
            continue
        command = [sys.executable, str(Path(__file__).resolve()), "_worker", "--config", str(config_path),
                   "--output", str(directory), "--window", str(window), "--deadline", str(deadline)]
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["OPENBLAS_NUM_THREADS"] = "1"
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            try:
                process = subprocess.run(command, cwd=ROOT, env=environment, timeout=remaining,
                                         stdout=log, stderr=subprocess.STDOUT, check=False)
                statuses[window] = "completed" if process.returncode == 0 else f"worker_exit_{process.returncode}"
            except subprocess.TimeoutExpired:
                statuses[window] = "external_deadline"
        failure_path = directory / "failure.json"
        if failure_path.exists():
            failures[window] = _read(failure_path)
        evidence = [*directory.glob("*.jsonl"), *directory.glob("ort-*.json")]
        raw_logs[window] = {path.relative_to(output).as_posix(): sha(path) for path in evidence}
        evidence = _window_receipt(directory, window, statuses[window] == "completed")
        if evidence is not None:
            if not evidence["completed"] and statuses[window] == "completed":
                statuses[window] = "completion_receipt_missing_or_changed"
            windows.append(evidence)
    result = dict(schema="heterogeneous_ort_timing_v1", packages=config["packages"],
                  pilot_sha256=config["pilot_sha256"], config_sha256=sha(config_path), windows=statuses,
                  window_failures=failures, raw_logs=raw_logs,
                  **combine_windows(windows, config=config))
    publish(output / "timing.json", result)


def _select(args):
    from fedcore.algorithm.heterogeneous.selection import (
        CandidateMeasurement, Objective, ObjectiveProfile, seal_storage_finalists)
    from fedcore.experiments.heterogeneous_ort_timing import CPU, package_timing

    pilot, pilot_sha = _read_receipt(args.pilot)
    rows = pilot["rows"]
    baseline, control = (_admitted_package(pilot, name, args.receipt_root) for name in ("S0", "dense_recovery"))
    timing, timing_sha = _read_receipt(args.timing) if args.timing else ({}, None)
    if timing and (timing["schema"] != "heterogeneous_ort_timing_v1"
                   or timing["pilot_sha256"] != pilot_sha):
        raise ValueError("The timing receipt must belong to the same frozen pilot")
    if timing:
        timing = _verified_timing(args.timing, timing)
    timing_profile = timing.get("profile")
    if timing_profile and timing_profile["provider"] != CPU:
        raise ValueError("The pilot Vsearch receipt is for ORT CPU")
    hardware = timing_profile["id"] if timing_profile else "onnxruntime_cpu_quality"
    quality_context = pilot["roles_sha"] + ":Vsearch"
    time_metrics = {"p95": Objective.P95, "throughput": Objective.THROUGHPUT}
    objectives = (Objective.CE, Objective.SIZE, *(time_metrics[name] for name in args.objective))
    quality = rows["dense_recovery"]["quality"]
    profile = ObjectiveProfile(hardware, control.backend, quality_context, max(0., quality["accuracy"] - .02),
                               quality["cross_entropy"] + .05, objectives)
    candidates = []
    timing_arms = {"dense_recovery": "dense", "uniform_P_SVD_Q": "hybrid"}
    for name, row in rows.items():
        rejection = _pilot_attempt(name, row, quality_context, args.receipt_root)
        if rejection is not None:
            candidates.append(CandidateMeasurement(name, None, hardware, "Vsearch", quality_context,
                                                   False, rejection != "late_or_incomplete", None, None))
            continue
        package = _package(row)
        quality = row.get("quality", {})
        p95, throughput = package_timing(timing if name in timing_arms else {}, package, hardware,
                                         arm=timing_arms.get(name))
        candidates.append(CandidateMeasurement(name, package, hardware, "Vsearch", quality_context,
                                               True, True,
                                               quality.get("cross_entropy"), quality.get("accuracy"), p95, throughput))
    sealed = seal_storage_finalists(candidates, profile, storage_limits=args.limit_bytes,
                                    baseline=baseline, control=control)
    sealed["pilot_sha256"] = pilot_sha
    sealed["timing_sha256"] = timing_sha
    publish(args.output, sealed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run", help="Run independent A/A and AB/BA timing windows")
    run.add_argument("--pilot", type=Path, required=True, help="Frozen local pilot.json")
    run.add_argument("--inputs", type=Path, required=True, help="Prepared (128,3,32,32) float32 CIFAR .npy")
    run.add_argument("--output", type=Path, required=True, help="New evidence directory")
    run.add_argument("--seconds", type=float, required=True, help="External total deadline in seconds")
    run.add_argument("--gpu-uuid", help="Optional explicitly bound RTX 4080 UUID for the CUDA profile")
    run.add_argument("--batch128-calls", type=int, choices=(4, 50), default=50,
                     help="Calls per side at batch 128 (the short block is for CPU only)")
    run.add_argument("--receipt-root", action="append", type=Path, default=[],
                     help="Original pilot root for copied packages; repeat for each prior split")
    run.set_defaults(action=_run)
    select = subcommands.add_parser("select", help="Seal finalists from the ORT CPU pilot Vsearch receipts")
    select.add_argument("--pilot", type=Path, required=True)
    select.add_argument("--timing", type=Path)
    select.add_argument("--limit-bytes", type=int, required=True, nargs="+")
    select.add_argument("--receipt-root", action="append", type=Path, default=[],
                        help="Original pilot root for copied packages; repeat for each prior split")
    select.add_argument("--objective", choices=("p95", "throughput"), action="append", default=[])
    select.add_argument("--output", type=Path, required=True, help="New selection JSON file")
    select.set_defaults(action=_select)
    worker = subcommands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--config", type=Path, required=True)
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--window", type=int, choices=(1, 2), required=True)
    worker.add_argument("--deadline", type=float, required=True)

    def worker_main(args):
        from fedcore.experiments.heterogeneous_ort_timing import run_worker

        try:
            run_worker(_read(args.config), args.output, window=args.window, deadline=args.deadline)
        except Exception as error:
            publish(args.output / "failure.json", dict(type=type(error).__name__, message=str(error)))
            raise

    worker.set_defaults(action=worker_main)
    args = parser.parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()
