"""Bounded Windows runner for the local ResNet18 pilot, Evo and timing windows."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedcore.experiments.heterogeneous_local import (  # noqa: E402
    MODEL_SHA, RSS_LIMIT, WINDOWS, append, publish, require_time, sha,
)
from fedcore.experiments.compression_search_cpu_observation import OwnedWindowsTree  # noqa: E402


GIB = 1024**3
MIB = 1024**2
PARETO_STAGES = {"pareto_search_exact", "pareto_search_survival", "pareto_search_h1", "pareto_search_h2"}
GPU_STAGES = {"noise", "pilot", "q_only", "search", "gpu_timing", *PARETO_STAGES}
TIMING_STAGES = {"noise", "cpu_timing", "gpu_timing"}
BACKGROUND_CONTEXT_STAGES = {"pareto_search_h1", "pareto_search_h2"}


def _nvidia_query(uuid, query):
    kind, fields = query.split("=", 1)
    command = ("nvidia-smi", "--id=" + uuid, kind + "=" + fields, "--format=csv,noheader,nounits")
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=3,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    raw = result.stdout.strip()
    return [] if raw == "No running processes found" else list(csv.reader(raw.splitlines(), skipinitialspace=True))


def gpu_snapshot(uuid):
    fields = "--query-gpu=uuid,name,driver_version,memory.total,memory.free,utilization.gpu,temperature.gpu,clocks.sm,pstate"
    row, = _nvidia_query(uuid, fields)
    actual, name, driver, total, free, utilization, temperature, clock, power_state = row
    if actual.lower() != uuid.lower() or "RTX 4080" not in name:
        raise ValueError("This profile is restricted to the declared local RTX 4080")
    pids = sorted({int(row[0]) for row in _nvidia_query(uuid, "--query-compute-apps=pid")})
    return dict(uuid=actual, name=name, driver=driver, total_bytes=int(total) * MIB,
                free_bytes=int(free) * MIB, utilization=int(utilization),
                temperature_c=int(temperature), clock_mhz=int(clock), power_state=power_state, pids=pids)


class NvmlSnapshot:
    """Use the driver directly so background-context monitoring need not spawn nvidia-smi."""

    def __init__(self, uuid):
        import pynvml as nvml

        nvml.nvmlInit()
        try:
            handle = nvml.nvmlDeviceGetHandleByUUID(uuid)
            actual = nvml.nvmlDeviceGetUUID(handle)
            name = nvml.nvmlDeviceGetName(handle)
            if actual.lower() != uuid.lower() or "RTX 4080" not in name:
                raise ValueError("This profile is restricted to the declared local RTX 4080")
            self.identity = dict(uuid=actual, name=name, driver=nvml.nvmlSystemGetDriverVersion())
        except BaseException:
            nvml.nvmlShutdown()
            raise
        self.nvml, self.handle = nvml, handle
        self.pending = None

    def sample(self, uuid):
        if uuid.lower() != self.identity["uuid"].lower():
            raise ValueError("The GPU UUID changed during resource observation")
        rows, errors = [], []

        def read():
            try:
                rows.append(self._read())
            except Exception as error:
                errors.append(error)

        self.pending = Thread(target=read, daemon=True)
        self.pending.start()
        self.pending.join(timeout=1.)
        if self.pending.is_alive():
            raise RuntimeError("NVML observation timed out")
        if errors:
            raise errors[0]
        row, = rows
        return row

    def _read(self):
        nvml, handle = self.nvml, self.handle
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        return dict(self.identity, total_bytes=memory.total, free_bytes=memory.free,
                    utilization=nvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                    temperature_c=nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU),
                    clock_mhz=nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM),
                    power_state=f"P{nvml.nvmlDeviceGetPerformanceState(handle)}",
                    pids=sorted({process.pid for process in nvml.nvmlDeviceGetComputeRunningProcesses(handle)}))

    def close(self):
        if self.pending is None or not self.pending.is_alive():
            self.nvml.nvmlShutdown()


class ComputeCounters:
    def __init__(self):
        import win32pdh as pdh
        self.pdh = pdh
        self.query = pdh.OpenQuery()
        try:
            self.counter = pdh.AddEnglishCounter(self.query, r"\GPU Engine(*)\Utilization Percentage")
            pdh.CollectQueryData(self.query)
        except BaseException:
            self.close()
            raise

    def active(self):
        self.pdh.CollectQueryData(self.query)
        samples = self.pdh.GetFormattedCounterArray(self.counter, self.pdh.PDH_FMT_DOUBLE)
        if not samples or not any(name.startswith("pid_") for name in samples):
            raise RuntimeError("Windows GPU Engine counters are unavailable")
        return {name: value for name, value in samples.items()
                if name.startswith("pid_") and name.lower().split("engtype_")[-1].startswith(("compute", "cuda"))
                and value > 0.1}

    def close(self):
        self.pdh.CloseQuery(self.query)


def _process_births(pids):
    import psutil
    result = {}
    for pid in pids:
        try:
            result[pid] = psutil.Process(pid).create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            result[pid] = None
    return result


def _resources(path, uuid, counters, snapshot=gpu_snapshot):
    import psutil
    system = Path(os.environ["SystemDrive"] + os.sep)
    gpu = snapshot(uuid) if uuid else None
    if gpu is not None:
        gpu.update(compute=counters.active(), pid_births=_process_births(gpu["pids"]))
    return dict(at=time.perf_counter(), ram_free=psutil.virtual_memory().available,
                system_free=psutil.disk_usage(str(system)).free,
                data_free=psutil.disk_usage(str(path)).free,
                gpu=gpu)


def preflight(path, uuid, counters, deadline, *, samples=30, gpu_utilization_limit_pct=10, snapshot=gpu_snapshot):
    import psutil
    quiet = []
    for _ in range(samples):
        require_time(deadline)
        cpu = psutil.cpu_percent(interval=.3)
        row = _resources(path, uuid, counters, snapshot)
        gpu = row["gpu"]
        row["cpu_pct"] = cpu
        gpu_above_limit = (gpu is not None and gpu_utilization_limit_pct is not None
                           and gpu["utilization"] > gpu_utilization_limit_pct)
        if (cpu > 25 or row["ram_free"] < 8 * GIB or row["system_free"] < 20 * GIB
                or row["data_free"] < 100 * GIB or gpu_above_limit
                or gpu and (gpu["free_bytes"] < 12 * GIB or gpu["compute"])):
            quiet.clear()
        else:
            quiet.append(row)
        append(path / "preflight.jsonl", **row, quiet_count=len(quiet))
        if len(quiet) == 3:
            return quiet
        time.sleep(.7)
    raise RuntimeError("Local window did not get three consecutive quiet resource samples")


def _source_files(stage=None):
    paths = (
        "scripts/run_heterogeneous_local.py", "fedcore/experiments/quantization_pilot_guard.py",
        "fedcore/experiments/compression_search_cpu_observation.py",
        "fedcore/experiments/heterogeneous_local.py", "fedcore/experiments/heterogeneous_local_timing.py",
        "fedcore/experiments/heterogeneous_qonly_local.py",
        "fedcore/experiments/heterogeneous_data.py", "fedcore/experiments/heterogeneous_runtime.py",
        "fedcore/algorithm/heterogeneous/backend.py", "fedcore/algorithm/heterogeneous/cv.py",
        "fedcore/algorithm/heterogeneous/policy.py", "fedcore/algorithm/heterogeneous/search.py",
        "fedcore/algorithm/low_rank/grammar_search.py", "fedcore/algorithm/low_rank/search_selection.py",
        "fedcore/experiments/heterogeneous_search_comparison.py", "fedcore/algorithm/heterogeneous/selection.py",
    )
    if stage == "pareto_search_h1":
        paths += ("fedcore/experiments/heterogeneous_pilot.py",)
    elif stage == "pareto_search_h2":
        paths += ("fedcore/interfaces/fedcore_optimizer.py", "fedcore/interfaces/fedcore_dispatcher.py",
                  "fedcore/experiments/heterogeneous_h1_vreport.py", "fedcore/experiments/heterogeneous_h2_resume.py")
    return {name: sha(ROOT / name) for name in paths}


def _verify_source(receipt):
    if receipt["source_files"] != _source_files(receipt["stage"]):
        raise ValueError("Local executor source changed")
    if sha(receipt["checkpoint"]) != MODEL_SHA:
        raise ValueError("Frozen ResNet18 checkpoint changed")
    for name, digest in receipt["inputs"].items():
        if sha(receipt[name]) != digest:
            raise ValueError(f"{name} changed after local plan seal")


def _run_child(plan_path, out, *, deadline, batch=None, window=None):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    uuid = plan["uuid"] if plan["stage"] in GPU_STAGES else None
    counters = ComputeCounters() if uuid else None
    nvml = None
    try:
        if plan.get("gpu_observer") == "nvml":
            nvml = NvmlSnapshot(uuid)
        return _observe_child(plan_path, plan, out, counters, uuid=uuid, deadline=deadline, batch=batch, window=window,
                              snapshot=nvml.sample if nvml else gpu_snapshot)
    finally:
        try:
            if nvml:
                nvml.close()
        finally:
            if counters:
                counters.close()


def _gpu_blocked(gpu, original_pids, owned_pids, *, allow_background_contexts):
    active_compute = {int(name.split("_")[1]) for name in gpu["compute"]}
    if gpu["free_bytes"] < 2 * GIB or active_compute - owned_pids:
        return True
    return not allow_background_contexts and any(
        pid not in owned_pids and (pid not in original_pids or birth != original_pids[pid])
        for pid, birth in gpu["pid_births"].items())


def _check_deadline_marker(marker):
    for attempt in range(4):
        try:
            active = json.loads(marker.read_text(encoding="utf-8"))
            if marker.is_file():
                require_time(active["deadline"])
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(.01)


def _observe_child(plan_path, plan, out, counters, *, uuid, deadline, batch, window, snapshot=gpu_snapshot):
    out.mkdir()
    worker_deadline = deadline - (300. if plan["stage"] in {"pilot", "search", *PARETO_STAGES} else 5.)
    samples = 180 if "admission_plan" in plan else 30
    before = preflight(out, uuid, counters, worker_deadline, samples=samples,
                       gpu_utilization_limit_pct=plan.get("gpu_utilization_limit_pct", 10), snapshot=snapshot)
    publish(out / "preflight.json", before)
    original_pids = before[-1]["gpu"]["pid_births"] if uuid else {}
    allow_background_contexts = (plan["stage"] in BACKGROUND_CONTEXT_STAGES
                                 and plan.get("allow_background_gpu_contexts") is True)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(plan_path), "--job", str(out)]
    if batch is not None:
        command.extend(("--batch", str(batch), "--window", str(window)))
    command.extend(("--deadline", str(worker_deadline)))
    scratch = Path("D:/FedCore-local-tmp")
    scratch.mkdir(exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="fedcore-", dir=scratch))
    publish(out / "scratch.json", dict(directory=str(temp)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid or "-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
               TMPDIR=str(temp), TMP=str(temp), TEMP=str(temp), PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    require_time(worker_deadline)
    with (out / "worker.log").open("xb") as log, (out / "stderr.log").open("xb") as errors:
        tree, status, failure, terminated, gone, returncode = None, "failed", None, False, False, None
        observation_gap, failed_operation, failed_path = None, None, None
        operation = "start_owned_job"
        began = time.perf_counter()
        try:
            tree = OwnedWindowsTree(command, ROOT, log, errors, env=env)
            last_gpu, last_snapshot, peak = 0., began, 0
            while tree.active_count():
                operation = "capture_owned_resources"
                require_time(worker_deadline)
                now = time.perf_counter()
                if now - last_snapshot > 2:
                    observation_gap = now - last_snapshot
                    raise RuntimeError("Resource observation gap exceeded two seconds")
                members = tree.capture()
                rss = sum(row["rss_bytes"] for row in members)
                live = {row["pid"] for row in members}
                peak = max(peak, rss)
                if rss > RSS_LIMIT:
                    raise MemoryError("Observed process-tree RSS exceeded 12 GiB")
                last_snapshot = now
                for marker in (out / "active-request.json", out / "active-arm.json"):
                    operation = f"read_{marker.name}"
                    _check_deadline_marker(marker)
                if now - last_gpu >= .75:
                    operation = "sample_hardware_resources"
                    row = _resources(out, uuid, counters, snapshot)
                    gpu = row["gpu"]
                    operation = "write_resource_journal"
                    append(out / "resources.jsonl", rss=rss, members=members, **row)
                    if row["ram_free"] < 6*GIB or row["system_free"] < 15*GIB or row["data_free"] < 50*GIB:
                        raise MemoryError("Available RAM or disk dropped below the local floor")
                    if gpu:
                        operation = "check_gpu_process_ownership"
                        live.update(tree.pids())
                        if _gpu_blocked(gpu, original_pids, live,
                                        allow_background_contexts=allow_background_contexts):
                            raise RuntimeError("Insufficient GPU memory or unexpected GPU process")
                    last_gpu = now
                time.sleep(.12)
                operation = "check_owned_processes"
            returncode = tree.poll()
            if returncode != 0:
                raise RuntimeError("Worker did not terminate cleanly: " + str(returncode))
            if time.perf_counter() - last_snapshot > 2 or not (out / "resources.jsonl").is_file():
                raise RuntimeError("Resource observation did not cover worker completion")
            status = "completed"
        except Exception as error:
            failure = repr(error)
            failed_operation, failed_path = operation, getattr(error, "filename", None)
        finally:
            try:
                if tree is not None:
                    if tree.active_count():
                        tree.terminate()
                        terminated = True
                    while tree.active_count() and time.perf_counter() < deadline:
                        time.sleep(.02)
                    gone = tree.active_count() == 0
                    returncode = tree.poll()
            finally:
                if tree is not None:
                    tree.close()
            publish(out / "supervisor.json", dict(status=status, failure=failure, returncode=returncode,
                owned_gone=gone, elapsed=time.perf_counter()-began, terminated=terminated,
                peak_sampled_rss=locals().get("peak"), observation_gap_seconds=observation_gap,
                failure_operation=failed_operation, failure_path=failed_path))
        if status != "completed" or not gone:
            raise RuntimeError(f"Local worker stopped: {failure}. Evidence: {out}")
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


def worker(args):
    import torch
    import onnx
    import onnxruntime
    from fedcore.experiments.heterogeneous_device import require_cuda_binding
    from fedcore.experiments.heterogeneous_local import LocalCV, run_pilot, run_searches
    from fedcore.experiments.heterogeneous_local_timing import timing_worker

    plan_path, out = Path(args.worker), Path(args.job)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    _verify_source(plan)
    stage = plan["stage"]
    if stage not in WINDOWS or not 0 < args.deadline <= plan["hard_deadline"]:
        raise ValueError("Worker is outside its original plan")
    _admission_evidence(stage, plan, plan["uuid"])
    if (str(torch.__version__) != "2.2.0+cu121" or onnx.__version__ != "1.16.2"
            or onnxruntime.__version__ != "1.18.1" or "CPUExecutionProvider" not in onnxruntime.get_available_providers()):
        raise ValueError("Unsupported pinned Torch/ONNX/ORT environment")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    require_time(args.deadline)
    binding = None
    if stage in GPU_STAGES:
        binding = require_cuda_binding(plan["uuid"])
        torch.cuda.reset_peak_memory_stats(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    elif torch.cuda.is_available():
        raise RuntimeError("CPU timing profile exposed a CUDA device")
    publish(out / "runtime.json", dict(torch=str(torch.__version__), onnx=onnx.__version__,
        ort=onnxruntime.__version__, gpu=binding, threads=torch.get_num_threads(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32))
    cv = LocalCV(plan["checkpoint"], plan["data_root"], args.deadline)
    publish(out / "data.json", dict(dataset_sha=cv.data.fingerprint, roles_sha=cv.data.roles.sha256,
        calibration_sha=cv.calibration_sha, checkpoint_sha=MODEL_SHA,
        roles={name: len(getattr(cv.data.roles, name)) for name in ("fit", "calibration", "search", "report")}))
    if stage in TIMING_STAGES:
        if args.batch not in (1, 128) or args.window not in (1, 2):
            raise ValueError("Timing batch or window differs from fixed plan")
        result = timing_worker(stage, plan["checkpoint"], cv, out / "timing", args.deadline,
                               args.batch, args.window, plan["pilot"], plan["search"], plan["noise"],
                               provenance=dict(model_sha=MODEL_SHA, inputs=plan["inputs"], gpu=binding,
                                               calibration_sha=cv.calibration_sha))
    elif stage == "pilot":
        previous = Path(plan["prior_log"]).parent if plan.get("prior_log") else None
        result = run_pilot(cv, out, args.deadline, previous=previous)
    elif stage == "q_only":
        from fedcore.experiments.heterogeneous_qonly_local import complete_q_only
        result = complete_q_only(cv, out, Path(plan["pilot"]), args.deadline)
    elif stage in PARETO_STAGES:
        from fedcore.experiments.heterogeneous_search_comparison import (
            Comparison, run_local_comparison, run_local_exact_table, validate_exact_table)
        if stage == "pareto_search_exact":
            result = run_local_exact_table(cv, out, plan["pilot"], args.deadline)
        else:
            validate_exact_table(plan["exact_table"], plan["pilot"])
            budget = {"paid_attempts": plan["paid_attempts_per_arm"]} if "retry_plan" in plan else {}
            if "resume_source_plan" in plan:
                from fedcore.experiments.heterogeneous_h2_resume import verified_h2_replay

                budget["replay"] = verified_h2_replay(plan)
            result = run_local_comparison(cv, out, plan["pilot"], args.deadline, Comparison(stage), **budget)
    else:
        result = run_searches(cv, out, plan["pilot"], args.deadline)
    require_time(args.deadline)
    _verify_source(plan)
    if binding is not None:
        result["peak_torch_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
    publish(out / "result.json", result)


def _read_receipt(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _completed_worker(work):
    receipt = work / "supervisor.json"
    observed = _read_receipt(receipt)
    if observed["status"] != "completed" or observed["owned_gone"] is not True or observed["returncode"] != 0:
        raise ValueError(f"External observer did not accept {work.name}")
    result = work / "result.json"
    return _read_receipt(result), (receipt, result)


def _admission_evidence(stage, filenames, uuid):
    if stage == "search" or stage in PARETO_STAGES:
        from fedcore.experiments.heterogeneous_local import pilot_gate

        path = Path(filenames["pilot"])
        pilot = _read_receipt(path)
        result, files = _completed_worker(path.parent)
        producer_path = path.parent.parent / "plan.json"
        producer = _read_receipt(producer_path)
        if (producer["stage"] not in ("pilot", "q_only") or producer["uuid"].lower() != uuid.lower()
                or pilot["status"] != "completed" or not pilot_gate(pilot["rows"])["ready_for_search"]
                or pilot["model_sha"] != MODEL_SHA or any(result.get(key) != value for key, value in pilot.items())):
            raise ValueError("The local pilot must admit search before the GPU worker is created")
        return (producer_path, *files)
    if stage == "gpu_timing":
        from fedcore.experiments.heterogeneous_local_timing import interval_report

        path = Path(filenames["noise"])
        noise = _read_receipt(path)
        if noise["stage"] != "noise":
            raise ValueError("RTX timing requires the preliminary A/A control stage")
        files = []
        rows = []
        for window in (1, 2):
            for batch in ((1, 128) if window == 1 else (128, 1)):
                row, receipts = _completed_worker(path.parent / f"w{window}-b{batch}")
                metadata = row["metadata"]
                if (metadata["batch"] != batch or metadata["window"] != window or metadata["stage"] != "noise"
                        or metadata["model_sha"] != MODEL_SHA or metadata["gpu"]["actual_uuid"].lower() != uuid.lower()
                        or row["speedups"] is not None):
                    raise ValueError("The preliminary A/A control session has different provenance")
                files.extend(receipts)
                rows.append(row)
        if noise["sessions"] != rows or noise["by_batch_metric"] != interval_report(rows):
            raise ValueError("The preliminary A/A summary differs from its accepted sessions")
        return tuple(files)
    return ()


def launch(args):
    from fedcore.experiments.heterogeneous_device import validate_gpu_uuid

    if sys.platform != "win32":
        raise ValueError("The fixed local profile requires Windows")
    if args.stage in GPU_STAGES:
        validate_gpu_uuid(args.uuid)
    elif args.uuid is not None:
        raise ValueError("CPU timing uses an explicit CPU-only process")
    if args.ignore_gpu_utilization and args.stage not in GPU_STAGES - TIMING_STAGES:
        raise ValueError("Ignoring GPU utilization is limited to recovery and search")
    if args.allow_background_gpu_contexts and args.stage not in BACKGROUND_CONTEXT_STAGES:
        raise ValueError("Allowing new background GPU contexts is limited to H1/H2 quality and storage search")
    window_seconds = WINDOWS[args.stage]
    if args.q_only_seconds is not None:
        if (args.stage != "q_only" or args.continue_admission_from is not None
                or not 5 < args.q_only_seconds <= window_seconds):
            raise ValueError("A shorter window requires a new Q-only admission within the original cap")
        window_seconds = args.q_only_seconds
    required = {**{stage: ("pilot", "exact_table") for stage in PARETO_STAGES},
                "pareto_search_exact": ("pilot",), "q_only": ("pilot",),
                "search": ("pilot",), "cpu_timing": ("pilot", "search"),
                "gpu_timing": ("pilot", "noise")}
    if not all(getattr(args, name) for name in ("output", "checkpoint", "data_root", *required.get(args.stage, ()))):
        raise ValueError("Stage inputs or destination are missing")
    root = Path(args.output).resolve()
    if root.drive.upper() != "D:":
        raise ValueError("The local run and intermediate files belong on drive D:")
    start = time.perf_counter()
    deadline = start + window_seconds
    filenames = {name: str(Path(getattr(args, name)).resolve(strict=True)) if getattr(args, name) else None
                 for name in ("checkpoint", "data_root", "pilot", "search", "noise", "exact_table")}
    if args.stage in PARETO_STAGES - {"pareto_search_exact"}:
        from fedcore.experiments.heterogeneous_search_comparison import validate_exact_table
        validate_exact_table(filenames["exact_table"], filenames["pilot"])
    elif args.stage == "q_only":
        from fedcore.experiments.heterogeneous_qonly_local import _prior_context
        _prior_context(Path(filenames["pilot"]))
    plan = dict(schema="fedcore-heterogeneous-local-v1", stage=args.stage, uuid=args.uuid,
                gpu_utilization_limit_pct=None if args.ignore_gpu_utilization else 10,
                allow_background_gpu_contexts=args.allow_background_gpu_contexts,
                gpu_observer="nvml" if args.allow_background_gpu_contexts else "nvidia-smi",
                source_revision=subprocess.check_output(("git","rev-parse","HEAD"), cwd=ROOT, text=True).strip(),
                source_files=_source_files(args.stage), hard_deadline=deadline, started_at=start, **filenames)
    plan["inputs"] = {name: sha(plan[name]) for name in ("pilot", "search", "noise", "exact_table") if plan[name]}
    for index, path in enumerate(_admission_evidence(args.stage, filenames, args.uuid)):
        name = f"admission_evidence_{index}"
        plan[name], plan["inputs"][name] = str(path), sha(path)
    if args.resume_pilot_from:
        if args.stage != "pilot":
            raise ValueError("Only the stopped local pilot has a continuation")
        previous = Path(args.resume_pilot_from).resolve(strict=True)
        original_path = previous / "plan.json"
        original = json.loads(original_path.read_text(encoding="utf-8"))
        previous_work = previous / "work"
        supervisor = json.loads((previous_work / "supervisor.json").read_text(encoding="utf-8"))
        if (original["stage"] != "pilot" or original.get("prior_log") or supervisor["status"] != "failed"
                or not supervisor["owned_gone"] or original["hard_deadline"] - original["started_at"] != WINDOWS["pilot"]
                or start < original["started_at"] or any(original[key] != plan[key] for key in ("uuid", "checkpoint", "data_root"))):
            raise ValueError("The previous pilot window or resource shutdown cannot be verified")
        deadline = original["hard_deadline"]
        require_time(deadline, reserve=300.)
        plan.update(hard_deadline=deadline, started_at=original["started_at"], resumed_at=start)
        for key, path in {"prior_plan": original_path, "prior_log": previous_work / "pilot.jsonl",
                          "prior_failure": previous_work / "Q_only" / "receipt.json"}.items():
            plan[key] = str(path)
            plan["inputs"][key] = sha(path)
    if args.stage == "cpu_timing":
        plan["selection"] = str(Path(plan["search"]).parent / "selection.json")
        plan["inputs"]["selection"] = sha(plan["selection"])
    if args.continue_admission_from:
        deadline = _continue_admission(plan, Path(args.continue_admission_from))
    if args.retry_h1_from or args.retry_h2_from:
        if args.continue_admission_from or args.resume_pilot_from or args.retry_h1_from and args.retry_h2_from:
            raise ValueError("A retry must point to a single preceding numerical run")
        if args.retry_h2_from:
            deadline = _prepare_h2_retry(plan, Path(args.retry_h2_from))
        else:
            deadline = _prepare_h1_retry(plan, Path(args.retry_h1_from))
    if args.resume_h2_from or args.replay_proof:
        if (not args.resume_h2_from or not args.replay_proof or args.retry_h1_from or args.retry_h2_from
                or args.continue_admission_from or args.resume_pilot_from):
            raise ValueError("An H2 continuation requires a single interrupted archive and confirmed replay proof")
        deadline = _prepare_h2_resume(plan, Path(args.resume_h2_from), Path(args.replay_proof))
    _verify_source(plan)
    root.mkdir()
    plan_path = root / "plan.json"
    publish(plan_path, plan)
    try:
        summary = _run_stage(args.stage, plan_path, root, deadline)
    except Exception as error:
        publish(root / "failure.json", dict(error=type(error).__name__, reason=str(error),
                elapsed=time.perf_counter() - start))
        raise
    publish(root / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False))


def _continue_admission(plan, previous):
    """Keep the original clock when hardware admission never launched the worker."""
    previous = previous.resolve(strict=True)
    worker = previous / "work"
    original_path = previous / "plan.json"
    failure_path = previous / "failure.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    samples = (worker / "preflight.jsonl").read_text(encoding="utf-8").splitlines()
    stage = plan["stage"]
    if (stage not in {"q_only", "pareto_search_h1"} or original["stage"] != stage
            or original.get("admission_plan")
            or any(original[key] != plan[key] for key in ("uuid", "checkpoint", "pilot", "data_root", "exact_table"))
            or original["inputs"] != plan["inputs"]
            or failure["reason"] != "Local window did not get three consecutive quiet resource samples"
            or len(samples) != 30 or any(json.loads(row)["quiet_count"] >= 3 for row in samples)
            or any((worker / name).exists() for name in
                   ("worker.log", "runtime.json", "supervisor.json", "resources.jsonl", "scratch.json"))
            or not math.isclose(original["hard_deadline"] - original["started_at"], WINDOWS[stage])
            or plan["started_at"] < original["started_at"]):
        raise ValueError("Only the original Q-only or H1 admission with zero worker activity can continue")
    deadline = original["hard_deadline"]
    require_time(deadline, reserve=300. if stage == "pareto_search_h1" else 30.)
    plan.update(hard_deadline=deadline, started_at=original["started_at"])
    for key, path in (("admission_plan", original_path), ("admission_failure", failure_path),
                      ("admission_samples", worker / "preflight.jsonl")):
        plan[key] = str(path)
        plan["inputs"][key] = sha(path)
    return deadline


def _interrupted_h1_run(plan, previous):
    previous = previous.resolve(strict=True)
    work = previous / "work"
    plan_path = previous / "plan.json"
    supervisor_path = work / "supervisor.json"
    original = json.loads(plan_path.read_text(encoding="utf-8"))
    stopped = json.loads(supervisor_path.read_text(encoding="utf-8"))
    stage = "pareto_search_h1"
    context_tolerant = original.get("allow_background_gpu_contexts") is True
    expected_failure = ("RuntimeError('Resource observation gap exceeded two seconds')" if context_tolerant
                        else "RuntimeError('Insufficient GPU memory or unexpected GPU process')")
    if (plan["stage"] != stage or original["stage"] != stage or original.get("gpu_observer") == "nvml"
            or any(original[key] != plan[key] for key in
                   ("uuid", "checkpoint", "pilot", "data_root", "exact_table", "gpu_utilization_limit_pct"))
            or any(original["inputs"].get(key) != digest for key, digest in plan["inputs"].items())
            or stopped["status"] != "failed" or stopped["owned_gone"] is not True
            or stopped["failure"] != expected_failure
            or not math.isclose(original["hard_deadline"] - original["started_at"], WINDOWS[stage])
            or plan["started_at"] < original["started_at"]):
        raise ValueError("An H1 retry requires the original interrupted operating window and data")
    journals = sorted(work.glob("*-*/search.jsonl"))
    if len(journals) != 1:
        raise ValueError("Expected the interrupted first arm only")
    journal, = journals
    events = [json.loads(row) for row in journal.read_text(encoding="utf-8").splitlines()]
    charges = [row["attempt_id"] for row in events if row["event"] == "evaluation_started"]
    if not charges or charges != list(range(1, len(charges) + 1)):
        raise ValueError("The interrupted H1 journal must contain contiguous paid attempts")
    return original, len(charges), {"retry_plan": plan_path, "retry_supervisor": supervisor_path, "retry_journal": journal}


def _prepare_h1_retry(plan, previous):
    """Spend the rest of the original H1 window on four equally bounded searches."""
    from fedcore.experiments.heterogeneous_search_comparison import PAID_ATTEMPTS, POPULATION, SEEDS

    original, paid, evidence = _interrupted_h1_run(plan, previous)
    history = [(original, paid)]
    parent = original
    for label in ("earlier_", "earliest_"):
        if "retry_plan" not in parent:
            break
        if plan.get("allow_background_gpu_contexts") is not True:
            raise ValueError("An additional H1 continuation requires the background context policy")
        ancestor, charged, ancestor_evidence = _interrupted_h1_run(plan, Path(parent["retry_plan"]).parent)
        if (parent["hard_deadline"] != ancestor["hard_deadline"]
                or parent["started_at"] != ancestor["started_at"]
                or any(Path(parent[key]) != path or parent["inputs"].get(key) != sha(path)
                       for key, path in ancestor_evidence.items())):
            raise ValueError("Interrupted H1 launches must preserve their sealed charges and deadline")
        history.append((ancestor, charged))
        evidence.update({label + key: path for key, path in ancestor_evidence.items()})
        parent = ancestor

    paid = 0
    arm_count = 2 * len(SEEDS)
    for run, charges in reversed(history):
        if paid == 0:
            if "retry_plan" in run or charges != 2:
                raise ValueError("The first H1 retry requires exactly two prior paid attempts")
        elif (run["prior_paid_attempts"] != paid
              or run["paid_attempts_per_arm"] != (arm_count * PAID_ATTEMPTS - paid) // arm_count
              or charges > run["paid_attempts_per_arm"]):
            raise ValueError("Interrupted H1 launches must preserve their sealed charges and deadline")
        paid += charges
    deadline = original["hard_deadline"]
    require_time(deadline, reserve=300.)
    per_arm = (arm_count * PAID_ATTEMPTS - paid) // arm_count
    if per_arm <= POPULATION:
        raise ValueError("The remaining H1 budget must fund variation after the common start")
    plan.update(hard_deadline=deadline, started_at=original["started_at"], prior_paid_attempts=paid,
                paid_attempts_per_arm=per_arm)
    for key, path in evidence.items():
        plan[key] = str(path)
        plan["inputs"][key] = sha(path)
    return deadline


def _prepare_h2_retry(plan, previous):
    """Preserve the interrupted panel's costs and close a fresh equal-budget panel."""
    from fedcore.algorithm.heterogeneous.policy import SearchArm
    from fedcore.experiments.heterogeneous_search_comparison import PAID_ATTEMPTS, SEEDS

    previous = previous.resolve(strict=True)
    work = previous / "work"
    sources = {"retry_plan": previous / "plan.json", "retry_supervisor": work / "supervisor.json",
               "retry_journal": work / f"{SEEDS[0]}-E0" / "search.jsonl"}
    original = json.loads(sources["retry_plan"].read_text(encoding="utf-8"))
    supervisor = json.loads(sources["retry_supervisor"].read_text(encoding="utf-8"))
    stage = "pareto_search_h2"
    identity = ("uuid", "checkpoint", "pilot", "data_root", "exact_table", "gpu_utilization_limit_pct",
                "allow_background_gpu_contexts", "gpu_observer", "inputs")
    if (plan["stage"] != stage or original["stage"] != stage or "retry_plan" in original
            or any(plan[key] != original[key] for key in identity)
            or supervisor["status"] != "failed" or supervisor["owned_gone"] is not True
            or supervisor["failure"] != "RuntimeError('Resource observation gap exceeded two seconds')"
            or supervisor["observation_gap_seconds"] <= 2.
            or not math.isclose(original["hard_deadline"] - original["started_at"], WINDOWS[stage])
            or plan["started_at"] < original["started_at"]
            or list(work.glob("*-*/search.jsonl")) != [sources["retry_journal"]]):
        raise ValueError("The H2 retry needs the original interrupted first arm, deadline and hardware policy")
    events = [json.loads(line) for line in sources["retry_journal"].read_text(encoding="utf-8").splitlines()]
    charges, terminal = ([item["attempt_id"] for item in events if item["event"] == event]
                         for event in ("evaluation_started", "evaluated"))
    if charges != list(range(1, 24)) or terminal != list(range(1, 23)):
        raise ValueError("The authorized H2 retry requires exactly 23 prior charges and 22 terminal rows")
    deadline = original["hard_deadline"]
    require_time(deadline, reserve=300.)
    arms = len(SEEDS) * len(SearchArm)
    per_arm = (arms * PAID_ATTEMPTS - len(charges)) // arms
    plan.update(hard_deadline=deadline, started_at=original["started_at"], prior_paid_attempts=len(charges),
                paid_attempts_per_arm=per_arm)
    for key, path in sources.items():
        plan[key] = str(path)
        plan["inputs"][key] = sha(path)
    return deadline


def _prepare_h2_resume(plan, archive, proof_path):
    from fedcore.experiments.heterogeneous_h2_resume import ARM_PAID, LIMIT, PREVIOUS_PAID, H2Replay

    replay = H2Replay(archive)
    original = replay.launch
    stage = "pareto_search_h2"
    proof_path = proof_path.resolve(strict=True)
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    identity = ("uuid", "checkpoint", "pilot", "data_root", "exact_table", "gpu_utilization_limit_pct",
                "allow_background_gpu_contexts", "gpu_observer")
    if (plan["stage"] != stage or any(plan[key] != original[key] for key in identity)
            or any(original["inputs"].get(key) != digest for key, digest in plan["inputs"].items())
            or proof["archive"] != replay.archive_identity() or proof["source_files"] != plan["source_files"]
            or not math.isclose(original["hard_deadline"] - original["started_at"], WINDOWS[stage])
            or plan["started_at"] < original["started_at"]):
        raise ValueError("The H2 resume differs from its verified prefix, resources or original clock")
    sources = {key: Path(original[key]) for key in ("retry_plan", "retry_supervisor", "retry_journal")}
    if any(sha(path) != original["inputs"][key] for key, path in sources.items()):
        raise ValueError("The first interrupted H2 window changed after the retry")
    deadline = original["hard_deadline"]
    require_time(deadline, reserve=300.)
    plan.update(hard_deadline=deadline, started_at=original["started_at"], prior_paid_attempts=PREVIOUS_PAID,
                paid_attempts_per_arm=LIMIT, previously_charged_in_resumed_arm=ARM_PAID)
    work = replay.root / "work"
    sources.update(resume_source_plan=replay.root / "plan.json", resume_supervisor=work / "supervisor.json",
                   resume_journal=replay.journal, resume_marker=replay.request_path, resume_proof=proof_path)
    for key, path in sources.items():
        plan[key] = str(path)
        plan["inputs"][key] = sha(path)
    return deadline


def _run_stage(stage, plan_path, root, deadline):
    if stage not in TIMING_STAGES:
        result = _run_child(plan_path, root / "work", deadline=deadline)
        return {k: result[k] for k in ("status", "gate") if k in result}
    from fedcore.experiments.heterogeneous_local_timing import interval_report
    rows = []
    for window in (1, 2):
        if window == 2:
            require_time(deadline, reserve=65.)
            time.sleep(60.)
        for batch in ((1, 128) if window == 1 else (128, 1)):
            rows.append(_run_child(plan_path, root / f"w{window}-b{batch}", deadline=deadline,
                                   batch=batch, window=window))
    return dict(stage=stage, by_batch_metric=interval_report(rows), sessions=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=WINDOWS)
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    for name in ("uuid", "output", "checkpoint", "data-root", "pilot", "search", "noise", "job", "exact-table"):
        parser.add_argument("--" + name)
    parser.add_argument("--resume-pilot-from")
    parser.add_argument("--continue-admission-from")
    parser.add_argument("--retry-h1-from")
    parser.add_argument("--retry-h2-from")
    parser.add_argument("--resume-h2-from")
    parser.add_argument("--replay-proof")
    parser.add_argument("--ignore-gpu-utilization", action="store_true",
                        help="Remove the GPU utilization cap for recovery and search admission")
    parser.add_argument("--allow-background-gpu-contexts", action="store_true",
                        help="Allow new desktop GPU contexts in H1/H2 while guarding active compute and VRAM")
    parser.add_argument("--q-only-seconds", type=int, help="Shorter bound for a new Q-only window")
    for name in ("batch", "window"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        launch(args)


if __name__ == "__main__":
    main()
