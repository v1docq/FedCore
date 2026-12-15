"""Run the December 2026 Windows M+S packet with its own clock and receipts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys
import time
import traceback

from .compression_search_cpu_observation import RAM_FLOOR, RSS_LIMIT, observe, supported_environment
from .compression_search_local2 import _telemetry, count_lines, read_json, source_hashes, write_json
from .compression_search_local3 import MODULE, PLAN, REPO, sha, source_witnesses
from .compression_search_local3_matrix import session_schedule
from .compression_search_local3_protocol import RESOURCE_MAX_GAP, metadata_tapes, schedule
from .compression_search_local3_worker import statistics_schedule
from .compression_search_local_ms_audit import audit

PUBLISHED_INVENTORY_SHA256 = "5e15e0dc4619f8c033ec73bec206b30e0f204cb7924d2a8be2fe054334a74586"
AUDITOR_SHA256 = "5a6442cc15be711c0bad3e2f5b399e5690156a5a8f102338f8c046ac6e1bfe7a"
PACKAGE_SECONDS = 5400
CLEANUP_SECONDS = 4
MATRIX_LIMIT = 4350
MLP_LIMIT = 1506
PLANNED_MATRIX = 4301
PLANNED_MATRIX_SVD = 3535
STAGES = {"prepare": 300, "matrix": 2520, "statistics": 1080}
ACTIONS_PER_WORKER = {"statistics_admission": 13, "statistics_streams": 489,
                      "matrix_admission": 21, "matrix": 856}


def ms_schedule():
    """Reuse the frozen M and S schedules with twelve serial workers."""
    return tuple(row for row in schedule() if row["stage"] in STAGES)


def get_auditor(path):
    if sha(path) != AUDITOR_SHA256:
        raise ValueError("The historical independent audit functions differ from their sealed copy")
    return runpy.run_path(str(path))


def check_observation(path, environment):
    receipt = read_json(path)
    names = ["venv_child_rss", "normal_nested_exit", "monitor_failure_cleanup"]
    cases = receipt["cases"]
    if (receipt["schema"] != "issue99-windows-observation-v1" or receipt["status"] != "passed"
            or receipt["environment"] != environment or [case["name"] for case in cases] != names
            or receipt["seconds"] > 1200):
        raise ValueError("A passed stage-2 witness from this Windows observer/environment is required")
    for index, case in enumerate(cases):
        directory = path.parent / case["name"]
        if (case != read_json(directory / "observation.json") or not case["passed"]
                or not case["captured_real_venv_python_rss"] or not case["descendants_closed"]
                or case["remaining_active_processes"] != 0
                or (index < 2 and (not case["coverage"]["complete"] or case["returncode"] != 0))
                or (index == 1 and (not case["captured_nested_rss"] or not case["saw_exit_between_samples"]))
                or (index == 2 and (case["stop"] != "resource_monitor_failed" or not case["terminated_by_observer"]))):
            raise ValueError(f"Failed stage-2 evidence for {case['name']}")
    return {str(item): sha(item) for item in [path, *(path.parent / name / file for name in names
            for file in ("observation.json", "resources.jsonl"))]}


def protocol_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def checkout_revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True, timeout=5).strip()


def require_launch_revision(expected):
    if re.fullmatch(r"[a-f0-9]{40}", expected) is None:
        raise ValueError("An approved full source commit SHA is required")
    actual = checkout_revision()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"],
                                    cwd=REPO, text=True, timeout=10)
    if actual != expected or dirty.strip():
        raise ValueError(f"Clean source checkout must match the approved revision {expected}")
    return actual


def verify_frozen(protocol):
    if checkout_revision() != protocol["git_revision"]:
        raise ValueError("Frozen checkout revision changed")
    if source_hashes() != protocol["source_files"]:
        raise ValueError("Frozen executed source changed")
    for name, digest in protocol["pinned_files"].items():
        if sha(name) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    for root_name, hashes_name in (("source_root", "expected_source_files"),
                                   ("matrix_source_root", "expected_matrix_files")):
        for relative, digest in protocol[hashes_name].items():
            if sha(Path(protocol[root_name]) / relative) != digest:
                raise ValueError(f"Frozen historical source changed: {relative}")


def build_protocol(started, source, matrix, observation, approved_plan, auditor, *,
                   source_revision, published_inventory):
    import psutil

    git_revision = require_launch_revision(source_revision)
    if sha(published_inventory) != PUBLISHED_INVENTORY_SHA256:
        raise ValueError("Local-2 inventory differs from the original published Git blob")
    source_protocol = source.parent / "protocol.json"
    source_bytes = source_protocol.read_bytes()
    source_digest = hashlib.sha256(source_bytes).hexdigest()
    published_digests = {row["path"]: row["sha256"] for row in read_json(published_inventory)}
    if published_digests.get("protocol.json") != source_digest:
        raise ValueError("Published local-2 protocol differs from its archived digest")
    source_env = json.loads(source_bytes)["environment"]
    environment = supported_environment()
    observation_files = check_observation(observation, environment)
    # Editable installs can expose identical metadata twice in the original
    # checkout. The executed FedCore source has a separate file-by-file seal.
    packages = sorted({(dist.metadata["Name"], dist.version) for dist in importlib.metadata.distributions()})
    if packages != sorted({tuple(row) for row in source_env["packages"]}):
        raise ValueError("Installed dependency inventory differs from the sealed local-2 environment")
    if approved_plan.name != "План локальных экспериментов FedCore — 2026-12-02.md":
        raise ValueError("Select the approved December 2 local plan")
    input_files, matrix_files = source_witnesses(source, matrix, published_inventory=published_inventory)
    files = source_hashes()
    jobs = ms_schedule()
    get_auditor(auditor)
    data = dict(schema="issue99-december-ms-v1", package_started_at=started,
                utc=datetime.now(timezone.utc).isoformat(), git_revision=git_revision,
                approved_plan=str(approved_plan), approved_plan_sha256=sha(approved_plan),
                historical_protocol_path=str(PLAN), historical_protocol_sha256=sha(PLAN),
                observation_receipt=str(observation), independent_auditor=str(auditor),
                pinned_files={**observation_files, str(approved_plan): sha(approved_plan),
                    str(PLAN): sha(PLAN), str(published_inventory): PUBLISHED_INVENTORY_SHA256,
                    str(auditor): AUDITOR_SHA256, str(source_protocol): source_digest},
                source_files=files, source_normalization="LF-normalized Python source bytes",
                source_sha256=protocol_digest(files),
                source_root=str(source), matrix_source_root=str(matrix),
                expected_source_files=input_files, expected_matrix_files=matrix_files,
                metadata_tapes=metadata_tapes(), schedule=list(jobs), stage_seconds=STAGES,
                matrix_schedule=[row for job in jobs if job["kind"] == "matrix"
                                 for row in session_schedule(job["n"], job["session_id"])],
                statistics_schedule=list(statistics_schedule()),
                limits=dict(seconds=PACKAGE_SECONDS, matrix_requests=MATRIX_LIMIT,
                            mlp_actions=MLP_LIMIT, planned_matrix=PLANNED_MATRIX,
                            planned_matrix_svd=PLANNED_MATRIX_SVD, planned_mlp=MLP_LIMIT,
                            workers=12, training_updates=0, test_evaluations=0, numerical_threads=2,
                            matrix_request_peak_bytes=1024**3, tree_rss_bytes=RSS_LIMIT,
                            available_ram_bytes=RAM_FLOOR, resource_max_gap_seconds=RESOURCE_MAX_GAP,
                            store_bytes=8*1024**2, request_seconds=20,
                            transition_and_close_seconds=1500),
                environment=dict(**environment, platform=platform.platform(), processor=platform.processor(),
                                 logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
                                 packages=packages))
    data["protocol_sha256"] = protocol_digest(data)
    return data


def run_job(output, job, protocol, deadline):
    verify_frozen(protocol)
    family = "matrix" if job["kind"].startswith("matrix") else "mlp"
    limit = MATRIX_LIMIT if family == "matrix" else MLP_LIMIT
    used = count_lines(output / f"{family}-attempts.jsonl")
    started = time.perf_counter()
    hard = min(started + job["hard_seconds"], deadline)
    work = hard - CLEANUP_SECONDS
    if started >= work or used + ACTIONS_PER_WORKER[job["kind"]] > limit:
        return dict(job=job["job"], kind=job["kind"], status="not_started", stop="admission_limit")
    directory = output / "jobs" / job["job"]
    directory.mkdir(exist_ok=False)
    admission = min(work, hard - 20) if job["kind"] in ("matrix", "statistics_streams") else work
    payload = dict(job, output=str(output), directory=str(directory), repo=str(REPO),
                   source_root=protocol["source_root"], matrix_source_root=protocol["matrix_source_root"],
                   expected_source_files=protocol["expected_source_files"], expected_tapes=protocol["metadata_tapes"],
                   worker_started_at=started, admission_deadline=admission, hard_deadline=hard,
                   package_deadline=protocol["package_started_at"] + PACKAGE_SECONDS,
                   compute_admission_deadline=admission, protocol_sha256=protocol["protocol_sha256"],
                   source_sha256=protocol["source_sha256"], mlp_attempt_limit=MLP_LIMIT)
    if job["kind"] == "matrix":
        payload["request_admission_deadline"] = admission
    write_json(directory / "job.json", payload)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONUTF8="1", PYTHONHASHSEED="0",
               TEMP=str(output / "tmp"), TMP=str(output / "tmp"))
    record = observe(directory, [sys.executable, "-m", MODULE, "--worker", str(directory / "job.json")],
                     env=env, started=started, work_deadline=work, hard_deadline=hard)
    result_path = directory / "result.json"
    result = read_json(result_path) if result_path.is_file() else {}
    charged = count_lines(output / f"{family}-attempts.jsonl") - used
    if not record["descendants_closed"] or record["error"] or record["stop"] in (
            "rss_limit", "ram_reserve", "descendant_survived_worker"):
        status = "failed"
    elif record["stop"] in ("hard_deadline", "request_hard_deadline") or result.get("status") == "partial" or result.get("partial"):
        status = "partial"
    elif record["returncode"] == 0 and result.get("status") == "succeeded" and charged == ACTIONS_PER_WORKER[job["kind"]]:
        status = "succeeded"
    else:
        status = "failed"
    record.update(job=job["job"], kind=job["kind"], session_id=job.get("session_id"), status=status,
                  result_path=str(result_path), charged_actions=charged, svd_telemetry=_telemetry(directory),
                  error=record["error"] or (None if status == "succeeded" else result.get("error", "Worker incomplete")))
    write_json(directory / "resources.json", record)
    return record


def run_package(output, source, matrix, observation, approved_plan, auditor, *,
                source_revision, published_inventory):
    started = time.perf_counter()
    deadline = started + PACKAGE_SECONDS
    output.mkdir(exist_ok=False, parents=True)
    (output / "jobs").mkdir()
    (output / "tmp").mkdir()
    ledger = dict(status="preparing", jobs=[], stages=[], started_at=started, stop_reason=None)

    def save():
        ledger.update(elapsed_seconds=time.perf_counter()-started,
                      mlp_attempts=count_lines(output / "mlp-attempts.jsonl"),
                      matrix_attempts=count_lines(output / "matrix-attempts.jsonl"))
        write_json(output / "resource-ledger.json", ledger)

    try:
        protocol = build_protocol(started, source, matrix, observation, approved_plan, auditor,
                                  source_revision=source_revision, published_inventory=published_inventory)
        verify_frozen(protocol)
        write_json(output / "protocol.json", protocol)
        write_json(output / "schedule.json", protocol["schedule"])
        write_json(output / "metadata-tapes.json", protocol["metadata_tapes"])
        ledger["status"] = "running"
        save()
        for name, seconds in STAGES.items():
            stage_start = time.perf_counter()
            stage_deadline = min(stage_start + seconds, deadline - 300)
            stage = dict(stage=name, started_at=stage_start, deadline=stage_deadline, jobs=[])
            ledger["stages"].append(stage)
            for job in (row for row in protocol["schedule"] if row["stage"] == name):
                job_deadline = stage_deadline - 120 if job["kind"] == "matrix" else stage_deadline
                row = run_job(output, job, protocol, job_deadline)
                ledger["jobs"].append(row)
                stage["jobs"].append(row["job"])
                save()
                print(json.dumps(dict(job=row["job"], status=row["status"], elapsed=ledger["elapsed_seconds"],
                                      mlp=ledger["mlp_attempts"], matrix=ledger["matrix_attempts"])), flush=True)
                if row["status"] == "failed":
                    raise RuntimeError(f"{row['job']}: {row.get('stop') or row['error']}")
                if job["kind"].endswith("_admission") and row["status"] != "succeeded":
                    raise TimeoutError(f"{row['job']}: required correctness admission incomplete")
            stage["completed_at"] = time.perf_counter()
            save()
        complete = len(ledger["jobs"]) == 12 and all(row["status"] == "succeeded" for row in ledger["jobs"])
        ledger["computation_status"] = "succeeded" if complete else "partial"
        ledger["status"] = "auditing"
        save()
    except BaseException as error:
        ledger.update(status="partial" if isinstance(error, TimeoutError) else "stopped",
                      stop_reason=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        save()
    if (output / "protocol.json").is_file():
        try:
            verify_frozen(protocol)
            evidence = audit(output, protocol, ledger, get_auditor(auditor), deadline=deadline)
            write_json(output / "independent-audit.json", evidence)
            ledger["independent_audit_sha256"] = sha(output / "independent-audit.json")
            if ledger["status"] == "auditing":
                ledger["status"] = ledger["computation_status"]
            if time.perf_counter() > deadline:
                ledger.update(status="partial", stop_reason="File audit or finalization exceeded the package clock")
        except Exception as error:
            write_json(output / "independent-audit.json", dict(status="failed", error=f"{type(error).__name__}: {error}"))
            if ledger["status"] == "auditing":
                ledger.update(status="stopped", stop_reason=f"File audit failed: {error}")
    save()
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("output", "source-root", "matrix-source-root", "observation", "approved-plan", "independent-auditor")
    for name in names:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-revision", required=True, help="Approved full SHA of the clean executable checkout")
    parser.add_argument("--published-inventory", type=Path, required=True,
                        help="Exact published local-2 artifact-manifest.json (see LOCAL_EXECUTION.md)")
    args = parser.parse_args()
    ledger = run_package(*(getattr(args, name.replace("-", "_")).resolve() for name in names),
                         source_revision=args.source_revision, published_inventory=args.published_inventory.resolve())
    print(json.dumps({key: ledger[key] for key in ("status", "elapsed_seconds", "mlp_attempts",
                                                  "matrix_attempts", "stop_reason")}), flush=True)
    return 0 if ledger["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
