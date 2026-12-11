"""Reconcile file evidence for the M/S-only packet without importing Torch."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bitwise_records(directory, streams, read_json):
    """The historical file comparator is value-exact; hashes also check signed zero."""
    saved = {}
    for stream in streams:
        if "tensor_artifacts" not in stream:
            continue
        for row in read_json(directory / stream["tensor_artifacts"]["index_file"])["records"]:
            if row["status"] != "finite":
                continue
            identity = row["solution_id"]
            digests = (row["logits"]["raw_sha256"], {
                scope: {name: value["raw_sha256"] for name, value in operator.items()}
                for scope, operator in row["operators"].items()})
            require(saved.setdefault(identity, digests) == digests,
                    f"Saved C0/C1 logits or reconstructed operators differ bitwise: {identity}")
    return len(saved)


def audit(output, protocol, ledger, helpers, *, deadline):
    started = time.perf_counter()
    expected = helpers["frozen_budget"]()
    require(expected["matrix_requests"] == 4301 and expected["matrix_svd"] == 3535
            and expected["mlp_admission"] == 39 and expected["mlp_reuse"] == 1467,
            "Independent budget derivation differs")
    signed = dict(protocol)
    digest = signed.pop("protocol_sha256")
    require(hashlib.sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest() == digest,
            "Protocol self hash differs")
    read_json, read_log = helpers["read_json"], helpers["read_jsonl"]
    schedule = read_json(output / "schedule.json")
    require(schedule == protocol["schedule"]
            and Counter(row["kind"] for row in schedule) == dict(
                statistics_admission=3, matrix_admission=1, matrix=5, statistics_streams=3),
            "Frozen twelve-worker M/S schedule differs")
    require(protocol["matrix_schedule"] == [
        row for session, n in helpers["MATRIX_SESSIONS"] for row in helpers["frozen_matrix_streams"](session, n)],
        "Matrix grid differs from the independent schedule")
    require(read_json(output / "metadata-tapes.json") == protocol["metadata_tapes"], "Frozen MLP tape differs")
    for prohibited in ("training-updates.jsonl", "test-attempts.jsonl", "search-trace.jsonl"):
        require(not any(output.rglob(prohibited)), f"Unauthorized artifact exists: {prohibited}")
    mlp, matrix = (read_log(output / f"{family}-attempts.jsonl") for family in ("mlp", "matrix"))
    counts = (helpers["budget_ledger"](mlp, number_key="attempt", cap=1506),
              helpers["budget_ledger"](matrix, number_key="global_attempt", cap=4350))
    require(len(mlp) == ledger["mlp_attempts"] and len(matrix) == ledger["matrix_attempts"],
            "Runtime summary and append-only charge counts differ")
    job_rows = ledger["jobs"]
    require([row["job"] for row in job_rows] == [job["job"] for job in schedule[:len(job_rows)]],
            "Executed workers do not match the frozen serial schedule")
    charges = {}
    for row in mlp + matrix:
        charges.setdefault(row["job"], []).append(row)
    require(not set(charges).difference(row["job"] for row in job_rows),
            "Charge belongs to a worker absent from the terminal ledger")

    resources, streams, statistics, forwards = [], [], [], []
    monitored = set()
    completed = {"mlp": set(), "matrix": set()}
    svd = {"mlp": Counter(started=0, completed=0), "matrix": Counter(started=0, completed=0)}
    for spec, resource in zip(schedule, job_rows):
        require(time.perf_counter() < deadline, "File audit deadline exhausted")
        name = spec["job"]
        directory = output / "jobs" / name
        family = "matrix" if spec["kind"].startswith("matrix") else "mlp"
        rows = charges.get(name, [])
        if resource["status"] == "not_started":
            require(not rows, f"Nonstarted worker charged actions: {name}")
            continue
        job = read_json(directory / "job.json")
        require(read_json(directory / "resources.json") == resource
                and all(job[key] == value for key, value in spec.items())
                and job["protocol_sha256"] == digest and resource["charged_actions"] == len(rows),
                f"Executed worker identity or charges differ: {name}")
        require(all(protocol["package_started_at"] <= entry["started_at"] < job["admission_deadline"]
                    for entry in rows), f"Charge is outside the frozen admission window: {name}")
        success = resource["status"] == "succeeded"
        if success or resource["status"] == "partial":
            observation = helpers["resource_audit"](directory, resource)
            require(resource["remaining_active_processes"] == 0,
                    f"Worker cleanup lacks terminal OS evidence: {name}")
            if observation["complete"]:
                monitored.add(name)
        else:
            observation = dict(complete=False, interval=[resource["resources"][key]
                               for key in ("started_at", "completed_at")], stop=resource["stop"],
                               descendants_closed=resource["descendants_closed"])
        resources.append(dict(job=name, **observation))
        if resource.get("svd_telemetry") and "started" in resource["svd_telemetry"]:
            info = resource["svd_telemetry"]
            require(info["completed"] <= info["started"], f"Invalid SVD telemetry: {name}")
            svd[family].update({field: info[field] for field in ("started", "completed")})
        result = read_json(directory / "result.json") if (directory / "result.json").is_file() else {}
        if family == "matrix":
            events = read_log(directory / "matrix-events.jsonl")
            for event in events:
                index = event["global_attempt"]
                require(0 < index <= len(matrix) and index not in completed["matrix"]
                        and matrix[index-1]["job"] == name and event["session_id"] == job["session_id"],
                        f"Duplicate or misattributed completed matrix request: {name}")
                require(event["observed_svd_starts"] == int(event["word"] == "LD" or event["arm"] == "B"),
                        f"Matrix SVD count does not match arm/request: {name}")
                duration = event["completed_at"] - matrix[index-1]["started_at"]
                require(0 <= duration <= 20, f"Matrix request exceeded 20 seconds: {name}/{index}")
                completed["matrix"].add(index)
            saved_streams = read_log(directory / "matrix-streams.jsonl")
            if spec["kind"] == "matrix":
                planned = helpers["frozen_matrix_streams"](name, job["n"])
                require(len(saved_streams) <= len(planned) and (not success or len(saved_streams) == len(planned)),
                        f"Unexpected matrix stream count: {name}")
                for saved, frozen in zip(saved_streams, planned):
                    require(all(saved[key] == value for key, value in frozen.items()), f"Matrix stream order differs: {name}")
                    entries = [row for row in events if row["stream_id"] == saved["stream_id"]]
                    order = list(range(8))
                    random.Random(saved["tape_seed"]).shuffle(order)
                    tape = [(index, "LL" if index < saved["invalid_count"] else "LD") for index in order]
                    require(saved["request_count"] == len(entries) == 8
                            and [(row["tape_id"], row["word"]) for row in entries] == tape,
                            f"Matrix request tape differs: {name}")
                    helpers["close_number"](saved["primary_seconds"], math.fsum(row["call_seconds"] for row in entries),
                                            f"Matrix primary time {name}")
            streams.extend(saved_streams)
        else:
            require(all(row["protocol_sha256"] == digest and row["purpose"] in
                        ("source_baseline_validation", "full_validation") for row in rows),
                    f"Unauthorized MLP charge: {name}")
            forward = helpers["forward_audit"](directory, complete_worker=success, strict_completed=success)
            forwards.append(dict(job=name, **forward))
            baselines = read_log(directory / "baseline-events.jsonl")
            evaluations = result.get("evaluations", [])
            for event in baselines + evaluations:
                index = event["global_attempt"]
                require(0 < index <= len(mlp) and index not in completed["mlp"] and mlp[index-1]["job"] == name,
                        f"Duplicate or misattributed completed MLP action: {name}")
                if event.get("completed_at") is not None:
                    end = event.get("outer_completed_at", event["completed_at"])
                    require(0 <= end - mlp[index-1]["started_at"] <= 20,
                            f"MLP request exceeded 20 seconds: {name}/{index}")
                completed["mlp"].add(index)
            if (directory / "statistics-streams.json").is_file():
                detail = helpers["audit_saved_statistics_job"](directory)
                tape = read_json(directory / "statistics-tape.json")
                admitted = spec["kind"] == "statistics_admission"
                expected_ids = protocol["metadata_tapes"]["admission_ids" if admitted else "statistics_ids"]
                require(tape["solution_ids"] == expected_ids, f"MLP candidate tape differs: {name}")
                if not admitted:
                    require(tape["schedule"] == protocol["statistics_schedule"], f"MLP stream order differs: {name}")
                source_manifest = read_json(directory / "source-manifest.json")
                source = Path(protocol["source_root"]) / str(job["split_seed"])
                require(source_manifest == read_json(source / "manifest.json"),
                        f"Reloaded M0 provenance differs: {name}")
                require(read_json(directory / "validation-labels.json")["manifest"]
                        == read_json(source / "roles.json")["roles"]["validation"]["manifest"],
                        f"Saved comparison labels differ from sealed validation provenance: {name}")
                require(all(event["metrics"] == source_manifest["baseline_validation"] for event in baselines),
                        f"Baseline validation differs from the sealed result: {name}")
                saved_streams = read_json(directory / "statistics-streams.json")
                checked_ids = bitwise_records(directory, saved_streams, read_json)
                if success:
                    require(checked_ids == len(expected_ids) and detail["candidates"] == (12 if admitted else 488),
                            f"Incomplete bitwise comparison evidence: {name}")
                counts_by_arm = {}
                for arm in ("C0", "C1"):
                    arm_events = [phase for row in evaluations if row.get("arm") == arm
                                  for phase in row.get("phases", [])
                                  if phase["phase"] in ("observe", "afm_whole_profile")
                                  and phase.get("state") == "completed"]
                    counts_by_arm[arm] = dict(observations=sum(p["phase"] == "observe" for p in arm_events),
                        actual_observe_forwards=sum(p.get("observe_forward_calls", 0) for p in arm_events),
                        actual_cache_hits=sum(p.get("cache_hit") is True for p in arm_events),
                        afm_profile_calls=sum(p["phase"] == "afm_whole_profile" for p in arm_events))
                statistics.append(dict(job=name, split_seed=job["split_seed"], kind=job["kind"],
                    verified_bitwise_candidate_ids=checked_ids, **detail, counts_by_arm=counts_by_arm,
                    timing=helpers["statistics_gates"](saved_streams, name in monitored)))
            elif success:
                raise ValueError(f"Successful MLP worker has no numerical evidence: {name}")
    require(all(left["interval"][1] <= right["interval"][0] for left, right in zip(resources, resources[1:])),
            "Numerical worker lifetimes overlapped")
    if ledger.get("computation_status") == "succeeded":
        require(len(resources) == 12 and len(mlp) == len(completed["mlp"]) == 1506
                and len(matrix) == len(completed["matrix"]) == 4301
                and svd["matrix"]["started"] == svd["matrix"]["completed"] == 3535,
                "Complete package disagrees with exact action/SVD counts")
    matrix_summary = helpers["matrix_summary"](streams, monitored_sessions=monitored)
    repeatability = []
    for size in (512, 1024):
        for invalid in helpers["INVALID_COUNTS"]:
            for arm in "AC":
                selected = [row for row in matrix_summary if (row["n"], row["invalid_count"], row["arm"])
                            == (size, invalid, arm)]
                repeatability.append(dict(n=size, invalid_count=invalid, arm=arm, repeatable_win=
                    len(selected) == 2 and all(row["observed_win"] for row in selected)))
    require(time.perf_counter() <= deadline, "File audit deadline exhausted")
    return dict(schema="issue99-december-ms-audit-v1", status="passed", protocol_sha256=digest,
                counts=dict(mlp=len(mlp), matrix=len(matrix)), mlp_ledger=counts[0], matrix_ledger=counts[1],
                incomplete_actions=dict(mlp=len(mlp)-len(completed["mlp"]), matrix=len(matrix)-len(completed["matrix"])),
                resources=resources, actual_svd=svd, forward_counts=forwards, matrix_summary=matrix_summary,
                matrix_repeatability=repeatability, statistics=statistics, seconds=time.perf_counter()-started)
