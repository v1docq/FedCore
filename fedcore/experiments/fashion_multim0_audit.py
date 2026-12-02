"""Read completed multi-M0 Fashion journals using the standard library only."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import time

from .fashion_comparison_plan import ComparisonPlan

MODE_KEYS = ("svd_only__random", "svd_only__evo", "heterogeneous__random", "heterogeneous__evo")
CONTRASTS = ((MODE_KEYS[0], MODE_KEYS[1]), (MODE_KEYS[2], MODE_KEYS[3]),
             (MODE_KEYS[0], MODE_KEYS[2]), (MODE_KEYS[1], MODE_KEYS[3]))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_log(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def selection_key(candidate, role):
    return (candidate[role]["cross_entropy"], candidate["artifact"]["physical_tensor_bytes"],
            candidate["canonical_solution_id"])


def trace_counts(trace, attempts):
    """Reconcile proposals, charge starts/completions and saved callback rows."""
    require(trace and trace[0]["event"] == "started", "Missing opening trace")
    require(trace[-1]["event"] == "stopped", "Missing terminal trace")
    by_event = {}
    for event in trace:
        by_event.setdefault(event["event"], []).append(event)
    starts = by_event.get("evaluation_started", [])
    ends = by_event.get("evaluated", [])
    proposals = by_event.get("proposal", [])
    caches = by_event.get("cache_observation", [])
    expected = list(range(1, len(attempts) + 1))
    for events in (starts, ends):
        require([event["charged_evaluations"] for event in events] == expected,
                "Trace charge numbers differ from the callback ledger")
        for event, attempt in zip(events, attempts):
            require(event["workflow_fingerprint"] == attempt["workflow_fingerprint"]
                    and event["canonical_solution_id"] == attempt["canonical_solution_id"],
                    "Trace charge identity differs from the callback ledger")
    require(len({event["attempt_id"] for event in starts}) == len(starts)
            and [event["attempt_id"] for event in starts] == [event["attempt_id"] for event in ends],
            "Duplicate, missing or reordered attempt completion")
    workflow_ids = [attempt["workflow_fingerprint"] for attempt in attempts]
    require(len(set(workflow_ids)) == len(workflow_ids), "Repeated charge for one workflow")
    proposal_ids = [p["canonical_solution_id"] for p in proposals]
    counts = dict(charged_evaluations=len(attempts), created_proposals=len(proposals),
                  cache_hits=sum(event["cache_hit"] for event in caches),
                  repeated_failures=sum(event["repeated_failure"] for event in caches),
                  component_reads=len(by_event.get("fitness_read", [])),
                  duplicate_proposals=len(proposal_ids) - len(set(proposal_ids)),
                  duplicate_charged_genotypes=len(attempts) - len({a["canonical_solution_id"] for a in attempts}),
                  failure_count=sum(a["status"] == "failed" for a in attempts),
                  late_evaluation_count=sum(not e["completed_within_deadline"] for e in ends))
    for key in ("charged_evaluations", "created_proposals", "cache_hits", "repeated_failures", "component_reads"):
        require(trace[-1][key] == counts[key], f"Terminal trace counter differs for {key}")
    return counts


def audit_job(model, job, guard, frozen, closed, manifest_digest, trained_digest, budget, dense):
    path = model / "jobs" / (job + ".json")
    job_result = read_json(path)
    require(job_result["job"] == job and job_result["manifest_sha256"] == manifest_digest
            and job_result["trained_sha256"] == trained_digest, "Search identity differs")
    require(frozen["result_sha256"] == file_hash(path) and frozen["status"] == job_result["status"]
            and frozen["artifact"] == job_result["artifact"], "Search differs from frozen selection")
    require(guard["status"] == "completed" and guard["returncode"] == 0, "Historical guard reported failure")
    space, algorithm_seed = job.split("__")
    algorithm, seed = algorithm_seed.split("_")
    stem = model / "jobs" / f"{algorithm}_{space}_{seed}"
    search = job_result["search"]
    details = read_json(stem.with_suffix(".search.json"))
    for field in ("search", "context", "initial_genotypes", "frozen_data_identity"):
        require(job_result[field] == details[field], f"Search sidecar differs for {field}")
    trace = read_log(stem.with_suffix(".trace.jsonl"))
    require(search["trace"] == trace, "Trace sidecar differs from embedded trace")
    attempts = read_log(stem.with_suffix(".attempts.jsonl"))
    require([{k: v for k, v in row.items() if k != "finite_archive_member"} for row in job_result["attempts"]]
            == attempts, "Charged-attempt sidecar differs from embedded attempts")
    counts = trace_counts(trace, attempts)
    for key, value in counts.items():
        if key in search:
            require(search[key] == value, f"Search summary counter differs for {key}")
    require(trace[0]["max_evaluations"] == 24 and trace[0]["max_proposals"] == 192,
            "Historical run did not use the frozen K/proposal limits")
    require(counts["charged_evaluations"] <= 24 and counts["created_proposals"] <= 192
            and counts["late_evaluation_count"] == 0 and search["wall_seconds"] <= 600,
            "Search exceeded its authorized budget")
    if search["stop_reason"] == "evaluation_budget":
        require(counts["charged_evaluations"] == 24, "Evaluation stop disagrees with K=24")
    for role in ("search_resources", "pick_resources"):
        require(job_result[role]["attempted_training_steps"] == job_result[role]["actual_training_steps"] == 0,
                "Training was charged during search or pick")
    archive = search["finite_archive"]
    accepted = {row["workflow_fingerprint"] for row in archive if row["quality_accepted"]}
    shortlist = sorted((row for row in job_result["attempts"] if row["workflow_fingerprint"] in accepted
                        and row["status"] == "succeeded"),
                       key=lambda row: selection_key(row, "search"))[:4]
    tried_pick_ids = [row["canonical_solution_id"] for row in job_result["pick_candidates"] + job_result["pick_failures"]]
    require(Counter(tried_pick_ids) == Counter(row["canonical_solution_id"] for row in shortlist),
            "Vpick inputs differ from the top four feasible archive entries")
    if shortlist:
        pick = read_json(stem.with_suffix(".pick.json"))
        require(pick["candidates"] == job_result["pick_candidates"] and pick["failures"] == job_result["pick_failures"],
                "Vpick sidecar differs from embedded results")
    picked = min(job_result["pick_candidates"], key=lambda row: selection_key(row, "pick"), default=None)
    require(job_result["selected"] == picked, "Finalist violates the frozen Vpick order")
    require((picked["artifact"] if picked else None) == frozen["artifact"], "Finalist artifact differs from lock")
    size = picked["artifact"]["physical_tensor_bytes"] if picked else None
    require(size is None or size <= budget, "Finalist exceeds physical tensor storage budget")
    test = closed if closed["status"] == "succeeded" else {}
    if test:
        require(picked and frozen["preflight"]["eligible"], "Scored test artifact lacks an eligible frozen finalist")
        accuracy = test["accuracy"]
        require(test["examples"] == 10000 and len(test["correct"]) == test["examples"]
                and math.isclose(sum(test["correct"]) / test["examples"], accuracy, abs_tol=1e-12),
                "Recorded test accuracy differs from saved correctness")
    failure_reasons = Counter(
        row["failure"].get("code", row["failure"].get("type", "unclassified"))
        for row in attempts if row["status"] == "failed")
    failure_reasons.update("infeasible" for row in attempts if row["status"] == "infeasible")
    return dict(status=job_result["status"], stop_reason=search["stop_reason"],
                **counts, failure_reasons=dict(failure_reasons),
                seconds_search=search["wall_seconds"], seconds_search_and_pick=job_result["full_search_and_pick_seconds"],
                seconds_guard=guard["wall_seconds"], peak_family_rss_bytes=guard["peak_family_rss_bytes"],
                pick_failures=job_result["pick_failures"], budget_bytes=budget, budget_slack_bytes=budget - size if picked else None,
                finalist_id=picked["canonical_solution_id"] if picked else None,
                finalist_sha256=frozen["artifact"]["sha256"] if picked else None,
                physical_tensor_bytes=size, tensor_bytes_over_dense=size / dense["bytes"] if picked else None,
                pick_accuracy=picked["pick"]["accuracy"] if picked else None,
                pick_ce=picked["pick"]["cross_entropy"] if picked else None,
                test_exploratory_status=closed["status"], test_exploratory_ce=test.get("cross_entropy"),
                test_exploratory_accuracy=test.get("accuracy"),
                test_exploratory_ce_vs_dense=test["cross_entropy"] - dense["ce"] if test else None,
                test_exploratory_accuracy_vs_dense=test["accuracy"] - dense["accuracy"] if test else None,
                finite_archive=[{k: item[k] for k in ("workflow_fingerprint", "quality", "cost", "quality_accepted")}
                                for item in archive]), job_result["initial_genotypes"]


def paired_summary(rows, plan):
    metrics = ("test_exploratory_ce", "test_exploratory_accuracy", "pick_ce", "pick_accuracy",
               "physical_tensor_bytes", "budget_slack_bytes", "charged_evaluations",
               "created_proposals", "failure_count", "duplicate_proposals", "seconds_search_and_pick",
               "peak_family_rss_bytes")
    index = {(row["model_seed"], row["search_seed"], row["mode"]): row for row in rows}
    result = []
    for base, compared in CONTRASTS:
        pairs = []
        per_model = {}
        for model in plan.model_seeds:
            block = []
            for seed in plan.search_seeds:
                first, second = (index[(model, seed, mode)] for mode in (base, compared))
                delta = {key: second[key] - first[key] if first[key] is not None and second[key] is not None
                         else None for key in metrics}
                delta["has_finalist"] = int(second["finalist_id"] is not None) - int(first["finalist_id"] is not None)
                block.append(dict(model_seed=model, search_seed=seed, **delta))
            pairs.extend(block)
            per_model[str(model)] = mean_metrics(block, (*metrics, "has_finalist"))
        across_models = {
            key: mean_metrics([v["means"] for v in per_model.values()], (key,))["means"][key]
            for key in (*metrics, "has_finalist")
        }
        result.append(dict(base=base, compared=compared, deltas="compared minus base",
                           pairs=pairs, per_m0=per_model, mean_of_m0_means=across_models))
    return result


def mean_metrics(rows, metrics):
    available = {key: [item[key] for item in rows if item[key] is not None] for key in metrics}
    return dict(means={key: mean(values) if values else None for key, values in available.items()},
                counts={key: len(values) for key, values in available.items()})


def audit(root):
    plan = ComparisonPlan()
    started = time.monotonic()
    completion = read_json(root / "QUEUE_COMPLETED.json")
    series = read_json(root / "SERIES.json")
    limits = read_json(root / "LIMITS.json")
    queue = read_log(root / "QUEUE.jsonl")
    locks = read_json(root / "GLOBAL_SELECTION_LOCK.json")
    require(completion["search_jobs"] == series["search_jobs"] == 60 and series["K"] == plan.evaluations,
            "Completion/series receipt is inconsistent")
    require(completion["deadline_unix"] == limits["deadline_unix"]
            and completion["completed_unix"] <= limits["deadline_unix"], "Queue exceeded its deadline")
    declared_jobs = plan.jobs()
    names = [f"search-{index:02d}-{j.model_seed}-{j.space}__{j.optimizer}_{j.search_seed}"
             for index, j in enumerate(declared_jobs)]
    searches = [entry["name"] for entry in queue if entry["name"].startswith("search-")]
    require(searches == names, "Queue order or cardinality differs from the frozen design")
    require(all(entry["status"] == "completed" for entry in queue), "Queue contains a noncompleted transition")
    stamps = {entry["name"]: entry["unix"] for entry in queue}
    require(len(stamps) == len(queue), "Queue contains duplicate entries")
    latest_freeze = max(stamps[f"{seed}-freeze"] for seed in plan.model_seeds)
    require(stamps[names[-1]] <= min(stamps[f"{seed}-freeze"] for seed in plan.model_seeds),
            "A finalist set was frozen before searches finished")
    contexts = {}
    model_evidence = []
    for seed in plan.model_seeds:
        model = root / f"m0-{seed}"
        manifest = read_json(model / "manifest.json")
        trained = read_json(model / "trained.json")
        frozen = read_json(model / "selection.lock.json")
        opening = read_json(model / "CLOSED_TEST_OPENED.json")
        closed = read_json(model / "closed_test.json")
        manifest_digest = manifest_hash(manifest)
        trained_digest = file_hash(model / "trained.json")
        selection_digest = file_hash(model / "selection.lock.json")
        require(manifest["model"]["seed"] == seed and manifest["search"]["evaluations"] == 24,
                f"M0 {seed} configuration differs")
        require(trained["manifest_sha256"] == frozen["manifest_sha256"] == closed["manifest_sha256"] == manifest_digest
                and frozen["trained_sha256"] == trained_digest, f"M0 {seed} provenance differs")
        require(frozen["prepared_sha256"] == file_hash(model / "prepared.json")
                and frozen["code_lock_sha256"] == file_hash(model / "code.lock.json"),
                f"M0 {seed} frozen metadata changed")
        require(opening["selection_sha256"] == closed["selection_sha256"] == locks[str(seed)] == selection_digest,
                f"M0 {seed} does not match the global selection lock")
        require(frozen["frozen_unix"] <= stamps[f"{seed}-freeze"] <= latest_freeze <= opening["opened_unix"]
                <= stamps[f"{seed}-test"], f"M0 {seed} final test was not after all freezes")
        frozen_jobs = {row["job"]: row for row in frozen["jobs"]}
        require(len(frozen_jobs) == len(frozen["jobs"]) and set(frozen_jobs) == set(manifest["jobs"]) == set(closed["jobs"]),
                f"M0 {seed} frozen jobs and test outcomes differ")
        for name in frozen_jobs.keys() - {f"{j.space}__{j.optimizer}_{j.search_seed}" for j in declared_jobs
                                          if j.model_seed == seed}:
            require(frozen_jobs[name]["result_sha256"] == file_hash(model / "jobs" / (name + ".json")),
                    f"M0 {seed} frozen control {name} changed")
        dense = dict(bytes=frozen_jobs["dense32"]["artifact"]["physical_tensor_bytes"],
                     ce=closed["jobs"]["dense32"]["cross_entropy"], accuracy=closed["jobs"]["dense32"]["accuracy"])
        contexts[seed] = (model, frozen_jobs, closed["jobs"], manifest_digest, trained_digest, trained["budget_bytes"], dense)
        model_evidence.append(dict(model_seed=seed, m0_sha256=trained["source"]["sha256"], budget_bytes=trained["budget_bytes"],
                                   selection_sha256=selection_digest, frozen_unix=frozen["frozen_unix"],
                                   test_exploratory_opened_unix=opening["opened_unix"], test_ids_sha256=closed["test_ids_sha256"],
                                   test_exploratory_dense=dense))
    require(len({row["m0_sha256"] for row in model_evidence}) == 3, "Expected three distinct M0 digests")
    require(len({row["test_ids_sha256"] for row in model_evidence}) == 1, "Test example order differs between M0s")
    rows, prefixes = [], {}
    for queue_name, job in zip(names, declared_jobs):
        require(time.monotonic() - started < 3590, "Audit window expired")
        model, locks, tests, manifest_digest, trained_digest, budget, dense = contexts[job.model_seed]
        mode = f"{job.space}__{job.optimizer}"
        name = f"{mode}_{job.search_seed}"
        guard = read_json(root / "guards" / (queue_name + ".json"))
        try:
            row, initial = audit_job(model, name, guard, locks[name], tests[name], manifest_digest, trained_digest,
                                     budget, dense)
        except (ValueError, KeyError, OSError) as error:
            raise ValueError(f"{queue_name}: {error}") from error
        require(guard["finished_unix"] <= stamps[queue_name] <= latest_freeze
                and guard["peak_family_rss_bytes"] <= limits["max_family_rss_bytes"],
                f"{queue_name}: historical clock or RSS limit differs")
        require(len(initial) == (24 if job.optimizer == "random" else 8)
                and len({manifest_hash(item) for item in initial}) == len(initial),
                f"{queue_name}: initial genotypes are duplicated or incomplete")
        prefixes[job.model_seed, job.search_seed, job.space, job.optimizer] = initial[:8]
        rows.append(dict(model_seed=job.model_seed, search_seed=job.search_seed, mode=mode, **row))
    for model, seed, space, algorithm in prefixes:
        if algorithm == "random":
            require(prefixes[model, seed, space, "evo"] == prefixes[model, seed, space, "random"],
                    f"Shared eight-genotype prefix differs for {model}/{seed}/{space}")
    mode_totals = {}
    count_metrics = ("charged_evaluations", "created_proposals", "cache_hits", "duplicate_proposals",
                     "duplicate_charged_genotypes", "repeated_failures", "failure_count", "late_evaluation_count")
    for mode in MODE_KEYS:
        group = [row for row in rows if row["mode"] == mode]
        failures = Counter()
        for row in group:
            failures.update(row["failure_reasons"])
        mode_totals[mode] = dict(jobs=len(group), jobs_with_full_k=sum(r["charged_evaluations"] == 24 for r in group),
                                 finalists=sum(r["finalist_id"] is not None for r in group),
                                 stop_reasons=dict(Counter(row["stop_reason"] for row in group)),
                                 failure_reasons=dict(failures), **{key: sum(r[key] for r in group) for key in count_metrics},
                                 **mean_metrics(group, ("test_exploratory_ce", "test_exploratory_accuracy",
                                                         "physical_tensor_bytes", "seconds_search_and_pick")))
    return dict(schema="fashion-multim0-file-audit-v1", status="passed", jobs=rows, modes=mode_totals, m0=model_evidence,
                paired=paired_summary(rows, plan), source_root=str(root), source_commit=series["commit"],
                source_open_policy="only saved metadata and result/trace journals; no dataset or checkpoints",
                interpretation="Exploratory: the official test had already been used. Paired differences are descriptive.",
                audited_in_seconds=time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.is_relative_to(source):
        parser.error("Place this audit outside the historical source")
    if output.exists():
        parser.error("Use a fresh output file")
    result = audit(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=result["status"], jobs=len(result["jobs"]), output=str(output))))


if __name__ == "__main__":
    main()
