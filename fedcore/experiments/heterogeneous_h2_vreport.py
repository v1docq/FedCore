"""Audit the complete H2 search archive and score its frozen finalists on CPU."""
import json
from pathlib import Path

from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.policy import SearchArm, paid_phase_boundaries
from fedcore.algorithm.heterogeneous.selection import ObjectiveProfile, seal_storage_finalists
from .heterogeneous_h1_vreport import ROWS, _matched_prefix, _measurements, _package, _read
from .heterogeneous_local import MODEL_SHA, publish, require_time, sha
from .heterogeneous_qonly_diagnostic import DATA_SHA256, ROLES_SHA256
from .heterogeneous_search_comparison import (
    H2_STAGNATION_TIMEOUT_MINUTES, PAID_ATTEMPTS, POPULATION, SEEDS, STORAGE_PERCENTS, h2_phase_evidence,
)


SCHEMA = "heterogeneous_h2_vreport_v1"
MAX_PACKAGES = len(SEEDS) * len(SearchArm) * len(STORAGE_PERCENTS) + 3


def _verify_arm(folder, arm, saved, wanted_start, deadline, *, paid_attempts, profile, baseline, control,
                control_quality, caps):
    journal = folder / "search.jsonl"
    trace = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    rows = _matched_prefix(journal, paid_attempts)
    phases = h2_phase_evidence(trace, arm, paid_attempts=paid_attempts)
    if (saved["status"] != "complete" or saved["stop_reason"] != "evaluation_budget"
            or saved["charged_attempts"] != paid_attempts or phases["mismatched"]
            or sum(row["event"] == "evaluation_started" for row in trace) != paid_attempts
            or phases != saved["mutation_phases"] or any(not row["completed_within_deadline"] for row in rows)):
        raise ValueError(f"H2 arm did not complete its matched paid budget: {folder}")
    first = rows[:POPULATION]
    if ({fingerprint(row["genotype"]) for row in first} != wanted_start or len(wanted_start) != POPULATION):
        raise ValueError(f"H2 common start changed: {folder}")
    finite = [row for row in rows if row["outcome"] == "GrammarFitness"]
    measurements, evidence = _measurements(folder, finite, profile, control_quality, deadline)
    prefix_ids = [row["canonical_attempt_key"] for row in first]
    if not set(prefix_ids) <= evidence.keys():
        raise ValueError(f"H2 common start lacks admitted Vsearch receipts: {folder}")
    signatures = [(identity, evidence[identity]["workflow"], evidence[identity]["manifest_sha"],
                   evidence[identity]["model_sha"], evidence[identity]["quality"]) for identity in prefix_ids]
    selection = folder / "selection.json"
    eligible = {row["canonical_attempt_key"] for row in finite if row["quality_accepted"]}
    replay = seal_storage_finalists((item for item in measurements if item.identity in eligible), profile,
                                    storage_limits=caps, baseline=baseline, control=control)
    if sha(selection) != saved["selection_sha256"] or replay != _read(selection):
        raise ValueError(f"H2 arm finalist seal disagrees with the audited paid prefix: {selection}")
    return signatures, replay["finalists"], sha(journal)


def _canonical_packages(slots, archive, pilot_root, deadline):
    """Store each verified pair of manifest/model hashes under one charged identity."""
    packages, aliases = {}, {}
    for name, row in slots.items():
        require_time(deadline)
        if row is None:
            aliases[name] = None
            continue
        root = pilot_root if name == "dense" or name.startswith("fixed-") else archive
        files = _package(row, root)
        canonical = packages.setdefault(files.manifest_sha256, dict(row, model_sha=files.model_sha256))
        if canonical["model_sha"] != files.model_sha256 or canonical["quality"] != row["quality"]:
            raise ValueError("An identical ONNX package has inconsistent Vsearch provenance")
        aliases[name] = files.manifest_sha256
    if len(packages) > MAX_PACKAGES:
        raise ValueError("H2 exceeds the Vreport package budget")
    return packages, aliases


_RESUME_INPUTS = ("resume_source_plan", "resume_supervisor", "resume_journal", "resume_marker", "resume_proof")


def _verify_resume_payments(work, result, launch):
    from .heterogeneous_h2_resume import ARM, ARM_PAID, COMPLETE, LIMIT

    inputs = launch.get("inputs", {})
    if not ("resume" in result or "previously_charged_in_resumed_arm" in launch
            or any(key in launch or key in inputs for key in _RESUME_INPUTS)):
        return
    if (type(result.get("resume")) is not dict or "previously_charged_in_resumed_arm" not in launch
            or any(key not in launch or key not in inputs for key in _RESUME_INPUTS)):
        raise ValueError("Incomplete H2 resume evidence before Vreport")
    if any(sha(Path(launch[key])) != inputs[key] for key in _RESUME_INPUTS):
        raise ValueError("An archived H2 resume source changed before Vreport")
    proof = _read(Path(launch["resume_proof"]))["archive"]
    journal = work / ARM / "search.jsonl"
    trace = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    payments = [row.get("payment") for row in trace if row["event"] == "evaluation_started"]
    rows = _matched_prefix(journal, LIMIT)
    receipt_hashes = [_read(journal.parent / row["workflow_fingerprint"] / "receipt.json")["prior_receipt_sha256"]
                      for row in rows[:COMPLETE]]
    if (result.get("resume") != proof or launch["previously_charged_in_resumed_arm"] != ARM_PAID
            or payments != ["archived"] * COMPLETE + ["settle_existing"] + ["new"] * (LIMIT - ARM_PAID)
            or rows[ARM_PAID - 1]["workflow_fingerprint"] != proof["workflow"]
            or receipt_hashes != proof["receipt_sha256"]):
        raise ValueError("H2 must carry every archived payment into the resumed arm exactly once")


def evaluate_h2_report(archive, archive_sha256, data_root, output, deadline):
    from .heterogeneous_data import CifarTrainingData
    from .heterogeneous_local import report_deployments

    work = Path(archive).resolve(strict=True) / "work"
    metadata = _read(work / "data.json")
    plan, launch = _read(work / "comparison-plan.json"), _read(work.parent / "plan.json")
    result_path = work / "result.json"
    if sha(result_path) != archive_sha256:
        raise ValueError("The H2 search receipt changed before Vreport")
    result, supervisor = _read(result_path), _read(work / "supervisor.json")
    vsearch = ROLES_SHA256 + ":Vsearch"
    paid_attempts = plan["paid_attempts"]
    prior = launch.get("prior_paid_attempts", 0)
    if (paid_attempts, prior) not in {(PAID_ATTEMPTS, 0), (20, 23)} or (
            prior and (launch["paid_attempts_per_arm"] != paid_attempts or any(
                sha(Path(launch[key])) != launch["inputs"][key] for key in ("retry_plan", "retry_supervisor", "retry_journal")))):
        raise ValueError("H2 archive does not match an authorized paid budget")
    _verify_resume_payments(work, result, launch)
    if (plan["comparison"] != "pareto_search_h2" or launch["stage"] != plan["comparison"]
            or plan["fitness_context"] != vsearch or plan["report_stage"] != "separate_cpu"
            or plan["population"] != POPULATION
            or tuple(plan["paid_batch_boundaries"]) != paid_phase_boundaries(paid_attempts, POPULATION)
            or plan["stagnation_timeout_minutes"] != H2_STAGNATION_TIMEOUT_MINUTES
            or result["status"] != "completed" or supervisor["status"] != "completed" or supervisor["owned_gone"] is not True
            or (metadata["dataset_sha"], metadata["roles_sha"], metadata["checkpoint_sha"]) != (DATA_SHA256, ROLES_SHA256, MODEL_SHA)):
        raise ValueError("Vreport requires the finished six-arm H2 archive and frozen CIFAR-10 roles")
    seal = work / "comparison-selection.json"
    if sha(seal) != result["selection_sha256"]:
        raise ValueError("The H2 finalist seal changed after the search")
    selected = _read(seal)
    pilot = Path(launch["pilot"])
    if sha(pilot) != plan["pilot_sha256"] or plan["pilot_sha256"] != launch["inputs"]["pilot"]:
        raise ValueError("The fixed Vreport controls differ from the H2 pilot")
    pilot_rows = _read(pilot)["rows"]
    baseline_row, control_row = (pilot_rows[name] for name in ("S0", "dense_recovery"))
    if plan["baseline"] != baseline_row or plan["control"] != control_row:
        raise ValueError("H2 archive changed the baseline or objective control")
    baseline, control = (_package(item, pilot.parent) for item in (baseline_row, control_row))
    control_quality = control_row["quality"]
    profile = ObjectiveProfile("onnxruntime_cpu_quality", control.backend, vsearch,
        max(0., control_quality["accuracy"] - .02), control_quality["cross_entropy"] + .05)
    control_recipes = dict(dense="dense_recovery", **{"fixed-16": "uniform_P_SVD_Q", "fixed-20": "uniform_SVD_Q",
                                                     "fixed-25": "uniform_SVD_Q"})
    slots = {name: pilot_rows[recipe] for name, recipe in control_recipes.items()}
    if any(selected.get(name) != item for name, item in slots.items()):
        raise ValueError("H2 fixed finalists differ from the admitted controls")

    searches = {(row["seed"], row["name"]): row for row in result["searches"]}
    journal_hashes = {}
    for seed in SEEDS:
        initial = {fingerprint(item) for item in _read(work / f"prefix-{seed}.json")}
        signatures = []
        for arm in SearchArm:
            name = f"{seed}-{arm.value}"
            started, winners, journal_hashes[name] = _verify_arm(work / name, arm, searches[seed, arm.value],
                initial, deadline, paid_attempts=paid_attempts, profile=profile, baseline=baseline, control=control,
                control_quality=control_quality, caps=plan["storage_caps"])
            signatures.append(started)
            if [winner["limit_bytes"] for winner in winners] != plan["storage_caps"]:
                raise ValueError("H2 finalists use different storage limits")
            for percent, winner in zip(STORAGE_PERCENTS, winners):
                slot = f"{name}-{percent}"
                item, package = selected.get(slot), winner["package"]
                if ((item is None) != (package is None) or item is not None
                        and (item["manifest"], item["manifest_sha"]) != (package["manifest_path"], package["manifest_sha256"])):
                    raise ValueError(f"H2 aggregate and arm selection disagree: {slot}")
                slots[slot] = item
        if not signatures[0] == signatures[1] == signatures[2]:
            raise ValueError(f"H2 common start must match in order, quality and package for seed {seed}")
    if set(selected) != {slot for slot, item in slots.items() if item is not None}:
        raise ValueError("H2 archive contains unplanned finalist positions")

    packages, aliases = _canonical_packages(slots, work, pilot.parent, deadline)
    cpu_seal = output / "selection.json"
    publish(cpu_seal, dict(schema=SCHEMA, archive_sha256=archive_sha256, source_seal_sha256=sha(seal),
        paid_attempts_per_arm=paid_attempts, prior_paid_attempts=prior, roles_sha256=ROLES_SHA256,
        journal_sha256=journal_hashes, slots=aliases, packages=packages))
    data = CifarTrainingData(data_root, split_seed=20261102, train_integrity_only=True)
    if (data.fingerprint, data.roles.sha256, len(data.roles.report)) != (DATA_SHA256, ROLES_SHA256, ROWS):
        raise ValueError("CIFAR-10 Vreport differs from the frozen H2 roles")
    scores = report_deployments(data, packages, output, deadline, max_finalists=MAX_PACKAGES)
    require_time(deadline)
    publish(output / "result.json", dict(schema=SCHEMA, selection_sha256=sha(cpu_seal), slots=aliases,
        completed_rows=sum(row["rows"] for row in scores.values()),
        packages={key: dict(bytes=item["bytes"], model_sha=item["model_sha"], vsearch=item["quality"], vreport=scores[key])
                  for key, item in packages.items()}))
