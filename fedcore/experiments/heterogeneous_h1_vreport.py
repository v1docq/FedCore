"""Equal-count H1 archive replay followed by a sealed CPU Vreport evaluation."""
from dataclasses import replace
import json
import math
from pathlib import Path

from fedcore.algorithm.heterogeneous.backend import inspect_deployment_files
from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.selection import (
    CandidateMeasurement, ObjectiveProfile, report_front, seal_storage_finalists,
)
from .heterogeneous_local import MODEL_SHA, RECOVERY_UPDATES, publish, quality_ok, require_time, sha
from .heterogeneous_qonly_diagnostic import DATA_SHA256, ROLES_SHA256
from .heterogeneous_search_comparison import (
    H1_INITIAL_RECIPES, POPULATION, SEEDS, STORAGE_PERCENTS, _verify_deployed_recipe, storage_caps,
)
from .search import hypervolume_2d


COUNT = 16
ROWS = 4000
PACKAGES = 6
MODES = ("homogeneous", "heterogeneous")
SCHEMA = "heterogeneous_h1_vreport_v1"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _matched_prefix(journal, count=COUNT):
    """Use paid attempts, preserving order and requiring a terminal row for each."""
    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    starts, finishes = ([row for row in events if row["event"] == event and row["attempt_id"] <= count]
                        for event in ("evaluation_started", "evaluated"))
    keys = ("attempt_id", "canonical_attempt_key", "genotype")
    if (any([row["attempt_id"] for row in rows] != list(range(1, count + 1)) for rows in (starts, finishes))
            or len({row["canonical_attempt_key"] for row in starts}) != count
            or any(fingerprint(row["genotype"]) != row["canonical_attempt_key"] for row in starts)
            or any(any(a[key] != b[key] for key in keys) for a, b in zip(starts, finishes))):
        raise ValueError(f"H1 archive has an incomplete or inconsistent paid prefix: {journal}")
    return finishes


def _package(receipt, root):
    path = Path(receipt["manifest"]).resolve(strict=True)
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"The deployment escaped its archive: {path}")
    files = inspect_deployment_files(path)
    if (files.backend != "onnxruntime" or files.manifest_sha256 != receipt["manifest_sha"]
            or files.package_bytes != receipt["bytes"]
            or receipt.get("model_sha", files.model_sha256) != files.model_sha256):
        raise ValueError(f"H1 requires the original sealed ONNX Runtime package: {path}")
    return files


def _measurements(folder, rows, profile, control, deadline):
    measurements, evidence = [], {}
    for row in rows:
        require_time(deadline)
        workflow = row["workflow_fingerprint"]
        directory = folder / workflow
        path = directory / "receipt.json"
        receipt = _read(path)
        quality = receipt["quality"]
        files = _package(receipt, directory)
        _verify_deployed_recipe(files.manifest_path, files.manifest_sha256, workflow, row["genotype"])
        if (row["outcome"] != "GrammarFitness" or row["completed_within_deadline"] is not True
                or receipt["status"] != "succeeded" or receipt["workflow_fingerprint"] != workflow
                or receipt["sgd_attempted"] != RECOVERY_UPDATES or receipt["sgd_completed"] != RECOVERY_UPDATES
                or receipt["validation_identity"] != profile.vsearch_fingerprint
                or receipt["validation_rows"] != ROWS or quality["rows"] != ROWS
                or row["fitness"] != [quality["cross_entropy"], receipt["bytes"]]
                or row["quality_accepted"] is not quality_ok(quality, control)):
            raise ValueError(f"Paid attempt disagrees with its archived Vsearch receipt: {path}")
        identity = row["canonical_attempt_key"]
        measurements.append(CandidateMeasurement(identity, files, profile.hardware, "Vsearch",
            profile.vsearch_fingerprint, True, True, quality["cross_entropy"], quality["accuracy"]))
        evidence[identity] = dict(attempt=row["attempt_id"], workflow=workflow, receipt_sha256=sha(path),
            manifest=files.manifest_path, manifest_sha=files.manifest_sha256, model_sha=files.model_sha256,
            bytes=files.package_bytes, quality=quality)
    return measurements, evidence


def _mixed(row):
    recipes = [gene["recipe"] for gene in row["genotype"]["genes"]]
    return len({(recipe["keep_channels"] is not None, recipe["rank"] is not None, recipe["ptq"])
                for recipe in recipes}) > 1


def _smallest_mixed(uniform, mixed, profile, mixed_ids):
    joint = (*uniform, *mixed)
    front, _ = report_front((replace(row, identity=str(index)) for index, row in enumerate(joint)), profile)
    return min((joint[int(row.identity)] for row in front if int(row.identity) >= len(uniform)
                and joint[int(row.identity)].identity in mixed_ids),
               key=lambda row: (row.package.package_bytes, row.cross_entropy, row.identity))


def prepare_h1_report(archive, archive_sha256, source_plan_sha256, output, deadline):
    archive = Path(archive).resolve(strict=True)
    work = archive / "work"
    plan_path = work / "comparison-plan.json"
    launcher, plan, data = (_read(path) for path in (archive / "plan.json", plan_path, work / "data.json"))
    result_path = work / "result.json"
    supervisor = _read(work / "supervisor.json")
    if (launcher["stage"] != "pareto_search_h1" or plan["comparison"] != launcher["stage"]
            or tuple(plan["seeds"]) != SEEDS or plan["population"] != POPULATION
            or sha(result_path) != archive_sha256 or sha(plan_path) != source_plan_sha256
            or supervisor["status"] != "completed" or supervisor["owned_gone"] is not True
            or (data["dataset_sha"], data["roles_sha"], data["checkpoint_sha"]) != (DATA_SHA256, ROLES_SHA256, MODEL_SHA)
            or data["roles"]["report"] != ROWS or plan["fitness_context"] != ROLES_SHA256 + ":Vsearch"):
        raise ValueError("The archived H1 run or its CIFAR-10 roles differ from the approved run")
    pilot = Path(launcher["pilot"])
    if sha(pilot) != plan["pilot_sha256"] or plan["pilot_sha256"] != launcher["inputs"]["pilot"]:
        raise ValueError("The fixed pilot packages must come from the launch receipt")
    pilot_rows = _read(pilot)["rows"]
    baseline_row, control_row = (pilot_rows[name] for name in ("S0", "dense_recovery"))
    baseline, control = (_package(row, pilot.parent) for row in (baseline_row, control_row))
    control_quality = control_row["quality"]
    profile = ObjectiveProfile("onnxruntime_cpu_quality", control.backend, plan["fitness_context"],
        control_quality["accuracy"] - .02, control_quality["cross_entropy"] + .05)
    caps = storage_caps(baseline.package_bytes)
    if (plan["baseline"] != baseline_row or plan["control"] != control_row or tuple(plan["storage_caps"]) != caps):
        raise ValueError("H1 baseline, control or byte limits differ from the archived plan")
    recorded = {f"{arm['seed']}-{arm['name']}": arm for arm in _read(result_path)["searches"]}
    packages, slots, arms = {}, {}, {}

    def pin(name, item):
        key = item["manifest_sha"]
        saved = packages.setdefault(key, item)
        if any(saved[field] != item[field] for field in ("model_sha", "bytes", "quality")):
            raise ValueError("Identical H1 packages must carry identical Vsearch measurements")
        slots[name] = key

    for name in ("dense_recovery", *H1_INITIAL_RECIPES):
        row = pilot_rows[name]
        package = _package(row, pilot.parent)
        pin(name, dict(row, model_sha=package.model_sha256))

    for seed in SEEDS:
        prefixes = []
        catalog = {}
        for mode in MODES:
            arm = f"{seed}-{mode}"
            folder = work / arm
            journal = folder / "search.jsonl"
            rows = _matched_prefix(journal)
            measurements, evidence = _measurements(folder, rows, profile, control_quality, deadline)
            seal = seal_storage_finalists(measurements, profile, storage_limits=caps, baseline=baseline, control=control)
            prefixes.append([(r["canonical_attempt_key"], e.package.manifest_sha256, e.package.model_sha256,
                              e.cross_entropy, e.top1) for r, e in zip(rows[:POPULATION], measurements[:POPULATION])])
            if ({fingerprint(r["genotype"]) for r in rows[:POPULATION]}
                    != {fingerprint(item) for item in _read(work / f"prefix-{seed}.json")}):
                raise ValueError(f"The first eight charged candidates differ from the sealed start for {arm}")
            best_ce = []
            for percent, finalist in zip(STORAGE_PERCENTS, seal["finalists"]):
                candidate = evidence[finalist["identity"]]
                pin(f"{arm}-{percent}", candidate)
                best_ce.append(candidate["quality"]["cross_entropy"])
            unscaled = [(point["objectives"]["cross_entropy"], point["objectives"]["package_bytes"]) for point in seal["front"]]
            scales = plan["scales"]
            hv = hypervolume_2d(((ce / scales[0], size / scales[1]) for ce, size in unscaled), plan["reference"])
            checkpoint = recorded[arm]["progress"]["curve"][COUNT - 1]
            if (checkpoint["attempts"] != COUNT or not math.isclose(hv, checkpoint["hypervolume"], rel_tol=1e-12)
                    or best_ce != checkpoint["best_ce"]):
                raise ValueError(f"Replayed H1 metrics do not match the recorded prefix for {arm}")
            arms[arm] = dict(journal_sha256=sha(journal), hv=hv, eligible=COUNT - len(seal["excluded"]),
                front=seal["front"], attempts=list(evidence.values()))
            catalog[mode] = (measurements, evidence, {r["canonical_attempt_key"] for r in rows if _mixed(r)})
        if prefixes[0] != prefixes[1]:
            raise ValueError(f"H1 start genomes, scores or artifact hashes differ for seed {seed}")
        if seed == SEEDS[0]:
            measured, evidence, mixed_ids = catalog["heterogeneous"]
            extra = _smallest_mixed(catalog["homogeneous"][0], measured, profile, mixed_ids)
            pin(f"{seed}-mixed-smallest-front", evidence[extra.identity])

    if len(packages) != PACKAGES:
        raise ValueError("The matched archive must produce exactly six independent Vreport loads")
    require_time(deadline)
    publish(output / "selection.json", dict(schema=SCHEMA, archive_sha256=archive_sha256,
        archive_revision=launcher["source_revision"], source_plan_sha256=source_plan_sha256,
        data_sha256=data["dataset_sha"], roles_sha256=data["roles_sha"], count=COUNT, rows_per_package=ROWS,
        profile=profile.describe(), caps=caps, arms=arms, slots=slots, packages=packages))


def evaluate_h1_report(seal_path, seal_sha256, data_root, output, deadline):
    from .heterogeneous_data import CifarTrainingData
    from .heterogeneous_local import report_deployments

    seal_path = Path(seal_path)
    if sha(seal_path) != seal_sha256:
        raise ValueError("The Vreport finalist seal changed after the CPU planning step")
    seal = _read(seal_path)
    packages = seal["packages"]
    if (seal["schema"] != SCHEMA or seal["count"] != COUNT or seal["rows_per_package"] != ROWS
            or len(packages) != PACKAGES or set(seal["slots"].values()) != packages.keys()):
        raise ValueError("Vreport requires the complete six-package selection seal")
    for key, package in packages.items():
        require_time(deadline)
        if key != package["manifest_sha"]:
            raise ValueError("Each package can have only one paid manifest identity")
        _package(package, Path(package["manifest"]).parent)
    data = CifarTrainingData(data_root, split_seed=20261102, train_integrity_only=True)
    if ((data.fingerprint, data.roles.sha256) != (seal["data_sha256"], seal["roles_sha256"])
            or len(data.roles.report) != ROWS):
        raise ValueError("CIFAR-10 Vreport rows differ from the sealed H1 population")
    scores = report_deployments(data, packages, output, deadline, max_finalists=PACKAGES)
    require_time(deadline)
    publish(output / "result.json", dict(schema=SCHEMA, selection_sha256=seal_sha256,
        packages={key: dict(bytes=package["bytes"], model_sha=package["model_sha"],
            vsearch=package["quality"], vreport=scores[key]) for key, package in packages.items()}, slots=seal["slots"]))
