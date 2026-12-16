"""Complete the stopped Windows Q-only pilot from immutable local evidence."""
import json
from pathlib import Path
from shutil import copyfile
import time

from .heterogeneous_local import (
    MODEL_SHA, PILOT_SEQUENCE, RECIPES, RECOVERY_UPDATES, _check_artifact,
    bounded_request, pilot_gate, publish, require_time, sha,
)
from .heterogeneous_runtime import RecoveryConfig, recovery_tape


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _cycle_durations(*workspaces):
    recorded = {}
    for work in workspaces:
        for line in (work / "pilot.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["name"] in recorded:
                raise ValueError("Duplicated cycle in the previous pilot journals")
            recorded[row["name"]] = row["seconds"]
    return recorded


def _prior_context(pilot_path):
    """Check that the provided result is exactly the partial continuation."""
    pilot_path = Path(pilot_path).resolve(strict=True)
    continuation = pilot_path.parent
    plan = _json(continuation.parent / "plan.json")
    if plan["stage"] != "pilot" or not all(plan.get(k) for k in ("prior_log", "prior_plan", "prior_failure")):
        raise ValueError("Q-only requires a sealed partial continuation")
    inputs = {k: Path(plan[k]).resolve(strict=True) for k in ("prior_log", "prior_plan", "prior_failure")}
    original = inputs["prior_log"].parent
    if (inputs["prior_failure"] != original / "Q_only" / "receipt.json"
            or inputs["prior_plan"] != original.parent / "plan.json"
            or original.parent.parent != continuation.parent.parent
            or any(sha(p) != plan["inputs"][key] for key, p in inputs.items())):
        raise ValueError("The previous pilot inputs differ from their seal")
    for work, expected in ((original, "failed"), (continuation, "completed")):
        supervisor = _json(work / "supervisor.json")
        if supervisor["status"] != expected or supervisor["owned_gone"] is not True:
            raise ValueError("The previous pilot workers must be closed")
    failure = _json(inputs["prior_failure"])
    if (failure["status"] != "failed" or failure["sgd_attempted"] != RECOVERY_UPDATES
            or failure["sgd_completed"] != RECOVERY_UPDATES
            or (original / "Q_only" / "recovered.pt").exists()
            or "FileNotFoundError" not in failure["failure"]["message"]
            or "float-inferred.onnx" not in failure["failure"]["message"]):
        raise ValueError("Expected the original path failure and no sealed Q-only weights")
    pilot = _json(pilot_path)
    expected_names = {name for name, _ in PILOT_SEQUENCE} - {"Q_only"}
    if (pilot["status"] != "partial" or pilot["model_sha"] != MODEL_SHA
            or set(pilot["rows"]) != expected_names
            or pilot_gate(pilot["rows"]) != pilot["gate"]
            or not pilot["gate"]["repeats_match"]):
        raise ValueError("The previous pilot must contain the eleven verified cycles")
    if _cycle_durations(original, continuation) != {name: row["seconds"] for name, row in pilot["rows"].items()}:
        raise ValueError("The previous cycle duration differs from the original journals")
    return pilot, original, continuation, failure


def _copy_prior_packages(rows, original, continuation, output, deadline):
    """Keep the original receipts and copy only immutable deployment files."""
    restored = {}
    prefix = {"S0", "dense_recovery", "uniform_P", "uniform_SVD"}
    for name, row in rows.items():
        require_time(deadline)
        work = original if name in prefix else continuation
        cycle = work / name
        manifest = _check_artifact(row, pilot_root=cycle)
        receipt_path = cycle / "receipt.json"
        receipt = _json(receipt_path)
        keys = ("manifest_sha", "bytes", "quality", "workflow")
        if receipt["status"] != "succeeded" or any(receipt[k] != row[k] for k in keys):
            raise ValueError(f"Previous deployment receipt changed: {name}")
        required_files = _json(manifest)["required_files"]
        if required_files != ["model.onnx", "manifest.json"]:
            raise ValueError("Expected an independently loadable ONNX Runtime package")

        target = output / name / "artifact"
        target.mkdir(parents=True)
        for file in required_files:
            copyfile(manifest.parent / file, target / file)
        restored[name] = dict(row, manifest=str(target / "manifest.json"))
        _check_artifact(restored[name], pilot_root=output)
        if "recovered_sha" in row:
            snapshot = cycle / "recovered.pt"
            copied = target.parent / snapshot.name
            copyfile(snapshot, copied)
            if sha(copied) != row["recovered_sha"]:
                raise ValueError(f"Previous recovered weights changed: {name}")
        restored[name]["prior_receipt_sha"] = sha(receipt_path)
    return restored


def _verify_pair(standard, alternative, output, calibration_sha):
    manifests = [_json(_check_artifact(row, pilot_root=output)) for row in (standard, alternative)]
    original, placed = manifests
    identity = original["recovered_float_fingerprint"]
    placement = placed["ptq_placement"]
    if (not identity or identity != placed["recovered_float_fingerprint"]
            or original["model_sha256"] == placed["model_sha256"]
            or "ptq_placement" in original
            or placement["policy"]["omit_output_qdq"] != ["layer1.0.conv1"]
            or placement["calibration_lineage"]["calibration_rows"] != 2000
            or any(m["calibration_fingerprint"] != calibration_sha or m["backend"] != "onnxruntime"
                   for m in manifests)):
        raise ValueError("The ONNX variants must use the same calibration and the same recovered weights")
    for row in (standard, alternative):
        if row["quality"]["rows"] != 4000:
            raise ValueError("The Q-only variant must evaluate exactly Vsearch")
        row["model_onnx_bytes"] = (Path(row["manifest"]).parent / "model.onnx").stat().st_size
    return identity


def _verify_recovery_tape(cv, *workspaces):
    # Historical plans pin the implementation. They predate serialized tapes.
    neighbors = ("heterogeneous_data.py", "heterogeneous_runtime.py")
    for work in workspaces:
        sources = _json(work.parent / "plan.json")["source_files"]
        for name in neighbors:
            if sources.get(f"fedcore/experiments/{name}") != sha(Path(__file__).with_name(name)):
                raise ValueError("The previous recovery tape implementation differs")
    config = RecoveryConfig(updates=200)
    expected = recovery_tape(cv.data.roles.fit, model_seed=20261124, config=config)
    if cv.config != config or cv.tape != expected:
        raise ValueError("The current recovery tape differs from the previous pilot")


def complete_q_only(cv, output, pilot_path, deadline):
    """One new recovery and two checked exports; first leave historical evidence sealed."""
    from fedcore.algorithm.heterogeneous import genotype_payload
    from .heterogeneous_pilot import fixed_genotypes

    source, original, continuation, previous_failure = _prior_context(pilot_path)
    if source["roles_sha"] != cv.data.roles.sha256 or source["calibration_rows"] != 2000:
        raise ValueError("The previous data roles do not match the current sealed roles")
    _verify_recovery_tape(cv, original, continuation)
    genotypes = fixed_genotypes(cv.space, RECIPES)
    recipes = {name: genotype_payload(value) for name, value in genotypes.items()}
    for work in (original, continuation):
        if _json(work / "recipes.json") != recipes:
            raise ValueError("The Q-only continuation must use the same fixed recipes")

    rows = _copy_prior_packages(source["rows"], original, continuation, output, deadline)
    publish(output / "recipes.json", recipes)
    begin = time.perf_counter()
    request_end = min(deadline, begin + 360.)
    with bounded_request(output, "Q_only", request_end):
        workflow = cv.compile(genotypes["Q_only"])
        placed = cv.placement_variant(genotypes["Q_only"])
        if (workflow.fingerprint != previous_failure["workflow_fingerprint"]
                or workflow.structural_workflow != placed.structural_workflow):
            raise ValueError("The new Q-only recipes changed the sealed float operator")
        failure, row = cv.evaluate(workflow, output / "Q_only", request_end,
                                   snapshot=True, placement=placed)
        total_seconds = time.perf_counter() - begin
        if failure is not None:
            raise RuntimeError(f"Local Q-only build failed: {failure}")
        identity = _verify_pair(row, row["placement"], output, cv.calibration_sha)
        receipt = _json(output / "Q_only" / "receipt.json")
        if (receipt["sgd_attempted"], receipt["sgd_completed"]) != (RECOVERY_UPDATES, RECOVERY_UPDATES):
            raise ValueError("The Q-only recovery steps do not match the fixed tape")
        row["seconds"] = max(row["seconds"], total_seconds - row["placement"]["seconds"])
        row["recovered_float_fingerprint"] = identity
        rows["Q_only"] = row
    gate = pilot_gate(rows)
    result = dict(status="completed", rows={name: rows[name] for name, _ in PILOT_SEQUENCE},
                  gate=gate, model_sha=MODEL_SHA, roles_sha=cv.data.roles.sha256,
                  calibration_rows=2000, previous_pilot_sha=sha(pilot_path),
                  previous_q_failure_sha=sha(original / "Q_only" / "receipt.json"))
    publish(output / "pilot.json", result)
    return result
