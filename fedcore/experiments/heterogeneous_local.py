"""Local hardware profile for the frozen ResNet18 pilot and bounded Evo panel."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import time


MODEL_SHA = "2e2fe8addc560f21fb3a833e1492123e1c18a10df998394e34f03daba126b323"
MODEL_SEED = 20261124
RSS_LIMIT = 12 * 1024**3
TORCH_VRAM_LIMIT = 10 * 1024**3
ATTEMPTS = 24
PROPOSALS = 240
RECOVERY_UPDATES = 200
RECIPES = ("dense_recovery", "uniform_P", "uniform_SVD", "Q_only",
           "uniform_P_SVD", "uniform_P_Q", "uniform_SVD_Q",
           "uniform_P_SVD_Q", "mixed_eight_families")
PILOT_SEQUENCE = (("S0", "dense_recovery"), *((name, name) for name in RECIPES),
                  ("dense_repeat", "dense_recovery"), ("hybrid_repeat", "uniform_P_SVD_Q"))
ORDERS = ((101, ("E0", "E1", "E2")), (211, ("E2", "E1", "E0")))
WINDOWS = dict(noise=2700, pilot=5400, q_only=1200, search=21600, cpu_timing=1800, gpu_timing=1800)
WINDOWS.update(pareto_search_exact=3600, pareto_search_survival=21600,
               pareto_search_h1=14400, pareto_search_h2=21600)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha_stream(stream)


def _sha_stream(stream):
    h = hashlib.sha256()
    for data in iter(lambda: stream.read(1024**2), b""):
        h.update(data)
    return h.hexdigest()


def publish(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.exists():
        raise FileExistsError(path)
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.rename(path)


def append(path, **row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()


def require_time(deadline, reserve=0.):
    if time.perf_counter() + reserve >= deadline:
        raise TimeoutError("Original local deadline leaves insufficient time")


@contextmanager
def bounded_request(output, name, deadline, *, record="active-request.json"):
    marker = Path(output) / record
    require_time(deadline)
    publish(marker, dict(name=name, deadline=deadline))
    try:
        yield
        require_time(deadline)
    finally:
        for retry in range(5):
            try:
                marker.unlink()
                break
            except PermissionError:
                if retry == 4:
                    raise
                time.sleep(.01)


def quality_ok(quality, control):
    return (quality["cross_entropy"] <= control["cross_entropy"] + .05
            and quality["accuracy"] >= control["accuracy"] - .02)


def repeat_ok(first, second, dense):
    return (first["bytes"] == second["bytes"]
            and quality_ok(first["quality"], dense) == quality_ok(second["quality"], dense)
            and all(abs(first["quality"][k] - second["quality"][k]) <= .002
                    for k in ("accuracy", "cross_entropy")))


def pilot_gate(rows):
    fixed = RECIPES + ("dense_repeat", "hybrid_repeat")
    standard = [rows[name] for name in fixed if name in rows]
    missing = [name for name, _ in PILOT_SEQUENCE if name not in rows]
    dense = rows["dense_recovery"]["quality"]
    stable = (repeat_ok(rows["dense_recovery"], rows["dense_repeat"], dense)
              and repeat_ok(rows["uniform_P_SVD_Q"], rows["hybrid_repeat"], dense))
    longest = max(row["seconds"] for row in standard)
    return dict(repeats_match=stable, longest_full_cycle_seconds=longest,
                missing_cycles=missing, ready_for_search=not missing and stable and
                all(math.isfinite(row["seconds"]) and 0 < row["seconds"] <= 100. for row in standard))


def load_source(checkpoint):
    from fedcore.tools.registry.checkpoint_manager import CheckpointManager
    raw = Path(checkpoint).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("Saved ResNet18 checkpoint hash differs")
    return CheckpointManager(None).deserialize_from_bytes(raw, device="cpu").eval()


class LocalCV:
    """Owns the frozen local inputs and delegates numerical work to existing executors."""

    def __init__(self, checkpoint, data_root, deadline, *, frozen_statistics=None):
        from fedcore.algorithm.heterogeneous.backend import BackendSpec
        from fedcore.algorithm.heterogeneous import default_alternatives, prepare_space
        from fedcore.algorithm.low_rank.compression_graph import RuntimeOptions
        from fedcore.algorithm.low_rank.cv_execution import _calibration
        from fedcore.algorithm.low_rank.plans import ValidationFailure
        from .heterogeneous_data import CifarTrainingData
        from .heterogeneous_qonly_diagnostic import DATA_SHA256, ROLES_SHA256, CALIBRATION_SHA256
        from .heterogeneous_runtime import RecoveryConfig, recovery_tape

        require_time(deadline)
        self.frozen_statistics = frozen_statistics
        self.source = load_source(checkpoint)
        self.data = CifarTrainingData(data_root, split_seed=20261102, train_integrity_only=True)
        self.calibration = self.data.calibration_tensor()
        self.calibration_sha = _calibration(self.calibration)
        if (self.data.fingerprint, self.data.roles.sha256, self.calibration_sha) != (
                DATA_SHA256, ROLES_SHA256, CALIBRATION_SHA256):
            raise ValueError("CIFAR-10 or calibration provenance differs from the trained M0")
        self.spec = BackendSpec()
        self.options = RuntimeOptions(max_peak_bytes=RSS_LIMIT, max_workspace_bytes=256 * 1024**2)
        self.alternatives = default_alternatives()
        self.space = prepare_space(self.source, self.calibration, alternatives=self.alternatives, options=self.options)
        if type(self.space) is ValidationFailure:
            raise ValueError(str(self.space))
        self.config = RecoveryConfig(updates=RECOVERY_UPDATES)
        self.tape = recovery_tape(self.data.roles.fit, model_seed=MODEL_SEED, config=self.config)

    def evaluate(self, workflow, output, deadline, *, recover=True, snapshot=False, placement=None):
        from fedcore.algorithm.heterogeneous import execute_float_workflow
        from fedcore.algorithm.low_rank.cv_execution import CVWorkflowSuccess
        from fedcore.tools.registry.checkpoint_manager import CheckpointManager
        from .heterogeneous_runtime import AttemptLedger, recover_owned
        import torch

        output = Path(output)
        ledger = AttemptLedger(output, workflow.fingerprint, 4000, self.data.roles.sha256 + ":Vsearch")
        status, details = "failed", {}
        started = time.perf_counter()
        try:
            result = execute_float_workflow(self.source, self.calibration, workflow,
                                            frozen_statistics=self.frozen_statistics)
            if type(result) is not CVWorkflowSuccess:
                details["failure"] = asdict(result)
                return result, None
            ledger.phase("recovery")
            model = result.model

            def progress(event, value):
                ledger.progress(event, value)
                if torch.cuda.max_memory_reserved(0) > TORCH_VRAM_LIMIT:
                    raise MemoryError("Local PyTorch reserved VRAM exceeded 10 GiB")

            recovery = (recover_owned(model, self.tape, self.data.training, config=self.config,
                        device="cuda:0", deadline=deadline, progress=progress, synchronize_updates=True)
                        if recover else {"updates": 0, "role": "original_dense_S0"})
            checkpoint = output / "recovered.pt"
            if snapshot:
                checkpoint.write_bytes(CheckpointManager(None).serialize_to_bytes(model))
            ledger.phase("export")
            row = self.export_score(model, workflow, recovery, output / "artifact", deadline, ledger)
            row.update(seconds=time.perf_counter() - started, workflow=workflow.fingerprint,
                       peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(0))
            if snapshot:
                row["recovered_sha"] = sha(checkpoint)
            if placement is not None:
                variant = execute_float_workflow(self.source, self.calibration, placement,
                                                 frozen_statistics=self.frozen_statistics)
                if (type(variant) is not CVWorkflowSuccess
                        or workflow.structural_workflow != placement.structural_workflow):
                    raise ValueError("Q/DQ ablation must use the same checked float structure")
                from fedcore.algorithm.low_rank.candidate_storage import capture_inventory, inventory_fingerprint
                variant.model.load_state_dict(model.state_dict(), strict=True)
                if inventory_fingerprint(capture_inventory(variant.model)) != inventory_fingerprint(capture_inventory(model)):
                    raise ValueError("Both PTQ policies must use identical recovered weights")
                alternative_started = time.perf_counter()
                row["placement"] = self.export_score(variant.model.eval(), placement, recovery,
                                                       output / "placement", deadline, ledger)
                row["placement"]["seconds"] = time.perf_counter() - alternative_started
            status, details = "succeeded", row
            return None, row
        except Exception as error:
            details["failure"] = dict(type=type(error).__name__, message=str(error))
            raise
        finally:
            ledger.close(status, **details)

    def export_score(self, model, workflow, recovery, output, deadline, ledger):
        from fedcore.algorithm.heterogeneous.backend import DeploymentArtifact, export_onnx_qdq
        from .heterogeneous_runtime import evaluate_loaded

        require_time(deadline)
        ledger.record("export_charged", artifact=output.name, calibration_rows=2000 if workflow.ptq_regions else 0)
        artifact = export_onnx_qdq(model, self.calibration, workflow, output, spec=self.spec,
                                   recovery_evidence=recovery)
        if type(artifact) is not DeploymentArtifact:
            raise RuntimeError("Deployment export failed: " + str(artifact))
        runner = artifact.load()
        require_time(deadline)
        ledger.record("quality_charged", artifact=output.name, role="Vsearch", rows=4000)
        quality = evaluate_loaded(runner, self.data.search_batches(), deadline=deadline, expected_rows=4000)
        return dict(manifest=artifact.manifest_path, manifest_sha=sha(artifact.manifest_path),
                    bytes=artifact.storage_bytes, quality=quality)

    def compile(self, genotype, space=None):
        from fedcore.algorithm.heterogeneous import compile_genotype, HeterogeneousWorkflow
        workflow = compile_genotype(genotype, self.space if space is None else space)
        if type(workflow) is not HeterogeneousWorkflow:
            raise ValueError(str(workflow))
        return workflow

    def placement_variant(self, prototype):
        from fedcore.algorithm.heterogeneous import PTQPlacement, prepare_space
        first = prototype.genes[0]
        recipe = replace(first.recipe, ptq_placement=PTQPlacement((first.path + ".conv1",)))
        choices = dict(self.alternatives)
        choices[first.path] += (recipe,)
        space = prepare_space(self.source, self.calibration, alternatives=choices, options=self.options)
        variant = replace(prototype, genes=(replace(first, recipe=recipe), *prototype.genes[1:]))
        return self.compile(variant, space)


def pilot_resume_prefix(work):
    """Resume only untouched recipes after the observed Windows export failure."""
    rows = {}
    failed_index = next(index for index, (name, _) in enumerate(PILOT_SEQUENCE) if name == "Q_only")
    prefix = [name for name, _ in PILOT_SEQUENCE[:failed_index]]
    for line in (work / "pilot.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        name = row.pop("name")
        if name in rows:
            raise ValueError("Duplicated pilot cycle in the saved prefix")
        rows[name] = row
        _check_artifact(row, pilot_root=work)
        receipt = json.loads((work / name / "receipt.json").read_text(encoding="utf-8"))
        if receipt["status"] != "succeeded" or receipt["manifest_sha"] != row["manifest_sha"]:
            raise ValueError("The saved pilot cycle receipt differs")
    failed = json.loads((work / "Q_only" / "receipt.json").read_text(encoding="utf-8"))
    message = failed.get("failure", {}).get("message", "")
    pending = PILOT_SEQUENCE[failed_index + 1:]
    if (list(rows) != prefix or (failed["sgd_attempted"], failed["sgd_completed"]) != (200, 200)
            or failed["status"] != "failed" or "FileNotFoundError" not in message
            or "float-inferred.onnx" not in message or any((work / name).exists() for name, _ in pending)):
        raise ValueError("Expected the exact stopped Q-only prefix and untouched recipes")
    return rows, pending


def run_pilot(cv, output, deadline, *, previous=None):
    from fedcore.algorithm.heterogeneous import genotype_payload
    from .heterogeneous_pilot import fixed_genotypes

    genotypes = fixed_genotypes(cv.space, RECIPES)
    recipes = {name: genotype_payload(value) for name, value in genotypes.items()}
    publish(output / "recipes.json", recipes)
    if previous is not None:
        rows, scheduled = pilot_resume_prefix(previous)
        if json.loads((previous / "recipes.json").read_text(encoding="utf-8")) != recipes:
            raise ValueError("The resumed pilot uses different recipes")
    else:
        rows, scheduled = {}, PILOT_SEQUENCE
    for name, prototype in scheduled:
        require_time(deadline)
        begin = time.perf_counter()
        request_end = min(deadline, begin + 360.)
        with bounded_request(output, name, request_end):
            workflow = cv.compile(genotypes[prototype])
            variant = cv.placement_variant(genotypes[prototype]) if name == "Q_only" else None
            failure, row = cv.evaluate(workflow, output / name, request_end, recover=name != "S0",
                                       snapshot=name in ("dense_recovery", "uniform_P_SVD"), placement=variant)
        if failure is not None:
            raise RuntimeError("Fixed recipe failed: " + name + " " + str(failure))
        row["seconds"] += max(0., time.perf_counter() - begin - row["seconds"]
                              - row.get("placement", {}).get("seconds", 0.))
        rows[name] = row
        append(output / "pilot.jsonl", name=name, **row)
    result = dict(status="partial" if previous is not None else "completed",
                  rows=rows, gate=pilot_gate(rows), model_sha=MODEL_SHA,
                  roles_sha=cv.data.roles.sha256, calibration_rows=2000)
    publish(output / "pilot.json", result)
    return result


def _check_artifact(row, *, pilot_root=None):
    from fedcore.algorithm.heterogeneous.backend import deployment_size
    path = Path(row["manifest"]).resolve(strict=True)
    if pilot_root is not None and not path.is_relative_to(Path(pilot_root).resolve()):
        raise ValueError("Artifact escaped the frozen pilot root")
    if sha(path) != row["manifest_sha"] or deployment_size(path) != row["bytes"]:
        raise ValueError("Artifact changed after evaluation")
    return path


def _select(result, observations, s0, failure=None):
    if (failure or result["status"] not in ("succeeded", "no_valid_fitness")
            or result["stop_reason"] != "evaluation_budget" or result["charged_evaluations"] != ATTEMPTS):
        return None, "incomplete"
    eligible = [dict(observations[event["workflow_fingerprint"]], attempt_key=event["canonical_attempt_key"])
                for event in result["trace"] if event["event"] == "evaluated"
                and event["outcome"] == "GrammarFitness" and event["completed_within_deadline"]
                and event["quality_accepted"] and event["fitness"][1] <= .5 * s0]
    return (min(eligible, key=_order_key), "selected") if eligible else (None, "infeasible")


def _order_key(row):
    return row["quality"]["cross_entropy"], row["bytes"], row.get("attempt_key", row["workflow"])


def _search_counts(trace, source_bytes):
    families, failures = Counter(), Counter()
    finite = accepted = eligible = 0
    for event in trace:
        if event["event"] != "evaluated":
            continue
        for gene in event["genotype"]["genes"]:
            recipe = gene["recipe"]
            family = "+".join(name for name, enabled in (("P", recipe["keep_channels"] is not None),
                ("SVD", recipe["rank"] is not None), ("Q", recipe["ptq"])) if enabled) or "Dense"
            families[family] += 1
        if event["outcome"] != "GrammarFitness":
            detail = event["failure_details"] or {}
            codes = {violation["code"] for violation in detail.get("violations", ())}
            failures.update(codes or {detail.get("code", event["outcome"])})
        elif event["completed_within_deadline"]:
            finite += 1
            accepted += event["quality_accepted"]
            eligible += event["quality_accepted"] and event["fitness"][1] <= .5 * source_bytes
    return dict(block_recipe_frequency=dict(families), failures=dict(failures), finite=finite,
                accepted_quality=accepted, eligible=eligible)


def run_searches(cv, output, pilot_path, deadline):
    from fedcore.algorithm.heterogeneous import genotype_payload
    from fedcore.algorithm.heterogeneous.policy import SearchArm
    from fedcore.algorithm.heterogeneous.search import common_initial, run_search
    from fedcore.algorithm.low_rank.grammar_search import GrammarFitness, GrammarSearchConfig

    pilot = json.loads(Path(pilot_path).read_text(encoding="utf-8"))
    if (pilot["model_sha"] != MODEL_SHA or pilot["roles_sha"] != cv.data.roles.sha256
            or not pilot_gate(pilot["rows"])["ready_for_search"]):
        raise ValueError("Local pilot is ineligible for Evo")
    fixed_rows = pilot["rows"]
    for row in fixed_rows.values():
        _check_artifact(row, pilot_root=Path(pilot_path).parent)
    control = fixed_rows["dense_recovery"]
    s0 = fixed_rows["S0"]["bytes"]
    panel, finalists = [], {"dense": control}
    fixed = [fixed_rows[name] for name in RECIPES if fixed_rows[name]["bytes"] <= .5 * s0
             and quality_ok(fixed_rows[name]["quality"], control["quality"])]
    if fixed:
        finalists["best_fixed"] = min(fixed, key=_order_key)
    for seed, order in ORDERS:
        require_time(deadline, 3 * 3000)
        prefix = common_initial(cv.space, 8, seed)
        publish(output / f"prefix-{seed}.json", [genotype_payload(item) for item in prefix])
        for value in order:
            work = output / f"{seed}-{value}"
            work.mkdir()
            observations, failure = {}, []
            arm_end = min(deadline, time.perf_counter() + 3000)

            def guard():
                if failure:
                    raise RuntimeError(failure[0])

            def assess(workflow):
                guard()
                try:
                    request_end = min(arm_end, time.perf_counter() + 360.)
                    with bounded_request(output, workflow.fingerprint, request_end):
                        error, row = cv.evaluate(workflow, work / workflow.fingerprint, request_end)
                    if error is not None:
                        raise RuntimeError(str(error))
                    observations[workflow.fingerprint] = row
                    return GrammarFitness(row["quality"]["cross_entropy"], float(row["bytes"]),
                                          quality_ok(row["quality"], control["quality"]))
                except Exception as error:
                    failure.append(repr(error))
                    raise

            config = GrammarSearchConfig(seed=seed, population_size=8, generations=64, max_evaluations=ATTEMPTS,
                                         max_seconds=3000., max_proposals=PROPOSALS)
            with bounded_request(output, f"{seed}-{value}", arm_end, record="active-arm.json"):
                result = run_search(cv.space, config, assess, arm=SearchArm(value), initial_genotypes=prefix,
                    context_guard=guard, fitness_context=cv.data.roles.sha256 + ":Vsearch",
                    absolute_deadline=arm_end, trace_callback=lambda event: append(work / "search.jsonl", **event))
            selected, status = _select(result, observations, s0, failure=failure)
            row = dict(seed=seed, arm=value, status=status, stop_reason=result["stop_reason"],
                       charged=result["charged_evaluations"], proposed=result["created_proposals"],
                       seconds=result["wall_seconds"], counts=_search_counts(result["trace"], s0),
                       failure=failure[0] if failure else None, archive=result["finite_archive"],
                       selection=selected)
            publish(work / "search.json", row)
            panel.append(row)
            if selected is not None:
                finalists[f"{seed}-{value}"] = selected
            if status == "incomplete":
                publish(output / "partial-panel.json", panel)
                return dict(status="incomplete", searches=panel)
    seal = output / "selection.json"
    for row in finalists.values():
        _check_artifact(row)
    publish(seal, finalists)
    report = report_sealed(cv, seal, deadline)
    comparisons = {}
    for seed, _ in ORDERS:
        for left, right in (("E2", "E0"), ("E1", "E0"), ("E2", "E1")):
            lhs, rhs = report.get(f"{seed}-{left}"), report.get(f"{seed}-{right}")
            comparisons[f"{seed}:{left}-{right}"] = dict(
                left_feasible=lhs is not None, right_feasible=rhs is not None,
                report_ce_difference=(lhs["cross_entropy"] - rhs["cross_entropy"] if lhs and rhs else None))
        for arm in ("E0", "E1", "E2"):
            lhs, rhs = report.get(f"{seed}-{arm}"), report.get("best_fixed")
            comparisons[f"{seed}:{arm}-fixed"] = dict(
                left_feasible=lhs is not None, right_feasible=rhs is not None,
                report_ce_difference=(lhs["cross_entropy"] - rhs["cross_entropy"] if lhs and rhs else None))
    summary = dict(status="completed", searches=panel, report=report, baseline_bytes=s0, comparisons=comparisons)
    publish(output / "panel.json", summary)
    return summary


def report_sealed(cv, seal, deadline, *, max_finalists=8):
    seal = Path(seal)
    finalists = json.loads(seal.read_text(encoding="utf-8"))
    return report_deployments(cv.data, finalists, seal.parent, deadline, max_finalists=max_finalists)


def report_deployments(data, finalists, output, deadline, *, max_finalists):
    import torch
    from fedcore.algorithm.heterogeneous.backend import load_deployment
    from .heterogeneous_runtime import evaluate_loaded

    if type(max_finalists) is not int or not 1 <= len(finalists) <= max_finalists:
        raise ValueError(f"The fixed panel reports at most {max_finalists} frozen deployment packages")
    results, evaluated = {}, {}

    def batches():
        for start in range(0, 4000, 128):
            ids = list(data.roles.report[start:start + 128])
            yield data._tensor(data.images[ids]), torch.from_numpy(data.labels[ids].copy())

    for name, row in finalists.items():
        path = _check_artifact(row)
        if path not in evaluated:
            append(output / "report-charges.jsonl", name=name, role="Vreport", rows=4000,
                   manifest_sha=sha(path))
            evaluated[path] = evaluate_loaded(load_deployment(path), batches(), deadline=deadline, expected_rows=4000)
        results[name] = evaluated[path]
        append(output / "report.jsonl", name=name, quality=results[name], manifest_sha=sha(path))
    return results
