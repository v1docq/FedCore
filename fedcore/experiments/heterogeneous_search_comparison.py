"""Bounded local comparisons of survivor policies, recipe families, and mutations."""
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import time

from fedcore.algorithm.heterogeneous.contracts import PTQPlacement, fingerprint
from fedcore.algorithm.heterogeneous.cv import (
    HeterogeneousGene, HeterogeneousGenotype, compile_genotype, genotype_payload, validate_space,
)
from fedcore.algorithm.heterogeneous.policy import SearchArm, paid_phase_boundaries, policy_for
from fedcore.algorithm.heterogeneous.search import (
    common_initial, homogeneous_catalog_size, homogeneous_genotypes, recipe_family, run_search,
)
from fedcore.algorithm.low_rank.grammar_execution import CallbackFailure, ResourceFailure, StructuralInvalid
from fedcore.algorithm.low_rank.grammar_search import GrammarFitness, GrammarSearchConfig
from fedcore.algorithm.low_rank.plans import ValidationFailure
from fedcore.algorithm.low_rank.search_selection import SearchObjective, SearchObjectives, SurvivorSelection
from fedcore.algorithm.pruning.sparse.cv_channels import BLOCK_OUTPUTS, BLOCK_PATHS
from fedcore.metrics.pareto import nondominated_indices
from .heterogeneous_local import append, bounded_request, publish, require_time, sha


POPULATION = 8
PAID_ATTEMPTS = 24
PROPOSALS = 240
ARM_SECONDS = 3000.
ARM_FINALIZATION_SECONDS = 30.
REQUEST_FINALIZATION_SECONDS = 10.
H2_STAGNATION_TIMEOUT_MINUTES = 60.
SEEDS = (101, 211)
STORAGE_PERCENTS = (16, 20, 25)
H1_INITIAL_RECIPES = ("uniform_SVD_Q", "uniform_P_SVD_Q")
EXACT_BLOCKS = ("layer1.0", "layer2.1")
OBJECTIVES = SearchObjectives((SearchObjective("cross_entropy", "nat/sample"),
                              SearchObjective("package_bytes", "bytes")))


class Comparison(str, Enum):
    SURVIVAL = "pareto_search_survival"
    H1 = "pareto_search_h1"
    H2 = "pareto_search_h2"


@dataclass(frozen=True)
class Run:
    name: str
    arm: SearchArm
    survival: SurvivorSelection = SurvivorSelection.LEGACY
    homogeneous: bool = False


def comparison_runs(comparison):
    if comparison is Comparison.SURVIVAL:
        return tuple(Run(mode.value, SearchArm.BASIC, mode) for mode in SurvivorSelection)
    if comparison is Comparison.H1:
        return (Run("homogeneous", SearchArm.BASIC, homogeneous=True),
                Run("heterogeneous", SearchArm.BASIC))
    if comparison is Comparison.H2:
        return tuple(Run(arm.value, arm) for arm in SearchArm)
    raise ValueError("An explicit survivor, H1 or H2 comparison is required")


def storage_caps(s0):
    if type(s0) is not int or s0 < 1:
        raise ValueError("The fixed S0 deployment size must be a positive byte count")
    return tuple(s0 * percent // 100 for percent in STORAGE_PERCENTS)


def _fitness(value):
    if (type(value) is not GrammarFitness or value.extra != () or type(value.quality_accepted) is not bool
            or type(value.quality) not in (int, float) or not math.isfinite(value.quality) or value.quality < 0
            or type(value.cost) not in (int, float) or not math.isfinite(value.cost)
            or not 1 <= value.cost or int(value.cost) != value.cost):
        return None
    return [value.quality, int(value.cost)]


def enumerate_catalog(genotypes, space, evaluate, *, deadline, emit, clock=time.perf_counter):
    """Charge each distinct finite candidate before compilation, once."""
    events, identities = [], set()
    reason = "catalog_exhausted"
    for genotype in genotypes:
        started = clock()
        if started >= deadline:
            reason = "time_budget"
            break
        payload = genotype_payload(genotype)
        identity = fingerprint(payload)
        if identity in identities:
            raise ValueError("A finite census cannot charge a candidate twice")
        identities.add(identity)
        attempt = len(events) + 1
        emit(dict(event="evaluation_started", attempt_id=attempt, canonical_attempt_key=identity,
                  charged_evaluations=attempt, genotype=payload, started_at=started))
        workflow_fingerprint = None
        try:
            workflow = compile_genotype(genotype, space)
            if type(workflow) is ValidationFailure:
                value = StructuralInvalid(workflow.violations)
            else:
                workflow_fingerprint = workflow.fingerprint
                value = evaluate(workflow)
        except Exception as error:
            value = CallbackFailure(type(error).__name__, str(error))
        ended = clock()
        fitness = _fitness(value)
        event = dict(event="evaluated", attempt_id=attempt, canonical_attempt_key=identity,
                     workflow_fingerprint=workflow_fingerprint, charged_evaluations=attempt, genotype=payload,
                     started_at=started, ended_at=ended, completed_within_deadline=ended <= deadline,
                     quality_accepted=value.quality_accepted if fitness is not None else None, fitness=fitness,
                     outcome=("GrammarFitness" if fitness is not None else "NumericalFailure"
                              if type(value) is GrammarFitness else type(value).__name__),
                     failure_details=({"code": value.code, "message": value.message}
                                      if type(value) in (CallbackFailure, ResourceFailure) else None),
                     failure=None if fitness is not None else str(value))
        events.append(event)
        emit(event)
        if ended > deadline:
            reason = "time_budget"
            break
    return dict(status="succeeded", stop_reason=reason, charged_evaluations=len(events), trace=events,
                cache_hits=0, repeated_failures=0, created_proposals=len(events))


def exact_two_block_table(space, blocks, evaluate, *, deadline, emit, clock=time.perf_counter):
    """Enumerate all nine cells of two three-choice scopes and fixed other scopes."""
    if validate_space(space) is not None or len(blocks) != 2 or len(set(blocks)) != 2:
        raise ValueError("A checked G1 space and two distinct scopes are required")
    domains = {domain.path: domain for domain in space.domains}
    if not set(blocks).issubset(domains) or any(
            len(domain.alternatives) != (3 if path in blocks else 1) for path, domain in domains.items()):
        raise ValueError("Only the two table scopes may have three alternatives")
    choices = (domain.alternatives for domain in space.domains)
    genotypes = (HeterogeneousGenotype(tuple(HeterogeneousGene(domain.path, choice)
                 for domain, choice in zip(space.domains, combination))) for combination in product(*choices))
    result = enumerate_catalog(genotypes, space, evaluate, deadline=deadline, emit=emit, clock=clock)
    eligible = [row for row in result["trace"] if _eligible(row)]
    front_indices = nondominated_indices((row["fitness"] for row in eligible), maximize=(False, False))
    return dict(result, expected_cells=9, complete=result["stop_reason"] == "catalog_exhausted"
                and result["charged_evaluations"] == 9, front=[eligible[index] for index in front_indices])


def _eligible(row):
    return row.get("event") == "evaluated" and row.get("outcome") == "GrammarFitness" and (
        row.get("completed_within_deadline") is True and row.get("quality_accepted") is True)


def _pilot(cv, pilot_path):
    from .heterogeneous_local import MODEL_SHA, pilot_gate

    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if (pilot["status"] != "completed" or pilot["model_sha"] != MODEL_SHA
            or pilot["roles_sha"] != cv.data.roles.sha256 or not pilot_gate(pilot["rows"])["ready_for_search"]):
        raise ValueError("The original local pilot must admit the bounded comparison")
    return pilot


def run_local_exact_table(cv, output, pilot_path, deadline):
    """Run the nine independent deployments before any expensive comparison."""
    from fedcore.algorithm.heterogeneous.cv import BlockRecipe
    from .heterogeneous_local import _check_artifact, quality_ok

    blocks = EXACT_BLOCKS
    output, pilot_path = Path(output), Path(pilot_path)
    control = _pilot(cv, pilot_path)["rows"]["dense_recovery"]
    _check_artifact(control, pilot_root=pilot_path.parent)
    chosen = []
    for domain in cv.space.domains:
        dense = next(recipe for recipe in domain.alternatives if recipe == BlockRecipe())
        recipes = (dense,)
        if domain.path in blocks:
            prune = min((recipe for recipe in domain.alternatives
                         if recipe.keep_channels is not None and recipe.rank is None and not recipe.ptq),
                        key=lambda recipe: recipe.keep_channels)
            svd = min((recipe for recipe in domain.alternatives
                       if recipe.rank is not None and recipe.keep_channels is None and not recipe.ptq),
                      key=lambda recipe: recipe.rank)
            recipes = (dense, prune, svd)
        chosen.append(replace(domain, alternatives=recipes))
    space = replace(cv.space, domains=tuple(chosen))
    work = output / "exact-cells"
    work.mkdir()
    artifacts = {}

    def evaluate(workflow):
        request_hard = min(deadline, time.perf_counter() + 360.)
        request_end = request_hard - REQUEST_FINALIZATION_SECONDS
        with bounded_request(output, workflow.fingerprint, request_hard):
            error, row = cv.evaluate(workflow, work / workflow.fingerprint, request_end)
        if error is not None:
            return error
        _check_artifact(row, pilot_root=work)
        receipt = work / workflow.fingerprint / "receipt.json"
        artifacts[workflow.fingerprint] = dict(row, receipt_sha256=sha(receipt))
        return GrammarFitness(row["quality"]["cross_entropy"], row["bytes"],
                              quality_ok(row["quality"], control["quality"]))

    table_deadline = deadline - ARM_FINALIZATION_SECONDS
    result = exact_two_block_table(space, blocks, evaluate, deadline=table_deadline,
                                  emit=lambda event: append(output / "exact-table.jsonl", **event))
    result.update(schema="heterogeneous_exact_two_block_v1", blocks=blocks, pilot_sha256=sha(pilot_path),
                  fitness_context=cv.data.roles.sha256 + ":Vsearch", artifacts=artifacts, absolute_deadline=table_deadline,
                  journal_sha256=sha(output / "exact-table.jsonl") if result["charged_evaluations"] else None,
                  admitted=result["complete"] and all(row["outcome"] == "GrammarFitness" for row in result["trace"]))
    result["evidence_sha256"] = fingerprint(result)
    publish(output / "exact-table.json", result)
    return result


def _verify_deployed_recipe(path, manifest_sha, workflow, genotype):
    """Match the recorded recipe against the sealed, exported representation."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != manifest_sha:
        raise ValueError("The deployment manifest changed before recipe verification")
    manifest = json.loads(raw)
    genes = genotype["genes"]
    if any(len(gene["aliases"]) != 1 for gene in genes):
        raise ValueError("The deployed recipe must name individual regions")
    recipes = {gene["aliases"][0]: gene["recipe"] for gene in genes}
    if len(genes) != len(recipes) or set(recipes) != set(BLOCK_PATHS):
        raise ValueError("The deployed recipe must cover the fixed CV regions exactly")
    expected_widths, expected_ranks, expected_quantized = [], [], set()
    expected_placement = []
    for region, width in zip(BLOCK_PATHS, BLOCK_OUTPUTS):
        recipe = recipes[region]
        keep, rank, ptq = (recipe[key] for key in ("keep_channels", "rank", "ptq"))
        if (type(ptq) is not bool or keep is not None and (type(keep) is not int or not 1 <= keep <= width)
                or rank is not None and (type(rank) is not int or not 1 <= rank <= width)):
            raise ValueError("Invalid deployment recipe dimensions")
        expected_widths.append(width if keep is None else keep)
        expected_ranks.append(rank)
        if ptq:
            expected_quantized.add(region + ".conv1")
            suffixes = (".conv2.0", ".conv2.1") if rank is not None else (".conv2",)
            expected_quantized.update(region + suffix for suffix in suffixes)
        if "ptq_placement" in recipe:
            placement = PTQPlacement.from_payload(recipe["ptq_placement"])
            if not ptq or any(path.rsplit(".", 1)[0] != region for path in placement.omit_output_qdq):
                raise ValueError("PTQ placement must belong to its quantized region")
            expected_placement.extend(placement.omit_output_qdq)
    representation = manifest["representation"]
    quantized = manifest["selected_conv_paths"]
    recorded_placement = manifest.get("ptq_placement", {}).get("policy")
    expected_policy = {"omit_output_qdq": sorted(expected_placement)} if expected_placement else None
    if (manifest["workflow_fingerprint"] != workflow or representation["version"] != 1
            or representation["block_widths"] != expected_widths or representation["conv2_ranks"] != expected_ranks
            or len(quantized) != len(expected_quantized) or set(quantized) != expected_quantized
            or recorded_placement != expected_policy
            or set(manifest["selected_conv_nodes"]) != expected_quantized):
        raise ValueError("The deployed representation differs from the recorded recipe")


def validate_exact_table(path, pilot_path):
    """Recheck the sealed cells, package receipts and independently derived front."""
    from .heterogeneous_local import _check_artifact, quality_ok

    path, pilot_path = Path(path), Path(pilot_path)
    table = json.loads(path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    trace = table["trace"]
    control = pilot["rows"]["dense_recovery"]
    roles = pilot["roles_sha"] + ":Vsearch"
    evidence = {key: value for key, value in table.items() if key != "evidence_sha256"}
    if (table["schema"] != "heterogeneous_exact_two_block_v1" or table["admitted"] is not True
            or table["status"] != "succeeded" or table["stop_reason"] != "catalog_exhausted"
            or table["complete"] is not True or table["expected_cells"] != 9
            or table["charged_evaluations"] != 9 or len(trace) != 9
            or table["pilot_sha256"] != sha(pilot_path) or table["fitness_context"] != roles
            or tuple(table["blocks"]) != EXACT_BLOCKS or table["evidence_sha256"] != fingerprint(evidence)):
        raise ValueError("Provide the complete sealed nine-cell table from the same frozen pilot")
    ledger_path = path.with_suffix(".jsonl")
    if sha(ledger_path) != table["journal_sha256"]:
        raise ValueError("The charged nine-cell journal changed")
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    if len(ledger) != 18 or ledger[1::2] != trace:
        raise ValueError("The charged journal must contain the start and terminal record for each cell")

    selections, fixed_scopes, identities, workflows = set(), None, set(), set()
    artifacts = table["artifacts"]
    artifact_dir = path.parent / "exact-cells"
    for number, (started, row) in enumerate(zip(ledger[::2], trace), 1):
        tagged = row["genotype"]
        keys = ("attempt_id", "canonical_attempt_key", "charged_evaluations", "genotype", "started_at")
        identity, workflow = row["canonical_attempt_key"], row["workflow_fingerprint"]
        values = row["fitness"]
        if (row["event"] != "evaluated" or row["outcome"] != "GrammarFitness"
                or started["event"] != "evaluation_started" or any(started[key] != row[key] for key in keys)
                or number != row["attempt_id"] or number != row["charged_evaluations"]
                or identity != fingerprint(tagged) or identity in identities or workflow in workflows
                or not isinstance(workflow, str) or not workflow or row["completed_within_deadline"] is not True
                or not 0 <= row["started_at"] <= row["ended_at"] <= table["absolute_deadline"]
                or type(row["quality_accepted"]) is not bool
                or type(values) is not list or len(values) != 2 or _fitness(GrammarFitness(*values)) is None):
            raise ValueError("A table cell has invalid, duplicate, late or incomplete fitness")
        genes = tagged["genes"]
        if any(len(gene["aliases"]) != 1 for gene in genes):
            raise ValueError("Each checked table gene must address one region")
        recipes = {gene["aliases"][0]: gene["recipe"] for gene in genes}
        if len(genes) != len(recipes) or not set(EXACT_BLOCKS).issubset(recipes):
            raise ValueError("Both table regions must be present in each distinct canonical plan")
        fixed = {name: recipe for name, recipe in recipes.items() if name not in EXACT_BLOCKS}
        if fixed_scopes is None:
            fixed_scopes = fixed
        elif fixed_scopes != fixed:
            raise ValueError("A third region changed between table cells")
        selections.add(tuple(fingerprint(recipes[name]) for name in EXACT_BLOCKS))
        identities.add(identity)
        workflows.add(workflow)

        artifact = artifacts[workflow]
        manifest = _check_artifact(artifact, pilot_root=artifact_dir)
        _verify_deployed_recipe(manifest, artifact["manifest_sha"], workflow, tagged)
        attempt = manifest.parent.parent / "receipt.json"
        if sha(attempt) != artifact["receipt_sha256"]:
            raise ValueError("A nine-cell deployment receipt changed")
        receipt = json.loads(attempt.read_text(encoding="utf-8"))
        quality = artifact["quality"]
        if (receipt["status"] != "succeeded" or receipt["validation_identity"] != roles
                or receipt["validation_rows"] != 4000 or quality["rows"] != 4000
                or receipt["workflow_fingerprint"] != workflow or artifact["workflow"] != workflow
                or any(receipt[key] != artifact[key] for key in ("manifest", "manifest_sha", "bytes", "quality"))
                or values != [quality["cross_entropy"], artifact["bytes"]]
                or row["quality_accepted"] != quality_ok(quality, control["quality"])):
            raise ValueError("A nine-cell receipt does not support its reported Vsearch score")

    if len(selections) != 9 or any(len(set(column)) != 3 for column in zip(*selections)) or set(artifacts) != workflows:
        raise ValueError("Expected the complete Cartesian product of three recipes in each of two regions")
    eligible = [row for row in trace if _eligible(row)]
    front_indices = nondominated_indices((row["fitness"] for row in eligible), maximize=(False, False))
    if table["front"] != [eligible[index] for index in front_indices]:
        raise ValueError("The reported nine-cell front does not match the checked measurements")


def compare_progress(result, *, started_at, arm_deadline, scales, reference, limits):
    """Read the paid trace once at each common count and time boundary."""
    from .search import hypervolume_2d

    if (len(scales) != 2 or len(reference) != 2 or any(
            not math.isfinite(value) or value <= 0 for value in (*scales, *reference))):
        raise ValueError("The comparison needs one positive finite scale and reference in each objective")
    attempt_rows = [row for row in result["trace"] if row["event"] == "evaluated"]
    eligible, snapshots = [], []

    def summary():
        return dict(hypervolume=hypervolume_2d(
            ((row["fitness"][0] / scales[0], row["fitness"][1] / scales[1]) for row in eligible), reference),
            best_ce=[min((row["fitness"][0] for row in eligible if row["fitness"][1] <= cap), default=None)
                     for cap in limits])

    for row in attempt_rows:
        if row["ended_at"] <= arm_deadline and _eligible(row):
            eligible.append(row)
        snapshots.append(dict(attempts=row["charged_evaluations"],
                              elapsed_seconds=min(row["ended_at"], arm_deadline) - started_at, **summary()))
    observed_attempts = sum(row["started_at"] < arm_deadline for row in attempt_rows)
    def family_assignment(row):
        return tuple((gene["recipe"]["keep_channels"] is not None, gene["recipe"]["rank"] is not None,
                      gene["recipe"]["ptq"]) for gene in row["genotype"]["genes"])

    families = [family_assignment(row) for row in eligible]
    return dict(curve=snapshots, at_deadline=dict(attempts=observed_attempts, **summary()),
                finite_eligible=len(eligible), distinct_family_assignments=len(set(families)),
                mixed_family_attempts=sum(len(set(assignment)) > 1 for assignment in families))


def sms_emoa_2d_step(points, reference):
    """One-offspring 2D hypervolume-contribution control for the cheap table."""
    from .search import hypervolume_2d

    if len(points) < 2:
        raise ValueError("A steady-state step needs a population and one added point")
    worst = tuple(range(len(points)))
    while True:
        front = nondominated_indices((points[index] for index in worst), maximize=(False, False))
        if len(front) == len(worst):
            break
        first = {worst[index] for index in front}
        worst = tuple(index for index in worst if index not in first)
    volume = hypervolume_2d((points[index] for index in worst), reference)
    remove = min(worst, key=lambda index: (volume - hypervolume_2d(
        (points[other] for other in worst if other != index), reference), -index))
    return tuple(index for index in range(len(points)) if index != remove)


def _comparison_pairs(comparison, searches):
    if comparison is Comparison.SURVIVAL:
        contrasts = ((mode.value, SurvivorSelection.LEGACY.value) for mode in SurvivorSelection
                     if mode is not SurvivorSelection.LEGACY)
        contrasts = tuple(contrasts)
    elif comparison is Comparison.H1:
        contrasts = (("heterogeneous", "homogeneous"),)
    else:
        contrasts = (("E1", "E0"), ("E2", "E1"))
    pairs = []
    known = {(row["seed"], row["name"]): row for row in searches}
    for seed, (left, right) in product(SEEDS, contrasts):
        lhs, rhs = known.get((seed, left)), known.get((seed, right))
        row = dict(seed=seed, left=left, right=right, status="incomplete_pair",
                   attempt_comparison="incomplete", time_comparison="incomplete")
        if lhs and rhs:
            statuses = {lhs["status"], rhs["status"]}
            if statuses <= {"complete", "exhaustive"}:
                matched = min(lhs["charged_attempts"], rhs["charged_attempts"])
                a, b = (arm["progress"]["curve"][matched - 1] for arm in (lhs, rhs))
                row.update(status="complete_pair", attempt_comparison="complete", attempts=matched,
                           hypervolume_difference_at_attempts=a["hypervolume"] - b["hypervolume"])
            if lhs.get("resumed_timing") or rhs.get("resumed_timing"):
                row["time_comparison"] = "not_comparable_resumed_arm"
            elif statuses <= {"complete", "exhaustive", "time_limited"}:
                final_a, final_b = (arm["progress"]["at_deadline"] for arm in (lhs, rhs))
                row.update(time_comparison="complete",
                           hypervolume_difference_at_deadline=final_a["hypervolume"] - final_b["hypervolume"],
                           left_best_ce=final_a["best_ce"], right_best_ce=final_b["best_ce"])
                if row["attempt_comparison"] != "complete":
                    row["status"] = "timed_pair_only"
        pairs.append(row)
    return pairs


def _arm_status(result, *, census, catalog, paid_attempts):
    if result["status"] not in ("succeeded", "no_valid_fitness"):
        return "incomplete"
    infrastructure_failure = any(
        row.get("outcome") in {"ResourceFailure", "CallbackFailure"}
        and (row.get("failure_details") or {}).get("code") != "TimeoutError" for row in result["trace"])
    if infrastructure_failure:
        return "incomplete"
    reason, charged = result["stop_reason"], result["charged_evaluations"]
    if census and reason == "catalog_exhausted" and charged == catalog:
        return "exhaustive"
    if not census and reason == "evaluation_budget" and charged == paid_attempts:
        return "complete"
    return "time_limited" if reason == "time_budget" else "incomplete"


def _h1_starting_recipes(space, pilot_rows):
    from .heterogeneous_pilot import fixed_genotypes

    fixed = fixed_genotypes(space, H1_INITIAL_RECIPES)
    workflows = {}
    for name, genotype in fixed.items():
        workflow = compile_genotype(genotype, space)
        if (len({recipe_family(gene.recipe) for gene in genotype.genes}) != 1
                or isinstance(workflow, ValidationFailure)
                or workflow.fingerprint != pilot_rows[name]["workflow"]):
            raise ValueError(f"H1 starting recipe differs from the admitted pilot: {name}")
        workflows[name] = workflow.fingerprint
    return tuple(fixed.values()), workflows


def _h1_shared_initial(space, population, seed, fixed):
    if len(fixed) > population or len(set(fixed)) != len(fixed):
        raise ValueError("H1 requires distinct fixed recipes within the shared population")
    sampled = common_initial(space, population, seed, homogeneous_only=True)
    # Sampling population entries leaves enough distinct entries after removing at most len(fixed).
    extra = tuple(item for item in sampled if item not in fixed)
    return (*fixed, *extra[:population - len(fixed)])


def h2_phase_evidence(trace, arm, *, paid_attempts=PAID_ATTEMPTS):
    mutations = {row["proposal_id"]: row for row in trace
                 if row["event"] == "variation" and row.get("operator") == "grammar_mutation"}
    proposed = Counter((row["mutation_details"]["stage"], row["kind"]) for row in mutations.values())
    paid, mismatched = Counter(), []
    for event in trace:
        if event["event"] != "evaluation_started" or event["attempt_id"] <= POPULATION:
            continue
        attempt = event["attempt_id"]
        expected = policy_for(arm, charged=attempt - 1, maximum=paid_attempts, initial=POPULATION).stage
        mutation = mutations.get(event["proposal_id"])
        stage, kind = (mutation["mutation_details"]["stage"], mutation["kind"]) if mutation else ("unattributed", "none")
        paid[stage, kind] += 1
        if stage != expected:
            mismatched.append(dict(attempt=attempt, stage=stage, expected=expected))

    def counts(counter):
        return [dict(stage=stage, action=action, count=count) for (stage, action), count in sorted(counter.items())]

    return dict(proposed=counts(proposed), paid=counts(paid), mismatched=mismatched)


def _search_config(comparison, seed, population, paid_attempts):
    h2 = comparison is Comparison.H2
    return GrammarSearchConfig(seed=seed, population_size=population, generations=64,
        max_evaluations=paid_attempts, max_seconds=ARM_SECONDS, max_proposals=PROPOSALS,
        mutation_only=comparison is Comparison.H1,
        paid_batch_boundaries=paid_phase_boundaries(paid_attempts, population) if h2 else (),
        stagnation_timeout_minutes=H2_STAGNATION_TIMEOUT_MINUTES if h2 else None)


def run_local_comparison(cv, output, pilot_path, deadline, comparison, *, paid_attempts=PAID_ATTEMPTS, replay=None):
    """Run one guarded local package using the existing recovery and heldout loaders."""
    from fedcore.algorithm.heterogeneous.backend import inspect_deployment_files
    from fedcore.algorithm.heterogeneous.selection import CandidateMeasurement, ObjectiveProfile, seal_storage_finalists
    from .heterogeneous_local import RECIPES, _check_artifact, quality_ok, report_sealed

    runs = comparison_runs(comparison)
    if (type(paid_attempts) is not int or not POPULATION < paid_attempts <= PAID_ATTEMPTS
            or comparison is Comparison.SURVIVAL and paid_attempts != PAID_ATTEMPTS):
        raise ValueError("A reduced H1/H2 paid budget must exceed the shared population size")
    pilot_path = Path(pilot_path)
    pilot = _pilot(cv, pilot_path)
    baseline_row, control_row = (pilot["rows"][name] for name in ("S0", "dense_recovery"))
    baseline, control = (inspect_deployment_files(_check_artifact(row, pilot_root=pilot_path.parent))
                         for row in (baseline_row, control_row))
    s0 = baseline.package_bytes
    limits = storage_caps(s0)
    quality_context = cv.data.roles.sha256 + ":Vsearch"
    quality = control_row["quality"]
    threshold_ce = quality["cross_entropy"] + .05
    profile = ObjectiveProfile("onnxruntime_cpu_quality", control.backend, quality_context,
                               max(0., quality["accuracy"] - .02), threshold_ce)
    scales = (max(quality["cross_entropy"], .05), s0)
    reference = (threshold_ce / scales[0] + .1, 1.10)
    catalog = homogeneous_catalog_size(cv.space) if comparison is Comparison.H1 else None
    if catalog is not None and catalog < 1:
        raise ValueError("The fixed G1 catalog has no homogeneous family across all scopes")
    population = min(POPULATION, catalog) if catalog is not None else POPULATION
    fixed_initial, starting_workflows = _h1_starting_recipes(cv.space, pilot["rows"]) if catalog is not None else ((), {})
    h2 = comparison is Comparison.H2
    batch_boundaries = paid_phase_boundaries(paid_attempts, population) if h2 else ()
    out = Path(output)
    publish(out / "comparison-plan.json", dict(comparison=comparison.value, seeds=SEEDS,
        paid_attempts=paid_attempts, proposal_limit=PROPOSALS, arm_seconds=ARM_SECONDS,
        search_seconds=ARM_SECONDS - ARM_FINALIZATION_SECONDS, arm_finalization_seconds=ARM_FINALIZATION_SECONDS,
        request_finalization_seconds=REQUEST_FINALIZATION_SECONDS,
        population=population, arms=[dict(name=run.name, parent_selection="SPEA2", survivor_update=run.survival.update)
                                     for run in runs], homogeneous_catalog_size=catalog,
        scales=scales, reference=reference, storage_caps=limits, baseline=baseline_row, control=control_row,
        pilot_sha256=sha(pilot_path), objective_profile=OBJECTIVES.describe(), fitness_context=quality_context,
        **({"starting_recipe_workflows": starting_workflows} if fixed_initial else {}),
        **({"paid_batch_boundaries": batch_boundaries, "stagnation_timeout_minutes": H2_STAGNATION_TIMEOUT_MINUTES,
            "crossover_probability": 1., "report_stage": "separate_cpu"} if h2 else {})))
    results, finalists = [], {"dense": control_row}
    fixed_rows = [(name, pilot["rows"][name]) for name in RECIPES
                  if quality_ok(pilot["rows"][name]["quality"], control_row["quality"])]
    for percent, limit in zip(STORAGE_PERCENTS, limits):
        fixed = min((item for item in fixed_rows if item[1]["bytes"] <= limit),
                    key=lambda item: (item[1]["quality"]["cross_entropy"], item[1]["bytes"], item[0]),
                    default=None)
        if fixed is not None:
            _, row = fixed
            _check_artifact(row, pilot_root=pilot_path.parent)
            finalists[f"fixed-{percent}"] = row
    for position, seed in enumerate(SEEDS):
        prefix = (_h1_shared_initial(cv.space, population, seed, fixed_initial) if fixed_initial
                  else common_initial(cv.space, population, seed))
        publish(out / f"prefix-{seed}.json", [genotype_payload(item) for item in prefix])
        for run in (runs if position == 0 else runs[::-1]):
            name = f"{seed}-{run.name}"
            resume_arm = h2 and replay is not None and name == "101-E0"
            arm_seconds = ARM_SECONDS - (replay.supervisor["elapsed"] if resume_arm else 0.)
            if time.perf_counter() + arm_seconds >= deadline:
                results.append(dict(seed=seed, name=run.name, status="insufficient_remaining_window"))
                continue
            work = out / name
            work.mkdir()
            observations = {}
            started = time.perf_counter()
            arm_hard = started + arm_seconds
            arm_end = arm_hard - ARM_FINALIZATION_SECONDS

            def evaluate(workflow):
                if resume_arm:
                    require_time(arm_end)
                    archived = replay.archived(workflow, work)
                    if archived is not None:
                        score, observation = archived
                        observations[workflow.fingerprint] = observation
                        return score
                request_seconds = 359. if resume_arm and replay.attempt == 15 else 360.
                request_hard = min(arm_hard, time.perf_counter() + request_seconds)
                request_end = min(arm_end, request_hard - REQUEST_FINALIZATION_SECONDS)
                with bounded_request(out, workflow.fingerprint, request_hard):
                    error, observation = cv.evaluate(workflow, work / workflow.fingerprint, request_end)
                if error is not None:
                    return error
                observations[workflow.fingerprint] = observation
                return GrammarFitness(observation["quality"]["cross_entropy"], observation["bytes"],
                                      quality_ok(observation["quality"], control_row["quality"]))

            def emit(row):
                if resume_arm:
                    replay.check_event(row)
                append(work / "search.jsonl", **row)

            def log_phase(row):
                if row["phase"] in ("parent_selection", "survivor_selection", "candidate_evaluation"):
                    append(work / "phases.jsonl", **row)

            census = run.homogeneous and catalog <= paid_attempts
            with bounded_request(out, name, arm_hard, record="active-arm.json"):
                if census:
                    prefix_keys = {fingerprint(item) for item in prefix}
                    tail = (item for item in homogeneous_genotypes(cv.space) if fingerprint(item) not in prefix_keys)
                    result = enumerate_catalog((*prefix, *tail), cv.space, evaluate, deadline=arm_end, emit=emit)
                else:
                    config = _search_config(comparison, seed, population, paid_attempts)
                    result = run_search(cv.space, config, evaluate, arm=run.arm, fitness_context=quality_context,
                        initial_genotypes=prefix, absolute_deadline=arm_end, trace_callback=emit, phase_callback=log_phase,
                        survivor_selection=run.survival, homogeneous_only=run.homogeneous, objectives=OBJECTIVES)
            if resume_arm and not replay.past_pending_check:
                raise ValueError("H2 resume refused new work because the original prefix did not replay")
            charged = result["charged_evaluations"]
            status = _arm_status(result, census=census, catalog=catalog, paid_attempts=paid_attempts)
            phases_h2 = h2_phase_evidence(result["trace"], run.arm, paid_attempts=paid_attempts) if h2 else None
            if h2 and (phases_h2["mismatched"] or any(not row["completed_within_deadline"]
                    for row in result["trace"] if row["event"] == "evaluated")):
                status = "incomplete"
            progress = compare_progress(result, started_at=started, arm_deadline=arm_end, scales=scales,
                                        reference=reference, limits=limits)
            phases_path = work / "phases.jsonl"
            phases = [json.loads(line) for line in phases_path.read_text(encoding="utf-8").splitlines()
                      ] if phases_path.is_file() else []
            row = dict(seed=seed, name=run.name, status=status, stop_reason=result["stop_reason"], progress=progress,
                       parent_selection="SPEA2" if not census else None,
                       survivor_update=run.survival.update if not census else None,
                       charged_attempts=charged, proposals=result["created_proposals"], cache_hits=result["cache_hits"],
                       repeated_failures=result["repeated_failures"],
                       phases_seconds={phase: math.fsum(item["completed_at"] - item["started_at"]
                                                      for item in phases if item["phase"] == phase)
                                       for phase in ("parent_selection", "survivor_selection", "candidate_evaluation")})
            if h2:
                row["mutation_phases"] = phases_h2
            if resume_arm:
                row["resumed_timing"] = dict(archived_seconds=replay.supervisor["elapsed"],
                                              continuation_seconds=time.perf_counter() - started)
            if status in ("complete", "exhaustive", "time_limited"):
                candidates, by_identity = [], {}
                for event in result["trace"]:
                    if not _eligible(event):
                        continue
                    observed = observations[event["workflow_fingerprint"]]
                    artifact = inspect_deployment_files(_check_artifact(observed, pilot_root=work))
                    identity = event["canonical_attempt_key"]
                    by_identity[identity] = observed
                    candidates.append(CandidateMeasurement(identity, artifact, profile.hardware, "Vsearch",
                        quality_context, True, True, observed["quality"]["cross_entropy"], observed["quality"]["accuracy"]))
                sealed = seal_storage_finalists(candidates, profile, storage_limits=limits,
                                                baseline=baseline, control=control)
                publish(work / "selection.json", sealed)
                for percent, finalist in zip(STORAGE_PERCENTS, sealed["finalists"]):
                    if finalist["identity"] is not None:
                        finalists[f"{name}-{percent}"] = by_identity[finalist["identity"]]
                row["selection_sha256"] = sha(work / "selection.json")
            publish(work / "search-result.json", row)
            results.append(row)
    seal = out / "comparison-selection.json"
    publish(seal, finalists)
    comparisons = _comparison_pairs(comparison, results)
    panel_status = ("completed" if all(row["attempt_comparison"] == "complete" for row in comparisons)
                    else "completed_by_time" if all(row["time_comparison"] == "complete" for row in comparisons)
                    else "incomplete")
    summary = dict(comparison=comparison.value, searches=results, pairs=comparisons, selection_sha256=sha(seal),
                   status=panel_status)
    if replay is not None and replay.past_pending_check:
        summary["resume"] = replay.proof()
    publish(out / "comparison-vsearch.json", summary)
    if not h2 and panel_status in ("completed", "completed_by_time"):
        summary["vreport"] = report_sealed(cv, seal, deadline,
            max_finalists=1 + len(limits) + len(runs) * len(SEEDS) * len(limits))
    return summary
