"""Closed grammar operators wired into the existing FedcoreEvoOptimizer.

GOLEM owns selection, inheritance and stopping. The adapter encodes choices,
compiles proposals and charges attempts. H2 can bound evaluation chunks within reproduction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import contextmanager
from collections.abc import Callable
from datetime import timedelta
import hashlib
import json
import math
import random
import time

from fedcore.metrics.pareto import nondominated_indices
from .compression_grammar import (CompressionGenotype, GrammarSpace, MutationKind,
    compile_genotype, crossover_genotypes, generate_genotype, genotype_payload,
    mutate_genotype, normalize_genotype, validate_grammar_space)
from .grammar_execution import (CallbackFailure, NumericalFailure, ResourceFailure,
    StructuralInvalid)
from .plans import ValidationFailure, Violation
from .search_selection import SearchObjectives, SurvivorSelection, age2_truncation, survivor_indices


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class GrammarSearchConfig:
    seed: int = 0
    population_size: int = 4
    generations: int = 3
    max_evaluations: int = 12
    max_seconds: float = 60.0
    mutation_only: bool = False
    max_proposals: int | None = None
    paid_batch_boundaries: tuple[int, ...] = ()
    stagnation_timeout_minutes: float | None = None

    def __post_init__(self):
        for key in ("seed", "population_size", "generations", "max_evaluations"):
            if type(getattr(self, key)) is not int or getattr(self, key) < (0 if key == "seed" else 1):
                raise ValueError(f"Invalid {key}")
        if (not _finite(self.max_seconds)
                or self.max_seconds <= 0 or type(self.mutation_only) is not bool):
            raise ValueError("Finite positive wall-time and explicit mutation_only are required")
        if self.max_proposals is not None and (type(self.max_proposals) is not int or self.max_proposals < 1):
            raise ValueError("max_proposals must be None or a positive integer")
        boundaries = self.paid_batch_boundaries
        if (type(boundaries) is not tuple or any(type(n) is not int or not self.population_size < n < self.max_evaluations
                for n in boundaries) or boundaries != tuple(sorted(set(boundaries)))):
            raise ValueError("Paid batch boundaries must be strictly ordered inside the variation budget")
        if self.stagnation_timeout_minutes is not None and (not _finite(self.stagnation_timeout_minutes)
                or self.stagnation_timeout_minutes <= 0):
            raise ValueError("Use a finite positive GOLEM stagnation timeout in minutes")


@dataclass(frozen=True)
class GrammarFitness:
    """Finite minimization fitness from the caller's explicit heldout context."""
    quality: float
    cost: float
    quality_accepted: bool = True
    extra: tuple[float, ...] = ()

    @property
    def values(self):
        return (self.quality, self.cost, *self.extra)


@dataclass(frozen=True)
class GrammarMutationDecision:
    """A checked domain planner may describe one atomic variation."""
    genotype: object
    kind: str
    details: tuple[tuple[str, str | int | float | bool], ...] = ()


@dataclass(frozen=True)
class GrammarAdapter:
    """Runtime capabilities for one checked finite metadata grammar.

    This is an interpreter boundary, never part of a genotype or checked plan.
    GOLEM reproduction, selection, cache, charging and trace remain common.
    """
    validate_space: Callable
    normalize: Callable
    generate: Callable
    mutate: Callable
    crossover: Callable
    compile: Callable
    payload: Callable
    domain: str = "closed frozen-M0 compression grammar"
    context_guard: Callable | None = None
    mutation_planner: Callable | None = None


G3_GRAMMAR_ADAPTER = GrammarAdapter(
    lambda space: validate_grammar_space(space),
    lambda genotype, space: normalize_genotype(genotype, space),
    lambda space, **options: generate_genotype(space, **options),
    lambda genotype, space, **options: mutate_genotype(genotype, space, **options),
    lambda first, second, space, **options: crossover_genotypes(first, second, space, **options),
    lambda genotype, space: compile_genotype(genotype, space),
    lambda genotype: genotype_payload(genotype))


class _BudgetStop(BaseException):
    pass


class _ContextInvalidStop(BaseException):
    pass


class _TraceCallbackStop(BaseException):
    def __init__(self, failure):
        self.failure = failure


@dataclass
class _SearchBudget:
    """Owned counters; reserving crossover's two children is atomic."""
    max_evaluations: int
    max_proposals: int | None
    deadline: float
    attempts: int = 0
    proposals: int = 0
    stopped_by: str | None = None

    def reason(self, now, *, include_proposals=True):
        if self.stopped_by is not None:
            return self.stopped_by
        if self.attempts >= self.max_evaluations:
            return "evaluation_budget"
        if now >= self.deadline:
            return "time_budget"
        if include_proposals and self.max_proposals is not None and self.proposals >= self.max_proposals:
            return "proposal_budget"
        return None

    def reserve_proposals(self, count, now):
        reason = self.reason(now)
        if reason is None and self.max_proposals is not None and self.proposals + count > self.max_proposals:
            reason = "proposal_budget"
        if reason is not None:
            self.stopped_by = reason
            raise _BudgetStop()
        first = self.proposals + 1
        self.proposals += count
        return tuple(range(first, self.proposals + 1))

    def charge_evaluation(self, now):
        # Reaching the proposal cap still permits assessment of already-created
        # children. Only creation of another proposal is forbidden by that cap.
        reason = self.reason(now, include_proposals=False)
        if reason is not None:
            self.stopped_by = reason
            raise _BudgetStop()
        self.attempts += 1
        return self.attempts


def _solution_id(genotype, adapter=G3_GRAMMAR_ADAPTER):
    payload = adapter.payload(genotype)
    payload["genes"].sort(key=lambda item: tuple(item["aliases"]))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False,
        separators=(",", ":")).encode()).hexdigest()


def grammar_graph(genotype):
    """One native GOLEM node carries only an immutable genotype."""
    from golem.core.optimisers.graph import OptGraph, OptNode
    return OptGraph([OptNode({"name": "compression_genotype", "params": {"genotype": genotype}})])


def graph_genotype(graph, space, *, adapter=G3_GRAMMAR_ADAPTER):
    """Checked native adapter boundary; no unknown params or topology allowed."""
    try:
        if (len(graph.nodes) != 1 or graph.nodes[0].nodes_from
                or set(graph.nodes[0].parameters) != {"genotype"}
                or graph.nodes[0].name != "compression_genotype"):
            return ValidationFailure((Violation("InvalidGrammarGraph", "graph", "Exactly one named genotype node with no parents or unrelated parameters is required"),))
        return adapter.normalize(graph.nodes[0].parameters["genotype"], space)
    except (AttributeError, TypeError, KeyError):
        return ValidationFailure((Violation("InvalidGrammarGraph", "graph", "A native one-node GOLEM grammar graph is required"),))


def run_grammar_search(space, config, evaluate, *, fitness_context, initial_genotypes=None,
                       absolute_deadline=None, trace_callback=None, phase_callback=None,
                       grammar_adapter=G3_GRAMMAR_ADAPTER, strict_deadline=False,
                       charge_before_compile=False, objectives=None,
                       survivor_selection=SurvivorSelection.LEGACY):
    """Run actual FedcoreEvoOptimizer with grammar mutation and crossover.

    ``evaluate(CheckedWorkflow)`` returns GrammarFitness or an explicit failure.
    Its model, data, evaluator and optional stores remain owned by the caller.
    Failed attempts are charged and receive GOLEM null fitness; finite quality
    rejections retain their real fitness and separate acceptance metadata.

    ``absolute_deadline`` uses ``time.perf_counter`` in the caller's process;
    it includes work before this entry point, including the imports below.
    ``trace_callback(event)`` receives each event immediately. Ordinary callback
    exceptions remain typed failures; a caller-owned BaseException can signal a
    fatal package stop. The default configuration preserves the old limits.
    """
    if (type(grammar_adapter) is not GrammarAdapter or type(strict_deadline) is not bool
            or type(charge_before_compile) is not bool):
        raise ValueError("A typed grammar adapter and explicit deadline mode are required")
    adapter = grammar_adapter
    if adapter.context_guard is not None and not callable(adapter.context_guard):
        raise ValueError('context_guard must be callable or None')
    if adapter.mutation_planner is not None and not callable(adapter.mutation_planner):
        raise ValueError('mutation_planner must be callable or None')
    failure = adapter.validate_space(space)
    if failure is not None:
        return {"status": "structurally_invalid", "failure": failure, "charged_evaluations": 0, "trace": []}
    if (type(config) is not GrammarSearchConfig or not callable(evaluate)
            or type(fitness_context) is not str or not fitness_context):
        raise ValueError("Search config, callable evaluation and explicit heldout fitness context are required")
    if absolute_deadline is not None and not _finite(absolute_deadline):
        raise ValueError("absolute_deadline must be a finite perf_counter timestamp")
    if trace_callback is not None and not callable(trace_callback):
        raise ValueError("trace_callback must be callable or None")
    if phase_callback is not None and not callable(phase_callback):
        raise ValueError("phase_callback must be callable or None")
    if objectives is not None and type(objectives) is not SearchObjectives:
        raise ValueError("Pass a frozen, typed SearchObjectives profile")
    if type(survivor_selection) is not SurvivorSelection:
        raise ValueError("Pass an explicit SurvivorSelection mode")
    directions = objectives.directions if objectives is not None else (False, False)
    if directions[:2] != (False, False):
        raise ValueError("Heldout loss and deployment cost are minimization objectives")
    from golem.core.adapter import IdentityAdapter
    from golem.core.optimisers.genetic.gp_params import GPAlgorithmParameters
    from golem.core.optimisers.genetic.operators.crossover import CrossoverTypesEnum
    from golem.core.optimisers.genetic.operators.selection import SelectionTypesEnum
    from golem.core.optimisers.objective import Objective
    from golem.core.optimisers.optimization_parameters import GraphRequirements
    from golem.core.optimisers.optimizer import GraphGenerationParams
    from fedcore.interfaces.fedcore_optimizer import FedcoreEvoOptimizer
    import numpy as np

    rng, started, trace, observations = random.Random(config.seed), time.perf_counter(), [], {}
    deadline = min(started + config.max_seconds, absolute_deadline) if absolute_deadline is not None else started + config.max_seconds
    budget = _SearchBudget(config.max_evaluations, config.max_proposals, deadline)
    measured_genotypes, proposal_metadata, latest_proposals, reads = {}, {}, {}, {}
    deadline_eligible = set()
    cache_hits, component_reads, repeated_failures = 0, 0, 0
    stop_reason, optimizer, trace_failure = "optimizer_stopped", None, None
    callback_working = True
    # The opt-in independent-CV contract charges a canonical genotype before
    # compilation, including failures. Legacy callers keep workflow-keyed
    # accounting. Actual workflow fingerprints remain distinct from cache keys.
    compiled_fingerprints = {}

    def identity_metadata(identity):
        if charge_before_compile:
            return {'workflow_fingerprint': compiled_fingerprints.get(identity),
                    'canonical_attempt_key': identity}
        return {'workflow_fingerprint': identity}
    context_failure = None

    def check_context():
        nonlocal context_failure
        if context_failure is None and adapter.context_guard is not None:
            try:
                checked=adapter.context_guard()
            except Exception as error:
                checked=CallbackFailure(type(error).__name__,str(error))
            if checked is not None:
                context_failure=(checked if type(checked) in (StructuralInvalid,NumericalFailure,ResourceFailure,CallbackFailure)
                                 else CallbackFailure('InvalidContextGuardResult','Return None or a typed execution failure'))
        if context_failure is not None:raise _ContextInvalidStop()

    @contextmanager
    def phase(name, **metadata):
        first = time.perf_counter() if phase_callback is not None else None
        try:
            yield
        finally:
            if phase_callback is not None:
                phase_callback({"phase": name, "started_at": first,
                    "completed_at": time.perf_counter(), **metadata})

    def emit(event, **values):
        nonlocal callback_working
        timestamp = time.perf_counter()
        record = {"event": event, "timestamp": timestamp, "elapsed_seconds": timestamp - started, **values}
        trace.append(record)
        if trace_callback is not None and callback_working:
            try:
                trace_callback(dict(record))
            except Exception as error:
                callback_working = False
                raise _TraceCallbackStop(CallbackFailure(type(error).__name__, str(error)))
        return record

    def exhausted():
        return budget.reason(time.perf_counter()) is not None

    def checked_graph(graph):
        # Preserve the historical G3 adapter effect boundary for callers and
        # existing recording tests that replace its two-argument decoder.
        return (graph_genotype(graph, space) if adapter is G3_GRAMMAR_ADAPTER else
                graph_genotype(graph, space, adapter=adapter))

    def decode(graph):
        genotype = checked_graph(graph)
        if isinstance(genotype, ValidationFailure):
            raise ValueError("Structurally invalid grammar graph")
        return genotype

    def proposal(genotype, operator, parents, number, *, operator_started, kind=None):
        identity = _solution_id(genotype, adapter)
        metadata = {"proposal_id": number, "proposal_number": number,
            "canonical_solution_id": identity, "genotype": adapter.payload(genotype),
            "operator": operator, "parents": parents, "kind": kind,
            "started_at": operator_started, "ended_at": time.perf_counter()}
        proposal_metadata[number] = metadata
        latest_proposals[identity] = number
        with phase("proposal_graph_creation", proposal_id=number):
            graph = grammar_graph(genotype)
        # GOLEM copies graph objects during variation; this metadata follows
        # those copies without changing the checked one-node genotype payload.
        graph._compression_proposal_id = number
        emit("proposal", **metadata, created_proposals=budget.proposals)
        return graph

    def mutate(graph, **kwargs):
        operator_started = time.perf_counter()
        number, = budget.reserve_proposals(1, operator_started)
        parent = decode(graph)
        details = {}
        if adapter.mutation_planner is None:
            kind = rng.choice((MutationKind.CHOICE, MutationKind.SCOPE))
            child = adapter.mutate(parent, space, kind=kind, seed=rng.randrange(2**32))
            kind_name = kind.value
        else:
            decision = adapter.mutation_planner(parent, space,
                seed=rng.randrange(2**32), charged=budget.attempts,
                maximum=config.max_evaluations, initial=config.population_size)
            if (type(decision) is not GrammarMutationDecision or type(decision.kind) is not str
                    or not decision.kind or type(decision.details) is not tuple
                    or any(type(row) is not tuple or len(row) != 2 or type(row[0]) is not str
                           or type(row[1]) not in (str, int, float, bool)
                           or type(row[1]) is float and not math.isfinite(row[1])
                           for row in decision.details)
                    or len(dict(decision.details)) != len(decision.details)):
                raise ValueError('A typed finite mutation decision is required')
            child, kind_name, details = decision.genotype, decision.kind, dict(decision.details)
        child = adapter.normalize(child, space)
        if isinstance(child, ValidationFailure):
            raise ValueError("Invalid closed-grammar mutation")
        emit("variation", operator="grammar_mutation", proposal_id=number, kind=kind_name,
             parent=adapter.payload(parent), child=adapter.payload(child), mutation_details=details)
        return proposal(child, "grammar_mutation", [_solution_id(parent, adapter)], number,
                        operator_started=operator_started, kind=kind_name)

    def cross(first, second, **kwargs):
        operator_started = time.perf_counter()
        numbers = budget.reserve_proposals(2, operator_started)
        left, right = decode(first), decode(second)
        children = adapter.crossover(left, right, space, seed=rng.randrange(2**32))
        if isinstance(children, ValidationFailure):
            raise ValueError("Invalid closed-grammar crossover")
        emit("variation", operator="grammar_crossover",
            parents=[adapter.payload(left), adapter.payload(right)],
            children=[adapter.payload(child) for child in children])
        return tuple(proposal(child, "grammar_crossover", [_solution_id(left, adapter), _solution_id(right, adapter)],
                     number, operator_started=operator_started) for child, number in zip(children, numbers))

    def _observed(graph, component):
        nonlocal cache_hits, component_reads, repeated_failures
        check_context()
        genotype = decode(graph)
        solution_id = _solution_id(genotype, adapter)
        if charge_before_compile:
            identity, workflow = solution_id, None
        else:
            with phase("candidate_compilation", component=component):
                workflow = adapter.compile(genotype, space)
            if isinstance(workflow, ValidationFailure):
                raise ValueError("Structurally invalid compilation")
            identity = workflow.fingerprint
        number = getattr(graph, "_compression_proposal_id", latest_proposals.get(solution_id))
        if number not in proposal_metadata or proposal_metadata[number]["canonical_solution_id"] != solution_id:
            number = latest_proposals.get(solution_id)
        if number is None:
            raise ValueError("An assessed graph must originate from a recorded grammar proposal")
        first_read = number not in reads
        reads[number] = reads.get(number, 0) + 1
        component_reads += 1
        cached = identity in observations
        if first_read:
            successful_hit = cached and type(observations[identity]) is GrammarFitness
            cache_hits += int(successful_hit)
            repeated_failures += int(cached and not successful_hit)
            emit("cache_observation", proposal_id=number, canonical_solution_id=solution_id,
                 **identity_metadata(identity), cache_hit=successful_hit,
                 prior_observation=cached, repeated_failure=cached and not successful_hit,
                 charged_evaluations=budget.attempts, cache_hits=cache_hits,
                 repeated_failures=repeated_failures)
        emit("fitness_read", proposal_id=number, **identity_metadata(identity),
             component=component, technical_read=not first_read,
             component_reads=component_reads)
        if identity not in observations:
            attempt = budget.charge_evaluation(time.perf_counter())
            evaluation_started = time.perf_counter()
            emit("evaluation_started", proposal_id=number, canonical_solution_id=solution_id,
                 **identity_metadata(identity), genotype=adapter.payload(genotype),
                 attempt_id=attempt, charged_evaluations=attempt, started_at=evaluation_started)
            try:
                if charge_before_compile:
                    with phase("candidate_compilation", component=component):
                        workflow = adapter.compile(genotype, space)
                    if not isinstance(workflow, ValidationFailure):
                        compiled_fingerprints[identity] = workflow.fingerprint
                if isinstance(workflow, ValidationFailure):
                    observation = StructuralInvalid(workflow.violations)
                else:
                    with phase("candidate_evaluation"):
                        observation = evaluate(workflow)
            except Exception as error:
                observation = CallbackFailure(type(error).__name__, str(error))
            if type(observation) is GrammarFitness:
                if (type(observation.extra) is not tuple or len(observation.extra) != len(directions) - 2
                        or any(not _finite(value) for value in observation.values)
                        or type(observation.quality_accepted) is not bool):
                    observation = NumericalFailure("NonfiniteFitness", "The complete objective vector must be finite")
            elif type(observation) not in (StructuralInvalid, NumericalFailure, ResourceFailure, CallbackFailure):
                observation = CallbackFailure("InvalidEvaluationResult", "Return GrammarFitness or a typed execution failure")
            observations[identity] = observation
            measured_genotypes[identity] = genotype
            evaluation_ended = time.perf_counter()
            if evaluation_ended <= deadline:
                deadline_eligible.add(identity)
            emit("evaluated", **identity_metadata(identity), proposal_id=number,
                canonical_solution_id=solution_id, attempt_id=attempt,
                genotype=adapter.payload(genotype), outcome=type(observation).__name__,
                quality_accepted=observation.quality_accepted if type(observation) is GrammarFitness else None,
                fitness=list(observation.values) if type(observation) is GrammarFitness else None,
                failure=None if type(observation) is GrammarFitness else str(observation),
                failure_details=None if type(observation) is GrammarFitness else asdict(observation),
                charged_evaluations=attempt, started_at=evaluation_started, ended_at=evaluation_ended,
                completed_within_deadline=evaluation_ended <= deadline,
                deadline_overrun_seconds=max(0.0, evaluation_ended - deadline))
            if strict_deadline and identity not in deadline_eligible:
                emit("deadline_excluded", **identity_metadata(identity), attempt_id=attempt,
                     charged_evaluations=attempt, reason="completed_after_absolute_deadline")
        observation = observations[identity]
        check_context()
        if strict_deadline and identity not in deadline_eligible:
            raise ValueError("Late evaluation is charged but cannot receive selection fitness")
        if type(observation) is not GrammarFitness:
            # GOLEM converts this objective exception to null fitness. There is
            # no synthetic low cost, zero loss or finite penalty for a failure.
            raise ValueError(f"Execution has no fitness: {type(observation).__name__}")
        return observation

    def observed(graph, component):
        with phase("objective_component", component=component):
            return _observed(graph, component)

    def objective_component(index, name, maximize):
        def metric(graph):
            value = observed(graph, name).values[index]
            return -value if maximize else value
        return metric

    initial = tuple(adapter.generate(space, seed=config.seed + i) for i in range(config.population_size)) if initial_genotypes is None else tuple(initial_genotypes)
    if not initial or any(isinstance(adapter.normalize(item, space), ValidationFailure) for item in initial):
        return {"status": "structurally_invalid", "charged_evaluations": 0, "trace": []}
    status, reason, best = "succeeded", None, []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(config.seed)
        np.random.seed(config.seed)
        emit("started", absolute_deadline=deadline, cache_entries=0,
             max_evaluations=config.max_evaluations, max_proposals=config.max_proposals)
        graphs = []
        for item in initial:
            operator_started = time.perf_counter()
            number, = budget.reserve_proposals(1, operator_started)
            graphs.append(proposal(adapter.normalize(item, space), "initial", [], number,
                                   operator_started=operator_started))
        if objectives is None:
            objective = Objective({"heldout_quality": lambda graph: observed(graph, "quality").quality},
                                  {"actual_cost": lambda graph: observed(graph, "cost").cost}, is_multi_objective=True)
        else:
            metrics = {item.name: objective_component(index, item.name, item.maximize)
                       for index, item in enumerate(objectives.objectives)}
            objective = Objective(metrics, is_multi_objective=True)
        parameters = GPAlgorithmParameters(multi_objective=True, pop_size=config.population_size,
            max_pop_size=config.population_size, mutation_types=[mutate], mutation_prob=1.0,
            crossover_types=[CrossoverTypesEnum.none] if config.mutation_only else [cross],
            crossover_prob=0.0 if config.mutation_only else 1.0,
            selection_types=[SelectionTypesEnum.spea2], variable_mutation_num=False,
            max_num_of_operator_attempts=4)
        # Recompute here, after internal imports and initial graph preparation.
        # GOLEM's timer may start later; the absolute guard still runs before
        # every new assessment and every variation operator.
        remaining_seconds = deadline - time.perf_counter()
        if remaining_seconds <= 0:
            budget.stopped_by = "time_budget"
            raise _BudgetStop()
        stagnation = ({"early_stopping_timeout": config.stagnation_timeout_minutes}
                      if config.stagnation_timeout_minutes is not None else {})
        requirements = GraphRequirements(num_of_generations=config.generations,
            timeout=timedelta(seconds=remaining_seconds), n_jobs=1, show_progress=False,
            keep_history=True, history_dir=None, agent_dir=None, max_depth=1, min_arity=0,
            max_arity=0, early_stopping_iterations=config.generations, **stagnation)
        generation = GraphGenerationParams(adapter=IdentityAdapter(),
            rules_for_constraint=(lambda graph: not isinstance(checked_graph(graph), ValidationFailure),),
            available_node_types=["compression_genotype"])
        optimizer = FedcoreEvoOptimizer(objective, graphs, requirements, generation, parameters,
            compression_grammar_profile=True)
        if config.paid_batch_boundaries:
            def batch_limit():
                if exhausted():
                    return 0
                endpoint = next((end for end in config.paid_batch_boundaries if end > budget.attempts),
                                config.max_evaluations)
                return endpoint - budget.attempts

            optimizer.limit_reproduction_batches(batch_limit)
        if phase_callback is not None and hasattr(optimizer, "reproducer"):
            select_parents = optimizer.reproducer.selection
            inherit = optimizer.inheritance

            def timed_parent_selection(*args, **kwargs):
                with phase("parent_selection", selection="SPEA2"):
                    return select_parents(*args, **kwargs)

            def timed_legacy_inheritance(*args, **kwargs):
                with phase("survivor_selection", selection=SurvivorSelection.LEGACY.value,
                           survivor_update=SurvivorSelection.LEGACY.update):
                    return inherit(*args, **kwargs)

            optimizer.reproducer.selection = timed_parent_selection
            optimizer.inheritance = timed_legacy_inheritance
        if survivor_selection is not SurvivorSelection.LEGACY:
            age2 = age2_truncation() if survivor_selection is SurvivorSelection.AGE2_GEOMETRY else None

            def select_survivors(parents, offspring):
                with phase("survivor_selection", selection=survivor_selection.value):
                    population = {individual.uid: individual for individual in (*parents, *offspring)
                                  if individual.fitness.valid}
                    ordered = sorted(population.values(),
                                     key=lambda individual: _solution_id(decode(individual.graph), adapter))
                    indices, method = survivor_indices((item.fitness.values for item in ordered),
                                                       parameters.pop_size, survivor_selection, age2=age2)
                emit("survivors_selected", selection=survivor_selection.value,
                     method=method, pool_size=len(ordered), size=len(indices))
                return [ordered[index] for index in indices]

            optimizer.inheritance = select_survivors
        original_stop = optimizer.stop_optimization
        optimizer.stop_optimization = lambda: exhausted() or original_stop()
        optimizer.set_iteration_callback(lambda population, *args: emit("population",
            size=len(population), generation=optimizer.current_generation_num,
            selection=survivor_selection.value, survivor_update=survivor_selection.update,
            engine="FedcoreEvoOptimizer"))
        with phase("optimizer_call"):
            best = [decode(graph) for graph in optimizer.optimise(objective)]
    except _ContextInvalidStop:
        status,stop_reason='failed','context_invalidated'
        reason=str(context_failure)
    except _BudgetStop:
        pass
    except _TraceCallbackStop as error:
        status, stop_reason = "failed", "trace_callback_failure"
        trace_failure = error.failure
        reason = f"{error.failure.code}: {error.failure.message}"
    except Exception as error:
        status = "no_valid_fitness" if observations and not any(type(item) is GrammarFitness for item in observations.values()) else "failed"
        stop_reason = "optimizer_failure"
        reason = f"{type(error).__name__}: {error}"
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    try:check_context()
    except _ContextInvalidStop:
        status,stop_reason,reason='failed','context_invalidated',str(context_failure)
    budget_reason = budget.reason(time.perf_counter())
    if context_failure is not None:
        stop_reason='context_invalidated'
    elif trace_failure is None and budget_reason is not None:
        stop_reason = budget_reason
    elif trace_failure is None and optimizer is not None and status == "succeeded":
        if optimizer.current_generation_num >= config.generations:
            stop_reason = "generation_limit"
        elif getattr(optimizer.generations, "stagnation_iter_count", 0) >= config.generations:
            stop_reason = "stagnation"
        elif optimizer.timer.minutes_from_start * 60 >= remaining_seconds:
            stop_reason = "time_budget"
    finite = [(identity, observation) for identity, observation in observations.items()
              if context_failure is None and type(observation) is GrammarFitness and (not strict_deadline or identity in deadline_eligible)]
    if observations and not finite and trace_failure is None and context_failure is None:
        status = "no_valid_fitness"
        reason = "All charged proposals failed before obtaining finite heldout fitness"
    # This is a reporting archive of observed finite fitness, including when a
    # budget interrupts GOLEM mid-generation. It is not another search loop.
    def front(rows):
        indices = nondominated_indices((obs.values for _, obs in rows), maximize=directions)
        return [rows[index] for index in indices]

    def archive_rows(rows):
        return [{**identity_metadata(identity), "quality": observation.quality,
                 "cost": observation.cost, "quality_accepted": observation.quality_accepted,
                 **({"objectives": list(observation.values)} if objectives is not None else {}),
                 "genotype": adapter.payload(measured_genotypes[identity])}
                for identity, observation in rows]

    archive = front(finite)
    eligible = [(identity, obs) for identity, obs in finite
                if obs.quality_accepted and identity in deadline_eligible]
    report_archive = archive if len(eligible) == len(finite) else front(eligible)
    best = [measured_genotypes[identity] for identity, _ in archive]
    # A failed trace sink cannot be called again, but the in-memory terminal
    # record still preserves the typed failure and final counters.
    try:
        emit("stopped", stop_reason=stop_reason, status=status,
             charged_evaluations=budget.attempts, created_proposals=budget.proposals,
             cache_entries=len(observations), cache_hits=cache_hits,
             component_reads=component_reads, repeated_failures=repeated_failures,
             failure_details=asdict(trace_failure) if trace_failure is not None else None)
    except _TraceCallbackStop as error:
        trace_failure = error.failure
        status, stop_reason = "failed", "trace_callback_failure"
        reason = f"{error.failure.code}: {error.failure.message}"
        trace[-1].update(status=status, stop_reason=stop_reason,
                         failure_details=asdict(trace_failure))
    try:check_context()
    except _ContextInvalidStop:
        status,stop_reason,reason='failed','context_invalidated',str(context_failure)
        best, archive, report_archive = [], [], []
        trace[-1].update(status=status,stop_reason=stop_reason,failure_details=asdict(context_failure))
    return {"status": status, "reason": reason, "engine": "FedcoreEvoOptimizer",
        "parent_selection": "SPEA2", "survivor_selection": survivor_selection.value,
        "survivor_update": survivor_selection.update,
        "objective_profile": objectives.describe() if objectives is not None else None,
        "domain": adapter.domain, "fitness_context": fitness_context,
        "best_genotypes": best, "charged_evaluations": budget.attempts, "trace": trace,
        "created_proposals": budget.proposals, "cache_hits": cache_hits,
        "repeated_failures": repeated_failures,
        "component_reads": component_reads, "cache_entries": len(observations),
        "trace_failure": asdict(trace_failure) if trace_failure is not None else None,
        "context_failure": asdict(context_failure) if context_failure is not None else None,
        "finite_archive": archive_rows(archive),
        "report_archive": archive_rows(report_archive),
        "best_role": "nondominated among evaluated finite fitness; quality acceptance is reported separately",
        "stop_reason": stop_reason, "wall_seconds": time.perf_counter() - started,
        "started_at": started, "ended_at": time.perf_counter(), "absolute_deadline": deadline,
        "budget_enforcement": "before each uncached callback; in-flight callbacks may overrun",
        "strict_deadline": strict_deadline,
        "charge_before_compile": charge_before_compile,
        "late_evaluation_count": sum(identity not in deadline_eligible for identity in observations) if strict_deadline else 0,
        "quality_rejection_count": sum(type(item) is GrammarFitness and not item.quality_accepted for item in observations.values()),
        "failure_count": sum(type(item) is not GrammarFitness for item in observations.values()),
        "utility_claim": "functional grammar integration only; empirical search benefit is untested"}


def run_cv_grammar_search(space, config, evaluate, *, context_guard=None, **options):
    """Use real FedcoreEvoOptimizer/SPEA2 with strict CV deadline eligibility."""
    from .cv_grammar import (validate_cv_grammar_space, normalize_cv_genotype, generate_cv_genotype,
        mutate_cv_genotype, crossover_cv_genotypes, compile_cv_genotype, cv_genotype_payload)
    adapter = GrammarAdapter(validate_cv_grammar_space, normalize_cv_genotype, generate_cv_genotype,
        mutate_cv_genotype, crossover_cv_genotypes, compile_cv_genotype, cv_genotype_payload,
        domain="closed frozen-M0 CIFAR ResNet18 structural-channel/SVD grammar",
        context_guard=context_guard)
    return run_grammar_search(space, config, evaluate, grammar_adapter=adapter, strict_deadline=True, **options)
