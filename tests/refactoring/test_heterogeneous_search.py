"""Exercise the actual G1 public search facade without training a network."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from fedcore.algorithm.heterogeneous.cv import (
    BlockRecipe,HeterogeneousDomain,HeterogeneousSpace,default_alternatives)
from fedcore.algorithm.heterogeneous.policy import SearchArm, paid_phase_boundaries
from fedcore.algorithm.heterogeneous.search import common_initial,run_search
from fedcore.algorithm.low_rank.compression_graph import CalibrationRef,ModelVersion
from fedcore.algorithm.low_rank.cv_grammar import CVBlockDomain,CVGrammarSpace
from fedcore.algorithm.low_rank.grammar_search import GrammarFitness,GrammarSearchConfig
from fedcore.algorithm.low_rank.search_selection import SurvivorSelection
from fedcore.experiments.heterogeneous_data import split_roles
from fedcore.experiments.heterogeneous_search_comparison import H2_STAGNATION_TIMEOUT_MINUTES, h2_phase_evidence


def metadata_space(paths=('layer1.0','layer1.1')):
    catalog = default_alternatives()
    structural = CVGrammarSpace(ModelVersion('g1-test','a'*64),
        CalibrationRef('b'*64,(2,3,32,32),'float32'),
        tuple(CVBlockDomain(path,tuple(dict.fromkeys(r.structural for r in catalog[path]))) for path in paths),
        'c'*64,44734408)
    return HeterogeneousSpace(structural,tuple(HeterogeneousDomain(path,catalog[path]) for path in paths))


@pytest.mark.parametrize('arm',tuple(SearchArm))
def test_evo_facade_uses_the_shared_paid_prefix_and_real_spea2(arm):
    space = metadata_space()
    config = GrammarSearchConfig(seed=42,population_size=2,generations=3,
        max_evaluations=5,max_proposals=40,max_seconds=30,mutation_only=True)
    prefix = common_initial(space,2,42)
    seen = []
    def evaluate(workflow):
        seen.append(workflow.fingerprint)
        return GrammarFitness(1.+len(workflow.ptq_regions),float(workflow.structural_workflow.expected_storage_bytes))
    result = run_search(space,config,evaluate,arm=arm,fitness_context='fixed metadata test',initial_genotypes=prefix)
    assert result['engine'] == 'FedcoreEvoOptimizer' and result['search_arm'] == arm.value
    assert result['charged_evaluations'] == len(set(seen)) == len(seen)
    assert len(seen) >= 2 and result['charge_before_compile'] and result['strict_deadline']
    assert result['finite_archive']
    assert any(event['event']=='population' and event['selection']=='SPEA2' for event in result['trace'])


def test_prefix_rejects_duplicates_and_wrong_length_before_evaluation():
    space = metadata_space(); prefix = common_initial(space,2,42)
    config = GrammarSearchConfig(population_size=2,max_evaluations=5)
    for initial in (prefix[:1],(prefix[0],prefix[0])):
        with pytest.raises(ValueError,match='distinct'):
            run_search(space,config,lambda w:pytest.fail('No evaluation permitted'),
                arm=SearchArm.STAGED,fitness_context='test',initial_genotypes=initial)


@pytest.mark.parametrize("selection", [SurvivorSelection.TRUTHFUL_CROWDING, SurvivorSelection.AGE2_GEOMETRY])
def test_real_golem_candidate_modes_use_their_survivor_policy(selection):
    if selection is SurvivorSelection.AGE2_GEOMETRY:
        pytest.importorskip("pymoo")
        pytest.importorskip("numba")
    space = metadata_space()
    config = GrammarSearchConfig(seed=101, population_size=4, generations=8, max_evaluations=20,
                                 max_proposals=120, max_seconds=45, mutation_only=True)
    prefix = common_initial(space, config.population_size, config.seed)

    def evaluate(workflow):
        size = workflow.structural_workflow.expected_storage_bytes
        return GrammarFitness(1.0 - size / 50_000_000, size)

    result = run_search(space, config, evaluate, arm=SearchArm.BASIC, fitness_context="finite front",
                        initial_genotypes=prefix, survivor_selection=selection)
    attempts = [row for row in result["trace"] if row["event"] == "evaluated"]
    survival = [row for row in result["trace"] if row["event"] == "survivors_selected"]
    assert result["parent_selection"] == "SPEA2"
    assert len(attempts) == result["charged_evaluations"] == config.max_evaluations
    assert len({row["canonical_attempt_key"] for row in attempts}) == len(attempts)
    assert survival and all(row["selection"] == selection.value for row in survival)


def test_new_roles_partition_and_stratify_training_only():
    labels = np.repeat(np.arange(10,dtype=np.int64),5000)
    roles = split_roles(labels)
    assert roles == split_roles(labels) and roles.sha256 == split_roles(labels).sha256
    groups = (roles.fit,roles.calibration,roles.search,roles.report)
    for ids,per_class in zip(groups,(4000,200,400,400)):
        assert np.array_equal(np.bincount(labels[list(ids)]),np.full(10,per_class))
    assert len(set(i for group in groups for i in group)) == 50000
    assert sum(map(len,groups)) == 50000


@pytest.mark.parametrize("seed", [101, 211])
@pytest.mark.parametrize(("count", "boundaries", "stages_e2"), [
    (24, (13, 20), {"explore": 5, "joint": 7, "refine": 4}),
    (20, (12, 17), {"explore": 4, "joint": 5, "refine": 3}),
])
def test_h2_real_golem_has_equal_common_start_and_all_paid_stages(seed, count, boundaries, stages_e2):
    space = metadata_space(tuple(default_alternatives()))
    prefix = common_initial(space, 8, seed)
    assert paid_phase_boundaries(count, 8) == boundaries
    config = GrammarSearchConfig(seed=seed, population_size=8, generations=64, max_evaluations=count,
        max_proposals=240, max_seconds=90, paid_batch_boundaries=boundaries,
        stagnation_timeout_minutes=H2_STAGNATION_TIMEOUT_MINUTES)

    def evaluate(workflow):
        size = workflow.structural_workflow.expected_storage_bytes
        return GrammarFitness(1.0 - size / 50_000_000, size)

    shared = None
    for arm in SearchArm:
        result = run_search(space, config, evaluate, arm=arm, fitness_context="bounded H2 test",
                            initial_genotypes=prefix)
        trace = result["trace"]
        paid = [row for row in trace if row["event"] == "evaluation_started"]
        terminal = [row for row in trace if row["event"] == "evaluated"]
        assert result["stop_reason"] == "evaluation_budget" and result["parent_selection"] == "SPEA2"
        assert len(paid) == len(terminal) == len({row["canonical_attempt_key"] for row in paid}) == count
        assert any(row.get("operator") == "grammar_crossover" for row in trace)
        starting = [row["canonical_attempt_key"] for row in paid[:8]]
        shared = starting if shared is None else shared
        assert starting == shared
        evidence = h2_phase_evidence(trace, arm, paid_attempts=count)
        assert evidence["mismatched"] == []
        stages = Counter()
        for item in evidence["paid"]:
            stages[item["stage"]] += item["count"]
        assert stages == {SearchArm.BASIC: {"fixed_basic": count - 8}, SearchArm.EXTENDED: {"fixed_extended": count - 8},
                          SearchArm.STAGED: stages_e2}[arm]


def test_h2_reproduction_chunks_count_actual_charges_and_keep_full_crossover():
    from fedcore.interfaces.fedcore_optimizer import FedcoreEvoOptimizer

    optimizer = object.__new__(FedcoreEvoOptimizer)
    charged, chunks, parents = 12, [], []

    def select(population, size):
        assert size == len(population) == 8
        return population

    def cross(population):
        parents.append(population)
        return population

    def mutate(chunk):
        chunks.append((charged, len(chunk)))
        return chunk

    def evaluate(chunk):
        nonlocal charged
        charged += sum(item != 7 for item in chunk)  # Candidate 7 is a cache hit.
        return list(reversed(chunk))

    optimizer.reproducer = SimpleNamespace(selection=select, crossover=cross, mutation=mutate)
    optimizer.limit_reproduction_batches(lambda: (13 if charged < 13 else 20) - charged)
    population = list(range(8))
    assert optimizer.reproducer.reproduce_uncontrolled(population, evaluate, 8) == population[::-1]
    assert parents == [population] and chunks == [(12, 1), (12, 1), (13, 6)]
