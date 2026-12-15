from math import inf
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.cv import BlockRecipe, HeterogeneousDomain, genotype_payload
from fedcore.algorithm.heterogeneous.policy import SearchArm
from fedcore.algorithm.heterogeneous.search import (
    common_initial, homogeneous_catalog_size, homogeneous_genotypes, recipe_family, run_search,
)
from fedcore.algorithm.low_rank import grammar_search as engine
from fedcore.algorithm.low_rank.grammar_search import GrammarFitness, GrammarSearchConfig
from fedcore.algorithm.pruning.sparse.cv_channels import BLOCK_OUTPUTS, BLOCK_PATHS
from fedcore.algorithm.low_rank.search_selection import (
    SearchObjective, SearchObjectives, SurvivorSelection, age2_truncation, survivor_indices, truthful_crowding,
)
from fedcore.experiments import heterogeneous_search_comparison as comparison


def test_truthful_crowding_gives_duplicate_no_extra_density_and_keeps_extremes():
    points = ((0., 1., 7.), (.5, .5, 7.), (.5, .5, 7.), (1., 0., 7.))
    scores = truthful_crowding(points)
    assert scores == (inf, 3., 0., inf)
    shifted = [(1000 + 1e4 * a, .003 * b - 2, c) for a, b, c in points]
    assert truthful_crowding(shifted) == pytest.approx(scores)
    assert survivor_indices(points, 3, SurvivorSelection.TRUTHFUL_CROWDING) == (
        (0, 3, 1), "truthful_crowding")


def test_survival_only_passes_the_splitting_front_to_age2():
    calls = []

    def truncate(points, size):
        calls.append((points, size))
        return [1], "pymoo_AGE_MOEA_II"

    points = ((0., 0., 0., -10.), (1., 2., 3., -9.), (2., 1., 3., -9.), (3., 3., 3., -8.))
    assert survivor_indices(points, 2, SurvivorSelection.AGE2_GEOMETRY, age2=truncate) == (
        (0, 2), "pymoo_AGE_MOEA_II")
    assert calls == [(points[1:3], 1)]
    with pytest.raises(ValueError, match="complete finite"):
        survivor_indices(((1., 2.), (float("nan"), 3.)), 1, SurvivorSelection.TRUTHFUL_CROWDING)
    with pytest.raises(ValueError, match="complete finite"):
        survivor_indices(((1., 2., 3.), (0., 1.)), 1, SurvivorSelection.TRUTHFUL_CROWDING)


def test_age2_delegates_to_author_survival_and_handles_identical_points():
    pytest.importorskip("pymoo")
    pytest.importorskip("numba")
    import numpy as np
    from pymoo.algorithms.moo.age2 import AGEMOEA2Survival
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem

    points = [(0., 1.), (.2, .8), (.5, .5), (1., 0.)]
    expected = AGEMOEA2Survival().do(Problem(n_var=0, n_obj=2), Population.new(F=np.asarray(points)),
                                     n_survive=3, return_indices=True, random_state=np.random.default_rng(0))
    truncate = age2_truncation()
    assert truncate(points, 3) == (expected, "pymoo_AGE_MOEA_II")
    actual, method = truncate([(1., 1., 3.)] * 5, 3)
    assert actual == [0, 1, 2] and method == "stable_fill_distinct_then_ties"


def test_age2_uses_recorded_fallback_when_projection_fails(monkeypatch):
    pytest.importorskip("pymoo")
    pytest.importorskip("numba")
    from pymoo.algorithms.moo.age2 import AGEMOEA2Survival

    def fail_projection(*args, **kwargs):
        raise ZeroDivisionError("degenerate projection")

    monkeypatch.setattr(AGEMOEA2Survival, "do", fail_projection)
    points = [(0., 1.), (.2, .8), (.5, .5), (1., 0.)]
    chosen, method = age2_truncation()(points, 3)
    assert tuple(chosen) == survivor_indices(points, 3, SurvivorSelection.TRUTHFUL_CROWDING)[0]
    assert method == "truthful_crowding_invalid_age2_geometry"


def _space(monkeypatch):
    from fedcore.algorithm.heterogeneous import cv

    monkeypatch.setattr(cv, "validate_space", lambda space: None)
    monkeypatch.setattr(comparison, "validate_space", lambda space: None)
    choices = (BlockRecipe(), BlockRecipe(keep_channels=1), BlockRecipe(rank=1))
    return SimpleNamespace(domains=(HeterogeneousDomain("layer1.0", choices),
                                   HeterogeneousDomain("layer1.1", choices)))


def test_exact_two_blocks_charges_9_and_filters_before_dominance(monkeypatch):
    space = _space(monkeypatch)
    ledger = []
    sequence = iter((GrammarFitness(.10, 100), GrammarFitness(.20, 80), GrammarFitness(.30, 40),
                     GrammarFitness(.11, 110), GrammarFitness(.16, 80), GrammarFitness(.20, 60),
                     GrammarFitness(.01, 1, False), GrammarFitness(float("nan"), 20), GrammarFitness(.40, 25)))

    def compile(genotype, _space):
        assert ledger[-1]["event"] == "evaluation_started"
        return SimpleNamespace(fingerprint=ledger[-1]["canonical_attempt_key"], genotype=genotype)

    monkeypatch.setattr(comparison, "compile_genotype", compile)
    table = comparison.exact_two_block_table(space, ("layer1.0", "layer1.1"), lambda workflow: next(sequence),
                                            deadline=100., emit=ledger.append, clock=lambda: 0.)
    assert table["complete"] is True and table["charged_evaluations"] == 9
    assert len(ledger) == 18 and len({row["canonical_attempt_key"] for row in table["trace"]}) == 9
    assert [row["fitness"] for row in table["front"]] == [[.10, 100], [.30, 40], [.16, 80], [.20, 60], [.40, 25]]


def test_exact_table_leaves_late_work_charged_but_unranked(monkeypatch):
    space = _space(monkeypatch)
    clock = iter((0., 10.)).__next__
    monkeypatch.setattr(comparison, "compile_genotype", lambda genotype, space: SimpleNamespace(fingerprint="w"))
    table = comparison.exact_two_block_table(space, ("layer1.0", "layer1.1"),
        lambda workflow: GrammarFitness(.1, 40), deadline=8., emit=lambda event: None, clock=clock)
    assert table["charged_evaluations"] == 1 and not table["complete"] and table["front"] == []
    assert table["trace"][0]["completed_within_deadline"] is False


def test_exact_admission_rechecks_the_charged_journal_receipts_and_front(monkeypatch, tmp_path):
    from fedcore.experiments import heterogeneous_local as local

    space = _space(monkeypatch)
    blocks = ("layer1.0", "layer1.1")
    space.domains += tuple(HeterogeneousDomain(region, (BlockRecipe(),))
                           for region in BLOCK_PATHS if region not in blocks)
    monkeypatch.setattr(comparison, "EXACT_BLOCKS", blocks)
    monkeypatch.setattr(comparison, "compile_genotype",
                        lambda genotype, space: SimpleNamespace(fingerprint=fingerprint(genotype_payload(genotype))))
    monkeypatch.setattr(local, "_check_artifact", lambda artifact, **options: tmp_path / artifact["manifest"])
    pilot = tmp_path / "pilot.json"
    quality = dict(rows=4000, cross_entropy=.2, accuracy=.91)
    local.publish(pilot, dict(roles_sha="split", rows={"dense_recovery": {"quality": quality}}))
    ledger = tmp_path / "exact-table.jsonl"

    def emit(event):
        local.append(ledger, **event)

    errors = iter(.2 + index / 1000 for index in range(9))
    payload = comparison.exact_two_block_table(space, blocks, lambda workflow: GrammarFitness(next(errors), 100),
                                               deadline=10., emit=emit, clock=lambda: 0.)
    artifacts = {}
    for event in payload["trace"]:
        workflow = event["workflow_fingerprint"]
        attempt = tmp_path / "exact-cells" / workflow
        manifest = attempt / "artifact" / "manifest.json"
        manifest.parent.mkdir(parents=True)
        recipes = {gene["aliases"][0]: gene["recipe"] for gene in event["genotype"]["genes"]}
        local.publish(manifest, dict(workflow_fingerprint=workflow, representation=dict(version=1,
            block_widths=[recipes[region]["keep_channels"] or width for region, width in zip(BLOCK_PATHS, BLOCK_OUTPUTS)],
            conv2_ranks=[recipes[region]["rank"] for region in BLOCK_PATHS]),
            selected_conv_paths=[], selected_conv_nodes={}))
        artifact = dict(manifest=str(manifest), manifest_sha=local.sha(manifest),
                        bytes=100, workflow=workflow, quality=dict(quality, cross_entropy=event["fitness"][0]))
        receipt = attempt / "receipt.json"
        local.publish(receipt, dict(artifact, status="succeeded", validation_rows=4000,
                                    validation_identity="split:Vsearch", workflow_fingerprint=workflow))
        artifacts[workflow] = dict(artifact, receipt_sha256=local.sha(receipt))
    payload.update(schema="heterogeneous_exact_two_block_v1", admitted=True, artifacts=artifacts, blocks=blocks,
                   fitness_context="split:Vsearch", absolute_deadline=10., pilot_sha256=local.sha(pilot),
                   journal_sha256=local.sha(ledger))
    table_path = ledger.with_suffix(".json")
    table_path.write_text(json.dumps(dict(payload, evidence_sha256=fingerprint(payload))), encoding="utf-8")
    assert comparison.validate_exact_table(table_path, pilot) is None
    first = payload["trace"][0]
    original = artifacts[first["workflow_fingerprint"]]
    placed = json.loads(Path(original["manifest"]).read_text(encoding="utf-8"))
    placed["ptq_placement"] = {"policy": {"omit_output_qdq": ["layer1.0.conv1"]}}
    altered = tmp_path / "altered-placement.json"
    local.publish(altered, placed)
    with pytest.raises(ValueError, match="representation differs"):
        comparison._verify_deployed_recipe(altered, local.sha(altered), first["workflow_fingerprint"], first["genotype"])
    valid_journal = ledger.read_text(encoding="utf-8")
    tampered = [json.loads(line) for line in valid_journal.splitlines()]
    for key in ("genotype", "canonical_attempt_key"):
        for offset in (0, 1):
            tampered[0 + offset][key], tampered[2 + offset][key] = tampered[2 + offset][key], tampered[0 + offset][key]
    ledger.write_text("\n".join(map(json.dumps, tampered)) + "\n", encoding="utf-8")
    forged = dict(payload, trace=tampered[1::2], front=tampered[1:2], journal_sha256=local.sha(ledger))
    table_path.write_text(json.dumps(dict(forged, evidence_sha256=fingerprint(forged))), encoding="utf-8")
    with pytest.raises(ValueError, match="representation differs"):
        comparison.validate_exact_table(table_path, pilot)
    ledger.write_text(valid_journal, encoding="utf-8")
    payload["journal_sha256"] = local.sha(ledger)
    payload["front"].pop()
    table_path.write_text(json.dumps(dict(payload, evidence_sha256=fingerprint(payload))), encoding="utf-8")
    with pytest.raises(ValueError, match="front does not match"):
        comparison.validate_exact_table(table_path, pilot)


def test_h1_uses_common_catalog_and_keeps_the_homogeneous_constraint_in_variation(monkeypatch):
    space = _space(monkeypatch)
    prefix = common_initial(space, 2, 101, homogeneous_only=True)
    exhaustive = list(homogeneous_genotypes(space))
    assert homogeneous_catalog_size(space) == len(exhaustive) == 3
    assert all(item in exhaustive for item in prefix)

    def fake_run(space, config, evaluate, *, initial_genotypes, grammar_adapter, **options):
        assert initial_genotypes == prefix
        mutations = [grammar_adapter.mutation_planner(prefix[0], space, seed=seed, charged=2, maximum=8, initial=2)
                     for seed in range(12)]
        assert any(move.kind == "homogeneous_family_change" for move in mutations)
        for move in mutations:
            assert len({recipe_family(gene.recipe) for gene in move.genotype.genes}) == 1
        return {}

    monkeypatch.setattr(engine, "run_grammar_search", fake_run)
    result = run_search(space, GrammarSearchConfig(population_size=2, max_evaluations=8, mutation_only=True),
                        lambda workflow: None, arm=SearchArm.BASIC, fitness_context="split",
                        initial_genotypes=prefix, homogeneous_only=True)
    assert result["family_constraint"] == "homogeneous"
    assert [run.arm for run in comparison.comparison_runs(comparison.Comparison.H2)] == list(SearchArm)
    assert {run.survival for run in comparison.comparison_runs(comparison.Comparison.H2)} == {SurvivorSelection.LEGACY}


def test_h1_forces_pilot_recipes_into_the_shared_start_without_growing_the_budget(monkeypatch):
    choices = (BlockRecipe(), BlockRecipe(rank=1, ptq=True), BlockRecipe(rank=2, ptq=True),
               BlockRecipe(keep_channels=1, rank=1, ptq=True))
    space = _space(monkeypatch)
    space.domains = tuple(HeterogeneousDomain(domain.path, choices) for domain in space.domains)
    monkeypatch.setattr(comparison, "compile_genotype", lambda genotype, space: SimpleNamespace(
        fingerprint=fingerprint(genotype_payload(genotype))))
    catalog = list(homogeneous_genotypes(space))
    expected = (next(g for g in catalog if all(gene.recipe == choices[2] for gene in g.genes)),
                next(g for g in catalog if all(gene.recipe == choices[3] for gene in g.genes)))
    pilot_rows = {name: {"workflow": fingerprint(genotype_payload(item))}
                  for name, item in zip(comparison.H1_INITIAL_RECIPES, expected)}

    fixed, workflows = comparison._h1_starting_recipes(space, pilot_rows)
    assert fixed == expected
    assert workflows == {name: row["workflow"] for name, row in pilot_rows.items()}
    # This sample contains both anchors, so filling must skip their duplicates.
    monkeypatch.setattr(comparison, "common_initial", lambda space, population, seed, *, homogeneous_only:
                        (*reversed(fixed), next(g for g in catalog if g not in fixed)))
    shared = comparison._h1_shared_initial(space, 3, 101, fixed)
    assert shared[:2] == fixed
    assert set(shared).issubset(catalog) and len(set(shared)) == len(shared) == 3

    pilot_rows[comparison.H1_INITIAL_RECIPES[0]]["workflow"] = "different-recipe"
    with pytest.raises(ValueError, match="differs from the admitted pilot"):
        comparison._h1_starting_recipes(space, pilot_rows)


def test_progress_distinguishes_a_paid_late_attempt_and_application_caps():
    def row(attempt, ended, values, *, accepted=True, timely=True):
        return dict(event="evaluated", outcome="GrammarFitness", started_at=ended - 2, ended_at=ended,
                    charged_evaluations=attempt, fitness=values, quality_accepted=accepted,
                    completed_within_deadline=timely, genotype={"genes": []})

    result = dict(trace=[row(1, 2., [.2, 16]), row(2, 3., [.1, 25]), row(3, 4., [.01, 1], accepted=False),
                         row(4, 6., [.01, 1], timely=False)])
    caps = comparison.storage_caps(100)
    observed = comparison.compare_progress(result, started_at=0., arm_deadline=5.,
                                           scales=(1., 100), reference=(1., 1.), limits=caps)
    assert observed["at_deadline"]["attempts"] == 4
    assert observed["at_deadline"]["best_ce"] == [.2, .2, .1]
    assert observed["curve"][-1]["hypervolume"] == pytest.approx(.747)
    assert observed["curve"][-1]["elapsed_seconds"] == 5.
    assert comparison.sms_emoa_2d_step(((.2, .16), (.1, .25), (.3, .40)), (1., 1.)) == (0, 1)


def test_objective_profile_is_versioned_and_keeps_directions():
    objectives = SearchObjectives((SearchObjective("ce", "nat"), SearchObjective("bytes", "bytes"),
                                   SearchObjective("p95", "ms"), SearchObjective("rate", "samples/s", True)))
    assert objectives.directions == (False, False, False, True)
    assert objectives.describe()["schema"] == "grammar_search_objectives_v1"
    assert GrammarFitness(.2, 120, True, (5., 500.)).values == (.2, 120, 5., 500.)
    with pytest.raises(ValueError, match="distinct objectives"):
        SearchObjectives((SearchObjective("dup", "ms"), SearchObjective("dup", "bytes")))
