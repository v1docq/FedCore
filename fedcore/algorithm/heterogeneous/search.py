"""G1 adapter for the common GOLEM grammar search."""
from dataclasses import replace
from itertools import product
import math
import random
from .policy import SearchArm, mutate_with_policy


def recipe_family(recipe):
    return recipe.keep_channels is not None, recipe.rank is not None, recipe.ptq


def _homogeneous_product(space):
    families = {recipe_family(choice) for choice in space.domains[0].alternatives}
    for domain in space.domains[1:]:
        families.intersection_update(recipe_family(choice) for choice in domain.alternatives)
    return {family: tuple(tuple(choice for choice in domain.alternatives if recipe_family(choice) == family)
                          for domain in space.domains) for family in sorted(families)}


def homogeneous_catalog_size(space):
    return sum(math.prod(map(len, alternatives)) for alternatives in _homogeneous_product(space).values())


def homogeneous_genotypes(space):
    """Enumerate the homogeneous family restriction in canonical catalog order."""
    from .cv import HeterogeneousGenotype, HeterogeneousGene

    for alternatives in _homogeneous_product(space).values():
        for choices in product(*alternatives):
            yield HeterogeneousGenotype(tuple(HeterogeneousGene(domain.path, recipe)
                                             for domain, recipe in zip(space.domains, choices)))


def _homogeneous_initial(space, population, seed):
    from .cv import HeterogeneousGenotype, HeterogeneousGene

    products = [(choices, math.prod(map(len, choices))) for choices in _homogeneous_product(space).values()]
    total = sum(size for _, size in products)
    if not 1 <= population <= total:
        raise ValueError("The homogeneous catalog must contain enough distinct shared plans")
    genotypes = []
    for code in random.Random(seed).sample(range(total), population):
        for choices, size in products:
            if code < size:
                break
            code -= size
        genes = []
        for domain, alternatives in zip(space.domains, choices):
            code, index = divmod(code, len(alternatives))
            genes.append(HeterogeneousGene(domain.path, alternatives[index]))
        genotypes.append(HeterogeneousGenotype(tuple(genes)))
    return tuple(genotypes)


def common_initial(space, population, seed, *, homogeneous_only=False):
    """Uniform sample without replacement from the finite canonical product."""
    from .cv import HeterogeneousGenotype, HeterogeneousGene, validate_space
    from fedcore.algorithm.low_rank.plans import ValidationFailure
    failure = validate_space(space)
    if type(failure) is ValidationFailure:
        raise ValueError(str(failure))
    total = math.prod(len(d.alternatives) for d in space.domains)
    if type(population) is not int or not 1 <= population <= total or type(seed) is not int or seed < 0:
        raise ValueError('Require a seed and enough distinct canonical initial genotypes')
    if homogeneous_only:
        return _homogeneous_initial(space, population, seed)
    result = []
    for code in random.Random(seed).sample(range(total), population):
        genes = []
        for domain in space.domains:
            code, index = divmod(code, len(domain.alternatives))
            genes.append(HeterogeneousGene(domain.path, domain.alternatives[index]))
        result.append(HeterogeneousGenotype(tuple(genes)))
    return tuple(result)


def run_search(space, config, evaluate, *, arm, fitness_context,
               initial_genotypes=None, context_guard=None, homogeneous_only=False, **options):
    from .cv import (validate_space, normalize_genotype, generate_genotype,
                     crossover_genotypes, compile_genotype, genotype_payload)
    from fedcore.algorithm.low_rank.grammar_search import GrammarAdapter, GrammarMutationDecision, run_grammar_search
    from fedcore.algorithm.low_rank.plans import ValidationFailure, Violation
    from fedcore.algorithm.low_rank.search_selection import SurvivorSelection
    from .contracts import fingerprint
    if type(arm) is not SearchArm:
        raise ValueError('The heterogeneous panel accepts E0/E1/E2 only')
    if config.max_evaluations <= config.population_size:
        raise ValueError('The paid budget must exceed the shared initial population')
    if (type(homogeneous_only) is not bool
            or homogeneous_only and (arm is not SearchArm.BASIC or not config.mutation_only)):
        raise ValueError("The homogeneous family comparison uses the common E0 mutation-only profile")
    if any(key in options for key in ('grammar_adapter','charge_before_compile','strict_deadline')):
        raise ValueError('G1 always charges before compilation and excludes late fitness')
    def normalize(genotype, domain):
        checked = normalize_genotype(genotype, domain)
        if (homogeneous_only and type(checked) is not ValidationFailure
                and len({recipe_family(gene.recipe) for gene in checked.genes}) != 1):
            return ValidationFailure((Violation("MixedFamily", "heterogeneous", "Expected one common family"),))
        return checked

    initial_genotypes = (common_initial(space, config.population_size, config.seed, homogeneous_only=homogeneous_only)
                         if initial_genotypes is None else tuple(initial_genotypes))
    normalized = tuple(normalize(g, space) for g in initial_genotypes)
    if (len(normalized) != config.population_size or any(type(g) is ValidationFailure for g in normalized)
            or len({fingerprint(g) for g in normalized}) != config.population_size):
        raise ValueError('The shared paid prefix must contain exactly population_size distinct valid plans')
    initial_genotypes = normalized
    family_products = _homogeneous_product(space) if homogeneous_only else {}

    def plan(parent, domain, **context):
        decision = mutate_with_policy(parent, domain, arm=arm, **context)
        if not homogeneous_only or type(decision) is ValidationFailure or decision.genotype == parent:
            return decision
        revised, = ((index, gene) for index, (old, gene) in enumerate(zip(parent.genes, decision.genotype.genes))
                    if old != gene)
        index, changed = revised
        family = recipe_family(changed.recipe)
        if family not in family_products:
            return GrammarMutationDecision(parent, "homogeneous_move_unavailable", decision.details)
        if family == recipe_family(parent.genes[index].recipe):
            return decision
        rng = random.Random(context["seed"])
        genes = tuple(gene if item == index else replace(gene, recipe=rng.choice(alternatives))
                      for item, (gene, alternatives) in enumerate(zip(decision.genotype.genes, family_products[family])))
        details = tuple((key, len(genes) if key == "changed_scopes" else value) for key, value in decision.details)
        return GrammarMutationDecision(replace(parent, genes=genes), "homogeneous_family_change", details)

    adapter = GrammarAdapter(validate_space, normalize, generate_genotype,
        # Used only by legacy API contracts; the explicit planner owns G1 variation.
        lambda parent, domain, **kw: mutate_with_policy(parent, domain, arm=arm,
            seed=kw['seed'], charged=config.population_size,
            maximum=config.max_evaluations, initial=config.population_size).genotype,
        crossover_genotypes, compile_genotype, genotype_payload,
        domain='heterogeneous CIFAR G1; Evo-only; fixed recovery outside genotype',
        context_guard=context_guard, mutation_planner=plan)
    result = run_grammar_search(space, config, evaluate, fitness_context=fitness_context,
        initial_genotypes=initial_genotypes, grammar_adapter=adapter,
        charge_before_compile=True, strict_deadline=True, **options)
    result['search_arm'] = arm.value
    selection = options.get("survivor_selection", SurvivorSelection.LEGACY)
    result['selection_contract'] = ('SPEA2 unchanged; family archive diagnostic only'
                                    if selection is SurvivorSelection.LEGACY else selection.value)
    if homogeneous_only:
        result["family_constraint"] = "homogeneous"
    return result
