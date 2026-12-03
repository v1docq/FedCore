"""Alternative survivor selection for the common compression grammar engine."""
from dataclasses import dataclass
from enum import Enum
import math

from fedcore.metrics.pareto import nondominated_indices


class SurvivorSelection(str, Enum):
    LEGACY = "SPEA2"
    TRUTHFUL_CROWDING = "SPEA2_with_truthful_crowding_survival"
    AGE2_GEOMETRY = "SPEA2_with_pymoo_AGE_MOEA_II_survival"

    @property
    def update(self):
        return ("GOLEM_generational_offspring_replacement" if self is SurvivorSelection.LEGACY
                else "combined_parent_offspring_nondominated_rank_and_truncation")


@dataclass(frozen=True)
class SearchObjective:
    name: str
    unit: str
    maximize: bool = False

    def __post_init__(self):
        if (type(self.name) is not str or not self.name or type(self.unit) is not str or not self.unit
                or type(self.maximize) is not bool):
            raise ValueError("An objective requires an explicit name, unit and direction")


@dataclass(frozen=True)
class SearchObjectives:
    objectives: tuple[SearchObjective, ...]

    def __post_init__(self):
        if (type(self.objectives) is not tuple or not 2 <= len(self.objectives) <= 4
                or any(type(item) is not SearchObjective for item in self.objectives)
                or len({item.name for item in self.objectives}) != len(self.objectives)):
            raise ValueError("Declare two to four distinct objectives for the entire search")

    @property
    def directions(self):
        return tuple(item.maximize for item in self.objectives)

    def describe(self):
        return dict(schema="grammar_search_objectives_v1",
                    objectives=[dict(name=item.name, unit=item.unit, maximize=item.maximize)
                                for item in self.objectives])


def _normalize(points):
    def scale(column):
        low, high = min(column), max(column)
        if high == low:
            return [0.] * len(column)
        if low < 0 < high:
            # Scaling first avoids overflow for opposite, finite extremes.
            magnitude = max(abs(low), high)
            column = [value / magnitude for value in column]
            low, high = low / magnitude, high / magnitude
        return [(value - low) / (high - low) for value in column]

    return tuple(zip(*(scale(column) for column in zip(*points))))


def truthful_crowding(points):
    """Definition in arXiv:2407.17687v2 §3.2, with stable input-order ties.

    Points have minimization coordinates, so the first entry in each ordering
    corresponds to the largest objective value in the source maximization form.
    """
    normalized = _normalize(points)
    if not normalized:
        return ()
    totals = [0.] * len(points)
    for objective in range(len(points[0])):
        order = sorted(range(len(points)), key=lambda index: points[index][objective])
        totals[order[0]] = math.inf
        for offset, index in enumerate(order[1:], 1):
            totals[index] += min(
                math.fsum(abs(a - b) for a, b in zip(normalized[index], normalized[previous]))
                for previous in order[:offset])
    return tuple(totals)


def age2_truncation():
    """Load the optional author implementation of splitting-front geometry."""
    try:
        import numba  # noqa: F401  # pymoo requires numba for AGE-MOEA-II
        import numpy as np
        from pymoo.algorithms.moo.age2 import AGEMOEA2Survival
        from pymoo.core.population import Population
        from pymoo.core.problem import Problem
    except ImportError as error:
        raise RuntimeError("The AGE-MOEA-II survivor mode requires FedCore's pareto-search extra") from error
    selector = AGEMOEA2Survival()

    def truncate(points, size):
        # Compare distinct coordinates in canonical order, and ignore constant axes.
        active = [index for index, column in enumerate(zip(*points)) if min(column) < max(column)]
        by_value = {}
        for index, point in enumerate(points):
            by_value.setdefault(tuple(point[axis] for axis in active), index)
        if len(by_value) <= size:
            front = list(by_value.values())
            front.extend(index for index in range(len(points)) if index not in by_value.values())
            return front[:size], "stable_fill_distinct_then_ties"
        distinct = tuple(by_value)
        if len(active) < 2 or len(distinct) < len(active):
            return _truthful_order(points, size), "truthful_crowding_degenerate_age2_front"
        candidates = Population.new(F=np.asarray(_normalize(distinct), dtype=float))
        problem = Problem(n_var=0, n_obj=len(active))
        try:
            survivors = selector.do(problem, candidates, n_survive=size, return_indices=True,
                                    random_state=np.random.default_rng(0))
        except (ArithmeticError, np.linalg.LinAlgError):
            return _truthful_order(points, size), "truthful_crowding_invalid_age2_geometry"
        if np.isnan(candidates.get("crowding")).any() or len(survivors) != size:
            return _truthful_order(points, size), "truthful_crowding_invalid_age2_geometry"
        return [by_value[distinct[index]] for index in survivors], "pymoo_AGE_MOEA_II"

    return truncate


def _truthful_order(points, size):
    score = truthful_crowding(points)
    return sorted(range(len(points)), key=lambda index: (-score[index], index))[:size]


def survivor_indices(points, size, mode, *, age2=None):
    """Fill lower nondominance ranks before truncating a single splitting front."""
    if type(mode) is not SurvivorSelection or mode is SurvivorSelection.LEGACY:
        raise ValueError("The original GOLEM survivor policy is owned by the legacy engine")
    if type(size) is not int or size < 1:
        raise ValueError("Require a positive survivor count")
    points = tuple(tuple(point) for point in points)
    if not points:
        return (), "no_finite_fitness"
    dimensions = len(points[0])
    if not 2 <= dimensions <= 4 or any(
            len(point) != dimensions or any(type(value) not in (int, float) or not math.isfinite(value)
                                           for value in point) for point in points):
        raise ValueError("Survival requires complete finite vectors with a single objective dimension")
    remaining = list(range(len(points)))
    chosen = []
    method = "rank_only"
    while remaining and len(chosen) < size:
        front = [remaining[index] for index in nondominated_indices(
            (points[index] for index in remaining), maximize=(False,) * dimensions)]
        places = size - len(chosen)
        if len(front) <= places:
            chosen.extend(front)
            front_set = set(front)
            remaining = [index for index in remaining if index not in front_set]
            continue
        vectors = tuple(points[index] for index in front)
        if mode is SurvivorSelection.TRUTHFUL_CROWDING:
            order, method = _truthful_order(vectors, places), "truthful_crowding"
        else:
            order, method = (age2 if age2 is not None else age2_truncation())(vectors, places)
        chosen.extend(front[index] for index in order)
        break
    return tuple(chosen), method
