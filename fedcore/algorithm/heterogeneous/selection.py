"""Sealed pre-report selection; missing or incomplete searches remain explicit."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from fedcore.metrics.pareto import nondominated_indices
from .contracts import DeploymentFiles, payload


class Objective(Enum):
    CE = ("cross_entropy", "nat/sample", "minimize")
    SIZE = ("package_bytes", "bytes", "minimize")
    P95 = ("p95_b1_ms", "ms/request", "minimize")
    THROUGHPUT = ("throughput_b128", "samples/s", "maximize")

    @property
    def name_in_report(self):
        return self.value[0]


class MeasurementStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Measurement:
    status: MeasurementStatus
    value: float | None = None

    def admitted(self):
        return self.status is MeasurementStatus.ACCEPTED and _finite(self.value) and self.value > 0


@dataclass(frozen=True)
class ObjectiveProfile:
    hardware: str
    backend: str
    vsearch_fingerprint: str
    min_top1: float
    max_ce: float
    objectives: tuple[Objective, ...] = (Objective.CE, Objective.SIZE)

    def __post_init__(self):
        if (not self.hardware or not self.backend or not self.vsearch_fingerprint
                or not _finite(self.min_top1) or not 0 <= self.min_top1 <= 1
                or not _finite(self.max_ce) or self.max_ce < 0
                or any(type(objective) is not Objective for objective in self.objectives)
                or len(self.objectives) != len(set(self.objectives))
                or not {Objective.CE, Objective.SIZE}.issubset(self.objectives)):
            raise ValueError("A comparable Vsearch profile requires CE, package bytes and explicit eligibility thresholds")

    def describe(self):
        return dict(schema="heterogeneous_objectives_v1", hardware=self.hardware, backend=self.backend,
                    split="Vsearch", vsearch_fingerprint=self.vsearch_fingerprint, min_top1=self.min_top1,
                    max_ce=self.max_ce, objectives=[dict(name=name, unit=unit, direction=direction)
                                                   for name, unit, direction in (item.value for item in self.objectives)])


@dataclass(frozen=True)
class CandidateMeasurement:
    identity: str
    package: DeploymentFiles | None
    hardware: str
    quality_split: str
    quality_fingerprint: str
    backend_accepted: bool
    completed_within_deadline: bool
    cross_entropy: float | None
    top1: float | None
    p95: Measurement = Measurement(MeasurementStatus.UNAVAILABLE)
    throughput: Measurement = Measurement(MeasurementStatus.UNAVAILABLE)

    def objective_values(self):
        return {
            Objective.CE: self.cross_entropy,
            Objective.SIZE: self.package.package_bytes if self.package else None,
            Objective.P95: self.p95.value if self.p95.admitted() else None,
            Objective.THROUGHPUT: self.throughput.value if self.throughput.admitted() else None,
        }


def _finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _ineligibility(candidate, profile):
    if candidate.completed_within_deadline is not True:
        return "late_or_incomplete"
    if candidate.package is None or candidate.backend_accepted is not True or candidate.package.backend != profile.backend:
        return "backend_not_admitted"
    if candidate.hardware != profile.hardware:
        return "different_hardware_profile"
    if candidate.quality_split != "Vsearch" or candidate.quality_fingerprint != profile.vsearch_fingerprint:
        return "different_quality_split"
    if (not _finite(candidate.top1) or not _finite(candidate.cross_entropy)
            or not 0 <= candidate.cross_entropy <= profile.max_ce
            or not profile.min_top1 <= candidate.top1 <= 1):
        return "quality_not_admitted"
    if type(candidate.package.package_bytes) is not int or candidate.package.package_bytes <= 0:
        return "invalid_package_bytes"
    if any(not _finite(candidate.objective_values()[objective]) for objective in profile.objectives):
        return "incomplete_objectives"
    return None


def report_front(candidates, profile):
    """Return the exact feasible front and the reasons for exclusion before dominance."""
    eligible, excluded, identities = [], {}, set()
    for candidate in candidates:
        if not candidate.identity or candidate.identity in identities:
            raise ValueError("Report candidates require distinct nonempty identities")
        identities.add(candidate.identity)
        reason = _ineligibility(candidate, profile)
        if reason is None:
            eligible.append(candidate)
        else:
            excluded[candidate.identity] = reason
    values = (item.objective_values() for item in eligible)
    indices = nondominated_indices(
        (tuple(row[objective] for objective in profile.objectives) for row in values),
        maximize=tuple(item.value[2] == "maximize" for item in profile.objectives))
    return tuple(eligible[index] for index in indices), excluded


def seal_storage_finalists(candidates, profile, *, storage_limits, baseline, control):
    """Select by Vsearch CE under byte caps and pin the files for later Vreport."""
    from .backend import inspect_deployment_files

    limits = tuple(storage_limits)
    if not limits or any(type(limit) is not int or limit <= 0 for limit in limits) or len(limits) != len(set(limits)):
        raise ValueError("Provide distinct positive package byte limits")
    if (baseline.backend != profile.backend or control.backend != profile.backend
            or baseline.package_bytes <= 0):
        raise ValueError("S0 and the control must belong to the selected backend")
    front, excluded = report_front(candidates, profile)
    ordered = sorted(front, key=lambda row: (row.cross_entropy, row.package.package_bytes, row.identity))
    selected = [(limit, next((row for row in ordered if row.package.package_bytes <= limit), None))
                for limit in limits]
    verify_sealed_packages([baseline, control, *(row.package for row in front)],
                           inspect=inspect_deployment_files)
    return dict(schema="heterogeneous_vsearch_selection_v1", objective_profile=profile.describe(),
                baseline=payload(baseline), control=payload(control), excluded=excluded,
                front=[dict(identity=row.identity, package=payload(row.package),
                            storage_ratio=row.package.package_bytes / baseline.package_bytes, top1=row.top1,
                            objectives={item.name_in_report: row.objective_values()[item] for item in profile.objectives})
                       for row in front],
                finalists=[dict(limit_bytes=limit, identity=row.identity if row else None,
                                package=payload(row.package) if row else None)
                           for limit, row in selected])


def verify_sealed_packages(packages, *, inspect=None):
    """Check that the files read for an independent report match their Vsearch seal."""
    if inspect is None:
        from .backend import inspect_deployment_files as inspect
    for package in set(packages):
        if inspect(package.manifest_path) != package:
            raise ValueError(f"Sealed Vsearch package changed: {package.manifest_path}")


@dataclass(frozen=True)
class SelectedFinalist:
    identity: str
    quality: float
    deployment_bytes: int
    genotype: dict


@dataclass(frozen=True)
class NoFeasibleFinalist:
    reason: str = 'No finite candidate satisfies the deployment byte constraint'


@dataclass(frozen=True)
class IncompleteSearch:
    charged: int
    expected: int
    reason: str


@dataclass(frozen=True)
class SelectionArchive:
    rows: tuple[dict, ...]
    source: str


def select_finalist(result, *, baseline_bytes, attempt_limit=64, storage_ratio=.5):
    if (type(baseline_bytes) is not int or baseline_bytes < 1
            or type(attempt_limit) is not int or attempt_limit < 1
            or type(storage_ratio) not in (int,float) or not math.isfinite(storage_ratio)
            or not 0 < storage_ratio <= 1):
        raise ValueError('Explicit comparable baseline package and selection limits required')
    charged = result['charged_evaluations']
    if result['status'] != 'succeeded' or charged != attempt_limit:
        return IncompleteSearch(charged,attempt_limit,result.get('stop_reason','unknown'))
    archive = selection_archive(result)
    if archive.source == "legacy_front_missing_eligible_points_possible":
        return IncompleteSearch(charged, attempt_limit, "missing_complete_selection_archive")
    finalists = []
    for row in archive.rows:
        quality, cost = row['quality'], row['cost']
        if (type(quality) not in (int,float) or not math.isfinite(quality)
                or type(cost) not in (int,float) or not math.isfinite(cost) or cost < 1
                or int(cost) != cost):
            raise ValueError('Finite CE and actual integer deployment bytes required')
        identity = row.get('canonical_attempt_key') or row['workflow_fingerprint']
        if row['quality_accepted'] and cost <= baseline_bytes * storage_ratio:
            finalists.append(SelectedFinalist(identity,quality,int(cost),row['genotype']))
    return min(finalists,key=lambda x:(x.quality,x.deployment_bytes,x.identity)) if finalists else NoFeasibleFinalist()


def selection_archive(result):
    """Prefer the eligible front, recovering it from complete legacy traces."""
    if "report_archive" in result:
        return SelectionArchive(tuple(result["report_archive"]), "eligible_front")
    evaluated = [event for event in result.get("trace", ()) if event.get("event") == "evaluated"]
    attempts = [event.get("attempt_id") for event in evaluated]
    required = {"workflow_fingerprint", "quality_accepted", "completed_within_deadline", "fitness", "genotype"}
    failures = {"StructuralInvalid", "NumericalFailure", "ResourceFailure", "CallbackFailure"}
    successful = [event for event in evaluated if event.get("outcome") == "GrammarFitness"]
    if (evaluated and len(evaluated) == result.get("charged_evaluations")
            and all(type(attempt) is int for attempt in attempts)
            and set(attempts) == set(range(1, len(evaluated) + 1))
            and all(isinstance(event.get("outcome"), str)
                    and (event["outcome"] == "GrammarFitness"
                         or event["outcome"] in failures and event.get("fitness") is None)
                    for event in evaluated)
            and all(required.issubset(event) and isinstance(event["fitness"], (tuple, list))
                    and len(event["fitness"]) == 2 and all(_finite(value) for value in event["fitness"])
                    for event in successful)):
        eligible = [event for event in successful
                    if event["quality_accepted"] is True and event["completed_within_deadline"] is True]
        indices = nondominated_indices((event["fitness"] for event in eligible), maximize=(False, False))
        recovered = []
        for index in indices:
            event = eligible[index]
            row = {key: event[key] for key in ("workflow_fingerprint", "canonical_attempt_key", "genotype") if key in event}
            quality, cost = event["fitness"]
            recovered.append(dict(row, quality=quality, cost=cost, quality_accepted=True))
        return SelectionArchive(tuple(recovered), "recovered_from_complete_trace")
    # Legacy front-only receipts cannot recover candidates already removed by dominance.
    return SelectionArchive(tuple(result.get("finite_archive", ())), "legacy_front_missing_eligible_points_possible")


def compare_report_pair(e0, e2, *, e0_report_ce=None, e2_report_ce=None):
    """Primary E2-E0 win with feasibility first; infrastructure gaps are not losses."""
    allowed = (SelectedFinalist,NoFeasibleFinalist,IncompleteSearch)
    if type(e0) not in allowed or type(e2) not in allowed: raise ValueError('Typed selections required')
    if type(e0) is IncompleteSearch or type(e2) is IncompleteSearch:
        return dict(status='incomplete_pair',e2_win=None,ce_difference=None)
    if type(e0) is NoFeasibleFinalist and type(e2) is NoFeasibleFinalist:
        return dict(status='both_infeasible',e2_win=.5,ce_difference=None)
    if type(e0) is NoFeasibleFinalist or type(e2) is NoFeasibleFinalist:
        return dict(status='one_feasible',e2_win=float(type(e2) is SelectedFinalist),ce_difference=None)
    if any(type(c) not in (int,float) or not math.isfinite(c) or c < 0 for c in (e0_report_ce,e2_report_ce)):
        raise ValueError('Both independently obtained Vreport CE values required')
    difference = e2_report_ce-e0_report_ce
    return dict(status='both_feasible',e2_win=1. if difference < 0 else 0. if difference > 0 else .5,
                ce_difference=difference)
