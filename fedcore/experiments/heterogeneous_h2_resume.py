"""Replay the admitted H2 E0 prefix before continuing its pending paid slot."""
import json
from pathlib import Path
import shutil

from fedcore.algorithm.heterogeneous.policy import SearchArm
from fedcore.algorithm.heterogeneous.search import common_initial, run_search
from fedcore.algorithm.low_rank.grammar_search import GrammarFitness
from .heterogeneous_h1_vreport import ROWS, _package, _read
from .heterogeneous_local import RECOVERY_UPDATES, publish, quality_ok, require_time, sha


SEED = 101
ARM = "101-E0"
PREVIOUS_PAID = 23
ARM_PAID = 15
COMPLETE = 14
LIMIT = 20
VOLATILE = frozenset(("timestamp", "elapsed_seconds", "started_at", "ended_at", "absolute_deadline",
                      "deadline_overrun_seconds"))


class _ReplayBoundary(BaseException):
    pass


class H2Replay:
    def __init__(self, archive):
        self.root = Path(archive).resolve(strict=True)
        work = self.root / "work"
        self.folder = work / ARM
        self.journal = self.folder / "search.jsonl"
        self.request_path = work / "active-request.json"
        self.supervisor = _read(work / "supervisor.json")
        self.launch = _read(self.root / "plan.json")
        self.comparison = _read(work / "comparison-plan.json")
        events = [json.loads(line) for line in self.journal.read_text(encoding="utf-8").splitlines()]
        charges = [row for row in events if row["event"] == "evaluation_started"]
        done = [row for row in events if row["event"] == "evaluated"]
        self.last = charges[-1]
        self.pending = _read(self.request_path)["name"]
        if (self.launch["stage"] != "pareto_search_h2" or self.launch["prior_paid_attempts"] != PREVIOUS_PAID
                or self.launch["paid_attempts_per_arm"] != LIMIT or "resume_proof" in self.launch
                or self.comparison["paid_attempts"] != LIMIT or self.comparison["paid_batch_boundaries"] != [12, 17]
                or self.supervisor["status"] != "failed" or self.supervisor["owned_gone"] is not True
                or self.supervisor["failure"] != "PermissionError(13, 'Permission denied')"
                or list(work.glob("*-*/search.jsonl")) != [self.journal]
                or [row["attempt_id"] for row in charges] != list(range(1, ARM_PAID + 1))
                or [row["attempt_id"] for row in done] != list(range(1, COMPLETE + 1))
                or len({row["canonical_attempt_key"] for row in charges}) != ARM_PAID
                or (self.folder / self.pending).exists()
                or len(list(self.folder.glob("*/receipt.json"))) != COMPLETE):
            raise ValueError("H2 replay needs the original 14 settled and one unstarted paid evaluation")
        self.receipts = []
        for start, row in zip(charges, done):
            self.receipts.append(self._validate_receipt(start, row))
        self.events = events[:events.index(self.last) + 1]
        self.position = 0
        self.attempt = 0
        self.past_pending_check = False

    def _validate_receipt(self, start, row):
        workflow = row["workflow_fingerprint"]
        path = self.folder / workflow / "receipt.json"
        receipt = _read(path)
        files = _package(receipt, path.parent)
        quality = receipt["quality"]
        if (any(start[key] != row[key] for key in ("attempt_id", "proposal_id", "canonical_attempt_key", "genotype"))
                or receipt["status"] != "succeeded" or row["outcome"] != "GrammarFitness"
                or row["completed_within_deadline"] is not True or receipt["workflow_fingerprint"] != workflow
                or receipt["sgd_attempted"] != RECOVERY_UPDATES or receipt["sgd_completed"] != RECOVERY_UPDATES
                or receipt["validation_identity"] != self.comparison["fitness_context"] or receipt["validation_rows"] != ROWS
                or row["fitness"] != [quality["cross_entropy"], files.package_bytes]
                or row["quality_accepted"] is not quality_ok(quality, self.comparison["control"]["quality"])):
            raise ValueError(f"Archived H2 receipt differs from the original paid evaluation: {path}")
        return receipt, sha(path), row["quality_accepted"]

    def check_event(self, event):
        if self.position < len(self.events):
            expected = self.events[self.position]
            actual_fields = {key: value for key, value in event.items() if key not in VOLATILE}
            expected_fields = {key: value for key, value in expected.items() if key not in VOLATILE}
            if json.dumps(actual_fields, sort_keys=True) != json.dumps(expected_fields, sort_keys=True):
                raise ValueError(f"H2 replay diverged at log record {self.position + 1} ({event['event']})")
            self.position += 1
        if event["event"] == "evaluation_started":
            self.attempt = event["attempt_id"]
            event["payment"] = ("archived" if self.attempt <= COMPLETE else
                                "settle_existing" if self.attempt == ARM_PAID else "new")

    def archived(self, workflow, work=None):
        if self.attempt <= COMPLETE:
            receipt, receipt_sha, accepted = self.receipts[self.attempt - 1]
            if workflow.fingerprint != receipt["workflow_fingerprint"]:
                raise ValueError("H2 replay compiled a different archived workflow")
            if work is not None:
                folder = work / workflow.fingerprint
                source = Path(receipt["manifest"])
                target = folder / "artifact"
                target.mkdir(parents=True)
                shutil.copyfile(source, target / source.name)
                shutil.copyfile(source.with_name("model.onnx"), target / "model.onnx")
                receipt = dict(receipt, manifest=str(target / source.name), prior_receipt_sha256=receipt_sha)
                _package(receipt, folder)
                publish(folder / "receipt.json", receipt)
            return GrammarFitness(receipt["quality"]["cross_entropy"], receipt["bytes"], accepted), receipt
        if self.attempt == ARM_PAID:
            if self.position != len(self.events) or workflow.fingerprint != self.pending:
                raise ValueError("H2 replay did not reach the original pending paid workflow")
            self.past_pending_check = True
        elif not self.past_pending_check:
            raise ValueError("H2 replay has not validated the pending paid workflow")
        return None

    def proof(self):
        if not self.past_pending_check:
            raise ValueError("H2 CPU replay did not reach the pending workflow")
        return self.archive_identity()

    def archive_identity(self):
        return dict(archive=str(self.root), journal_sha256=sha(self.journal),
                    pending_marker_sha256=sha(self.request_path), receipt_sha256=[item[1] for item in self.receipts],
                    settled=COMPLETE, previously_paid=ARM_PAID, workflow=self.pending)


def verified_h2_replay(plan):
    from hashlib import sha256

    raw = Path(plan["resume_proof"]).read_bytes()
    if sha256(raw).hexdigest() != plan["inputs"]["resume_proof"]:
        raise ValueError("The H2 resume proof changed before the worker opened the archive")
    proof = json.loads(raw)
    if proof["source_files"] != plan["source_files"]:
        raise ValueError("The H2 resume proof was produced by different source files")
    replay = H2Replay(Path(plan["resume_source_plan"]).parent)
    if proof["archive"] != replay.archive_identity():
        raise ValueError("The H2 resume archive changed after its verified prefix")
    return replay


def verify_h2_replay(archive, deadline):
    from .heterogeneous_local import LocalCV
    from .heterogeneous_search_comparison import Comparison, OBJECTIVES, POPULATION, _search_config

    replay = H2Replay(archive)
    cv = LocalCV(replay.launch["checkpoint"], replay.launch["data_root"], deadline)
    prefix = common_initial(cv.space, POPULATION, SEED)
    config = _search_config(Comparison.H2, SEED, POPULATION, LIMIT)

    def evaluate(workflow):
        result = replay.archived(workflow)
        if result is None:
            raise _ReplayBoundary()
        return result[0]

    try:
        result = run_search(cv.space, config, evaluate, arm=SearchArm.BASIC,
            fitness_context=replay.comparison["fitness_context"], initial_genotypes=prefix, absolute_deadline=deadline,
            trace_callback=replay.check_event, objectives=OBJECTIVES)
    except _ReplayBoundary:
        require_time(deadline)
        return replay.proof()
    # GOLEM's disabled progress bar suppresses the signal on context exit.
    if (replay.past_pending_check and result["charged_evaluations"] == ARM_PAID
            and sum(row["event"] == "evaluated" for row in result["trace"]) == COMPLETE
            and result["trace_failure"] is None):
        require_time(deadline)
        return replay.proof()
    raise ValueError(f"CPU replay stopped before validating H2 attempt 15: {result['stop_reason']}; {result['reason']}")
