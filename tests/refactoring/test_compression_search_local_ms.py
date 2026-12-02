"""Checks for the isolated M/S schedule and byte-exact file evidence."""
from collections import Counter
import json

import pytest

from fedcore.experiments.compression_search_local3_protocol import schedule
from fedcore.experiments.compression_search_local_ms import (
    ACTIONS_PER_WORKER, MATRIX_LIMIT, MLP_LIMIT, PACKAGE_SECONDS, PLANNED_MATRIX, STAGES, ms_schedule)
from fedcore.experiments.compression_search_local_ms_audit import bitwise_records


def test_m_s_schedule_preserves_historical_order_and_conserves_budgets():
    jobs = ms_schedule()
    assert len(jobs) == len({row["job"] for row in jobs}) == 12
    assert Counter(row["kind"] for row in jobs) == {
        "statistics_admission": 3, "matrix_admission": 1, "matrix": 5, "statistics_streams": 3}
    assert [row["job"] for row in jobs] == [row["job"] for row in schedule() if row["stage"] != "search"]
    assert sum(ACTIONS_PER_WORKER[row["kind"]] for row in jobs if row["stage"] == "matrix") == PLANNED_MATRIX == 4301
    assert sum(ACTIONS_PER_WORKER[row["kind"]] for row in jobs if row["stage"] != "matrix") == MLP_LIMIT == 1506
    assert MATRIX_LIMIT == 4350
    assert PACKAGE_SECONDS - sum(STAGES.values()) == 1500


def test_file_evidence_rejects_distinct_bit_patterns(tmp_path):
    def index(name, digest):
        row = dict(status="finite", solution_id="one", logits={"raw_sha256": digest}, operators={})
        (tmp_path / name).write_text(json.dumps({"records": [row]}), encoding="utf-8")
        return {"tensor_artifacts": {"index_file": name}}

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    first = index("C0.json", "positive-zero-bytes")
    second = index("C1.json", "positive-zero-bytes")
    assert bitwise_records(tmp_path, [first, second], read_json) == 1
    changed = index("C1.json", "negative-zero-bytes")
    with pytest.raises(ValueError, match="bitwise"):
        bitwise_records(tmp_path, [first, changed], read_json)
