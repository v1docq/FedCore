"""Synthetic publication and ledger regressions for the independent issue 99 auditor."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "docs/svd_compression/issue99-report-source/verify_run.py"
spec = importlib.util.spec_from_file_location("verify_run", SCRIPT)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


@pytest.mark.parametrize("kind", ["admission", "search", "order", "cache", "oracle", "finalize",
                                  "admissibility", "early_late"])
def test_missing_manifest_is_allowed_only_for_toy_chains(tmp_path, kind):
    audit = verifier.Audit()
    name = {"admissibility": "admissibility", "early_late": "early-late-9911-A"}.get(kind, f"{kind}-41")
    item = {"path": tmp_path, "job": {"kind": kind, "model_seed": 41}}
    verifier.collect_manifest(audit, name, item, defaultdict(list))
    if kind in ("admissibility", "early_late"):
        assert not audit.failures
    else:
        assert any(name in failure["detail"] for failure in audit.failures)


@pytest.mark.parametrize("seed", [41, 42])
def test_manifest_must_match_job_model_and_remains_available_for_quality_checks(tmp_path, seed):
    audit = verifier.Audit()
    source = tmp_path / "weights"
    source.write_bytes(b"fixture")
    manifest = {"seed": seed, "source_path": str(source), "checkpoint_sha256": verifier.sha(source)}
    (tmp_path / "source-manifest.json").write_text(json.dumps(manifest))
    records = defaultdict(list)
    job = {"kind": "search", "model_seed": 41}
    verifier.collect_manifest(audit, "search-41-time-11-E", {"path": tmp_path, "job": job}, records)
    assert bool(audit.failures) == (seed != 41)
    if seed == 41:
        assert records[seed] == [("search-41-time-11-E", manifest)]


@pytest.mark.parametrize("mutation", ["none", "swap", "wrong_job", "wrong_protocol", "duplicate", "missing_id", "row_protocol"])
def test_charges_bind_the_exact_result_to_one_attempt_and_protocol(mutation):
    audit = verifier.Audit()
    name = "search-41-time-11-E"
    job = {"job": name, "protocol_sha256": "active"}
    rows = [{"global_attempt": i, "job": name, "solution_id": key} for i, key in enumerate(("a", "b"), 2)]
    charges = [dict(job, purpose="full_validation", attempt=i, solution_id=key) for i, key in enumerate(("a", "b"), 2)]
    charges.insert(0, dict(charges[1], protocol_sha256="superseded", attempt=1))
    if mutation == "swap":
        charges[1]["solution_id"], charges[2]["solution_id"] = "b", "a"
    if mutation == "wrong_job":
        rows[0]["job"] = "other"
    if mutation == "wrong_protocol":
        charges[1]["protocol_sha256"] = "other"
    if mutation == "row_protocol":
        rows[0]["protocol_sha256"] = "other"
    if mutation == "duplicate":
        rows.append(rows[0])
    if mutation == "missing_id":
        charges[1].pop("solution_id")
    verifier.check_evaluation_charges(audit, name, job, rows, charges)
    assert bool(audit.failures) == (mutation != "none")


def publication():
    data = {"status": "complete", "protocol_sha256": "active", "hypervolume_reference": [2., 1.05],
            "normalization_area": 2.1, "issues": [], "missing_jobs": [], "failed_jobs": [],
            "paired": [], "paired_summary_by_model": [], "common_byte_pairs": [], "search_runs": [],
            "cache_pairs": [], "oracle_runs": [], "order_pairs": [],
            "early_late_pairs": [{"stream_seed": i} for i in range(9911, 9917)]}
    for model in (41, 42, 43):
        data["oracle_runs"].append({"job": f"oracle-{model}"})
        data["cache_pairs"].extend({"model_seed": model, "stream_seed": i} for i in (9921, 9922, 9923))
        data["order_pairs"].extend({"model_seed": model, "pair": name} for name in (
            "mask-0.25-8", "mask-0.25-16", "mask-0.5-8", "mask-0.5-16", "packing-8", "packing-16"))
        for budget in ("time", "attempts"):
            for comparison in ("RT", "TE"):
                data["paired_summary_by_model"].append(dict(model_seed=model, budget=budget, comparison=comparison))
            for seed in (11, 22, 33):
                key = dict(model_seed=model, budget=budget, search_seed=seed)
                prefix = f"search-{model}-{budget}-{seed}-"
                data["search_runs"].extend({"job": prefix + mode} for mode in "RTE")
                for left, right in (("T", "E"), ("R", "T")):
                    data["paired"].append(dict(key, comparison=left+right, left_job=prefix+left, right_job=prefix+right))
                data["common_byte_pairs"].extend(dict(key, tensor_bytes=n) for n in (12488, 22792, 39112))
    data["frontiers"] = data["search_runs"] + data["oracle_runs"]
    return data


@pytest.mark.parametrize("field", ["paired", "paired_summary_by_model", "common_byte_pairs", "cache_pairs",
                                   "early_late_pairs", "order_pairs", "search_runs", "oracle_runs", "frontiers"])
@pytest.mark.parametrize("mutation", ["empty", "duplicate", "missing"])
def test_incomplete_or_duplicate_publication_is_rejected_before_arithmetic(tmp_path, field, mutation):
    data = publication()
    if mutation == "empty":
        data[field].clear()
    elif mutation == "duplicate":
        data[field][-1] = data[field][0]
    else:
        data[field].pop()
    audit = verifier.Audit()
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert verifier.load_publication(audit, path, "active") is None
    assert any(field in failure["detail"] for failure in audit.failures)


def test_pair_jobs_must_match_their_comparison_and_seed(tmp_path):
    data = publication()
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    audit = verifier.Audit()
    assert verifier.load_publication(audit, path, "active") == data
    assert not audit.failures
    data["paired"][0]["right_job"] = data["paired"][1]["right_job"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert verifier.load_publication(audit, path, "active") is None
    assert audit.failures


def test_explicit_missing_analysis_fails_but_omission_only_warns(tmp_path):
    audit = verifier.Audit()
    assert verifier.load_publication(audit, None, "active") is None
    assert audit.warnings and not audit.failures
    path = tmp_path / "missing.json"
    assert verifier.load_publication(audit, path, "active") is None
    assert any(path.name in failure["detail"] for failure in audit.failures)


def test_cli_rejects_an_explicit_missing_analysis(tmp_path):
    (tmp_path / "protocol.json").write_text(json.dumps({"protocol_sha256": "active"}))
    result = subprocess.run([sys.executable, str(SCRIPT), "--run", str(tmp_path),
                             "--analysis", str(tmp_path / "missing.json")], capture_output=True, text=True)
    assert result.returncode == 1
    summary = json.loads(result.stdout)
    assert summary["status"] == "failed"
    assert any("missing.json" in failure["detail"] for failure in summary["failures"])
