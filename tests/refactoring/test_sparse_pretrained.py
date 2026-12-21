"""Invariants for the real pretrained adapter, data roles and portable bundle."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
pytest.importorskip("transformers", reason="BERT experiments require the llm extra")
from transformers import BertConfig, BertForMaskedLM

from fedcore.experiments.sparse_pretrained import (
    Article, adapt_bert_ffns, assign_articles, mask_windows, parse_articles,
    load_bundle, load_source, logits, save_bundle, SOURCE_DEFAULT, file_hash,
    InitialParityError,
    runtime_tensor_bytes,
)
from fedcore.experiments.measurement import tensor_state_bytes
from fedcore.experiments import sparse_pretrained as v1


def test_source_manifest_covers_loaded_files_in_active_directory(tmp_path):
    source = tmp_path / "source"
    names = ["model/config.json", "model/vocab.txt", "model/pytorch_model.bin"]
    names += [f"data/wikitext-2-raw-v1/{s}-00000-of-00001.parquet" for s in ("train", "validation", "test")]
    entries = []
    for name in names:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"input")
        entries.append({"path": str(path), "sha256": file_hash(path), "bytes": path.stat().st_size})
    weights = source / names[2]
    torch.save(torch.zeros(2, 2), weights)
    entries[2].update(sha256=file_hash(weights), bytes=weights.stat().st_size)
    v1.write_json(source / "manifest.json", entries)
    assert v1.verify_sources(source) == entries
    copied = shutil.copytree(source, tmp_path / "copied")
    torch.save(torch.ones(2, 2), copied / names[2])
    with pytest.raises(ValueError):
        v1.verify_sources(copied)
    for entry, name in zip(entries, names):
        entry["path"] = name
    v1.write_json(copied / "manifest.json", entries)
    with pytest.raises(ValueError, match="hash/size"):
        v1.verify_sources(copied)
    v1.write_json(source / "manifest.json", entries)
    assert v1.verify_sources(source) == entries
    for incomplete in (entries[:-1], [*entries, entries[1]], []):
        v1.write_json(source / "manifest.json", incomplete)
        with pytest.raises(ValueError):
            v1.verify_sources(source)


@pytest.mark.parametrize("race", ["memory", "enumeration"])
def test_bounded_case_enforces_deadline_after_child_disappears(tmp_path, monkeypatch, race):
    process = Mock(pid=100, returncode=0)
    process.poll.side_effect = [None, None, 0]
    parent, gone, live = Mock(), Mock(), Mock()
    parent.memory_info.return_value.rss = 10
    live.memory_info.return_value.rss = 70
    vanished = v1.psutil.NoSuchProcess(101)
    gone.memory_info.side_effect = vanished
    parent.children.side_effect = [vanished if race == "enumeration" else [gone, live], [live]]
    monkeypatch.setattr(v1.psutil, "Process", lambda pid: parent)

    def launch(*args, **kwargs):
        v1.write_json(tmp_path / "result.json", {"status": "succeeded"})
        return process

    monkeypatch.setattr(v1.subprocess, "Popen", launch)
    clock = Mock()
    clock.monotonic.side_effect = [0, 1, 601]
    clock.time.return_value = 100
    monkeypatch.setattr(v1, "time", clock)
    row = v1.run_bounded_case(["worker"], tmp_path, 100, "dense", 17)
    assert parent.children.call_count == 2
    live.kill.assert_called_once()
    process.kill.assert_called_once()
    process.wait.assert_called_once()
    assert row["observed_family_rss_max_bytes"] == 80
    assert row["status"] == "failed" and "10 minutes" in row["reason"]
    assert json.loads((tmp_path / "failed_worker_result.json").read_text()) == {"status": "succeeded"}


@pytest.mark.parametrize("code,writes,success", [(7, False, False), (0, False, False), (7, True, False), (0, True, True)])
def test_bounded_case_requires_current_result_and_clean_exit(tmp_path, monkeypatch, code, writes, success):
    case = tmp_path / "dense_seed17"
    old = {"status": "succeeded", "old": True}
    v1.write_json(case / "result.json", old)
    v1.write_json(case / "progress.json", old)
    (case / "worker.log").write_text("first attempt")

    def launch(*args, **kwargs):
        if writes:
            v1.write_json(case / "result.json", {"status": "succeeded", "new": True})
        return SimpleNamespace(poll=lambda: code, wait=lambda: code, returncode=code)

    monkeypatch.setattr(v1.subprocess, "Popen", launch)
    row = v1.run_bounded_case(["worker"], case, 0, "dense", 17)
    assert row["status"] == ("succeeded" if success else "failed")
    assert "old" not in row
    if success:
        assert row["new"]
    elif code:
        assert "7" in row["reason"]
    assert json.loads((case / "result.json").read_text()) == row
    previous = Path(row["previous_attempt"])
    assert json.loads((previous / "result.json").read_text()) == old
    assert (previous / "worker.log").read_text() == "first attempt"


def test_timing_audit_preserves_historical_reports_without_reload_hash(tmp_path):
    report = tmp_path / "main/report.json"
    v1.write_json(report, {"results": [{"method": "dense", "seed": 17, "status": "succeeded", "reload": {}}]})
    original = report.read_bytes()
    with pytest.raises(ValueError, match="manifest SHA-256"):
        v1.audit_timing(tmp_path)
    assert report.read_bytes() == original
    assert not (tmp_path / "main/timing_audit").exists()


def test_timing_rechecks_manifest_bytes_at_load(tmp_path):
    bundle = tmp_path / "bundle"
    v1.write_json(bundle / "files.json", {"config.json": {"sha256": "a" * 64}})
    digest = file_hash(bundle / "files.json")
    v1.write_json(tmp_path / "result.json", {"status": "succeeded", "transfer_gate": True,
                                            "reload": {"bundle_manifest_sha256": digest}})
    assert v1.timing_manifest(bundle) == digest
    v1.write_json(bundle / "files.json", {"config.json": {"sha256": "b" * 64}})
    with pytest.raises(ValueError, match="manifest"):
        load_bundle(bundle, expected_manifest_sha256=digest)


def test_article_heading_and_duplicate_role_invariants():
    articles = parse_articles(["lead\n", " = Title = \n", "a\n", " == Section == \n", "b\n",
                               " = Other = \n", "c\n"], "train")
    assert len(articles) == 3
    assert "Section" in articles[1].text
    duplicate = Article(articles[1].article_id, articles[1].title, "different", "new_hash", "test")
    assigned = assign_articles([*articles, duplicate])
    assert assigned[1][1] == "excluded_overlap"
    assert assigned[-1][1] == "test"


@pytest.mark.parametrize("seed", [101, 103, 107, 109])
def test_mask_exact_count_specials_and_determinism(seed):
    original = torch.arange(64).repeat(5, 1)
    x, y = mask_windows(original, 103, seed)
    again_x, again_y = mask_windows(original, 103, seed)
    assert torch.equal(x, again_x) and torch.equal(y, again_y)
    assert ((y != -100).sum(1) == 9).all()
    assert torch.equal(x[:, [0, 63]], original[:, [0, 63]])
    assert (y[:, [0, 63]] == -100).all()
    assert torch.equal(y[y != -100], original[y != -100])


def test_adapter_exact_logits_and_refusal():
    torch.set_num_threads(4)
    config = BertConfig(hidden_size=256, intermediate_size=1024, num_hidden_layers=4,
                        num_attention_heads=4, vocab_size=30522, hidden_act="gelu")
    model = BertForMaskedLM(config).eval()
    x = torch.randint(0, 30522, (1, 64))
    with torch.inference_mode():
        expected = logits(model, x)
        adapt_bert_ffns(model, (0, 1, 2, 3))
        actual = logits(model, x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    config.hidden_act = "relu"
    with pytest.raises(ValueError, match="configuration"):
        adapt_bert_ffns(model, (0,))


def test_initial_parity_failure_is_not_a_trained_quality_result():
    expected = torch.tensor([0., 1.])
    actual = torch.tensor([2e-5, 1.])
    error = InitialParityError(actual, expected)
    assert error.evidence["training_steps"] == 0
    assert error.evidence["mismatched_elements"] == 1
    assert error.evidence["total_elements"] == 2
    assert error.evidence["atol"] == 1e-5
    json.dumps(error.evidence, allow_nan=False)


def test_runtime_storage_includes_nonpersistent_buffers_and_counts_aliases_once():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.ones(2, 3))
    model.alias = model.weight
    model.register_buffer("persisted", torch.arange(4))
    model.register_buffer("same_buffer", model.persisted, persistent=False)
    model.register_buffer("temporary", torch.ones(5), persistent=False)
    assert tensor_state_bytes(model) == 24 + 32
    assert runtime_tensor_bytes(model) == 24 + 32 + 20


@pytest.mark.skipif(not (SOURCE_DEFAULT / "model/pytorch_model.bin").exists(), reason="Pinned local source unavailable")
def test_real_head_bundle_without_source_and_stale_keys(tmp_path):
    model, evidence = load_source(SOURCE_DEFAULT)
    assert evidence["unique_parameters"] == 11_201_594
    adapt_bert_ffns(model, (1,))
    x = torch.arange(64)[None]+200
    with torch.inference_mode():
        expected = logits(model, x)
    save_bundle(model, tmp_path, (1,), SOURCE_DEFAULT)
    assert not list(tmp_path.rglob("pytorch_model.bin"))
    loaded = load_bundle(tmp_path)
    with torch.inference_mode():
        torch.testing.assert_close(logits(loaded, x), expected, rtol=1e-4, atol=1e-5)
    assert loaded.cls.predictions.decoder.weight is loaded.bert.embeddings.word_embeddings.weight
    state = torch.load(tmp_path / "surrounding.pt", weights_only=True)
    assert not any(name.startswith("bert.encoder.layer.1.intermediate.") for name in state)
    assert not any(name.startswith("bert.encoder.layer.1.output.dense.") for name in state)
    config = json.loads((tmp_path / "config.json").read_text())
    config["hidden_size"] = 100_000
    (tmp_path / "config.json").write_text(json.dumps(config))
    files = json.loads((tmp_path / "files.json").read_text())
    files["config.json"]["sha256"] = file_hash(tmp_path / "config.json")
    (tmp_path / "files.json").write_text(json.dumps(files))
    with pytest.raises(ValueError, match="configuration"):
        load_bundle(tmp_path)
