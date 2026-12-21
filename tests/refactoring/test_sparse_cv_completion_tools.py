import json
from pathlib import Path
import runpy
import sys

import pytest

from fedcore.experiments import cv_sparse_continuation as worker
from fedcore.experiments import cv_sparse_supervision as supervisor


TOOLS = Path(__file__).resolve().parents[2] / 'docs/svd_compression/results/a100-completion-2026-10-26/tools'


@pytest.mark.parametrize('entry', [worker, supervisor])
@pytest.mark.parametrize('execute', [False, True])
@pytest.mark.parametrize('target', ['nested', 'equal', 'ancestor'])
def test_parent_overlap_precedes_writes_and_gpu_preflight(tmp_path, monkeypatch, entry, execute, target):
    root = tmp_path / 'immutable'
    root.mkdir()
    manifest = root / 'source.json'
    manifest.write_bytes(b'{}')
    output = {'nested': root / 'new/out', 'equal': root, 'ancestor': tmp_path}[target]
    parent_arg = '--parent-root' if entry is worker else '--continuation-parent'
    args = ['--data-root', str(tmp_path), '--output-root', str(output), '--source-manifest', str(manifest),
            parent_arg, str(root), '--parent-inventory', str(root / 'inventory.json')]
    if execute:
        args.append('--execute')
    monkeypatch.setattr(supervisor, 'gpu_processes', lambda: pytest.fail('unexpected GPU preflight'))
    monkeypatch.setattr(worker, 'preparation', lambda *args: pytest.fail('unexpected worker preparation'))
    with pytest.raises(ValueError, match='disjoint'):
        entry.main(args)
    assert list(root.rglob('*')) == [manifest]
    assert manifest.read_bytes() == b'{}'


def test_interrupted_latency_keeps_finished_checks_only():
    verify = runpy.run_path(str(TOOLS / 'analyze_completion.py'))['verify_latency']
    checks, labels = {}, []
    marker = {'reason': 'final_stage_deadline'}
    latency = {'incomplete': marker}
    inventory = {'model.pt': {'sha256': 'x', 'bytes': 1}}

    def run():
        return verify(latency, 'M0', True, inventory,
                      lambda aa, key: labels.append(key), lambda key, passed: checks.update({key: passed}))

    assert run() == marker
    assert not labels and all(checks.values())
    latency['M0'] = {'AA': {'accepted': True},
                     'torchscript': {'path': 'model.pt', 'sha256': 'x', 'file_bytes': 1}}
    assert run() == marker
    assert labels == ['M0'] and all(checks.values())
    latency['M0']['AB'] = {}
    run()
    assert not checks['speed_gate:M0']


def test_incomplete_latency_report_keeps_quality_and_omits_timing_claims(tmp_path, monkeypatch):
    rows = [dict(artifact_id=role, roles=[role], tensor_bytes=1, fraction_M0=.5, accepted=False,
                 top1=.5, delta_to_recovered_dense_pp=0, delta_to_M0_pp=0)
            for role in ('dense_original', 'dense_recovery', 'fixed_svd', 'evolution_finalist')]
    analysis = dict(verification_consistent=True, status='completed', rows=rows, AA=[], checks=1,
                    completion_seconds=1, total_seconds=2, prediction_files=1, prediction_rows=1,
                    peak_allocated_bytes=1, peak_reserved_bytes=1, peak_rss_bytes=1,
                    source_commit='example', wheel_sha256='example',
                    latency_incomplete={'reason': 'final_stage_deadline'})
    (tmp_path / 'analysis.json').write_text(json.dumps(analysis))
    script = TOOLS / 'build_completion_report.py'
    output = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', [str(script), str(tmp_path), str(output)])
    runpy.run_path(str(script))
    for name in ('A100_COMPLETION.md', 'a100-completion-report.html'):
        report = (output / name).read_text(encoding='utf-8')
        assert 'Top-1' in report and 'Измерение задержки не завершено' in report
        assert 'пакет 128 — нет' not in report and '__DATA__' not in report
