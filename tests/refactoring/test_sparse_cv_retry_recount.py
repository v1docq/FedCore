"""CPU-only checks of the archived pilot recount on tiny, synthetic evidence."""
import json
from pathlib import Path
import runpy
import sys

import pytest


TOOLS = Path(__file__).resolve().parents[2] / 'docs/svd_compression/results/a100-pilot-2-2026-10-22/tools'


@pytest.mark.parametrize('missing_in', ['baseline.json', 'report.json', 'both'])
def test_missing_baseline_prediction_reference_cannot_silently_reduce_recounts(tmp_path, monkeypatch, missing_in):
    baseline = {
        'training': {'updates': 1, 'all_parameters_received_finite_gradients': True,
                     'all_parameter_tensors_changed': True},
        'validation': {'top1': 1., 'prediction_file': 'baseline.npz'},
        'tensor_bytes': 1, 'artifact_id': 'example', 'solution_id': 'dense',
        'sha256': 'x', 'phase': 'dense_original', 'path': 'model', 'file_bytes': 1,
    }
    report = {'started_at': 1, 'ended_at': 2, 'baseline': json.loads(json.dumps(baseline))}
    if missing_in != 'report.json':
        del baseline['validation']['prediction_file']
    if missing_in != 'baseline.json':
        del report['baseline']['validation']['prediction_file']
    for name in ('ledger.jsonl', 'heartbeats.jsonl', 'retry_budget_guard.py'):
        (tmp_path / name).touch()
    for name, value in [('baseline.json', baseline), ('report.json', report),
                        ('launch-receipt-pilot-2-2026-10-22.json', {'launch_monotonic': 0})]:
        (tmp_path / name).write_text(json.dumps(value))
    command = TOOLS / 'analyze_retry_pilot.py'
    monkeypatch.setattr(sys, 'argv', [str(command), str(tmp_path), str(tmp_path / 'analysis')])
    with pytest.raises(ValueError, match='prediction_file'):
        runpy.run_path(str(command))['main']()
