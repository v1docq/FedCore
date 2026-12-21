import ast
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[2] / 'docs/svd_compression/results/a100-pilot-2-2026-10-22'


def test_retry_probe_reads_the_shipped_guard_without_launching_it():
    probe = runpy.run_path(str(ROOT / 'tools/probe_retry_guard.py'))
    guard = ast.parse((ROOT / 'raw/retry_budget_guard.py').read_text(encoding='utf-8'))
    expected = [node for node in guard.body if isinstance(node, ast.FunctionDef)
                and node.name in ('capture_worker', 'stop_owned')]
    assert len(expected) == 2
    assert list(map(ast.dump, probe['functions'])) == list(map(ast.dump, expected))


def test_retry_template_ships_beside_builder():
    template = ROOT / 'tools/a100-retry-report.template.html'
    assert template.read_text(encoding='utf-8').count('__DATA__') == 1
