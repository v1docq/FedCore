import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from fedcore.experiments import compression_search_digits_worker as worker


def test_archived_cnn_reads_the_named_git_object_and_validates_bytes(monkeypatch, tmp_path):
    raw = b'{"data":{"roles":{}}}'
    digest = hashlib.sha256(raw).hexdigest()
    monkeypatch.setitem(worker._HISTORICAL_CNN_SHA256, 41, digest)

    def cat_file(command, *, cwd, stderr, timeout):
        assert command[:3] == ("git", "cat-file", "blob") and cwd == tmp_path
        assert command[3].startswith(worker._HISTORICAL_CNN_REVISION + ":")
        assert command[3].endswith("runs/cnn-seed-41.json")
        return raw

    monkeypatch.setattr(subprocess, "check_output", cat_file)
    _, checked, data = worker._historical_cnn(tmp_path, 41)
    assert checked == digest and data == {"roles": {}}
    monkeypatch.setitem(worker._HISTORICAL_CNN_SHA256, 41, "0" * 64)
    with pytest.raises(ValueError, match="evidence changed"):
        worker._historical_cnn(tmp_path, 41)


def test_local2_parent_import_stays_outside_ml_runtime():
    repo = Path(__file__).resolve().parents[2]
    code = ("import sys; import fedcore.experiments.compression_search_local2; "
            "assert not {'torch', 'numpy', 'sklearn', 'golem', 'fedot'}.intersection(sys.modules)")
    subprocess.run([sys.executable, "-c", code], cwd=repo, check=True, timeout=30)
