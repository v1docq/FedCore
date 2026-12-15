from hashlib import sha256
import subprocess

import pytest

from scripts import restore_a100_test_fixtures as fixtures


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def test_restores_only_pinned_bytes_from_a_clean_shallow_clone(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "--quiet")
    git(origin, "config", "user.name", "FedCore test")
    git(origin, "config", "user.email", "test@example.invalid")
    git(origin, "config", "commit.gpgsign", "false")
    git(origin, "config", "uploadpack.allowFilter", "true")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    relative = "pilot/raw/predictions.npz"
    source = origin / fixtures.RESULTS / relative
    source.parent.mkdir(parents=True)
    original = b"\x00fixed\r\narchive\n\xff"
    source.write_bytes(original)
    git(origin, "add", ".")
    git(origin, "commit", "--quiet", "-m", "Pinned archive")
    rev = git(origin, "rev-parse", "HEAD").decode().strip()
    git(origin, "rm", "-q", "--", source.relative_to(origin).as_posix())
    git(origin, "commit", "--quiet", "-m", "Checkout without archives")
    checkout = tmp_path / "clean checkout"
    git(tmp_path, "clone", "--quiet", "--depth=1", origin.as_uri(), str(checkout))

    monkeypatch.setattr(fixtures, "REVISION", rev)
    monkeypatch.setattr(fixtures, "FILES", {relative: sha256(original).hexdigest()})
    applied = tmp_path / "a100 archives"
    with pytest.raises(subprocess.CalledProcessError):
        git(checkout, "cat-file", "-e", rev)
    fixtures.restore(checkout, applied)
    assert (applied / relative).read_bytes() == original
    assert git(checkout, "status", "--porcelain") == b""
    with pytest.raises(subprocess.CalledProcessError):
        git(checkout, "cat-file", "-e", rev)
    assert not (checkout / fixtures.RESULTS / relative).exists()
    fixtures.restore(checkout, applied)

    (applied / relative).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="unexpected SHA-256"):
        fixtures.restore(checkout, applied)
    assert (applied / relative).read_bytes() == b"corrupted"

    destination = tmp_path / "invalid archives"
    monkeypatch.setattr(fixtures, "FILES", {relative: "0" * 64})
    with pytest.raises(ValueError, match="unexpected SHA-256"):
        fixtures.restore(checkout, destination)
    assert not destination.exists()
