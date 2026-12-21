"""Read pinned issue-99 evidence without importing a numerical runtime."""
import hashlib
import json
from pathlib import Path
import subprocess


ARCHIVE_REVISION = "8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52"
HISTORICAL_MLP_SHA256 = {
    41: "1e7eb83028c98c294f4219a4d96c2f7a312c3f03519797af2be7f0a6abce4e01",
    42: "59847030d9f9dda7ae74658262cfca7d40155c1c475e69878f9156a29f71dc4f",
    43: "90786e4be85743091d4fa00b9040621933ef6ddc3951726857da74130789452c",
}


def pinned_json(repo, relative, expected_sha256):
    """Read an exact archived JSON object from a supplied checkout or Git history."""
    path = Path(repo) / relative
    if path.is_file():
        raw = path.read_bytes()
    else:
        record = f"{ARCHIVE_REVISION}:{relative}"
        try:
            raw = subprocess.check_output(("git", "cat-file", "blob", record),
                                          cwd=Path(repo), stderr=subprocess.PIPE, timeout=5)
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                f"Archived evidence unavailable: {record}; fetch PR #140 history or supply the pinned file"
            ) from error
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(f"Archived evidence changed: {relative}")
    return json.loads(raw), digest


def historical_record(repo, seed):
    if seed not in HISTORICAL_MLP_SHA256:
        raise ValueError(f"Unknown historical MLP seed: {seed}")
    relative = f"docs/svd_compression/results/local-2026-10-13/runs/mlp-seed-{seed}.json"
    return pinned_json(repo, relative, HISTORICAL_MLP_SHA256[seed])
