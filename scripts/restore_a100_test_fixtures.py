"""Restore the A100 inputs for CPU regression tests from the archived FedCore commit.

Run `python scripts/restore_a100_test_fixtures.py <output>`, then set
`FEDCORE_A100_TEST_ARCHIVES` to that directory before running pytest.
If needed, the pinned Git objects are fetched into a temporary repository.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


REVISION = "8cfa54d2abdc1e56fc3dbbd457a06588fe4d6e52"
RESULTS = "docs/svd_compression/results"
PILOT = "a100-pilot-2-2026-10-22/raw"
FILES = {
    f"{PILOT}/report.json": "10ea02afb504252e925bedb9556712ba3b2d9964659e39c93691c3fc5a4af05d",
    f"{PILOT}/source_manifest.json": "a0fa02f0c0074fef9c595d82c127aa64797da9c7d04f09c7c7799bd16106519d",
    f"{PILOT}/data_roles.json": "02657ebff2f36eca41744cdd5b093b3b63f2f1beba64a538dd5d90a32345111f",
    f"{PILOT}/environment.json": "ee04f8849fe55b338b7564ef31dadbd5389829ad7da2ec4a5743f135e640323c",
    f"{PILOT}/environment_freeze.txt": "327d3185f660307242702ff076c1b09c2e0fd46074d1042c82a134aa56e4698d",
    f"{PILOT}/predictions/baseline_validation.npz": "588e866775621b786db062679a2addfc8541ec330093a20c551d860e75a7c0e6",
    "a100-completion-2026-10-26/raw/report.json": "2aa82ef99dd7a3137900c191c2fd9d1890f3cdeca6311fedbefee43156d22303",
    "bn-ts-diagnostic-2026-10-26/raw/report.json": "a73489d743b541d58e267e9df75f01557499c92f552cd44c77909466a27848a9",
    "recovery-bn-matrix-2026-10-26/raw/report.json": "dda102a72595317c7f32345806f4c99b95d717a9361ea8592eb28d703590925c",
}


def _verify(relative, raw):
    if sha256(raw).hexdigest() != FILES[relative]:
        raise ValueError(f"A100 test fixture has an unexpected SHA-256: {relative}")


def _read_files(repo):
    results = {}
    for relative in FILES:
        raw = subprocess.check_output(
            ["git", "cat-file", "blob", f"{REVISION}:{RESULTS}/{relative}"], cwd=repo,
        )
        _verify(relative, raw)
        results[relative] = raw
    return results


def _fetch_files(repo):
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=repo, text=True).strip()
    paths = {f"{RESULTS}/{relative}".encode() for relative in FILES}
    with TemporaryDirectory() as scratch:
        subprocess.run(["git", "init", "--quiet"], cwd=scratch, check=True)
        setup = subprocess.run(["git", "remote", "add", "origin", remote], cwd=scratch, capture_output=True)
        if setup.returncode:
            raise ValueError("Could not configure the temporary archive origin")
        fetch = ["git", "fetch", "--no-tags", "--no-write-fetch-head", "--no-recurse-submodules"]
        subprocess.run([*fetch, "--depth=1", "--filter=blob:none", "origin", REVISION], cwd=scratch, check=True)
        tree = subprocess.check_output(
            ["git", "ls-tree", "-r", "-z", REVISION, "--", *sorted(path.decode() for path in paths)],
            cwd=scratch,
        )
        blobs = {}
        for entry in tree.split(b"\0"):
            if entry:
                details, path = entry.split(b"\t", 1)
                mode, kind, oid = details.split()
                if mode != b"100644" or kind != b"blob":
                    raise ValueError("A100 fixture must be a regular Git blob")
                blobs[path] = oid.decode("ascii")
        if blobs.keys() != paths:
            raise ValueError("The pinned Git tree does not contain every A100 test fixture")
        subprocess.run([*fetch, "origin", *sorted(set(blobs.values()))], cwd=scratch, check=True)
        return _read_files(scratch)


def restore(repo, output):
    if output.exists():
        for relative in FILES:
            _verify(relative, (output / relative).read_bytes())
        return

    check = subprocess.run(
        ["git", "cat-file", "-e", f"{REVISION}^{{commit}}"],
        cwd=repo, capture_output=True,
    )
    contents = _fetch_files(repo) if check.returncode else _read_files(repo)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "archives"
        for relative, raw in contents.items():
            path = stage / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        restore(Path(__file__).resolve().parents[1], args.output.resolve())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Could not restore A100 test fixtures from {REVISION}: {error}\n")
    print(f"Verified {len(FILES)} A100 test fixtures from {REVISION}")


if __name__ == "__main__":
    main()
