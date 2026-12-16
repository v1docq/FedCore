"""Windows worker ownership, RSS evidence and synthetic observation admission."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from .compression_search_local2 import append_event, read_json, write_json
from .compression_search_local3_protocol import resource_coverage
from .quantization_pilot_guard import WindowsJob

MODULE = "fedcore.experiments.compression_search_cpu_observation"
REPO = Path(__file__).resolve().parents[2]
POLL_SECONDS = .1
RSS_LIMIT = 8 * 1024**3
RAM_FLOOR = 4 * 1024**3
OBSERVATION_FILES = ("compression_search_cpu_observation.py", "quantization_pilot_guard.py")


class OwnedWindowsTree(WindowsJob):
    """Use Job Object membership for both the venv launcher and its Python."""

    commit_limit_bytes = None

    def capture(self):
        """Sample current members and reconcile processes that exit mid-snapshot."""
        deadline = time.perf_counter() + .5
        while True:
            before = set(self.pids())
            members = {}
            for pid in before:
                try:
                    process = psutil.Process(pid)
                    birth = process.create_time()
                    rss = process.memory_info().rss
                    if psutil.Process(pid).create_time() == birth and process.is_running():
                        members[pid] = dict(pid=pid, created_at=birth, rss_bytes=rss)
                except psutil.NoSuchProcess:
                    continue
            after = set(self.pids())
            if after <= members.keys():
                if after:
                    return [members[pid] for pid in sorted(after)]
                if self.poll() is not None and self.active_count() == 0:
                    return []
            if time.perf_counter() >= deadline:
                raise RuntimeError("RSS missing for one or more live owned processes")
            time.sleep(.01)


def supported_environment():
    if os.name != "nt" or sys.version_info[:3] != (3, 10, 0):
        raise RuntimeError("The Windows Python 3.10.0 environment is required")
    if importlib.metadata.version("torch") != "2.2.0+cpu":
        raise RuntimeError("The installed torch build must be 2.2.0+cpu")
    return dict(executable=str(Path(sys.executable).resolve()), python=sys.version,
                torch=importlib.metadata.version("torch"), psutil=psutil.__version__,
                observer_source_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                        for name in OBSERVATION_FILES})


def observe(directory, command, *, env, started, work_deadline, hard_deadline,
            after_sample=None, before_sample=None, interval=POLL_SECONDS):
    """Observe one kernel-owned tree and confirm all members exited before returning."""
    tree = None
    seen = {}
    samples = []
    cleanup_errors = []
    monitor_error = None
    stop = None
    root_pid = returncode = remaining = None
    terminated_by_observer = False
    observed_completed_at = started
    with (directory / "stdout.log").open("wb") as stdout, (directory / "stderr.log").open("wb") as stderr:
        try:
            tree = OwnedWindowsTree(command, REPO, stdout, stderr, env=env)
            root_pid = tree.pid
            active = directory / "active-request.json"
            while True:
                if before_sample is not None:
                    before_sample()
                members = tree.capture()
                now = time.perf_counter()
                returncode = tree.poll()
                if not members:
                    observed_completed_at = now
                    break
                for member in members:
                    pid = member["pid"]
                    previous = seen.setdefault(pid, member["created_at"])
                    if previous != member["created_at"]:
                        raise RuntimeError(f"Owned process birth changed for PID {pid}")
                rss = sum(member["rss_bytes"] for member in members)
                available = psutil.virtual_memory().available
                sample = dict(timestamp=now, rss_bytes=rss, available_ram_bytes=available,
                              observed_pids=sorted(seen), members=members, monitor_error=None)
                append_event(directory / "resources.jsonl", sample)
                samples.append(sample)
                if after_sample is not None:
                    after_sample(tree, sample)
                if rss > RSS_LIMIT:
                    stop = "rss_limit"
                elif available < RAM_FLOOR:
                    stop = "ram_reserve"
                elif returncode is not None:
                    if tree.active_count() == 0:
                        observed_completed_at = time.perf_counter()
                        break
                    stop = "descendant_survived_worker"
                elif time.perf_counter() >= work_deadline:
                    stop = "hard_deadline"
                elif active.is_file():
                    state = read_json(active)
                    if state["active"] and time.perf_counter() >= state["hard_deadline"]:
                        # Refresh the state to account for normal completion during the read.
                        current = read_json(active)
                        if current == state:
                            stop = "request_hard_deadline"
                if stop is not None:
                    observed_completed_at = time.perf_counter()
                    break
                time.sleep(min(interval, max(0., work_deadline - time.perf_counter())))
        except Exception as error:
            stop = "resource_monitor_failed"
            monitor_error = f"{type(error).__name__}: {error}"
            observed_completed_at = time.perf_counter()
            append_event(directory / "resources.jsonl", dict(timestamp=observed_completed_at, rss_bytes=None,
                         available_ram_bytes=None, observed_pids=sorted(seen), members=[], monitor_error=monitor_error))
            samples.append(dict(timestamp=observed_completed_at, rss_bytes=None, monitor_error=monitor_error))
        finally:
            if tree is not None:
                try:
                    remaining = tree.active_count()
                    if remaining:
                        tree.terminate()
                        terminated_by_observer = True
                        while time.perf_counter() < hard_deadline:
                            remaining = tree.active_count()
                            if remaining == 0:
                                break
                            time.sleep(min(.02, max(0., hard_deadline - time.perf_counter())))
                        remaining = tree.active_count()
                    returncode = tree.poll()
                except Exception as error:
                    remaining = None
                    cleanup_errors.append(f"{type(error).__name__}: {error}")
                finally:
                    tree.close()

    completed = time.perf_counter()
    coverage = resource_coverage(samples, started, completed)
    if not coverage["complete"] and monitor_error is None:
        stop = "resource_coverage_failed"
        monitor_error = "Resource sampling did not cover the worker interval"
    return dict(root_pid=root_pid, returncode=returncode, stop=stop, error=monitor_error,
                observed_processes=[dict(pid=pid, created_at=birth) for pid, birth in seen.items()],
                coverage=coverage, descendants_closed=remaining == 0 and not cleanup_errors,
                remaining_active_processes=remaining, terminated_by_observer=terminated_by_observer,
                descendant_errors=cleanup_errors, observed_completed_at=observed_completed_at,
                resources=dict(started_at=started, completed_at=completed, elapsed_seconds=completed-started,
                    peak_tree_rss_bytes=coverage["peak_rss_bytes"], samples=len(samples),
                    minimum_available_ram_bytes=min((row["available_ram_bytes"] for row in samples
                                                     if "available_ram_bytes" in row), default=None)))


def wait_for(path, *, seconds=20):
    limit = time.perf_counter() + seconds
    while not path.is_file():
        if time.perf_counter() >= limit:
            raise TimeoutError(f"Synthetic worker did not receive {path.name}")
        time.sleep(.01)


def synthetic_worker(directory, scenario):
    allocation = bytearray(32 * 1024**2)
    for position in range(0, len(allocation), 4096):
        allocation[position] = 1
    if scenario == "nested":
        write_json(directory / "nested-ready.json", dict(pid=os.getpid(), allocated_bytes=len(allocation)))
        wait_for(directory / "release-nested")
        return
    write_json(directory / "ready.json", dict(pid=os.getpid(), allocated_bytes=len(allocation)))
    if scenario == "normal_nested_exit":
        with subprocess.Popen([sys.executable, "-m", MODULE, "--synthetic-worker", "nested", str(directory)],
                              cwd=REPO) as child:
            if child.wait(timeout=20) != 0:
                raise RuntimeError("Synthetic nested child failed")
        write_json(directory / "nested-exited.json", dict(exited=True))
    wait_for(directory / "release-main")


def check_observer(output):
    environment = supported_environment()
    started = time.perf_counter()
    output.mkdir(exist_ok=False, parents=True)
    cases = []
    for name in ("venv_child_rss", "normal_nested_exit", "monitor_failure_cleanup"):
        directory = output / name
        directory.mkdir()
        captured_main = captured_nested = saw_exit_between_samples = False
        ready_path = directory / "ready.json"
        nested_path = directory / "nested-ready.json"

        def advance(tree, sample):
            nonlocal captured_main, captured_nested, saw_exit_between_samples
            if not ready_path.is_file():
                return
            ready = read_json(ready_path)
            members = {member["pid"]: member for member in sample["members"]}
            real_pid = ready["pid"]
            captured_main |= (tree.pid in members and real_pid != tree.pid and real_pid in members
                              and members[real_pid]["rss_bytes"] >= ready["allocated_bytes"])
            if name == "venv_child_rss" and captured_main:
                (directory / "release-main").touch()
            if name == "normal_nested_exit" and nested_path.is_file():
                child = read_json(nested_path)
                child_pid = child["pid"]
                if child_pid in members and members[child_pid]["rss_bytes"] >= child["allocated_bytes"]:
                    captured_nested = True
                    (directory / "release-nested").touch()
                if captured_nested and child_pid not in members and (directory / "nested-exited.json").is_file():
                    saw_exit_between_samples = True
                    (directory / "release-main").touch()

        def inject():
            if name == "monitor_failure_cleanup" and captured_main:
                raise RuntimeError("Injected observer failure after measured child RSS")

        case_start = time.perf_counter()
        case_deadline = min(started + 1200, case_start + 30)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1")
        record = observe(directory, [sys.executable, "-m", MODULE, "--synthetic-worker", name, str(directory)],
                         env=env, started=case_start, work_deadline=case_deadline - 4,
                         hard_deadline=case_deadline, after_sample=advance, before_sample=inject)
        passed = record["descendants_closed"] and captured_main
        if name == "monitor_failure_cleanup":
            passed = (passed and record["terminated_by_observer"] and record["returncode"] == 125
                      and record["stop"] == "resource_monitor_failed"
                      and "Injected observer failure" in (record["error"] or ""))
        else:
            passed = passed and record["coverage"]["complete"] and record["stop"] is None and record["returncode"] == 0
            if name == "normal_nested_exit":
                passed = passed and captured_nested and saw_exit_between_samples
        case = dict(name=name, passed=passed, captured_real_venv_python_rss=captured_main,
                    captured_nested_rss=captured_nested, saw_exit_between_samples=saw_exit_between_samples, **record)
        cases.append(case)
        write_json(directory / "observation.json", case)
    receipt = dict(schema="issue99-windows-observation-v1", environment=environment, cases=cases,
                   status="passed" if all(case["passed"] for case in cases) else "failed",
                   seconds=time.perf_counter()-started)
    write_json(output / "observation-receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-worker", choices=("nested", "venv_child_rss", "normal_nested_exit",
                                                       "monitor_failure_cleanup"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.synthetic_worker:
        synthetic_worker(args.output, args.synthetic_worker)
        return 0
    receipt = check_observer(args.output.resolve())
    print(receipt["status"], flush=True)
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
