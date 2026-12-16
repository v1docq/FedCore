"""Small CPU process-ownership tests; no model/data replay."""
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from scripts import run_heterogeneous_block_oracle as supervisor


class MissingProcess(Exception):
    pass


class FakeProcesses:
    NoSuchProcess = MissingProcess
    def __init__(self):
        self.rows = {11: dict(birth=1., parent=1, rss=2_000_000, alive=True),
                     22: dict(birth=2., parent=11, rss=30_000_000, alive=True)}
        self.signals = []
    def Process(self, pid):
        owner = self
        def row():
            value = owner.rows.get(pid)
            if value is None or not value["alive"]:
                raise MissingProcess(pid)
            return value
        row()
        class Process:
            def __init__(self):
                self.pid = pid
            def create_time(self):
                return row()["birth"]
            def ppid(self):
                return row()["parent"]
            def memory_info(self):
                return SimpleNamespace(rss=row()["rss"])
            def children(self, recursive):
                assert recursive is False
                return [owner.Process(child) for child, value in owner.rows.items()
                        if value["alive"] and value["parent"] == pid]
            def kill(self):
                row()["alive"] = False
                owner.signals.append(pid)
        return Process()


class FakeChild:
    pid = 11
    def __init__(self, processes):
        self.processes = processes
    def poll(self):
        return None if self.processes.rows[self.pid]["alive"] else -9
    def wait(self, timeout):
        result = self.poll()
        if result is None:
            raise subprocess.TimeoutExpired("owned CPU launcher", timeout)
        return result


def test_redirector_sample_sums_launcher_and_real_worker_rss_and_keeps_captured_births():
    processes = FakeProcesses()
    tree = supervisor.OwnedCpuTree(FakeChild(processes), processes)
    rss, live = tree.capture()
    assert rss == 32_000_000 and set(live) == {11, 22}
    assert tree.owned == {11: (1., 0), 22: (2., 1)}
    processes.rows[11]["alive"] = False
    processes.rows[22]["parent"] = 1  # already captured child remains owned after reparenting
    assert tree.capture() == (30_000_000, (22,))


def test_normal_exit_between_sample_and_poll_uses_fresh_descendant_lifetimes():
    processes = FakeProcesses()
    class ExitingChild(FakeChild):
        def poll(self):
            for row in self.processes.rows.values(): row["alive"] = False
            return 0
    child = ExitingChild(processes)
    tree = supervisor.OwnedCpuTree(child, processes)
    result = supervisor.monitor_owned_child(child, tree, work_deadline=10., hard_deadline=14.,
        clock=lambda: 1., sleep=lambda seconds: None)
    assert result["reason"] == "worker_exited" and result["returncode"] == 0
    assert result["known_owned_tree_gone"] and processes.signals == []


@pytest.mark.parametrize("exits_on_next_poll,work_deadline,expected_reason,expected_signals", [
    (True, 4., "worker_exited", []),
    (False, 4., "launcher_exited_with_live_descendants", [22]),
    (True, 1.025, "launcher_exited_with_live_descendants", [22]),
])
def test_successful_launcher_exit_confirms_descendants_on_one_more_poll(
        exits_on_next_poll, work_deadline, expected_reason, expected_signals):
    processes = FakeProcesses()

    class ExitedLauncher(FakeChild):
        def poll(self):
            self.processes.rows[self.pid]["alive"] = False
            return 0

    child = ExitedLauncher(processes)
    tree = supervisor.OwnedCpuTree(child, processes)
    now = [1.]

    def sleep(seconds):
        now[0] += seconds
        if exits_on_next_poll:
            processes.rows[22]["alive"] = False

    result = supervisor.monitor_owned_child(child, tree, work_deadline=work_deadline, hard_deadline=5.,
        clock=lambda: now[0], sleep=sleep)
    assert result["reason"] == expected_reason
    assert result["known_owned_tree_gone"] and processes.signals == expected_signals


@pytest.mark.parametrize("already_captured,child_survives,new_birth", [
    (True, True, None), (False, False, None), (False, True, None), (True, False, 99.),
])
def test_parent_exit_during_descendant_sample_does_not_acquire_an_unverified_child(
        already_captured, child_survives, new_birth, monkeypatch):
    processes = FakeProcesses()
    tree = supervisor.OwnedCpuTree(FakeChild(processes), processes)
    if already_captured:
        tree.capture()
    if new_birth is not None:
        processes.rows[22]["birth"] = new_birth
    original_process = processes.Process

    def process(pid):
        observed = original_process(pid)
        if pid == 22:
            def parent_exits():
                processes.rows[11]["alive"] = False
                processes.rows[22].update(alive=child_survives, parent=1)
                return 11
            observed.ppid = parent_exits
        return observed

    monkeypatch.setattr(processes, "Process", process)
    if new_birth is not None:
        with pytest.raises(RuntimeError, match="descendant birth changed"):
            tree.capture()
        assert tree.reused == {22}
        assert tree.owned[22][0] == 2.
        tree.kill()
        assert processes.signals == []
    elif not already_captured and child_survives:
        with pytest.raises(RuntimeError, match="parent exited during descendant acquisition"):
            tree.capture()
        assert set(tree.owned) == {11}
        assert tree.kill() == []
    elif already_captured:
        assert tree.capture() == (30_000_000, (22,))
    else:
        assert tree.capture() == (0, ())
        assert set(tree.owned) == {11}


@pytest.mark.parametrize("limit,deadline,reason", [(100_000_000, 1., "deadline"), (20_000_000, 10., "RSS_limit")])
def test_limit_or_timeout_cleans_captured_child_before_launcher(limit, deadline, reason):
    processes = FakeProcesses(); child = FakeChild(processes)
    tree = supervisor.OwnedCpuTree(child, processes)
    now = [1.]
    result = supervisor.monitor_owned_child(child, tree, work_deadline=deadline, hard_deadline=5.,
        rss_limit=limit, clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    assert result["reason"] == reason and result["returncode"] == -9
    assert result["peak_RSS_bytes"] == 32_000_000
    assert processes.signals == [22, 11]
    assert result["known_owned_tree_gone"] and not result["remaining_owned_pids"]


def test_captured_pid_reuse_fails_closed_and_never_signals_the_replacement():
    processes = FakeProcesses(); child = FakeChild(processes)
    tree = supervisor.OwnedCpuTree(child, processes)
    tree.capture()
    processes.rows[22]["birth"] = 99.
    now = [1.]
    result = supervisor.monitor_owned_child(child, tree, work_deadline=10., hard_deadline=5.,
        clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    assert result["reason"] == "supervision_failed" and "birth changed" in result["failure"]
    assert result["reused_pids_not_signalled"] == [22]
    assert processes.signals == [11] and processes.rows[22]["alive"]
    assert result["known_owned_tree_gone"]  # captured old lifetime gone, unrelated replacement untouched


@pytest.mark.parametrize("previous,expected", [(0., (180., 176.)), (3.14, (176.86, 172.86)), (174.9, (5.1, 1.1))])
def test_original_budget_subtracts_previous_cost_and_keeps_four_second_reserve(previous, expected):
    remaining, work = supervisor.remaining_budget(previous)
    assert (remaining, work) == pytest.approx(expected)
    assert remaining - work == pytest.approx(4.) and previous + remaining == pytest.approx(180.)


@pytest.mark.parametrize("previous", [-1., 175., float("nan"), float("inf"), True])
def test_invalid_previous_cost_cannot_expand_or_reset_budget(previous):
    with pytest.raises(ValueError):
        supervisor.remaining_budget(previous)


def test_supervisor_passes_the_frozen_absolute_inputs_to_its_worker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, evidence = tmp_path / "model.onnx", tmp_path / "evidence"
    model.touch()
    evidence.mkdir()
    head = "a" * 40
    output = tmp_path / "report"
    launches = []
    monkeypatch.setattr(supervisor.subprocess, "check_output",
        lambda command, **_: head if command[1] == "rev-parse" else "")
    monkeypatch.setattr(supervisor.subprocess, "Popen",
        lambda command, **kwargs: launches.append((command, kwargs["cwd"])))
    monkeypatch.setattr(supervisor, "OwnedCpuTree", lambda *_: None)
    monkeypatch.setattr(supervisor, "monitor_owned_child", lambda *_args, **_kwargs: {
        "returncode": 0, "reason": "worker_exited", "known_owned_tree_gone": True,
    })
    assert supervisor.supervise(SimpleNamespace(model=model.name, evidence=evidence.name,
        output=output.name, source_revision=head)) == 0
    command, cwd = launches[0]
    plan = json.loads((output / "plan.json").read_text())
    assert cwd == supervisor.REPO
    assert command[command.index("--model") + 1] == plan["model"] == str(model)
    assert command[command.index("--evidence") + 1] == plan["evidence"] == str(evidence)


def test_native_short_cpu_redirector_child_is_measured_and_reaped():
    psutil = pytest.importorskip("psutil")
    # A synthetic redirector waits for its child; the child holds 12 MiB briefly.
    code = "import subprocess,sys; p=subprocess.Popen([sys.executable,'-u','-c','import time; x=bytearray(12*1024*1024); x[::4096]=bytes([1])*(len(x)//4096); print(\"ready\",flush=True); time.sleep(.75)'],stdout=sys.stdout,stderr=sys.stderr,creationflags=0x08000000 if sys.platform=='win32' else 0); p.wait()"
    started = time.monotonic()
    child = subprocess.Popen([sys.executable, "-u", "-c", code], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    assert child.stdout.readline().strip() == "ready"
    tree = supervisor.OwnedCpuTree(child, psutil)
    result = supervisor.monitor_owned_child(child, tree, work_deadline=started + 4.,
        hard_deadline=started + 5., rss_limit=64 * 1024**2)
    assert result["returncode"] == 0 and result["reason"] == "worker_exited", result
    assert len(result["owned_processes"]) >= 2
    assert 12 * 1024**2 <= result["peak_RSS_bytes"] <= 64 * 1024**2
    assert result["known_owned_tree_gone"]
