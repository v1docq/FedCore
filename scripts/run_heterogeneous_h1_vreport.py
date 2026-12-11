"""Run the frozen local Pareto Vreport stages on CPU under a Windows Job Object."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = {"prepare": 600, "report": 900, "h2-report": 900, "h2-replay-check": 180}


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--archive", required=True, type=Path)
    prepare.add_argument("--archive-sha256", required=True)
    prepare.add_argument("--source-plan-sha256", required=True)
    report = commands.add_parser("report")
    report.add_argument("--seal", required=True, type=Path)
    report.add_argument("--seal-sha256", required=True)
    report.add_argument("--data-root", required=True, type=Path)
    h2 = commands.add_parser("h2-report")
    h2.add_argument("--archive", required=True, type=Path)
    h2.add_argument("--archive-sha256", required=True)
    h2.add_argument("--data-root", required=True, type=Path)
    replay = commands.add_parser("h2-replay-check")
    replay.add_argument("--archive", required=True, type=Path)
    for command in (prepare, report, h2, replay):
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--worker-deadline", type=float, help=argparse.SUPPRESS)
    return parser.parse_args()


def _worker(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise ValueError("The Windows report worker must be launched in the CPU-only environment")
    from fedcore.experiments.heterogeneous_h1_vreport import evaluate_h1_report, prepare_h1_report

    if args.stage == "prepare":
        prepare_h1_report(args.archive, args.archive_sha256, args.source_plan_sha256, args.output, args.worker_deadline)
    elif args.stage == "h2-replay-check":
        from fedcore.experiments.heterogeneous_h2_resume import verify_h2_replay
        from fedcore.experiments.heterogeneous_local import publish
        from scripts.run_heterogeneous_local import _source_files

        proof = verify_h2_replay(args.archive, args.worker_deadline)
        publish(args.output / "result.json", dict(archive=proof, source_files=_source_files("pareto_search_h2")))
    else:
        import torch

        torch.set_num_threads(2)
        if args.stage == "h2-report":
            from fedcore.experiments.heterogeneous_h2_vreport import evaluate_h2_report

            evaluate_h2_report(args.archive, args.archive_sha256, args.data_root, args.output, args.worker_deadline)
        else:
            evaluate_h1_report(args.seal, args.seal_sha256, args.data_root, args.output, args.worker_deadline)


def _supervise(args):
    from fedcore.experiments.compression_search_cpu_observation import OwnedWindowsTree
    from fedcore.experiments.heterogeneous_local import publish, require_time

    if sys.platform != "win32" or args.output.resolve().drive.upper() != "D:":
        raise ValueError("The local report stages require Windows and a new output directory on D:")
    started = time.perf_counter()
    deadline = started + WINDOWS[args.stage]
    output = args.output.resolve()
    output.mkdir()
    revision = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker-deadline", str(deadline - 2.)]
    with (output / "worker.log").open("xb") as log, (output / "stderr.log").open("xb") as errors:
        tree = OwnedWindowsTree(command, Path.cwd(), log, errors, env=env)
        success = False
        try:
            while tree.active_count():
                require_time(deadline)
                time.sleep(.1)
            require_time(deadline)
            if tree.poll() != 0:
                raise RuntimeError(f"CPU report worker failed. See {output / 'stderr.log'}")
            success = True
        finally:
            try:
                if tree.active_count():
                    tree.terminate()
                    while tree.active_count() and time.perf_counter() < deadline:
                        time.sleep(.02)
                gone = tree.active_count() == 0
            finally:
                tree.close()
            publish(output / "supervisor.json", dict(stage=args.stage, source_revision=revision, cpu_only=True,
                status="completed" if success and gone else "failed", owned_gone=gone,
                elapsed_seconds=time.perf_counter() - started, wall_limit_seconds=WINDOWS[args.stage]))
    print(output / ("selection.json" if args.stage == "prepare" else "result.json"))


def main():
    sys.path.insert(0, str(ROOT))
    args = _arguments()
    if args.worker_deadline is None:
        _supervise(args)
    else:
        _worker(args)


if __name__ == "__main__":
    main()
