"""Submit LFM once after a successful local Qwen job. Never overlap the two servers."""
import argparse
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import time
from uuid import UUID

from ..design import ROOT, read
from .results import export


def orx(*args):
    return subprocess.check_output(["orx", *map(str, args)], text=True)


def status(experiment):
    return json.loads(orx("exp", "status", experiment, "--json"))


def completion(run_dir):
    """Observe ORX's local completion file, including an exit while the watch is installed."""
    outcome = run_dir / "exit.json"
    for _ in range(60):
        if run_dir.is_dir():
            break
        time.sleep(1)
    fd = os.open(run_dir, os.O_RDONLY)
    try:
        with closing(select.kqueue()) as queue:
            queue.control([select.kevent(fd, filter=select.KQ_FILTER_VNODE,
                                         flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                         fflags=select.KQ_NOTE_WRITE | select.KQ_NOTE_RENAME |
                                         select.KQ_NOTE_DELETE)], 0)
            while not outcome.is_file():
                if not run_dir.is_dir():
                    raise FileNotFoundError(run_dir)
                queue.control(None, 1, 120)
    finally:
        os.close(fd)
    for _ in range(10):
        try:
            return read(outcome)
        except json.JSONDecodeError:
            time.sleep(.2)
    raise ValueError(f"Bad exit file {outcome}")


def commit_export(dest, branch, model):
    """Optionally record only newly exported data on the requested worktree branch."""
    if not branch:
        return
    if subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip() != branch:
        raise RuntimeError(f"Expected the dedicated results branch {branch}")
    files = [str((dest / name).relative_to(ROOT)) for name in [*read(dest / "sha256.json"), "sha256.json"]]
    if subprocess.check_output(["git", "ls-files", "--", *files], cwd=ROOT):
        return
    subprocess.run(["git", "add", "--", *files], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "--only", "-m", f"Record paired HumanEval measurements for {model}",
                    "--", *files], cwd=ROOT, check=True)


def collect(job, store, expected, branch, out):
    run = str(UUID(job["runId"]))
    root = store / run
    print("Inspecting", run, flush=True)
    exit_info = completion(root)
    if exit_info["code"] != 0 or exit_info.get("signal") is not None:
        raise RuntimeError(f"Unsuccessful ORX job {run}, see orx logs {run}")
    # Reconciliation of a freshly written exit file may still be in progress.
    for _ in range(12):
        current = status(job["experimentId"])
        if current["runId"] != run:
            raise RuntimeError("The experiment has a different run")
        if current["status"] == "done":
            break
        time.sleep(5)
    else:
        raise RuntimeError(f"ORX did not confirm successful completion of {run}")
    print(orx("logs", run))
    source = root / "repo/build/measurement"
    state = read(source / "provenance.json")
    assert state["run"] == run and state["model"] == expected
    n = state["requests"]
    assert f"completed {n} of {n}" in (root / "log").read_text()
    dest = export(source, out)
    print(dest, (dest / "README.md").read_text().splitlines()[2], flush=True)
    commit_export(dest, branch, expected)


def sequence(qwen, lfm, store, branch=None, out=ROOT / "results/humaneval"):
    collect(qwen, store, "Qwen3-1.7B Q8_0", branch, out)
    previous = status(lfm)
    if previous["runId"] is None:
        print(orx("exp", "run", lfm, "--backend", "local", "--estimate"))
        print(orx("exp", "run", lfm, "--backend", "local"), flush=True)
        previous = status(lfm)
        print(orx("exp", "view", "check", previous["runId"]), flush=True)
    if previous["runId"] is None:
        raise RuntimeError("ORX did not report a run ID")
    collect(previous, store, "LFM2.5-2.6B Q8_0", branch, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_experiment", type=UUID)
    parser.add_argument("qwen_run", type=UUID)
    parser.add_argument("lfm_experiment", type=UUID)
    parser.add_argument("--record-on", choices=["orx/humaneval"])
    parser.add_argument("--out", type=Path, default=ROOT / "results/humaneval",
                        help="Parent for the qwen and lfm exports. Use a fresh path for a new run.")
    parser.add_argument("--store", type=Path, default=Path.home() / ".local/share/openresearch/local-runs")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires assertions")
    out = args.out.resolve()
    if args.record_on and not out.is_relative_to(ROOT / "results/humaneval"):
        parser.error("--record-on requires a destination under results/humaneval")
    job = status(args.qwen_experiment)
    if job["runId"] != str(args.qwen_run):
        parser.error("Qwen run does not match the selected experiment")
    (ROOT / "build").mkdir(exist_ok=True)
    with (ROOT / "build/humaneval-sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sequence(job, args.lfm_experiment, args.store, args.record_on, out)
