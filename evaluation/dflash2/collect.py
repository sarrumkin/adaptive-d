"""Export just the portable evidence and policy from a completed local ORX run."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import UUID

from evaluation.design import ROOT, read, save, sha
from .design import POLICY, STAGES
from .replay import RESULTS, replay


def collect(run, experiment, store, results=RESULTS, policy=POLICY):
    src = store / str(UUID(str(run)))
    exit_info = read(src / "exit.json")
    assert exit_info["code"] == 0 and exit_info.get("signal") is None
    data = src / "repo/build/adaptive-dflash2"
    record = read(data / "manifest.json")
    assert str(run) == record["run"]
    # ORX_EXPERIMENT is the slug in the snapshot. The CLI needs a UUID.
    env = read(src / "launch.json")["env"]
    assert (env["ORX_RUN_ID"], env["ORX_COMMIT"], env["ORX_EXPERIMENT"]) == (
        str(run), record["commit"], record["experiment"])
    record["experiment_id"] = str(UUID(str(experiment)))
    launch = record["launch"]
    status = json.loads(subprocess.check_output(
        ["orx", "exp", "status", record["experiment_id"], "--run", str(run), "--json"], text=True))
    if (status["status"] != "done" or status["runId"] != str(run)
            or status["experimentId"] != record["experiment_id"]):
        raise ValueError(f"Unfinished run {run}")
    log = (src / "log").read_text(errors="replace")
    assert str(run) in log and record["commit"] in log
    for stage in STAGES[launch]:
        stageinfo = read(data / "evidence" / stage / "stage.json")
        assert f"verified {stage} {stageinfo['requests']} responses" in log
    for name, digest in record["files"].items():
        assert name.split("/")[0] in ("policy", "evidence")
        assert sha(data / name) == digest
    if (results / "runs.json").exists():
        runs = read(results / "runs.json")
        if launch in runs and runs[launch] != record:
            raise FileExistsError(f"A different {launch} run is already recorded")
    else:
        runs = {}
    runs[launch] = record
    # Stage into a temporary directory, including previously verified stages.
    # Bad evidence must not replace a usable policy or existing measurements.
    with TemporaryDirectory(dir=ROOT / "build") as tmp:
        staged = Path(tmp) / "results"
        if results.exists():
            shutil.copytree(results, staged)
        shutil.copytree(data / "evidence", staged / "data", dirs_exist_ok=True)
        save(staged / "runs.json", runs)
        candidate = data / "policy" if launch == "learn" else policy
        stats = replay(staged, candidate)
        save(staged / "summary.json", stats)
        if launch == "learn":
            if policy.exists() and any((not (policy / f.name).exists() or sha(f) != sha(policy / f.name))
                                       for f in candidate.iterdir()):
                raise FileExistsError(f"A different trained router exists at {policy}")
            shutil.copytree(candidate, policy, dirs_exist_ok=True)
        shutil.copytree(staged, results, dirs_exist_ok=True)
    print("verified", record["commit"], str(run), list(stats["panels"]), results)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=UUID)
    parser.add_argument("--experiment", type=UUID, required=True)
    parser.add_argument("--store", type=Path, default=Path.home()/".local/share/openresearch/local-runs")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--policy", type=Path, default=POLICY)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires assertions")
    (ROOT / "build").mkdir(exist_ok=True)
    collect(args.run, args.experiment, args.store, args.results, args.policy)
