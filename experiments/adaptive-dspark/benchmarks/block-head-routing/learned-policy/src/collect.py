"""Archive study evidence from explicitly named local ORX runs, including full Git snapshots."""
import argparse
from datetime import datetime
import gzip
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tarfile
from zoneinfo import ZoneInfo

from common import STUDY, read, sha, write

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[4]
assert ROOT/STUDY == HERE
DATA = HERE/"data"
CACHE = ROOT/"tmp/vocab-k4"
PROJECT = "52f16aa2-bac2-4a95-a6e9-abdd5b54c89b"
STORE = Path.home()/".local/share/openresearch"
REPO = Path.home()/"OpenResearch/lfm2-5-m1-pro-ar-vs-dspark"


def msk(ms):
    return datetime.fromtimestamp(ms/1000, ZoneInfo("Europe/Moscow")).isoformat(timespec="seconds")


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha(dest) == sha(src):
        return
    shutil.copyfile(src, dest)


def compress(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(dest), "wb", compresslevel=5, mtime=0) as writer, src.open("rb") as f:
        shutil.copyfileobj(f, writer)


def pack_native(files, dest):
    with gzip.GzipFile(str(dest), "wb", compresslevel=5, mtime=0) as stream:
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for path in sorted(files):
                info = tarfile.TarInfo(path.name)
                info.size = path.stat().st_size
                with path.open("rb") as f:
                    archive.addfile(info, f)


def collect(stage, run_id, answered):
    """Use read-only local run metadata for IDs and wall-clock boundaries."""
    with sqlite3.connect((STORE/"orx.db").as_uri()+"?mode=ro", uri=True) as db:
        row = db.execute("""SELECT status, exit_code, experiment_id, project_id, commit_sha, command,
                            created_at, ended_at FROM runs WHERE id=?""", (run_id,)).fetchone()
    status, code, exp, project, commit, command, created, ended = row
    if answered:
        assert (status, code) == ("done", 0)
    assert project == PROJECT and command == "python3 run.py"
    source = CACHE/run_id
    log = STORE/"run-logs"/(run_id+".log")
    raw = STORE/"local-runs"/run_id/"log"
    if not log.exists() or (raw.exists() and sha(log) != sha(raw)):
        log = raw
    path = DATA/"orx"/stage
    path.mkdir(parents=True, exist_ok=True)
    snapshot = path/"source.tar.gz"
    packed = subprocess.check_output(["git", "-C", REPO, "archive", "--format=tar.gz", commit])
    snapshot.write_bytes(packed)
    with tarfile.open(snapshot) as archive:
        cfg = json.load(archive.extractfile("stage.json"))
    if answered:
        metadata = read(source/"metadata.json")
        assert metadata["commit"] == commit and metadata["stage"] == cfg
        assert metadata["nice"] == 15 and metadata["threads"] == "1"
        assert "FINAL " in log.read_text()
    record = subprocess.check_output(["orx", "exp", "status", exp, "--run", run_id], text=True)
    branch = next(line.split(":", 1)[1].strip() for line in record.splitlines()
                  if line.strip().startswith("branch:"))
    copy(log, path/"run.log")
    return dict(stage=stage, status=status, project_id=project, experiment_id=exp, run_id=run_id,
                branch=branch, commit=commit, command=command, backend="local", created_msk=msk(created),
                finished_msk=msk(ended), answered=answered,
                log=str((path/"run.log").relative_to(HERE)), log_sha256=sha(path/"run.log"),
                snapshot=str(snapshot.relative_to(HERE)), snapshot_sha256=sha(snapshot), config=cfg)


def capture(records):
    """Keep scalar evidence in Git. Large original hidden-state files stay in the local cache."""
    labels = DATA/"labels"
    labels.mkdir(exist_ok=True, parents=True)
    by_stage = {v["stage"]: CACHE/v["run_id"] for v in records if v["answered"]}
    pool = {}
    raw = {}
    for entry in records:
        if not entry["answered"]:
            continue
        run_id = entry["run_id"]
        cfg = entry["config"]
        folder = CACHE/run_id
        if cfg["stage"] == "teacher":
            for key in cfg["splits"]:
                info = read(folder/(key+"-audit.json"))
                assert sha(folder/(key+".trace")) == info["trace_sha256"]
                raw[key] = dict(run=run_id, file=str((folder/(key+".trace")).relative_to(ROOT)),
                                bytes=(folder/(key+".trace")).stat().st_size, **info)
                if key in cfg.get("resume", {}):
                    prefix = cfg["resume"][key]
                    previous = CACHE/prefix["run"]
                    raw[key]["prefix"] = prefix
                    assert sha(previous/(key+".jsonl")) == prefix["journal"]
                    compress(previous/(key+".log"), DATA/"teacher"/(key+"-prefix.log.gz"))
                for suffix in (".jsonl", "-prompts.jsonl", ".log"):
                    name = key+suffix
                    if (folder/name).exists():
                        compress(folder/name, DATA/"teacher"/(name+".gz"))
        if cfg["stage"] == "calibration":
            directory = DATA/"calibration"
            compress(folder/"responses.jsonl", directory/"responses.jsonl.gz")
            pack_native([*folder.glob("b*.log"), *folder.glob("b*-warm.json")], directory/"native.tar.gz")
            copy(folder/"summary.json", directory/"summary.json")
        if cfg["stage"] in ("events", "evaluate"):
            label_dir = folder if cfg["stage"] == "events" else folder/"labels"
            pool.update(read(label_dir/"summary.json"))
            for key in cfg["keys"]:
                for suffix in (".json", ".npz"):
                    copy(label_dir/(key+suffix), labels/(key+suffix))
            for name in ("schema.json", "audit-native.json", "lexicon.npz"):
                if (label_dir/name).exists():
                    copy(label_dir/name, labels/name)
    write(labels/"summary.json", pool)
    write(DATA/"traces.json", raw)
    frozen = by_stage["freeze"]
    copy(frozen/"decision.json", HERE/"decision.json")
    decision = read(frozen/"decision.json")
    evaluation = by_stage["evaluation"]
    copy(evaluation/"summary.json", HERE/"summary.json")
    if "inspection" in by_stage:
        copy(by_stage["inspection"]/"audit.json", HERE/"audit.json")
    assert set(decision["heads"]) == set(read(HERE/"summary.json")["heads"])
    for model, result in decision["candidates"].items():
        folder = CACHE/result["run"]
        assert folder in by_stage.values()
        for filename in ("weights.npz", "model.json", "summary.json", "curve.json", "cal.npz", "direct_cal.npz"):
            if (folder/filename).exists():
                copy(folder/filename, DATA/"models"/model/filename)
        for key in ("test", "direct_test"):
            copy(evaluation/"predictions"/model/(key+".npz"), DATA/"predictions"/model/(key+".npz"))
    spotcheck()


def spotcheck():
    """One reproducible held-out input per block for an independent weight check."""
    import numpy as np
    from samples import Sample
    for key in ("test", "direct_test", "cal", "direct_cal"):
        part = Sample(DATA/"labels", key)
        trace = part.trace(ROOT)
        indices = []
        for panel in np.unique(part.panel):
            for b in np.unique(part.block[part.panel == panel]):
                subset = np.flatnonzero((part.panel == panel) & (part.block == b))
                indices.append(subset[len(subset)//2])
        rows = part.data["offset"][indices, None]+np.arange(4)
        hidden = trace["hidden"][rows]
        np.savez_compressed(DATA/"labels"/(key+"-hidden.npz"), indices=indices, hidden=hidden)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", nargs=2, action="append", metavar=("NAME", "RUN_ID"), default=[])
    parser.add_argument("--unanswered", action="append", default=[])
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    file = HERE/"runs.json"
    records = {r["stage"]: r for r in read(file)} if file.exists() else {}
    for name, run_id in args.add:
        if name in records and records[name]["run_id"] != run_id:
            raise ValueError(f"{name} already identifies another run")
        records[name] = collect(name, run_id, name not in args.unanswered)
    ordered = sorted(records.values(), key=lambda r: r["created_msk"])
    write(file, ordered)
    if args.capture:
        capture(ordered)


if __name__ == "__main__":
    main()
