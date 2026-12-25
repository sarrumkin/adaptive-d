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

from common import read, sha, write

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[4]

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


def pack_native(files, dest, root):
    with gzip.GzipFile(str(dest), "wb", compresslevel=5, mtime=0) as stream:
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for path in sorted(files):
                info = tarfile.TarInfo(path.relative_to(root).as_posix())
                info.size = path.stat().st_size
                with path.open("rb") as f:
                    archive.addfile(info, f)


def collect(stage, run_id, answered):
    """Use read-only local run metadata for IDs and wall-clock boundaries."""
    with sqlite3.connect((STORE/"store.db").as_uri()+"?mode=ro", uri=True) as db:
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
                finished_msk=msk(ended) if ended is not None else None, answered=answered,
                log=str((path/"run.log").relative_to(HERE)), log_sha256=sha(path/"run.log"),
                snapshot=str(snapshot.relative_to(HERE)), snapshot_sha256=sha(snapshot), config=cfg)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--add',nargs=2,action='append',metavar=('STAGE','RUN_ID'),required=True)
    parser.add_argument('--unanswered',action='append',default=[])
    args=parser.parse_args()
    file=HERE/'runs.json'
    records={r['stage']:r for r in read(file)}
    for stage,run_id in args.add:
        assert stage not in records or records[stage]['run_id']==run_id
        info=collect(stage,run_id,stage not in args.unanswered)
        root=CACHE/run_id
        dest=DATA/'orx'/stage/'evidence.tar.gz'
        cohort=[p for p in root.iterdir() if p.is_file() and p.suffix in {
            '.log','.json','.jsonl','.events','.audit','.gz','.npz'}]
        if info['config']['stage']=='long_mixed' or info['config'].get('inputs')=='russian-long.json':
            cohort.extend(p for p in (root/'verify').glob('c*.*')
                          if p.is_file() and p.suffix in {'.json','.jsonl','.log','.events'})
        # A clipped cell must be kept separate. Preserve it for an audit, but
        # never let its answers or elapsed times enter a completed cell.
        excluded=sorted(p for p in (root/'interrupted').rglob('*') if p.is_file())
        if excluded:
            info['excluded']=[dict(file=str(p.relative_to(root)),sha256=sha(p)) for p in excluded]
        pack_native(cohort+excluded,dest,root)
        info.update(evidence=str(dest.relative_to(HERE)),evidence_sha256=sha(dest))
        print(stage,run_id,info['commit'][:10],len(cohort),dest.stat().st_size)
        records[stage]=info
    write(file,list(records.values()))

if __name__=='__main__':
    main()
