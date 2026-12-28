"""Reproduce the six Qwen stages locally, keeping each raw run separate."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from .design import ROOT, configuration, read, save

STAGES = ("verify", "teacher", "calibrate", "train", "test", "mixed")
# Only the parts needed to derive the comparisons leave the raw run directory.
DETAILS = {
    "verify": ("verification.json",),
    "teacher": ("train-labels.json", "cal-labels.json"),
    "calibrate": ("selection.json",),
    "train": ("model.json", "validation.json"),
}


def export_stage(source, dest):
    """Keep recorded IDs, timers and decisions. Never package activations or weights."""
    stage = read(source / "stage.json")
    step = stage["stage"]
    summary = read(source / "summary.json")
    if summary["completed"] != stage["requests"] or summary["planned"] != stage["requests"]:
        raise ValueError(f"Incomplete stage {step}")
    records = (source / "responses.jsonl").read_bytes()
    tags = Counter(json.loads(line)["tag"] for line in records.splitlines())
    if sum(tags.values()) != stage["requests"]:
        raise ValueError(f"Incomplete response records for {step}")
    servers = []
    for path in sorted(source.glob("*-p*-b*-a*.json")):
        included = path.stem in tags
        meta = read(path)
        if meta["tag"] != path.stem or (included and tags[path.stem] != meta["responses"]):
            raise ValueError(f"Inconsistent server record {path.name}")
        servers.append(dict(**meta, included=included))
    if len(tags) != sum(s["included"] for s in servers):
        raise ValueError(f"Missing server records for {step}")

    dest.mkdir(parents=True, exist_ok=True)
    for name in ("provenance.json", "stage.json", "summary.json", *DETAILS.get(step, ())):
        shutil.copyfile(source / name, dest / name)
    (dest / "responses.jsonl.gz").write_bytes(gzip.compress(records, mtime=0))
    content = json.dumps(servers, separators=(",", ":")).encode()
    (dest / "servers.json.gz").write_bytes(gzip.compress(content, mtime=0))
    if step in ("train", "test", "mixed"):
        with zipfile.ZipFile(dest / "rounds.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(source.glob("*.events")):
                if path.stem in tags:
                    archive.write(path, path.name)


def execute(work, path, name):
    """Match the ORX launcher's resource and threading settings."""
    env = os.environ.copy()
    for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    command = ["/usr/bin/caffeinate", "-s", sys.executable, "-u", "-m", "evaluation.study",
               str(work), str(path), "--name", name]
    subprocess.run(command, env=env, cwd=ROOT, check=True)


def reproduce(work, name, through, resume):
    """Resume only complete stages with matching settings and unchanged dependencies."""
    directory = work / "replications" / name
    directory.mkdir(parents=True, exist_ok=resume)
    data = directory / "data"
    data.mkdir(exist_ok=True)
    shutil.copyfile(work / "inputs/panel.tsv", data / "panel.tsv")
    sources = {}
    manifest = directory / "runs.json"
    if resume and manifest.exists():
        sources = read(manifest)
    for stage in STAGES[:STAGES.index(through)+1]:
        config = configuration(work, stage, sources)
        if stage != "verify":
            first = work / "runs" / sources["verify"]
            config["binaries"] = read(first / "provenance.json")["binaries"]
        if stage in sources:
            raw = work / "runs" / sources[stage]
            if config != read(raw / "stage.json") or not (raw / "summary.json").is_file():
                raise ValueError(f"Previous {stage} is incomplete or used different inputs")
            print("Reuse", raw.name)
        else:
            # Never overwrite output from a failed attempt.
            attempt = 1
            raw = work / "runs" / f"{name}-{stage}-{attempt}"
            while raw.exists():
                attempt += 1
                raw = work / "runs" / f"{name}-{stage}-{attempt}"
            path = directory / f"{raw.name}.json"
            save(path, config)
            execute(work, path, raw.name)
        export_stage(raw, data / stage)
        if stage == "verify" and read(raw / "verification.json")["cpu_mismatches"]:
            raise ValueError(f"Check CPU/Metal proposal differences in {raw / 'verification.json'}")
        sources[stage] = raw.name
        save(manifest, sources)
    if through in ("test", "mixed"):
        from .analyze import analyze
        splits = ("test", "mixed") if through == "mixed" else ("test",)
        analyze(data, work, directory / "analysis", splits)
    print("Artifacts", directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Unique local series name, for example repeat-01")
    parser.add_argument("--work", type=Path, default=ROOT / "build/qwen")
    parser.add_argument("--through", choices=STAGES, default="mixed")
    parser.add_argument("--resume", action="store_true", help="Reuse complete stages of the same series")
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("Choose a single directory name")
    if not __debug__:
        parser.error("Validation requires assertions")
    os.nice(10)
    reproduce(args.work.resolve(), args.name, args.through, args.resume)


if __name__ == "__main__":
    main()
