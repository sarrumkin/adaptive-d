"""Reconstruct HumanEval inputs and audit source-task overlap before inference."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess

from ..data import render
from ..design import ROOT, read, sha

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SOURCE = read(DATA / "sources.json")["HumanEval.jsonl.gz"]
PREVIOUS = ROOT / "results/data/panel.tsv"
ARCHIVE = DATA / "previous.tsv"
HEADER = "Implement this Python function. Return the complete function only, with no explanation."
BLOCKS = 16
PANELS = ("heldout", "all", "unseen")
INDEX = HERE / "panel.tsv"
EXPECTED = {"train": 24, "cal": 6, "test": 12, "archive-test": 12,
            "archive-replication": 30, "archive-cutoff": 12, "unseen": 68}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def history():
    manifest = read(DATA / "manifest.json")
    assert sha(PREVIOUS) == manifest["inputs"]["panel.tsv"]
    assert sha(ARCHIVE) == manifest["previous_sha256"]
    groups, rows = {}, {}
    with PREVIOUS.open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if r["id"].startswith("humaneval-py/"):
                i = int(r["id"].split("/")[1])
                assert i not in groups
                rows[i] = r
                groups[i] = r["split"]
    with ARCHIVE.open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            i, part = int(r["humaneval"]), r["split"]
            if part in ("train", "cal"):
                assert groups[i] == part
            else:
                assert i not in groups
                groups[i] = "archive-" + part
    return groups, rows


def layout():
    groups, _ = history()
    label = {i: groups.get(i, "unseen") for i in range(164)}
    assert set(groups) <= label.keys()
    assert {k: list(label.values()).count(k) for k in set(label.values())} == EXPECTED
    # Round-robin distribution within each stratum keeps all panels in all blocks.
    batches = [[] for _ in range(BLOCKS)]
    rank = lambda i: digest(f"20261228/humaneval/{i}".encode())
    ordered = sorted(label, key=lambda i: (list(EXPECTED).index(label[i]), rank(i)))
    for n, i in enumerate(ordered):
        batches[n % BLOCKS].append(i)
    for block, items in enumerate(batches):
        for pos, i in enumerate(sorted(items, key=rank)):
            yield block, pos, i, label[i]


def load_source(source):
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", str(source), SOURCE["url"]], check=True)
    if sha(source) != SOURCE["sha256"]:
        raise ValueError(f"Wrong HumanEval archive: {source}")
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        tasks = [json.loads(line) for line in stream]
    raw = {r["task_id"]: r["prompt"] for r in tasks}
    assert len(tasks) == len(raw) == len(set(raw.values())) == 164
    return raw


def make_panel(source, tokenizer):
    raw = load_source(source)
    _, overlap = history()
    inputs, buf = [], io.StringIO()
    out = csv.writer(buf, delimiter="\t", lineterminator="\n")
    out.writerow(["block", "position", "id", "history", "input_tokens", "prompt_sha256", "ids_sha256"])
    for block, pos, i, label in layout():
        prompt = HEADER + "\n\n" + raw[f"HumanEval/{i}"]
        key = f"humaneval-py/{i}"
        ids = tokenizer.encode(render(prompt), add_special_tokens=False).ids
        assert len(ids) + 128 + 9 <= 2048 and ids[0] == 151644
        prompt_hash = digest(prompt.encode())
        ids_hash = digest(struct.pack(f"<{len(ids)}i", *ids))
        if i in overlap:
            assert (prompt_hash, ids_hash) == (overlap[i]["prompt_sha256"], overlap[i]["ids_sha256"])
        inputs.append(dict(block=block, position=pos, id=key, family="code", prompt=prompt, tokens=ids))
        out.writerow([block, pos, key, label, len(ids), prompt_hash, ids_hash])
    return inputs, buf.getvalue().encode()


def index():
    with INDEX.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [(int(r["block"]), int(r["position"]), r["id"], r["history"]) for r in rows] == [
        (b, p, f"humaneval-py/{i}", label) for b, p, i, label in layout()]
    return rows


def in_panel(label, name):
    return {"heldout": label not in ("train", "cal"), "all": True, "unseen": label == "unseen"}[name]


def load_inputs(source, work, freeze=False):
    from tokenizers import Tokenizer
    tok = work / "models/tokenizer/tokenizer.json"
    assert sha(tok) == read(ROOT / "artifacts/assets.json")["qwen"]["files"]["tokenizer/tokenizer.json"]["sha256"]
    tokenizer = Tokenizer.from_file(str(tok))
    inputs, data = make_panel(source, tokenizer)
    if freeze:
        with INDEX.open("xb") as target:
            target.write(data)
    if data != INDEX.read_bytes():
        raise ValueError("Inputs differ from the preregistered panel")
    return inputs, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "build/humaneval/HumanEval.jsonl.gz")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    inputs, _ = load_inputs(args.source, args.work, args.freeze)
    print("input lengths", min(len(r["tokens"]) for r in inputs), max(len(r["tokens"]) for r in inputs))
    print("panel", sha(INDEX))
    for name in PANELS:
        print(name, sum(in_panel(r["history"], name) for r in index()))
