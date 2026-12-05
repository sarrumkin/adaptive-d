"""Time frequency selection, GGUF export and packing of the two text-only specialists."""
import argparse
import gzip
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[3]
SERIES = ROOT / "experiments/adaptive-dspark/benchmarks"
STUDY = SERIES / "multidomain"
BASE = ROOT / "experiments/drafter-pruning"
MODELS = BASE / "local-assets/models"
TARGET = MODELS / "LFM2.5-2.6B-Q8_0.gguf"
DRAFT = MODELS / "LFM2.5-2.6B-DSpark-Q8_0.gguf"
TOKENIZER = BASE / "local-assets/tokenizer.json"
SPANISH = ROOT / "tmp/multidomain-input/es_gsd-ud-train.conllu"
sys.path.insert(0, str(Path(__file__).resolve().parent / "free-generation"))
from prepare import ARCHIVE, CACHE, GGUF, Tokenizer, digest, encoded, export_one, file_sources, np


def read(path):
    return json.loads(path.read_bytes())


def build(head, directory):
    if head == "python":
        _, texts = file_sources()
    else:
        texts = [line.removeprefix("# text = ") for line in SPANISH.read_text().splitlines() if line.startswith("# text = ")]
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    counts = np.zeros(tokenizer.get_vocab_size(), dtype=np.int64)
    for ids in encoded(tokenizer, texts):
        np.add.at(counts, ids, 1)
    special = json.loads(gzip.decompress((SERIES / "data/head-ids.json.gz").read_bytes()))["ru"][:5]
    ids = (special + [i for i in np.argsort(-counts, kind="stable").tolist() if i not in special])[:8192]
    gguf = directory / "draft.gguf"
    info = export_one(GGUF(DRAFT), GGUF(TARGET), ids, gguf)
    model = GGUF(gguf)
    packed = directory / "head.bin"
    with gguf.open("rb") as src, packed.open("wb") as dest:
        for name in ("markov_w2.weight", "output.weight", "d2t"):
            tensor = model.by_name[name]
            src.seek(model.data_start + tensor["offset"])
            dest.write(src.read(tensor["length"]))
    expected = read(STUDY / "heads.json")[head]
    checksum = digest(packed)
    assert info["all_copied_rows_exact"] and info["sha256"] == expected["source_gguf_sha256"]
    assert checksum == expected["sha256"] and packed.stat().st_size == expected["bytes"]
    return dict(head=head, documents=len(texts), tokens=int(counts.sum()), gguf_sha256=info["sha256"], packed_sha256=checksum)


def measure():
    engine = read(STUDY / "engine.json")
    assets = read(SERIES / "free-generation/assets.json")
    assert digest(TARGET) == engine["target"] and digest(DRAFT) == engine["stock"]
    assert digest(CACHE / ARCHIVE) == assets["cpython_sha256"] and digest(TOKENIZER) == assets["tokenizer_sha256"]
    assert digest(SPANISH) == read(STUDY / "heads.json")["spanish"]["training_sha256"]
    runs = []
    for head in ("spanish", "python", "python", "spanish", "spanish", "python"):
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as work:
            start = time.perf_counter()
            result = subprocess.check_output([sys.executable, __file__, head, work])
            elapsed = time.perf_counter() - start
        runs.append(dict(**json.loads(result), elapsed_s=elapsed))
    return dict(hardware=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                macos=platform.mac_ver()[0], python=platform.python_version(), numpy=version("numpy"),
                tokenizers=version("tokenizers"), runs=runs,
                median_s={h:statistics.median(r["elapsed_s"] for r in runs if r["head"] == h) for h in ("python", "spanish")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", nargs="?", choices=("python", "spanish"))
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    if bool(args.head) != bool(args.directory):
        parser.error("Pass both head and directory for a single build")
    result = build(args.head, args.directory) if args.head else measure()
    print(json.dumps(result, indent=2))
