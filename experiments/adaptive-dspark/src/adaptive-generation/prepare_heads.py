"""Extract and pin just the three required tensors from each verified specialist."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile

DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "adaptive-generation"
ROOT = DATA.parents[3]
BASE = ROOT / "experiments/drafter-pruning"
sys.path.insert(0, str(BASE / "model"))
from shortlist import GGUF, digest

def main():
    source = {"gazeta": BASE / "weights/LFM2.5-2.6B-DSpark-shortlist-8192.gguf",
              "python": ROOT / "tmp/open-generation-input/heads/python.gguf"}
    expected = json.loads((DATA.parent / "free-generation/data/environment.json").read_bytes())["weights"]
    dest = ROOT / "tmp/adaptive-free-heads"
    dest.mkdir(exist_ok=True)
    metadata = {}
    for number, (name, path) in enumerate(source.items(), 1):
        assert digest(path) == expected[name]
        model = GGUF(path)
        payload = bytearray()
        with path.open("rb") as stream:
            for tensor in ("markov_w2.weight", "output.weight", "d2t"):
                entry = model.by_name[tensor]
                stream.seek(model.data_start + entry["offset"])
                data = stream.read(entry["length"])
                assert len(data) == entry["length"]
                payload.extend(data)
        assert len(payload) == 20086784
        checksum = hashlib.sha256(payload).hexdigest()
        output = dest / f"{number}.bin"
        if not output.exists() or digest(output) != checksum:
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as packed:
                temporary = Path(packed.name)
            try:
                temporary.write_bytes(payload)
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
        metadata[name] = dict(id=number, bytes=len(payload), sha256=checksum,
                              source_gguf_sha256=expected[name])
    print(json.dumps(metadata, indent=2))
if __name__ == "__main__":
    main()
