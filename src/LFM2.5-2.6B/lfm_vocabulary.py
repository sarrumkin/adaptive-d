"""Pack the router and exact Q8_0 row slices in the order expected by live-k4.cpp."""
import json
from pathlib import Path
import struct
import numpy as np

HEADS = {"fr32": 32768, "russian": 8192, "python": 8192, "spanish": 8192}


class GGUF:
    """Read tensor offsets from the two verified GGUF v3 files."""
    def __init__(self, path):
        self.path = Path(path)
        self.by_name = {}
        with self.path.open("rb") as stream:
            def read(fmt):
                return struct.unpack("<" + fmt, stream.read(struct.calcsize(fmt)))[0]

            def string():
                return stream.read(read("Q")).decode("utf-8")

            def skip(kind, count=1):
                if kind == 8:
                    for _ in range(count):
                        stream.seek(read("Q"), 1)
                elif kind == 9:
                    element = read("I")
                    skip(element, read("Q"))
                else:
                    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    stream.seek(count * widths[kind], 1)

            if stream.read(4) != b"GGUF" or read("I") != 3:
                raise ValueError(f"Expected GGUF v3 in {path}")
            tensors, metadata = read("Q"), read("Q")
            for _ in range(metadata):
                string()
                skip(read("I"))
            for _ in range(tensors):
                name = string()
                dims = [read("Q") for _ in range(read("I"))]
                self.by_name[name] = dict(dims=dims, kind=read("I"), offset=read("Q"))
            self.data_start = (stream.tell() + 31) // 32 * 32


def tensor(gguf, name, width):
    item = gguf.by_name[name]
    if item["dims"] != [width, 128000] or item["kind"] != 8:
        raise ValueError(f"{name} must be a Q8_0 matrix of shape [128000, {width}]")
    return np.memmap(gguf.path, mode="r", dtype="u1", offset=gguf.data_start + item["offset"],
                     shape=(128000, width // 32 * 34))


def pack(target, drafter, artifacts, output):
    vocab = artifacts / "vocabularies"
    router = artifacts / "router"
    full = tensor(GGUF(target), "token_embd.weight", 2048)
    bias = tensor(GGUF(drafter), "markov_w2.weight", 256)
    policy = json.loads((router / "model.json").read_text())["policy"]
    with (np.load(router / "weights.npz") as weights, np.load(vocab / "lexicon.npz") as lex,
          output.open("wb") as stream):
        stream.write(b"LFMK4v01")
        np.array(policy["prices"] + [policy["lambda"]], "<f8").tofile(stream)
        for key in ("mean", "std", "scale", "a", "b", "c", "d"):
            weights[key].astype("<f4").tofile(stream)
        lex["rank"].astype("<f8").tofile(stream)
        rows = np.column_stack((lex["rank"], lex["masks"][1:].T, lex["indicators"]))
        rows.astype("<f4").tofile(stream)
        lex["patterns"][lex["piece"]].astype("S6").tofile(stream)
        for index, (name, size) in enumerate(HEADS.items(), start=1):
            ids = np.fromfile(vocab / f"{name}.i32", dtype="<i4")
            if len(ids) != size or not np.array_equal(np.sort(ids), np.flatnonzero(lex["masks"][index])):
                raise ValueError(f"{name} ID list and router features disagree")
            ids.tofile(stream)
            for matrix in (full, bias):
                for start in range(0, size, 512):
                    matrix[ids[start:start + 512]].tofile(stream)
