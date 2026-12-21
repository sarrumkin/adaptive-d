"""Read the candidate's inputs in trace order, without materializing all hidden vectors."""
import numpy as np

from common import read, sha
from features import D
from policy import model_features, predict

LAYERS = {"pilot": (0,), "tokens": (), "confidence": (), "lfm": (0,), "shared": (0, 1, 2, 3),
          "first": (0, 1), "draft": (1, 2, 3)}
DTYPE = np.dtype([("pos", "<u4"), ("prev", "<u4"), ("top", "<u4", (16,)),
                  ("hidden", "<f4", (D,))])


class Sample:
    def __init__(self, path, key):
        self.key = key
        self.summary = read(path/"summary.json")[key]
        file = path/(key+".npz")
        assert sha(file) == self.summary["sha256"]
        assert sha(path/(key+".json")) == self.summary["metadata_sha256"]
        with np.load(file, allow_pickle=False) as data:
            self.data = {name: data[name] for name in data.files}
        self.prompts = read(path/(key+".json"))
        self.y = self.data["y"]
        self.group = self.data["group"]
        self.panel = np.array([r["panel"] for r in self.prompts])[self.group]
        self.block = np.array([r["block"] for r in self.prompts])[self.group]
        assert len(self.group) == len(self.y) == self.summary["n"]

    def trace(self, root):
        run = self.summary["source"]
        if self.key == "archive":
            path = root/"tmp/dynaspec-runs"/run/"train.trace"
        else:
            path = root/"tmp/vocab-k4"/run/(self.key+".trace")
        if sha(path) != self.summary["alignment"]["trace_sha256"]:
            raise ValueError(f"{self.key} trace hash mismatch")
        return np.memmap(path, dtype=DTYPE, offset=16, mode="r")


def chunks(parts, root, features, size=384):
    layers = np.array(LAYERS[features], dtype=int)
    start = 0
    for part in parts:
        lex = part.data["lex"]
        if features == "confidence":
            lex = np.column_stack((lex, part.data["confidence"]))
        if features == "pilot":
            lex = lex[:, :7]
        traces = part.trace(root) if len(layers) else None
        for i in range(0, len(lex), size):
            x = lex[i:i+size]
            if traces is not None:
                rows = part.data["offset"][i:i+size, None] + layers
                hidden = traces["hidden"][rows].reshape(len(x), len(layers)*D)
                x = np.concatenate((x, hidden), axis=1)
            assert x.dtype == np.float32
            yield slice(start, start+len(x)), x
            start += len(x)


def normalize(parts, root, features, tick):
    sums = squares = 0.
    n = 0
    for _, x in chunks(parts, root, features):
        sums += x.sum(0, dtype=np.float64)
        squares += np.square(x, dtype=np.float64).sum(0)
        n += len(x)
        tick()
    mean = sums/n
    std = np.sqrt(np.maximum(squares/n-mean**2, 1e-10))
    # Equal nominal input energy per stream irrespective of number of coordinates.
    k = len(LAYERS[features])
    lexical = len(mean)-k*D
    scale = np.full(len(mean), np.sqrt(128/((1+k)*D)), "f")
    scale[:lexical] = np.sqrt(128/((1+k)*lexical))
    return dict(mean=mean.astype("f"), std=std.astype("f"), scale=scale)


def cache(parts, root, features, scaler, tick):
    n = sum(len(p.y) for p in parts)
    output = np.empty((n, len(scaler["mean"])), dtype=np.float16)
    for indices, batch in chunks(parts, root, features):
        output[indices] = model_features(batch, scaler, "mlp")
        tick()
    assert np.isfinite(output).all()
    return output


def forward(parts, root, candidate, weights, tick):
    arch = candidate["architecture"]
    outputs = []
    for _, raw in chunks(parts, root, candidate["features"]):
        inp = model_features(raw, weights, arch)
        outputs.append(predict(inp, weights, arch))
        tick()
    result = np.concatenate(outputs)
    assert np.isfinite(result).all()
    return result
