"""Fit the shared retention MLP from labelled K4 rounds with MLX on Apple Silicon."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRACE = np.dtype([("pos", "<u4"), ("prev", "<u4"), ("top", "<u4", (16,)), ("hidden", "<f4", (2048,))])


def targets(y):
    """Mask ambiguous events. The full vocabulary must have an exact acceptance length."""
    if y.ndim != 3 or y.shape[1:] != (5, 2) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Expected integer y[round, head, lower/upper]")
    lo, hi = y.astype("i4").transpose(2, 0, 1)
    if np.any(lo < 0) or np.any(lo > hi) or np.any(hi > 4) or np.any(lo[:, 0] != hi[:, 0]):
        raise ValueError("Invalid acceptance bounds")
    j = np.arange(1, 5)
    yes = lo[:, :, None] >= j
    stock = yes[:, :1]
    known = (hi[:, 1:, None] < j) | yes[:, 1:]
    values = np.concatenate((stock, ~yes[:, 1:], yes[:, 1:]), axis=1)
    mask = np.concatenate((np.ones_like(stock), known & stock, known & ~stock), axis=1)
    return values.reshape(len(y), 36).astype("f"), mask.reshape(len(y), 36).astype("f")


def read_part(file):
    with np.load(file) as data:
        y = data["y"]
        if "x" in data:
            x = data["x"]
        else:
            # Original training labels index four consecutive DYTRACE1 states per round.
            path = file.with_suffix(".trace")
            with path.open("rb") as stream:
                if stream.read(8) != b"DYTRACE1":
                    raise ValueError(f"{path} lacks the DYTRACE1 header")
            trace = np.memmap(path, dtype=TRACE, offset=16, mode="r")
            indices = data["offset"][:, None] + np.arange(4)
            if np.any(indices < 0) or np.any(indices >= len(trace)):
                raise ValueError(f"{file} contains invalid trace offsets")
            x = np.column_stack((data["lex"], trace["hidden"][indices].reshape(len(y), 8192)))
    if x.shape != (len(y), 8315) or x.dtype != np.float32 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"{file} requires float32 features [N, 8315]")
    return x, y


def normalize(parts):
    sums = squares = 0.
    n = 0
    for part in parts:
        for i in range(0, len(part), 384):
            x = part[i:i+384]
            sums += x.sum(0, dtype=np.float64)
            squares += np.square(x, dtype=np.float64).sum(0)
            n += len(x)
    mean = sums / n
    std = np.sqrt(np.maximum(squares / n - mean**2, 1e-10))
    # Equal nominal energy for the lexical input and each of the four states.
    scale = np.full(8315, np.sqrt(128 / (5 * 2048)), "f")
    scale[:123] = np.sqrt(128 / (5 * 123))
    return dict(mean=mean.astype("f"), std=std.astype("f"), scale=scale)


def fit(x, y, model, *, after_epoch=None):
    import mlx.core as mx
    import mlx.optimizers as optim
    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(model["seed"])
    labels, mask = targets(y)
    frequency = mask.mean(0)
    p = ((labels*mask).sum(0)+.5)/(mask.sum(0)+1.)
    # Gentle upweighting for rare changes. Smooth the soft-label intercept.
    weights = 1/np.sqrt(np.maximum(p*(1-p), .015)*np.maximum(frequency, .02))
    mask *= weights/(weights*frequency).mean()
    width = model["width"]
    d = x.shape[1]
    initial = dict(a=rng.normal(0, np.sqrt(2/128), (d, width)), b=np.zeros(width),
                   c=rng.normal(0, .1/np.sqrt(width), (width, len(p))))
    initial["d"] = np.log(p/(1-p))
    params = {k: mx.array(v.astype("f")) for k, v in initial.items()}
    optimizer = optim.Adam(learning_rate=model["lr"])

    def loss(par, block, truth, valid, drop):
        z = block @ par["a"]
        penalty = mx.sum(par["a"]**2) * (128/d)
        z = (mx.maximum(z + par["b"], 0)*drop) @ par["c"]
        penalty = penalty + mx.sum(par["c"]**2)
        z = z + par["d"]
        bce = mx.mean(valid*(mx.logaddexp(0., z) - z*truth))
        return bce + model["regularization"]*penalty

    step = mx.value_and_grad(loss)
    batch_n = model["batch"]
    keep = 1-model["dropout"]
    for epoch in range(1, model["epoch"]+1):
        order = rng.permutation(len(x))
        total = 0.
        for begin in range(0, len(x), batch_n):
            i = order[begin:begin+batch_n]
            drop = (rng.random((len(i), width)) < keep).astype("f")/keep
            block = mx.array(x[i]).astype(mx.float32)
            loss_value, gradient = step(params, block, mx.array(labels[i]), mx.array(mask[i]), mx.array(drop))
            params = optimizer.apply_gradients(gradient, params)
            mx.eval(loss_value, params, optimizer.state)
            total += loss_value.item()*len(i)
        if not np.isfinite(total):
            raise ValueError("Training diverged")
        print(f"epoch {epoch}, loss {total/len(x):.6f}")
        if after_epoch is not None:
            after_epoch(epoch, total / len(x), params)
    return {k: np.array(v, copy=True) for k, v in params.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Training-only NPZ partitions, in order")
    parser.add_argument("--out", type=Path, required=True, help="New .npz file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file to preserve existing weights")
    model = json.loads((ROOT / "artifacts/LFM2.5-2.6B/router/model.json").read_text())
    features, labels = zip(*(read_part(file) for file in args.inputs))
    scaler = normalize(features)
    for x in features:
        x -= scaler["mean"]
        x /= scaler["std"]
        np.clip(x, -5, 5, out=x)
        x *= scaler["scale"]
    x = np.concatenate(features, dtype=np.float16, casting="same_kind")
    params = fit(x, np.concatenate(labels), model)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, **scaler, **params)


if __name__ == "__main__":
    main()
