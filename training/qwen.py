"""Fit LFM's retention objective on Qwen states and calibrate one utility policy."""

import numpy as np

from evaluation.design import ROOT, read, save, sha
from evaluation.traces import HEADS, INPUT, K, read_trace
from src.qwen_routers import ROUTERS
from .train import fit, normalize, read_part

PARAMS = ("mean", "std", "scale", "a", "b", "c", "d")
SHAPES = ((INPUT,), (INPUT,), (INPUT,), (INPUT, 64), (64,), (64, 36), (36,))
MAGIC = ROUTERS["dspark"].magic


def expected(logits):
    """Stock survival, conditional miss and rescue give the five prefix probabilities."""
    p = 1 / (1 + np.exp(-np.clip(logits.astype(np.float64), -80, 80)))
    p = p.reshape(len(p), 9, K)
    stock, miss, rescue = p[:, :1], p[:, 1:5], p[:, 5:]
    survival = np.concatenate((stock, stock * (1 - miss) + (1 - stock) * rescue), axis=1)
    return 1 + survival.sum(axis=2)


def optimum(mu, costs):
    """Maximize pooled expected progress per ms on calibration prefixes."""
    costs = np.asarray(costs, dtype=np.float64)
    if (np.shape(mu) != (len(mu), 5) or costs.shape != (5,) or not len(mu)
            or not np.isfinite(mu).all() or not np.isfinite(costs).all() or np.any(costs <= 0)):
        raise ValueError("Expected a finite N×5 progress matrix and five positive prices")
    rate = 0.0
    for _ in range(100):
        actions = (mu - rate * costs).argmax(axis=1)
        new = mu[np.arange(len(mu)), actions].sum() / costs[actions].sum()
        if abs(new - rate) < 1e-12:
            return float(new), actions
        rate = new
    raise ArithmeticError("Dinkelbach iteration did not converge")


def transform(x, scaler):
    z = (x - scaler["mean"]) / scaler["std"]
    return (np.clip(z, -5, 5) * scaler["scale"]).astype("<f2")


def predict(x, weights):
    hidden = np.maximum(0, x.astype("<f4") @ weights["a"] + weights["b"])
    return expected(hidden @ weights["c"] + weights["d"])


def export(path, model, costs, rate, *, magic=MAGIC):
    with path.open("xb") as stream:
        stream.write(magic)
        np.asarray([*costs, rate], dtype="<f8").tofile(stream)
        for key, shape in zip(PARAMS, SHAPES):
            x = np.asarray(model[key], dtype="<f4")
            if x.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"Bad tensor {key}")
            x.tofile(stream)


def load(path, *, magic=MAGIC):
    with path.open("rb") as stream:
        if stream.read(8) != magic:
            raise ValueError("Not a Qwen K4 retention policy")
        prices = np.fromfile(stream, "<f8", 6)
        weights = {k: np.fromfile(stream, "<f4", int(np.prod(s))).reshape(s)
                   for k, s in zip(PARAMS, SHAPES)}
        if stream.read(1):
            raise ValueError("Unexpected trailing bytes in router")
    return weights, prices[:5], prices[5]


def train(deps, out, report, *, magic=MAGIC):
    hp = read(ROOT / "training/hyperparameters.json")
    hp["epoch"] = max(hp["checkpoints"])
    selection = read(deps["selection.json"])
    costs = np.asarray(selection["prices_ms"])
    train_x, train_y = read_part(deps["train.npz"])
    cal_x, cal_y = read_part(deps["cal.npz"])
    scaler = normalize([train_x])
    x = transform(train_x, scaler)
    cal = transform(cal_x, scaler)
    del train_x, cal_x
    progress = 1 + cal_y[:, :, 0].astype(int)
    baseline = HEADS.index(selection["selected"]["fixed"])
    ref = progress[:, baseline].mean() / costs[baseline]
    curve, best = [], {}

    def after_epoch(epoch, loss, params):
        report(phase="train", step=epoch, of=hp["epoch"], unit="epochs", m={"loss": loss})
        if epoch not in hp["checkpoints"]:
            return
        model = {**scaler, **{k: np.array(v, copy=True) for k, v in params.items()}}
        mu = predict(cal, model)
        rate, actions = optimum(mu, costs)
        tokens = progress[np.arange(len(actions)), actions].sum()
        ratio = float(tokens / costs[actions].sum() / ref)
        item = dict(epoch=epoch, loss=loss, rate=rate, proxy_ratio=ratio,
                    selections=np.bincount(actions, minlength=5).tolist())
        curve.append(item)
        print("calibration proxy", item)
        if not best or ratio > best["proxy_ratio"]:
            best.update(item, model=model)

    fit(x, train_y, hp, after_epoch=after_epoch)
    dest = out / "router.bin"
    export(dest, best["model"], costs, best["rate"], magic=magic)
    save(out / "model.json", dict(hyperparameters=hp, checkpoints=curve, epoch=best["epoch"],
                                   policy={"heads": list(HEADS), "prices_ms": costs.tolist(),
                                           "lambda": best["rate"]}, train_examples=len(x),
                                   calibration_examples=len(cal), weights_sha256=sha(dest)))
    print("locked epoch", best["epoch"], "lambda", best["rate"], "prices", costs.tolist())


def validate_policy(out, rows, *, magic=MAGIC):
    """Compare native scores to the exported NumPy policy on fresh debug prefixes."""
    tag = next(r["tag"] for r in rows if r["split"] == "dev" and r["mode"] == "round")
    events, states = read_trace(out / (tag + ".events"), True)
    weights, costs, rate = load(out / "router.bin", magic=magic)
    utility = predict(transform(states[:, :INPUT], weights), weights) - rate * costs
    np.testing.assert_allclose(utility, events["score"], rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(utility.argmax(axis=1), events["chosen"])
    info = dict(rounds=len(events), disagreements=0,
                max_abs=float(np.abs(utility - events["score"]).max()))
    print("Python vs native policy", info)
    return info
