"""Train an offline vocabulary router. New models use MLX Metal. Pilot repeats NumPy Adam."""
import json
import sys
import time

import numpy as np

from common import STUDY, emit, read, sha, write
from controls import HEADS
from native import guard
from policy import (calibrated_policy, choose, expected, optimum, predict, price_vector,
                    score, target)
from samples import Sample, cache, chunks, forward, normalize


def archived(root, train, tick):
    """Export the pilot weights, including its original scaler, head order and prices."""
    assert train.key == "archive"
    src = (root/STUDY).parent/"lfm-pilot"
    old = read(src/"summary.json")
    x = np.concatenate([a for _, a in chunks([train], root, "pilot")])
    mean = x.mean(0)
    x -= mean
    std = np.maximum(x.std(0), 1e-6)
    x /= std
    np.clip(x, -5, 5, out=x)
    x[:, :7] *= 4
    x = np.column_stack((x, np.ones(len(x), "f")))
    y, mask = target(train.data["pilot_y"], "pilot")
    mask /= mask.sum(0)
    p = (y*mask).sum(0)
    assert np.all((0 < p) & (p < 1))
    w = np.zeros((x.shape[1], len(p)), dtype="f")
    w[-1] = np.log(p/(1-p))
    m, v = 0, 0
    for t in range(1, 51):
        prob = 1/(1+np.exp(-(x @ w)))
        grad = x.T @ ((prob-y)*mask)
        grad[:-1] += .1*w[:-1]
        m = .9*m + .1*grad
        v = .999*v + .001*grad**2
        w -= .01*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        tick()
    assert w.size == old["pre"]["parameters"]
    policy = dict(prices=[old["calibration"][h]["ms_per_cycle"] for h in old["heads"]],
                  heads=[0, 1, 4], **{"lambda": old["routing"]["cal_rate"]})
    return dict(w=w, mean=mean, std=std), policy


def gpu_fit(x, y, model, tick):
    import mlx.core as mx
    import mlx.optimizers as optim
    assert x.dtype == np.float16
    rng = np.random.default_rng(model["seed"])
    labels, mask = target(y, model["objective"])
    frequency = mask.mean(0)
    p = ((labels*mask).sum(0)+.5)/(mask.sum(0)+1.)
    # Gentle upweighting for rare changes. Smooth the soft-label intercept.
    weights = 1/np.sqrt(np.maximum(p*(1-p), .015)*np.maximum(frequency, .02))
    mask *= weights/(weights*frequency).mean()
    width = model["width"]
    arch = model["architecture"]
    d = x.shape[1]
    if arch == "mlp":
        initial = dict(a=rng.normal(0, np.sqrt(2/128), (d, width)), b=np.zeros(width),
                       c=rng.normal(0, .1/np.sqrt(width), (width, len(p))))
    else:
        assert arch == "linear"
        initial = dict(a=np.zeros((d, len(p))))
    initial["d"] = np.log(p/(1-p))
    params = {k: mx.array(v.astype("f")) for k, v in initial.items()}
    optimizer = optim.Adam(learning_rate=model["lr"])
    print("FIT", model, "features", d, "samples", len(y),
          "outputs", len(p), "target_means", p.tolist())

    def loss(par, block, truth, valid, drop):
        z = block @ par["a"]
        penalty = mx.sum(par["a"]**2) * (128/d)
        if arch == "mlp":
            z = (mx.maximum(z + par["b"], 0)*drop) @ par["c"]
            penalty = penalty + mx.sum(par["c"]**2)
        z = z + par["d"]
        bce = mx.mean(valid*(mx.logaddexp(0., z) - z*truth))
        return bce + model["regularization"]*penalty

    step = mx.value_and_grad(loss)
    batch_n = model["batch"]
    keep = 1-model["dropout"]
    for epoch in range(1, max(model["checkpoints"])+1):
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
            tick()
        assert np.isfinite(total)
        if epoch in model["checkpoints"]:
            yield epoch, total/len(x), {k: np.array(v, copy=True) for k, v in params.items()}


def load_cost(root, cfg):
    data = root/"tmp/vocab-k4"/cfg["calibration"]
    result = read(data/"summary.json")
    assert result["responses_sha256"] == sha(data/"responses.jsonl")
    return price_vector(result["cost"]["all"]), HEADS.index(result["winners"]["public"])


def measure_candidate(part, mu, policy, cost, fixed):
    a = choose(mu, policy)
    scores = {}
    for panel in np.unique(part.panel):
        m = part.panel == panel
        result = score(part.y[m], cost, a[m], fixed)
        oracle = optimum(1+part.y[m, :, 0], cost)[0]
        result.update(oracle=float(oracle*cost[fixed]/(1+part.y[m, fixed, 0]).mean()))
        scores[str(panel)] = result
    return scores


def evaluate_cached(x, params, arch, tick):
    result = []
    for i in range(0, len(x), 256):
        result.append(predict(x[i:i+256].astype("f"), params, arch))
        tick()
    return np.concatenate(result)


def candidate(root, out, cfg, train, cal, cost, fixed, tick):
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(64*1024**2)
    mx.set_memory_limit(1536*1024**2)
    print("DEVICE", mx.default_device(), mx.device_info(), flush=True)
    spec = cfg["model"]
    features = spec["features"]
    scaler = normalize(train, root, features, tick)
    x = cache(train, root, features, scaler, tick)
    y = np.concatenate([p.y for p in train])
    held = cache([cal], root, features, scaler, tick)
    public = cal.panel == "public"
    curve, best = [], None
    for epoch, loss, params in gpu_fit(x, y, spec, tick):
        pred = evaluate_cached(held, params, spec["architecture"], tick)
        mu = expected(pred, spec["objective"])
        policy = calibrated_policy(mu, public, cost)
        metrics = measure_candidate(cal, mu, policy, cost, fixed)
        ratio = metrics["public"]["ratio"]
        point = dict(epoch=epoch, loss=loss, policy=policy, metrics=metrics)
        curve.append(point)
        if best is None or ratio > best[0]:
            best = (ratio, dict(**scaler, **params), policy, epoch)
        print("CHECKPOINT", json.dumps(point))
        emit("fit", epoch, max(spec["checkpoints"]), "epochs", ratio=ratio,
             best=best[0], loss=loss)
    print("PEAK MLX BYTES", mx.get_peak_memory())
    write(out/"curve.json", curve)
    return best[1:]


def run(root, out, cfg):
    sys.path.insert(0, str((root/STUDY).parents[2]/"dynaspec/training"))
    from fit import DutyCycle
    guard(out)
    pace = DutyCycle()
    pace.target = cfg["active_fraction"]
    labels = out.parent/cfg["labels"]
    spec = cfg["model"]
    train = [Sample(labels, k) for k in cfg["training"]]
    cal = Sample(labels, "cal")
    assert set(cfg["training"]) <= {"archive", "train", "direct_train"}
    cost, fixed = load_cost(root, cfg)
    if spec["architecture"] == "pilot":
        weights, policy = archived(root, train[0], pace.tick)
        epoch = 50
    else:
        weights, policy, epoch = candidate(root, out, cfg, train, cal, cost, fixed, pace.tick)
    weights_file = out/"weights.npz"
    np.savez_compressed(weights_file, **weights)
    model = dict(**spec, policy=policy, epoch=epoch, weights_sha256=sha(weights_file),
                 parameters=sum(v.size for k, v in weights.items() if k not in ("mean", "std", "scale")),
                 train_examples=sum(len(p.y) for p in train), training=cfg["training"])
    write(out/"model.json", model)
    summary = dict(model=model, price=cost.tolist(), fixed=HEADS[fixed])
    for key in ("cal", "direct_cal"):
        part = cal if key == "cal" else Sample(labels, key)
        logits = forward([part], root, model, weights, pace.tick)
        mu = expected(logits, model["objective"])
        a = choose(mu, policy)
        np.savez_compressed(out/(key+".npz"), logits=logits, choice=a)
        summary[key] = measure_candidate(part, mu, policy, cost, fixed)
    if spec["architecture"] != "pilot":
        curve = read(out/"curve.json")
        assert next(p for p in curve if p["epoch"] == epoch)["metrics"] == summary["cal"]
    write(out/"summary.json", summary)
    report = summary["cal"]["public"]
    emit("export", 1, 1, "models", ratio=report["ratio"], oracle=report["oracle"])
    print("FINAL learned calibration", json.dumps(summary, allow_nan=False))
    pace.tick(force=True)
