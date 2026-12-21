"""Calibrate read-only probes using the frozen policy's recorded choices."""
import json
import sys

import numpy as np

from common import STUDY, emit, sha, read, write
from controls import HEADS
from depth_inputs import CAL, EARLY, K, PROBES, Selected, clauses, read_inputs, targets
from features import D
from native import guard
from policy import model_features
from samples import chunks

ALPHA = .01


def monotone(q):
    """Least-squares projection onto non-increasing rows via interval means."""
    q = np.clip(np.asarray(q, dtype="d"), 0., 1.)
    n = len(q)
    c = np.column_stack((np.zeros(n), np.cumsum(q, axis=1)))
    out = []
    for j in range(K):
        candidates = [np.maximum.reduce([(c[:, b+1]-c[:, a])/(b+1-a) for b in range(j, K)])
                      for a in range(j+1)]
        out.append(np.minimum.reduce(candidates))
    p = np.column_stack(out)
    np.testing.assert_allclose(q.sum(1), p.sum(1), rtol=0, atol=1e-12)
    assert np.all(np.diff(p, axis=1) < 1e-12)
    return p


def prior_weights(study):
    model = read(study/"decision.json")["candidates"]["augmented"]["model"]
    file = study/"data/models/augmented/weights.npz"
    assert sha(file) == model["weights_sha256"]
    with np.load(file) as weights:
        width = weights["a"].shape[0]-3*D
        assert width == 123+D
        return {k: weights[k][:width] for k in ("mean", "std", "scale", "a")} | {"b": weights["b"]}


def prior_projection(root, split, tick, gpu=False):
    """Use only the first 2171 inputs and bias. No post-DSpark state or vocabulary."""
    w = prior_weights(split.study)
    if gpu:
        import mlx.core as mx
        mat, bias = mx.array(w["a"]), mx.array(w["b"])
    columns = []
    for _, x in chunks([split.part], root, "lfm"):
        values = model_features(x, w, "mlp")
        if gpu:
            z = mx.array(values) @ mat + bias
            mx.eval(z)
            columns.append(np.array(z, copy=True))
        else:
            columns.append(values @ w["a"]+w["b"])
        tick()
    values = np.concatenate(columns)
    assert values.shape == (len(split.part.group), 64) and np.isfinite(values).all()
    return values


def enable_gpu(root, out, cfg):
    import mlx.core as mx
    sys.path.insert(0, str((root/STUDY).parents[2]/"dynaspec/training"))
    from fit import DutyCycle
    guard(out)
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(64*1024**2)
    mx.set_memory_limit(512*1024**2)
    print("DEVICE", mx.default_device(), mx.device_info()["device_name"], "projection only")
    pace = DutyCycle()
    pace.target = cfg["active_fraction"]
    return pace


def prior_cache(root, study, out, keys, pace):
    result = {}
    for i, key in enumerate(keys, 1):
        split = Selected(study, key)
        z = prior_projection(root, split, pace.tick, gpu=True)
        path = out/(key+".npz")
        np.savez_compressed(path, prefix=z)
        result[key] = sha(path)
        print("SKETCH", key, z.shape, "choices", split.fingerprint, "projection", result[key])
        emit("project", i, len(keys), "formats", anchors=len(z))
    return result


def features(split, projection):
    """Early inputs remain invariant under changes of actual post-backbone head."""
    pre = dict(prefix=projection)
    for name in ("early", "lexical"):
        pre[name] = read_inputs(split.study, name, split.key)
    assert set(pre) == set(EARLY)
    h = np.eye(len(HEADS))[split.head]
    return dict(**pre,
        confidence=np.column_stack((h, split.part.data["confidence"])),
        calibrated=np.column_stack((h, split.z, split.native)))


def ridge(x, y):
    x = x.astype("d")
    n, d = x.shape
    m, s = x.mean(0), np.maximum(x.std(0), 1e-6)
    z = (x-m)/s
    b = y.mean(0)
    w = np.linalg.solve(z.T @ z/n + ALPHA*np.eye(d), z.T @ (y-b)/n)
    return dict(mean=m.tolist(), std=s.tolist(), weight=w.tolist(), bias=b.tolist())


def apply(x, model):
    z = (x.astype("d")-model["mean"])/model["std"]
    return monotone(z @ np.array(model["weight"])+np.array(model["bias"]))


def predictions(x, native, h, coef, base):
    result = dict(head=np.array(base["by_head"])[h],
                  global_mean=np.tile(base["global_mean"], (len(h), 1)),
                  native=monotone(native))
    for k in PROBES:
        result[k] = apply(x[k], coef[k])
    return result


def fit(study, cache, base, notify=lambda i: None):
    result = dict(alpha=ALPHA, cal={})
    for i, key in enumerate(CAL, 1):
        split = Selected(study, key)
        assert base[key]["choice_sha256"] == split.fingerprint
        with np.load(cache/(key+".npz"), allow_pickle=False) as data:
            x = features(split, data["prefix"])
        entries = {}
        for panel, take in split.panels.items():
            y = targets(split.bounds[take, 0])
            design = {k: col[take] for k, col in x.items()}
            coefs = {k: ridge(design[k], y) for k in PROBES}
            cal = predictions(design, split.native[take], split.head[take], coefs,
                              base[key]["panels"][panel])
            thresholds = {k: np.quantile(p.sum(1), [.25, .75]).tolist() for k, p in cal.items()}
            entries[panel] = dict(n=len(y), coef=coefs, thresholds=thresholds)
        result["cal"][key] = entries
        notify(i)
    return result


def run(root, out, cfg):
    study = root/STUDY
    clauses(study, cfg)
    path = out.parent/cfg["reference"]/"base.json"
    assert sha(path) == cfg["ref_sha256"]
    pace = enable_gpu(root, out, cfg)
    files = prior_cache(root, study, out, CAL, pace)
    result = fit(study, out, read(path), lambda i: emit("fit", i, len(CAL), "formats"))
    result["projections"] = files
    write(out/"coefficients.json", result)
    cal = result["cal"]["cal"]["public"]
    emit("lock", 1, 1, "files", anchors=cal["n"], probes=len(PROBES))
    print("FINAL depth fit", json.dumps(dict(
          n=cal["n"], widths={k: len(v["mean"]) for k, v in cal["coef"].items()},
          alpha=ALPHA, native_cutoffs=cal["thresholds"]["native"], sha256=sha(out/"coefficients.json"))))
    pace.tick(force=True)
