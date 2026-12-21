"""Paired scoring of a frozen vocabulary router as a K4 length predictor."""
import json

import numpy as np

from common import STUDY, emit, sha, read, write
from controls import HEADS
from depth_fit import enable_gpu, features, predictions, prior_cache
from depth_inputs import TEST, K, Selected, clauses, head_means, targets

NBOOT = 10_000
SEED = 20261221
LIMIT = .05


def rmse(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))


def interval(x):
    return np.quantile(x, [.025, .975]).tolist()


def improvement(score, reference):
    return float(1-score/reference) if reference else None


def compatible(bounds, pred, base):
    """Extrema of 1-RMSE(pred)/RMSE(base) for the *same* unknown A at each anchor."""
    known = bounds[:, 0] == bounds[:, 1]
    truth = bounds[known, 0]
    num = np.sum((pred[known]-truth)**2)
    den = np.sum((base[known]-truth)**2)
    assert den > 0
    if known.all():
        return [float(1-np.sqrt(num/den))]*2
    lo, hi = bounds[~known].T
    values = np.arange(K+1)[None, :]
    valid = (values >= lo[:, None]) & (values <= hi[:, None])
    loss = (pred[~known, None]-values)**2
    ref = (base[~known, None]-values)**2
    def extreme(sign):
        ratio = num/den
        row = np.arange(len(lo))
        for _ in range(50):
            action = np.where(valid, sign*(loss-ratio*ref), -np.inf).argmax(1)
            new = (num+loss[row, action].sum())/(den+ref[row, action].sum())
            if abs(new-ratio) < 1e-13:
                return float(1-np.sqrt(new))
            ratio = new
        raise ArithmeticError("Acceptance interval search did not converge")
    return [extreme(1), extreme(-1)]


def band(a, est, threshold):
    lo, hi = threshold
    if hi <= lo:
        return None
    def group(take):
        x = a[take]
        if not len(x):
            return dict(n=0)
        return dict(n=len(x), predicted=float(est[take].mean()), actual=float(x.mean()),
                    all_four=float((x == K).mean()), none=float((x == 0).mean()))
    return dict(cutoffs=threshold, low=group(est <= lo), high=group(est >= hi))


def panelscore(bounds, h, blocks, family, scores, thresholds):
    y = bounds[:, 0]
    truth = targets(y)
    exact = bounds[:, 0] == bounds[:, 1]
    opt = head_means(truth, h)
    q = dict(**scores, hindsight_head=np.array(opt["by_head"])[h])
    mean = {k: v.sum(1) for k, v in q.items()}
    head = mean["head"]
    block_ids, ids = np.unique(blocks, return_inverse=True)
    b = len(block_ids)
    assert b == 12
    resample = np.random.default_rng(SEED).multinomial(b, np.full(b, 1/b), size=NBOOT)
    num = np.bincount(ids)
    sizes = resample @ num
    sq = {k: np.bincount(ids, weights=(v-y)**2) for k, v in mean.items()}
    boot = {k: np.sqrt((resample @ v)/sizes) for k, v in sq.items()}
    def measures(p, label):
        pred = mean[label]
        err = rmse(pred, y)
        brier = ((p-truth)**2).mean(0)
        compare = {}
        for ref in ("global_mean", "head", "hindsight_head"):
            compare[ref] = dict(reduction=improvement(err, rmse(mean[ref], y)),
                               ci=interval(1-boot[label]/boot[ref]))
        exact_gain = improvement(rmse(pred[exact], y[exact]), rmse(head[exact], y[exact]))
        return dict(rmse=err, rmse_ci=interval(boot[label]), mae=float(np.abs(pred-y).mean()),
            bias=float((pred-y).mean()), brier=float(brier.mean()), position_brier=brier.tolist(),
            compare=compare, exact_reduction=exact_gain, compatible=compatible(bounds, pred, head),
            quartiles=band(y, pred, thresholds[label]) if label in thresholds else None)
    def subset(take):
        ref = rmse(head[take], y[take])
        return dict(n=int(take.sum()), observed=float(y[take].mean()),
                    counts=np.bincount(y[take], minlength=5).tolist(),
                    rmse={k: rmse(v[take], y[take]) for k, v in mean.items()},
                    reduction={k: improvement(rmse(v[take], y[take]), ref) for k, v in mean.items()})
    all_stats = {k: measures(v, k) for k, v in q.items()}
    native = all_stats["native"]["compare"]["head"]
    return dict(n=len(y), uncertain=int((~exact).sum()), actual=float(y.mean()),
                accepted_counts=np.bincount(y, minlength=5).tolist(),
                by_head={name: subset(h == j) for j, name in enumerate(HEADS) if np.any(h == j)},
                by_task={str(t): subset(family == t) for t in np.unique(family)},
                by_block={str(i): subset(blocks == i) for i in block_ids}, scores=all_stats,
                meets_threshold=native["reduction"] >= LIMIT and native["ci"][0] > 0.)


def evaluate(study, cache, base, fit, files, tick=lambda i: None):
    result = dict(seed=SEED, bootstraps=NBOOT, threshold=LIMIT, projections=files,
                  decision=sha(study/"decision.json"), choice_sha256={})
    for i, key in enumerate(TEST, 1):
        split = Selected(study, key)
        result["choice_sha256"][key] = split.fingerprint
        source = cache/(key+".npz")
        assert sha(source) == files[key]
        with np.load(source) as f:
            x = features(split, f["prefix"])
        entries = {}
        cal = key.replace("test", "cal")
        for panel, take in split.panels.items():
            coef = fit["cal"][cal][panel]
            design = {k: z[take] for k, z in x.items()}
            h = split.head[take]
            scores = predictions(design, split.native[take], h, coef["coef"], base[cal]["panels"][panel])
            by_task = np.array([row["id"].split("/")[0] if panel == "public" else
                row["id"].rsplit("/", 1)[-1] if panel == "mixed" else "chat"
                for row in split.part.prompts])[split.part.group[take]]
            entries[panel] = panelscore(split.bounds[take], h, split.part.block[take],
                                        by_task, scores, coef["thresholds"])
        result[key] = entries
        tick(i)
    return result


def run(root, out, cfg):
    study = root/STUDY
    clauses(study, cfg)
    path = out.parent/cfg["reference"]/"base.json"
    assert sha(path) == cfg["ref_sha256"]
    fit = out.parent/cfg["fitting"]/"coefficients.json"
    assert sha(fit) == cfg["coef_sha256"]
    pace = enable_gpu(root, out, cfg)
    files = prior_cache(root, study, out, TEST, pace)
    result = evaluate(study, out, read(path), read(fit), files,
                      lambda i: emit("score", i, len(TEST), "formats"))
    write(out/"summary.json", result)
    for k in TEST:
        for p, summary in result[k].items():
            print("PANEL", k, p, summary["n"], "RMSE",
                  json.dumps({m: v["rmse"] for m, v in summary["scores"].items()}))
    s = result["test"]["public"]
    main = s["scores"]["native"]
    emit("verify", 1, 1, "reports", rmse=main["rmse"], gain=main["compare"]["head"]["reduction"])
    print("FINAL depth test", json.dumps(dict(
        n=s["n"], head=s["scores"]["head"]["rmse"], native=main["rmse"],
        comparison=main["compare"]["head"], compatible=main["compatible"],
        passed=s["meets_threshold"], sha256=sha(out/"summary.json"))))
    pace.tick(force=True)
