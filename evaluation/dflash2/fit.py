"""Calibrate DFlash2 policy and transfer control on teacher prefixes only."""
import numpy as np

from evaluation.design import read, save, sha
from evaluation.traces import HEADS
from training.qwen import export, load, optimum, predict, train, transform
from training.train import read_part
from .design import DSPARK, MAGIC


def oracle(y, costs):
    """Diagnostic conditional on the Full trajectory, not a bound on live speed."""
    costs = np.asarray(costs, dtype=np.float64)
    results = {}
    for i, name in enumerate(("lower", "upper")):
        progress = 1.0 + y[:, :, i]
        fixed = progress.mean(axis=0) / costs
        rate, choices = optimum(progress, costs)
        results[name] = dict(proxy_tps=1000*rate, fixed=HEADS[int(fixed.argmax())],
                             fixed_proxy_tps=1000*float(fixed.max()),
                             delta_pct=100*(rate/float(fixed.max()) - 1),
                             selections=np.bincount(choices, minlength=len(HEADS)).tolist())
    return results


def fit(calibrate, teacher, dest, report):
    selection = read(calibrate / "selection.json")
    costs = np.asarray(selection["prices_ms"])
    cal_x, cal_y = read_part(teacher / "cal.npz")
    save(dest / "oracle.json", oracle(cal_y, costs))
    weights, _, _ = load(DSPARK)
    mu = predict(transform(cal_x, weights), weights)
    rate, actions = optimum(mu, costs)
    transfer = dest / "transfer.bin"
    export(transfer, weights, costs, rate, magic=MAGIC)
    save(dest / "transfer.json", dict(source=sha(DSPARK), weights=sha(transfer), rate=rate,
                                     prices_ms=costs.tolist(), selections=np.bincount(actions, minlength=5).tolist()))
    del cal_x, cal_y, weights
    deps = {"selection.json": calibrate / "selection.json", "train.npz": teacher / "train.npz",
            "cal.npz": teacher / "cal.npz"}
    train(deps, dest, report, magic=MAGIC)
    model = read(dest / "model.json")
    model.update(drafter="DFlash2", format=MAGIC.decode(), dependencies={k: sha(v) for k, v in deps.items()})
    save(dest / "model.json", model)
    return dict(weights=dest / "router.bin", transfer=transfer, fixed=selection["selected"]["fixed"])
