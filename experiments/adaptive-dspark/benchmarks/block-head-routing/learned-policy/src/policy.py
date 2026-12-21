"""Policy training targets, inference and utility in tokens per calibrated ms."""
import numpy as np

from controls import HEADS
from features import K

N = len(HEADS)


def optimum(mu, cost):
    """Dinkelbach iteration over independent actions. Ties follow HEADS order."""
    rate = 0.
    mu = np.asarray(mu, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    assert np.isfinite(mu).all() and (cost > 0).all() and mu.shape[1] == len(cost)
    for _ in range(100):
        a = (mu - rate*cost).argmax(1)
        new = mu[np.arange(len(mu)), a].sum()/cost[a].sum()
        if abs(new-rate) < 1e-12:
            return float(new), a
        rate = new
    raise ArithmeticError("No optimum")


def target(y, objective):
    """Soft BCE targets. Omit a label whenever its value cannot be determined."""
    lo, hi = y.astype("i4").transpose(2, 0, 1)
    j = np.arange(1, K+1)
    yes = lo[:, :, None] >= j
    if objective == "conditional" or objective == "pilot":
        reached_failure = ((lo == hi)[:, :, None] & (lo[:, :, None]+1 == j))
        mask = yes | reached_failure
        return yes.reshape(len(y), -1).astype("f"), mask.reshape(len(y), -1).astype("f")
    if objective == "delta":
        # Exact identity A_h = A_stock - positive_loss + positive_gain.
        # Targets scaled to [0,1] and learned with separate nonnegative outputs.
        def response(a):
            delta = a[:, 1:] - a[:, :1]
            return np.column_stack((a[:, 0], np.maximum(-delta, 0), np.maximum(delta, 0)))
        left, right = response(lo), response(hi)
        return left.astype("f")/K, (left == right).astype("f")
    if objective == "retention":
        # Predict stock survival and heads conditional on each stock event.
        # E[I_h] = p_s * (1 - missed | stock) + (1 - p_s) * (rescue | !stock).
        stock = yes[:, :1]
        known = (hi[:, 1:, None] < j) | yes[:, 1:]
        values = np.concatenate((stock, ~yes[:, 1:], yes[:, 1:]), axis=1)
        mask = np.concatenate((np.ones_like(stock), known & stock, known & ~stock), axis=1)
        return values.reshape(len(y), -1).astype("f"), mask.reshape(len(y), -1).astype("f")
    raise KeyError(objective)


def expected(logits, objective):
    dtype = "f" if objective == "pilot" else "d"
    p = 1/(1+np.exp(-np.clip(logits.astype(dtype), -80, 80)))
    if objective in ("conditional", "pilot"):
        survival = np.cumprod(p.reshape(len(p), -1, K), axis=2)
        return 1+survival.astype("d").sum(2)
    if objective == "delta":
        changes = p[:, N:] - p[:, 1:N]
        return 1+K*np.column_stack((p[:, 0], p[:, :1]+changes)).clip(0, 1)
    if objective == "retention":
        state = p.reshape(len(p), 2*N-1, K)
        s, miss, rescue = state[:, :1], state[:, 1:N], state[:, N:]
        survival = np.concatenate((s, s*(1-miss)+(1-s)*rescue), axis=1)
        return 1+survival.sum(2)
    raise KeyError(objective)


def choose(mu, model):
    prices = np.asarray(model["prices"])
    ids = np.asarray(model["heads"], dtype=int)
    assert len(prices) == mu.shape[1] == len(ids)
    return ids[(mu-model["lambda"]*prices).argmax(1)]


def score(y, cost, a, fixed):
    progress = 1+y[:, :, 0].astype("i4")
    idx = np.arange(len(a))
    selected = progress[idx, a]
    rate = selected.sum()/cost[a].sum()
    ref = progress[:, fixed].mean()/cost[fixed]
    return dict(n=len(a), rate=float(rate), ratio=float(rate/ref),
                counts=np.bincount(a, minlength=N).tolist(),
                tokens=int(selected.sum()), ms=float(cost[a].sum()))


def calibrated_policy(mu, calibration, cost, price_scale=1.):
    price = optimum(mu[calibration], cost)[0]
    return dict(prices=cost.tolist(), heads=list(range(N)), **{"lambda": price*price_scale})


def price_vector(mapping):
    return np.array([mapping[h] for h in HEADS], dtype=np.float64)


def model_features(raw, weights, architecture):
    z = np.clip((raw-weights["mean"])/weights["std"], -5, 5)
    if architecture == "pilot":
        z[:, :7] *= 4
        return z
    # Match the memory-bounded input cache used during MLX training.
    return (z * weights["scale"]).astype("f2").astype("f")


def predict(x, weights, architecture):
    if architecture == "pilot":
        return np.column_stack((x, np.ones(len(x), "f"))) @ weights["w"]
    if architecture == "mlp":
        return np.maximum(x @ weights["a"]+weights["b"], 0) @ weights["c"]+weights["d"]
    if architecture == "linear":
        return x @ weights["a"]+weights["d"]
    raise KeyError(architecture)
