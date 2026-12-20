"""One-round, fixed-anchor feasibility study. Run from any working directory."""
import gzip
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
DYNA = HERE.parents[2] / "dynaspec"
DATA = DYNA / "data"
TEACHER = DATA / "teacher"
sys.path.insert(0, str(DYNA / "training"))
from audit_alignment import audit
from fit import D, V, sha, traces

HEADS = ("stock", "fr32", "spanish8")
FR = HEADS.index("fr32")
K = 4


def requests(archive, name):
    with tarfile.open(archive, "r:gz") as source:
        return source.extractfile(name + ".jsonl").read()


def calibrate(ids):
    measures = {}
    controls = {}
    teacher = list(map(json.loads, requests(TEACHER / "teacher-requests.tar.gz", "cal").splitlines()))[:16]
    for mode in ("ar", *HEADS):
        raw = requests(DATA / "calibrate/evidence.tar.gz", mode)
        rows = list(map(json.loads, raw.splitlines()))
        assert [r["id"] for r in rows] == ids
        assert all(r["submitted"] == r["concurrent"] == 1 for r in rows)
        controls[mode] = [(r["tokens"], r["native_stop"]) for r in rows]
        assert [r["prompt_ids"] for r in rows] == [r["rendered_ids"] for r in teacher]
        if mode == "stock":
            assert controls[mode] == [(r["tokens"], r["native_stop"]) for r in teacher]
        ms = sum(r["timings"]["predicted_ms"] for r in rows)
        n = sum(len(r["tokens"]) - 1 for r in rows)
        cycles = sum(r["timings"].get("draft_cycles", 0) for r in rows)
        measures[mode] = dict(ms=ms, ids=n, cycles=cycles, ms_per_cycle=ms / cycles if cycles else None,
                              tps=n * 1000 / ms, wall_s=np.mean([r["completion_wall_s"] for r in rows]),
                              id_diff=sum(a[0] != b[0] for a, b in zip(controls["ar"], controls[mode])),
                              stop_diff=sum(a[1] != b[1] for a, b in zip(controls["ar"], controls[mode])))
    assert max(measures, key=lambda mode: measures[mode]["tps"]) == "fr32"
    return measures


def bounds(top, truth, allowed):
    """Accepted prefix lengths, under the common ranking assumption."""
    j = 0
    while j < len(truth):
        if not allowed[truth[j]]:
            return j, j
        candidate = next((token for token in top[j] if allowed[token]), None)
        if candidate is None:
            break
        if candidate != truth[j]:
            return j, j
        j += 1
        if candidate != top[j-1][0]:
            # A rescue changes the Markov input of the next draft position.
            break
    upper = j
    while upper < len(truth) and allowed[truth[upper]]:
        upper += 1
    return j, upper


def vocabularies():
    rank_file = DATA / "prepare/frequency.i32"
    manifest = json.loads((DATA / "prepare/corpus.json").read_text())
    assert sha(rank_file) == manifest["files"][rank_file.name]
    freq = np.fromfile(rank_file, dtype="<i4")
    spanish = np.fromfile(HERE.parent / "spanish.i32", dtype="<i4")
    assert len(set(spanish)) == len(spanish) == 8192
    assert np.array_equal(np.sort(freq), np.arange(V))
    rank = np.empty(V)
    rank[freq] = np.log(np.arange(1, V+1))
    masks = np.zeros((len(HEADS), V), dtype=bool)
    masks[0] = True
    masks[FR, freq[:32768]] = True
    masks[2, spanish] = True
    return masks, rank


def examples(name, masks, rank, directory):
    response = directory / (name + ".jsonl")
    response.write_bytes(requests(TEACHER / "teacher-requests.tar.gz", name))
    trace = directory / (name + ".trace")
    manifest = json.loads((TEACHER / "trace-parts.json").read_text())
    record = next(m for m in manifest if m["raw"] == trace.name)
    with trace.open("wb") as stream:
        for part in record["parts"]:
            path = TEACHER / part["file"]
            assert sha(path) == part["sha256"]
            with gzip.open(path) as source:
                shutil.copyfileobj(source, stream)
    alignment = audit(DATA / "prepare" / response.name, response, trace)
    assert alignment == json.loads((TEACHER / (name + "-alignment.json")).read_text())
    data = traces(trace)
    rows = list(map(json.loads, response.read_bytes().splitlines()))
    ids, groups, labels, features, offsets, totals = [], [], [], [], [], []
    for group, row in enumerate(rows):
        ids.append(row["id"])
        tokens = row["tokens"]
        anchor = 0
        totals.append((row["trace_end"] - row["trace_start"]) // K)
        for offset in range(row["trace_start"], row["trace_end"], K):
            top = data["top"][offset:offset+K]
            truth = tokens[anchor+1:anchor+K+1]
            if len(tokens) - anchor - 1 >= K + 1:
                window = tokens[max(0, anchor-15):anchor+1]
                extra = [rank[window[-1]], rank[window].mean(), float(anchor == 0)]
                for mask in masks[1:]:
                    extra.extend([mask[window[-1]], mask[window].mean()])
                features.append(extra)
                offsets.append(offset)
                labels.append([bounds(top, truth, mask) for mask in masks])
                groups.append(group)
            accepted = 0
            while accepted < len(truth) and truth[accepted] == top[accepted, 0]:
                accepted += 1
            anchor += accepted + 1
    hidden = data["hidden"][np.array(offsets)[:, None] + np.arange(K)]
    x = np.column_stack((features, hidden.reshape(len(groups), K * D))).astype("f")
    return ids, np.array(groups), np.array(labels), x, np.array(totals)


def train(x, y, train_n):
    """Conditional BCE per output. Unknown and unreachable events have zero weight."""
    x = x.copy()
    x -= x[:train_n].mean(0)
    x /= np.maximum(x[:train_n].std(0), 1e-6)
    np.clip(x, -5, 5, out=x)
    x[:, :7] *= 4
    x = np.column_stack((x, np.ones(len(x), dtype="f")))
    lo, hi = y[:train_n].transpose(2, 0, 1)
    j = np.arange(1, K+1)
    match = (lo[..., None] >= j)
    observed = match | ((lo == hi)[..., None] & (lo[..., None] + 1 == j))
    target = match.reshape(train_n, -1).astype("f")
    mask = observed.reshape(train_n, -1).astype("f")
    mask /= mask.sum(0)
    p = (target * mask).sum(0)
    assert np.all((0 < p) & (p < 1))
    w = np.zeros((x.shape[1], len(p)), dtype="f")
    w[-1] = np.log(p / (1 - p))
    m, v = 0, 0
    train_x = x[:train_n]
    for t in range(1, 51):
        prob = 1 / (1 + np.exp(-(train_x @ w)))
        grad = train_x.T @ ((prob - target) * mask)
        grad[:-1] += 0.1 * w[:-1]
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        w -= 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    prob = 1 / (1 + np.exp(-(x[train_n:] @ w)))
    survival = np.cumprod(prob.reshape(-1, y.shape[1], K), axis=2)
    assert np.isfinite(survival).all()
    return survival.astype(float), dict(parameters=w.size, observations=observed.sum(0).tolist(),
                                        matches=match.sum(0).tolist())


def optimum(progress, cost):
    """Maximize sum(progress)/sum(cost), including for an oracle with hindsight."""
    rate = 0.
    for _ in range(100):
        a = (progress - rate * cost).argmax(1)
        new = progress[np.arange(len(a)), a].sum() / cost[a].sum()
        if abs(new - rate) < 1e-12:
            return new, a
        rate = new
    raise ArithmeticError("Fractional objective did not converge")


def trial(progress, cost, choice, fixed, bootstrap):
    idx = np.arange(len(choice))
    picked = progress[idx, choice]
    base = progress[:, fixed]
    ms = cost[choice]
    ratio = (picked.sum() / ms.sum()) / (base.sum() / (len(idx)*cost[fixed]))
    sampled = bootstrap @ np.column_stack([picked, ms, base, np.full(len(idx), cost[fixed])])
    a, b, c, d = sampled.T
    return dict(counts=np.bincount(choice, minlength=len(cost)).tolist(), ids=int(picked.sum()),
                ms=ms.sum(), ratio=ratio, interval=np.quantile(a*d/(b*c), [.025, .975]).tolist(),
                extra_ms_at_3pct=ms.mean()*(ratio/1.03 - 1))


def head_test(y, predictions, cost, cal_n, bootstrap):
    mu = 1 + predictions.sum(2)
    rate, _ = optimum(mu[:cal_n], cost)
    choice = (mu[cal_n:] - rate * cost).argmax(1)
    results = dict(cal_rate=rate)
    for i, key in enumerate(("lower", "upper")):
        progress = 1 + y[:, :, i]
        _, ideal = optimum(progress, cost)
        # Conservative envelopes also allow an uncertain FR32 reference.
        lo_ref, hi_ref = 1 + y[:, FR, :].sum(0) / len(choice)
        base = progress[:, FR].mean()
        scores = {}
        for label, selection in (("learned", choice), ("oracle", ideal)):
            metrics = trial(progress, cost, selection, FR, bootstrap)
            metrics["outer_ratio"] = metrics["ratio"] * base / (hi_ref if i == 0 else lo_ref)
            # Decompose the value of the small vocabulary after observing the result.
            ref = progress[selection == 2, FR]
            alt = progress[selection == 2, 2]
            metrics["spanish8_vs_fr32"] = dict(both_reject_first=int(((ref == alt) & (ref == 1)).sum()),
                                               same_nonzero_prefix=int(((ref == alt) & (ref > 1)).sum()),
                                               longer=int((alt > ref).sum()), shorter=int((alt < ref).sum()))
            scores[label] = metrics
        scores["fixed_ratios"] = (progress.mean(0) * cost[FR] / (cost * base)).tolist()
        scores["vs_fr32"] = {}
        for h, name in enumerate(HEADS):
            delta = progress[:, h] - progress[:, FR] * cost[h] / cost[FR]
            scores["vs_fr32"][name] = dict(more=int((delta > 0).sum()),
                                          same_progress=int((progress[:, h] == progress[:, FR]).sum()),
                                          chosen_wins=int(((delta > 0) & (choice == h)).sum()),
                                          chosen_losses=int(((delta < 0) & (choice == h)).sum()))
        results[key] = scores
    return results


def serial(accepted, predictions, cost_full, cal_n, bootstrap):
    """Fixed K4. Costs for L < 4 are scenarios, not measurements."""
    result = {}
    progress = 1 + np.minimum(accepted[:, None], np.arange(1, K+1))
    mu = 1 + predictions.cumsum(1)
    for slope in (0, 2, 5, 8, 10):
        cost = cost_full * (1 - slope / 100 * np.arange(K-1, -1, -1))
        fixed = (progress[:cal_n].mean(0) / cost).argmax()
        rate, _ = optimum(mu[:cal_n], cost)
        choice = (mu[cal_n:] - rate * cost).argmax(1)
        test = progress[cal_n:]
        metrics = trial(test, cost, choice, fixed, bootstrap)
        metrics["fixed_L"] = int(fixed + 1)
        metrics["ratio_to_full"] = metrics["ids"] / metrics["ms"] * cost_full / test[:, -1].mean()
        result[slope] = metrics
    return result


def allocate(survival, slots):
    order = sorted(((i, j) for i in range(len(survival)) for j in range(K)),
                   key=lambda ij: (-survival[ij], ij[1], ij[0]))
    return np.bincount([i for i, j in order[:slots]], minlength=len(survival))


def batched(groups, accepted, predictions, slots):
    blocks = []
    for first in range(0, 48, 8):
        members = [np.flatnonzero(groups == g) for g in range(first, first+8)]
        total = np.zeros(3, dtype=int)
        rotated = np.zeros(7, dtype=int)
        hist = np.zeros(K+1, dtype=int)
        for indices in zip(*members):
            idx = list(indices)
            L = allocate(predictions[idx], slots)
            n = accepted[idx]
            total += [8 + np.minimum(n, L).sum(), 8 + np.minimum(n, slots//8).sum(), 8 + n.sum()]
            # Post-hoc diagnostic. Same predicted lengths, seven wrong assignments.
            for shift in range(1, 8):
                rotated[shift-1] += 8 + np.minimum(n, np.roll(L, shift)).sum()
            hist += np.bincount(L, minlength=K+1)
        blocks.append(dict(rounds=min(map(len, members)), ids=total.tolist(), counts=hist.tolist(),
                           rotated_ids=rotated.tolist()))
    learned, uniform, full = np.sum([row["ids"] for row in blocks], axis=0)
    shuffled = np.sum([row["rotated_ids"] for row in blocks], axis=0)
    return dict(blocks=blocks, ratio=learned/uniform, ratio_to_full=learned/full,
                rotated_ratios=(shuffled/uniform).tolist(),
                required_time_reduction_at_3pct=1 - learned/(1.03*full))


def main():
    masks, rank = vocabularies()
    with tempfile.TemporaryDirectory() as tmp:
        train_ids, train_groups, train_y, train_x, train_total = examples("train", masks, rank, Path(tmp))
        dev_ids, dev_groups, dev_y, dev_x, dev_total = examples("cal", masks, rank, Path(tmp))
    assert len(set(train_ids + dev_ids)) == 320 and len(train_ids) == 256
    measures = calibrate(dev_ids[:16])
    cost = np.array([measures[name]["ms_per_cycle"] for name in HEADS])
    cal_n = int((dev_groups < 16).sum())
    groups = dev_groups[cal_n:] - 16
    assert np.array_equal(np.unique(groups), np.arange(48))
    out = dict(heads=HEADS, calibration=measures, splits={})
    for key, counts, labels in (("train", train_total, train_y), ("cost", dev_total[:16], dev_y[:cal_n]),
                                ("evaluation", dev_total[16:], dev_y[cal_n:])):
        out["splits"][key] = dict(prompts=len(counts), total=int(counts.sum()), included=len(labels),
                                  uncertain=(labels[..., 0] != labels[..., 1]).sum(0).tolist(),
                                  accepted=labels.sum(0).tolist())
    x = np.concatenate((train_x, dev_x))
    y = np.concatenate((train_y, dev_y))
    del train_x, dev_x
    pre, out["pre"] = train(x[:, :7+D], y, len(train_groups))
    post, out["post"] = train(x, y[:, FR:FR+1], len(train_groups))
    rng = np.random.default_rng(20261220)
    weights = rng.multinomial(48, np.full(48, 1/48), size=2000)
    bootstrap = weights[:, groups].astype(float)
    out["routing"] = head_test(dev_y[cal_n:], pre, cost, cal_n, bootstrap)
    out["length"] = {}
    for name, predictions in (("pre", pre[:, FR]), ("post", post[:, 0])):
        variants = {}
        for j, bound in enumerate(("lower", "upper")):
            accepted = dev_y[:, FR, j]
            stats = dict(serial=serial(accepted, predictions, cost[FR], cal_n, bootstrap))
            stats["batch"] = {slots: batched(groups, accepted[cal_n:], predictions[cal_n:], slots)
                              for slots in (16, 24)}
            variants[bound] = stats
            if np.array_equal(accepted, dev_y[:, FR, 1]):
                break
        out["length"][name] = variants
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
