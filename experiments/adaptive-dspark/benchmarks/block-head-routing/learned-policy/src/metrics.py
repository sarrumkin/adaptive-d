"""Paired evidence on common K4 anchors. No generation, fitting or threshold search."""
import numpy as np

from controls import HEADS
from policy import N, optimum, price_vector

SEED = 20261220
RESAMPLES = 10_000


def counts(values, length=N):
    return np.bincount(values, minlength=length)


def grouped(index, values, n):
    return np.bincount(index, weights=values, minlength=n)


def interval(series):
    return np.quantile(series, [.025, .975]).tolist()


def weights(n):
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=RESAMPLES)


def bootstrap(block, left, right, draws):
    """Resample whole queue blocks, keeping requests, anchors and methods paired."""
    _, b = np.unique(block, return_inverse=True)
    n = draws.shape[1]
    assert b.max()+1 == n
    sums = np.column_stack([grouped(b, arr, n) for arr in (*left, *right)])
    a, b, c, d = (draws @ sums).T
    return interval(a*d/(b*c))


def progress(y, a):
    return 1+y[np.arange(len(y)), a, :].astype("i4")


def ratio(left, right):
    ids, ms = left
    ref_ids, ref_ms = right
    return float((ids.sum()*ref_ms.sum())/(ms.sum()*ref_ids.sum()))


def pair(y, cost, a, b, block, draws):
    assert len(a) == len(b) == len(block) == len(y)
    p, q = progress(y, a), progress(y, b)
    ms, ref_ms = cost[a], cost[b]
    rate = ratio((p[:, 0], ms), (q[:, 0], ref_ms))
    # Equal actions must share the same unknown outcome. The ratio is monotone
    # in the sum of those shared values, so its extrema occur at the endpoints.
    identical = a == b
    shared = p[identical].sum(0)
    left = p[~identical].sum(0)
    right = q[~identical].sum(0)
    multiplier = ref_ms.sum()/ms.sum()
    low = float(np.min((left[0]+shared)/(right[1]+shared))*multiplier)
    high = float(np.max((left[1]+shared)/(right[0]+shared))*multiplier)
    ci = bootstrap(block, (p[:, 0], ms), (q[:, 0], ref_ms), draws)
    return dict(ratio=rate, ci=ci, bounds=[low, high],
                tokens=int(p[:, 0].sum()), uncertain=int((p[:, 0] != p[:, 1]).sum()),
                ms=float(ms.sum()), counts=counts(a).tolist(),
                overhead_break_even_ms=float(ms.mean()*(rate-1)),
                overhead_three_pct_ms=float(ms.mean()*(rate/1.03-1)))


def oracle_by_prompt(mu, cost, g):
    """Optimize one head per request, charging for its true number of eligible anchors."""
    n = counts(g, g.max()+1)
    total = np.column_stack([grouped(g, column, len(n)) for column in mu.T])
    valid = n > 0
    mean = total[valid]/n[valid, None]
    rate = 0.
    for _ in range(100):
        a = (mean - rate*cost).argmax(1)
        chosen = np.zeros(len(n), "i4")
        chosen[valid] = a
        full = chosen[g]
        new = mu[np.arange(len(mu)), full].sum()/cost[full].sum()
        if abs(new-rate) < 1e-12:
            return full
        rate = new
    raise ArithmeticError("Per-request optimum did not converge")


def timing_scenarios(metrics, old):
    result = {k: price_vector(v) for k, v in metrics["cost"].items()}
    reference = old["calibration"]
    result["pilot"] = np.array([reference[k]["ms_per_cycle"] for k in (
        "stock", "fr32", "spanish8", "spanish8", "spanish8")])
    result["equal"] = np.full(N, result["all"][1])
    return result


def path_calibration(y, cost, live):
    """Compare fixed-head proxies to fixed-head timings on the OPEN calibration panel.

    All native paths here produced identical token IDs. Empirical overhead is
    either spread over every use of a head or attributed to shortened prefixes.
    No part of this calculation enters the policy.
    """
    a = y[:, :, 0].astype("i4")
    lost = np.maximum(0, a[:, :1]-a).sum(0)
    cycles = np.array([live[h]["cycles"] for h in HEADS])
    tps = np.array([live[h]["tps"] for h in HEADS])
    assert len({live[h]["decode_ids"] for h in HEADS}) == 1
    assert (lost[1:] > 0).all() and (cycles >= cycles[0]).all()
    extra = (cycles-cycles[0])/np.maximum(lost, 1)
    proxy = 1000*(1+a.mean(0))/cost
    return dict(n=len(a), measured_tps=tps.tolist(), replay_id_per_s=proxy.tolist(),
                replay_vs_measured=(proxy/tps).tolist(),
                effective_ms=(cost*proxy/tps).tolist(), cycles=cycles.tolist(),
                lost=lost.tolist(), extra_cycles_per_lost_id=extra.tolist())


def path_sensitivity(calibrated, y, cost, choice, block, draws):
    """Two diagnostics for the same decisions. Neither simulates a live adaptive path."""
    unit = np.ones(len(y))
    stock = unit*cost[0]
    chosen = progress(y, choice)[:, 0]
    base = 1+y[:, 0, 0].astype("i4")
    eff = np.array(calibrated["effective_ms"])
    extra = np.array(calibrated["extra_cycles_per_lost_id"])[choice]
    lost = np.maximum(0, base-chosen)
    repairs = cost[choice]*extra*lost
    def summary(left, right):
        return dict(ratio=ratio(left, right), ci=bootstrap(block, left, right, draws))
    budget = float((stock-cost[choice]).sum())
    return dict(uniform_by_head=summary((chosen, eff[choice]), (base, unit*eff[0])),
                by_shortfall=summary((unit, cost[choice]+repairs), (unit, stock)),
                lost_ids=int(lost.sum()), saved_ms_before_losses=budget,
                attributed_extra_ms=float(repairs.sum()),
                break_even_ms_per_lost_id=budget/float(lost.sum()) if lost.sum() else None)


def action_sets(part, panel, mu, chosen, policy, calibrated):
    """Mask alternatives, without refitting scores, costs, or lambda."""
    assert policy["heads"] == list(range(N))
    cost = np.asarray(policy["prices"])
    take = part.panel == panel
    y = part.y[take]
    block = part.block[take]
    draws = weights(len(np.unique(block)))
    scores = mu[take]-policy["lambda"]*cost
    full = chosen[take]
    assert np.array_equal(full, scores.argmax(1))
    stock = np.zeros(len(block), "i4")
    fr = np.ones(len(block), "i4")
    alternatives = {}
    for label, allowed in (("stock_fr32", [0, 1]), ("pruned", list(range(1, N)))):
        a = np.array(allowed)[scores[:, allowed].argmax(1)]
        low_value = 1+y[:, allowed, 0].astype("i4")
        optimal = np.array(allowed)[optimum(low_value, cost[allowed])[1]]
        alternatives[label] = dict(
            vs_stock=pair(y, cost, a, stock, block, draws),
            vs_fr32=pair(y, cost, a, fr, block, draws),
            vs_full=pair(y, cost, a, full, block, draws),
            oracle_vs_stock=pair(y, cost, optimal, stock, block, draws),
            path=path_sensitivity(calibrated, y, cost, a, block, draws))
    return alternatives, path_sensitivity(calibrated, y, cost, full, block, draws)


def joint_uncertainty(metrics, y, choice, fixed, block, draws):
    """Resample calibration blocks separately from test blocks, fixing decisions."""
    prices = []
    rng = np.random.default_rng(SEED+1)
    calibration = rng.multinomial(6, np.full(6, 1/6), size=len(draws))
    for head in (("stock",), ("fr32",), HEADS[2:]):
        sums = []
        for i in range(6):
            arm = metrics["metrics"][f"block_{i}"]
            sums.append([sum(arm[h][k] for h in head) for k in ("decode_ms", "cycles")])
        ms, cycles = (calibration @ np.array(sums)).T
        prices.append(ms/cycles)
    prices = np.column_stack([prices[i] for i in (0, 1, 2, 2, 2)])
    _, b = np.unique(block, return_inverse=True)
    n = b.max()+1
    def sampled(a):
        sums = np.column_stack([grouped(b, a == j, n) for j in range(N)])
        actual = grouped(b, progress(y, a)[:, 0], n)
        return (draws @ actual)/np.sum((draws @ sums)*prices, axis=1)
    return interval(sampled(choice)/sampled(fixed))


def auc(labels, scores):
    """Probability a random costly miss ranks above a random safe choice, half for ties."""
    n = int(labels.sum())
    if n == 0 or n == len(labels):
        return None
    order = np.argsort(scores)
    values = scores[order]
    _, first, freq = np.unique(values, return_index=True, return_counts=True)
    ranks = np.repeat(first+(freq+1)/2, freq)
    return float((ranks[labels[order]].sum()-n*(n+1)/2)/(n*(len(labels)-n)))


def risk_auc(y, mu):
    if mu.shape[1] != N:
        return {}
    result = {}
    for h in range(2, N):
        exact = (y[:, h, 0] == y[:, h, 1]) & (y[:, 1, 0] == y[:, 1, 1])
        loss = y[exact, 1, 0] > y[exact, h, 0]
        result[HEADS[h]] = dict(n=len(loss), shorter=int(loss.sum()),
                                auc=auc(loss, mu[exact, 1]-mu[exact, h]))
    return result


def attributions(y, cost, choice, fixed):
    ref = 1+y[:, fixed, 0].astype("i4")
    rate = ref.mean()/cost[fixed]
    result = {}
    for i, head in enumerate(HEADS):
        mask = choice == i
        p = 1+y[mask, i, 0].astype("i4")
        d = p-ref[mask]
        value = d-rate*(cost[i]-cost[fixed])
        result[head] = dict(n=len(p), longer=int((d > 0).sum()), shorter=int((d < 0).sum()),
            equal_positive=int(((d == 0) & (p > 1)).sum()), both_zero=int(((d == 0) & (p == 1)).sum()),
            tokens_lost=int(-d[d < 0].sum()), tokens_gained=int(d[d > 0].sum()),
            net_equivalent_tokens=float(value.sum()),
            benefit=float(value[value > 0].sum()), harm=float(-value[value < 0].sum()))
    return result


def first_action_and_shuffle(g, a, mu, cost):
    """Use first choice throughout. Separately compute mean under within-request shuffling."""
    _, ix, inv = np.unique(g, return_index=True, return_inverse=True)
    freq = counts(inv, len(ix))
    first = a[ix[inv]]
    totals = np.column_stack([grouped(inv, col, len(ix)) for col in mu.T])
    selected = np.column_stack([grouped(inv, a == i, len(ix)) for i in range(N)])
    shuffled = float(np.sum(totals*selected/freq[:, None]))
    return first, shuffled/cost[a].sum()


def subset(y, a, cost, fixed, g):
    pick = progress(y, a)[:, 0]
    ref = (1+y[:, fixed, 0]).astype("i4")
    ms = cost[a].sum()
    return dict(anchors=len(y), requests=len(set(g.tolist())), counts=counts(a).tolist(),
                ids=int(pick.sum()), ref_ids=int(ref.sum()), ms=float(ms),
                ratio=float(pick.sum()*len(y)*cost[fixed]/(ms*ref.sum())))


def report(part, panel, actions, predictions, selected, metrics, scenarios, other_fixed=None):
    """One independent panel. Public and mixed share source tasks, never pool them."""
    use = part.panel == panel
    cost = scenarios["all"]
    g, y, block = part.group[use], part.y[use], part.block[use]
    selected_actions = actions[selected][use]
    fixed = HEADS.index(metrics["winners"]["public"])
    per_panel = HEADS.index(metrics["winners"][panel])
    const = lambda h: np.full(len(g), h, dtype=int)
    reference = const(fixed)
    mu = 1+y[:, :, 0].astype("i4")
    draws = weights(len(np.unique(block)))
    def against(a, b=reference):
        return pair(y, cost, a, b, block, draws)
    comparisons = {}
    for label, assignment in actions.items():
        comparisons[label] = against(assignment[use])
        comparisons[label]["risk"] = risk_auc(y, predictions[label][use])
    constants = {h: against(const(i)) for i, h in enumerate(HEADS)}
    best_after = int((mu.mean(0)/cost).argmax())
    lower_oracle = optimum(mu, cost)[1]
    upper_rate = optimum(1+y[:, :, 1], cost)[0]
    oracle = against(lower_oracle)
    oracle["bounds"][1] = float(upper_rate*cost[fixed]/mu[:, fixed].mean())
    per_prompt = oracle_by_prompt(mu, cost, g)
    first, shuffled = first_action_and_shuffle(g, selected_actions, mu, cost)
    p = progress(y, selected_actions)[:, 0]
    ref = mu[:, fixed]
    ms = cost[selected_actions]
    ref_ms = np.full(len(y), cost[fixed])
    switches = (g[1:] == g[:-1]) & (selected_actions[1:] != selected_actions[:-1])
    trans = np.zeros((N, N), dtype=int)
    np.add.at(trans, (selected_actions[:-1][switches], selected_actions[1:][switches]), 1)
    main = comparisons[selected]
    extra_ms = main["overhead_break_even_ms"]*len(g)
    headroom = oracle["ratio"]-1
    switch_n = int(switches.sum())
    by_task = np.array([row["id"].split("/")[0] if panel == "public" else
                        row["id"].rsplit("/", 1)[-1] if panel == "mixed" else "chat"
                        for row in part.prompts])[g]
    def by_category(labels):
        return {str(k): subset(y[labels == k], selected_actions[labels == k], cost, fixed, g[labels == k])
                for k in np.unique(labels)}
    entries = [r for r in part.prompts if r["panel"] == panel]
    effects = dict(by_task=by_category(by_task), by_block=by_category(block),
                   by_phase=by_category(part.data["phase"][use]))
    details = {}
    for name, price in scenarios.items():
        details[name] = dict(ratio=ratio((p, price[selected_actions]), (ref, price[reference])),
            best_fixed=HEADS[int((mu.mean(0)/price).argmax())],
            vs_best_fixed=float((p.sum()/price[selected_actions].sum())/(mu.mean(0)/price).max()))
    return dict(prompts=len(entries), usable_prompts=len(set(g.tolist())), eligible=len(g),
        total=sum(r["anchors"] for r in entries), visible=sum(r["visible"] for r in entries),
        fences=sum(r["fences"] >= 1 for r in entries), complete_fences=sum(r["fences"] >= 2 for r in entries),
        uncertain=(y[..., 0] != y[..., 1]).sum(0).tolist(),
        fixed=HEADS[fixed], per_panel_fixed=HEADS[per_panel],
        secondary_fixed=HEADS[other_fixed] if other_fixed is not None else None,
        best_fixed_after=HEADS[best_after], selected=selected, fixed_results=constants,
        models=comparisons, oracle=oracle, oracle_per_prompt=against(per_prompt),
        first=against(first), vs_first=against(selected_actions, first),
        vs_model={k: against(selected_actions, a[use]) for k, a in actions.items() if k != selected},
        vs_panel_fixed=against(selected_actions, const(per_panel)),
        vs_secondary_fixed=against(selected_actions, const(other_fixed)) if other_fixed is not None else None,
        vs_best_fixed_after=against(selected_actions, const(best_after)),
        shuffled_ratio=shuffled/(ref.sum()/ref_ms.sum()),
        share_of_headroom=float((main["ratio"]-1)/headroom) if headroom > 1e-9 else None,
        switches=switch_n, transition_matrix=trans.tolist(),
        extra_ms_per_switch=extra_ms/switch_n if switch_n else None,
        different_first=int((first != selected_actions).sum()),
        attribution=attributions(y, cost, selected_actions, fixed),
        oracle_attribution=attributions(y, cost, lower_oracle, fixed), sensitivity=details,
        joint_ci=joint_uncertainty(metrics, y, selected_actions, reference, block, draws), **effects)


def crossing(part, actions, prices, fixed):
    """First observed prose-to-code change per RU/ES mixed answer.

    Hold the final pre-fence action constant for a local control. Score up to
    three common teacher anchors starting where the fence is already known.
    """
    eligible = 0
    before, after, repeated, immediate, within = [], [], [], [], []
    details = []
    phase = part.data["phase"]
    for i, record in enumerate(part.prompts):
        if record["panel"] != "mixed" or record["id"].endswith("/py"):
            continue
        if not record["has_transition"]:
            continue
        eligible += 1
        loc = np.flatnonzero(part.group == i)
        change = np.flatnonzero((phase[loc[:-1]] == 1) & (phase[loc[1:]] == 2))
        if not len(change):
            continue
        left = int(change[0])
        last = loc[left]
        window = []
        for j in loc[left+1:left+4]:
            if phase[j] != 2:
                break
            window.append(j)
        before.append(last)
        after.extend(window)
        repeated.extend([actions[last]]*len(window))
        immediate.append(actions[window[0]] != actions[last])
        within.append(any(actions[j] != actions[last] for j in window))
        details.append(dict(id=record["id"], block=record["block"],
            first_code_anchor=int(part.data["position"][window[0]]), previous=HEADS[actions[last]],
            after=[HEADS[actions[j]] for j in window]))
    summary = dict(real_transitions=eligible, matched=len(before), details=details)
    if after:
        a = actions[after]
        y = part.y[after]
        keep = np.asarray(repeated, dtype=int)
        b = np.full(len(a), fixed, dtype=int)
        learned = progress(y, a)[:, 0], prices[a]
        summary.update(code_anchors=len(a), immediately_changed=int(sum(immediate)),
            changed_within_three=int(sum(within)), before_counts=counts(actions[before]).tolist(),
            first_counts=counts(np.array([HEADS.index(r["after"][0]) for r in details])).tolist(),
            after_counts=counts(a).tolist(), first_code_ids=int(learned[0].sum()),
            retained_ids=int(progress(y, keep)[:, 0].sum()),
            ratio_vs_keep=ratio(learned, (progress(y, keep)[:, 0], prices[keep])),
            ratio_vs_fixed=ratio(learned, (progress(y, b)[:, 0], prices[b])))
    return summary


def examples(part, panel, actions, mu, prices, fixed):
    """Select exact, distinct-action examples by utility gain, with deterministic ties."""
    take = part.panel == panel
    rate = (1+part.y[take, fixed, 0]).mean()/prices[fixed]
    y = part.y
    selected = progress(y, actions)
    ref = 1+y[:, fixed, :].astype("i4")
    exact = (selected[:, 0] == selected[:, 1]) & (ref[:, 0] == ref[:, 1])
    delta = selected[:, 0]-ref[:, 0]
    value = delta-rate*(prices[actions]-prices[fixed])
    result = {}
    groups = {"saved": (delta == 0) & (value > 0),
              "longer": (delta > 0) & (value > 0), "mistake": value < 0}
    for key, suitable in groups.items():
        indexes = np.flatnonzero(take & exact & suitable & (actions != fixed))
        if not len(indexes):
            continue
        direction = -1 if key == "mistake" else 1
        # Prefer examples with a positive accepted prefix when lengths tie.
        best = max(indexes, key=lambda j: (direction*value[j], selected[j, 0], -j))
        info = part.prompts[part.group[best]]
        h = actions[best]
        result[key] = dict(row=int(best), id=info["id"], block=info["block"],
            position=int(part.data["position"][best]), head=HEADS[h],
            actual_accepted=int(selected[best, 0]-1), fixed_accepted=int(ref[best, 0]-1),
            expected_ids=float(mu[best, h]), fixed_expected_ids=float(mu[best, fixed]),
            delta_ms=float(prices[h]-prices[fixed]), equivalent_ids=float(value[best]),
            target=part.data["truth"][best].tolist(),
            teacher_first=part.data["top"][best, :, 0].tolist())
    return result
