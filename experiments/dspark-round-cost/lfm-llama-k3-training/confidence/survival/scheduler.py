"""Reference allocator for greedy verification. A budget includes one anchor per request."""
from itertools import accumulate
from math import isfinite
from operator import mul


def priorities(confidence, combine=mul):
    if any(not 0 <= c <= 1 for c in confidence):
        raise ValueError("Expected conditional probabilities")
    return list(accumulate(confidence, combine))


def allocations(curves, budgets):
    """Produce all requested shapes after one ranking. Earlier positions win ties."""
    n = len(curves)
    if not n or any(not 0 <= p <= 1 or (j and p > curve[j - 1])
                    for curve in curves for j, p in enumerate(curve)):
        raise ValueError("Expected nonempty batch of decreasing survival curves")
    ranked = sorted((-p, j, i) for i, curve in enumerate(curves) for j, p in enumerate(curve))
    lengths = [1] * n
    value = n
    used = n
    for budget in sorted(set(budgets)):
        if not isinstance(budget, int) or not n <= budget <= n + len(ranked):
            raise ValueError("Budget outside useful packed lengths")
        while used < budget:
            neg_p, j, i = ranked[used - n]
            assert lengths[i] == 1 + j
            lengths[i] += 1
            used += 1
            value -= neg_p
        yield budget, tuple(lengths), value


def schedule(confidences, step_ms):
    """Maximize predicted progress per ms at supplied executable sizes, assuming no stop."""
    if not step_ms or any(not isfinite(t) or t <= 0 for t in step_ms.values()):
        raise ValueError("Provide positive step costs in ms")
    candidates = allocations([priorities(c) for c in confidences], step_ms)
    return max(candidates, key=lambda a: a[2] / step_ms[a[0]])
