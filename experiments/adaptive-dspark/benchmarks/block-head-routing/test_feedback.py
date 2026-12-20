"""Exhaustive small-vocabulary check of feedback bounds under shared ordering."""
from itertools import permutations, product

from feedback import accepted_bounds


def check():
    ids = range(3)
    orders = list(permutations(ids))
    heads = [{i for i in ids if mask & (1 << i)} for mask in range(1, 8)]
    cases = 0
    exact = 0
    for target in product(ids, repeat=2):
        # The second score order is conditional on the common first token.
        # Off-path second tokens can never increase the accepted length.
        for first, second in product(orders, repeat=2):
            checks = []
            for head in heads:
                pairs = []
                for ranking, truth in zip((first, second), target):
                    proposal = next(t for t in ranking if t in head)
                    pairs.append((proposal, truth))
                    if proposal != truth:
                        break
                checks.append((head, pairs, sum(p == t for p, t in pairs)))
            for (active, pairs, _), (alternative, _, length) in product(checks, repeat=2):
                lo, hi = accepted_bounds(active, alternative, pairs)
                assert lo <= length <= hi, (active, alternative, pairs, lo, hi, length)
                cases += 1
                exact += lo == hi
    # In a narrow vocabulary the target may have been absent from the outset.
    assert accepted_bounds({0}, {0, 1}, [(0, 1)]) == (0, 2)
    assert accepted_bounds({0, 1}, {0}, [(0, 0)], k=1) == (1, 1)
    print(f"{cases} checked, {exact} singleton intervals")


if __name__ == "__main__":
    check()
