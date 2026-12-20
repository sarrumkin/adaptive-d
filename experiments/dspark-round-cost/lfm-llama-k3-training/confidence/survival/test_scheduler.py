"""Small exact checks for greedy packed scheduling, including ties and empty tails."""
from itertools import product
from math import isclose

from scheduler import allocations, priorities, schedule


def check():
    assert all(isclose(p, q) for p, q in zip(priorities([.9, .7, .3]), [.9, .63, .189]))
    assert schedule([[.9, .7, .3]], {2: 10, 3: 11, 4: 15})[1] == (3,)
    assert schedule([[.9, .7, .3]], {4: 10})[1] == (4,)
    assert schedule([[1, 1], [1, 1]], {4: 1})[1] == (2, 2)
    assert schedule([[], [0]], {2: 1, 3: 1})[1] == (1, 1)
    count = 0
    curves = [priorities(c) for c in product([0., .5, 1.], repeat=3)]
    for pair in product(curves, repeat=2):
        for budget, lengths, score in allocations(pair, range(2, 9)):
            assert sum(lengths) == budget
            def objective(lens):
                return 2 + sum(sum(row[:n - 1]) for row, n in zip(pair, lens))
            best = max(objective(ns) for ns in product(range(1, 5), repeat=2) if sum(ns) == budget)
            assert score == objective(lengths) == best
            count += 1
    print(f"{count} allocations verified by exhaustive search")


if __name__ == "__main__":
    check()
