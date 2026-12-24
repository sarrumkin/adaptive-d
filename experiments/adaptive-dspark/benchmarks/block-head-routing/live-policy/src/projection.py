"""Same projection as learned-depth/src/depth_fit.py."""
import numpy as np
K=4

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
