"""Independent NumPy reader and inference path for the native router binary."""
import numpy as np
from traces import F, D, K, buckets, histogram, read_trace


def unpack(path):
    with path.open("rb") as f:
        version, width_in, width, n_outputs = map(int, np.fromfile(f, "<i4", 4))
        assert version == 170401 and width_in == F and n_outputs == 3 and 0 < width <= 512

        def get(*shape):
            return np.fromfile(f, "<f4", int(np.prod(shape))).reshape(shape)
        arrays = (get(F), get(F), get(width, F), get(width), get(3, width), get(3), get(3))
        assert not f.read(1) and all(np.isfinite(a).all() for a in arrays) and min(arrays[-1]) > 0
    return arrays


def scores(params, features):
    mean, invsd, weights, bias, output, intercept, price = params
    z = ((features - mean) * invsd).clip(-6, 6)
    hidden = np.maximum(0, z @ weights.T + bias)
    length = (hidden @ output.T + intercept).clip(0, 4)
    return (1 + length) / price


def validate_native(work, out, prompts, rows, model):
    path = next(out.glob("p0-b00-adaptive-*.events"))
    ev, hidden = read_trace(path, True)
    idx = np.flatnonzero(ev["request"] > 0)
    rank = buckets(np.fromfile(work / "inputs/shortlist.i32", "<i4"))
    x = np.empty((len(idx), F), "f4")
    x[:, :K*D] = hidden[idx]
    for i, e in enumerate(ev[idx]):
        pos = e["request"] - 1
        prefix = (prompts[pos]["tokens"] + rows[pos]["tokens"])[:int(e["pos"]) + 1]
        assert prefix[-1] == e["anchor"]
        x[i, K*D:] = histogram(prefix, rank)
    actual = ev["score"][idx]
    expected = scores(unpack(model), x)
    delta = abs(expected - actual)
    bad = int((expected.argmax(1) != ev["chosen"][idx]).sum())
    report = dict(rounds=len(idx), choices_different=bad, max_abs_tps_delta=float(delta.max()),
                  chosen=np.bincount(ev["chosen"][idx], minlength=3).tolist())
    print("C++ vs NumPy", report)
    assert not bad
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-3)
    return report
