"""Per-round trace format shared by the audit, teacher, fixed and learned policies."""
from pathlib import Path
import numpy as np

K, D, V = 4, 2048, 151936
HEADS = (4096, 32768, V)
F = D*K + 16
EVENT = np.dtype([("request", "<i4"), ("pos", "<i4"), ("anchor", "<i4"), ("chosen", "<i4"),
                  ("ids", "<i4", (3, K)), ("score", "<f4", 3), ("decision_us", "<f4")])
assert EVENT.itemsize == 80


def env_for(work, cfg, out, tag, mode):
    if mode.startswith("fixed-") or mode in ("teacher", "adaptive"):
        env = {"QROUTER_MODE": mode.removeprefix("fixed-"),
               "QROUTER_LIST": str(work / "inputs/shortlist.i32")}
        if mode == "teacher" or (mode == "adaptive" and cfg["stage"] == "validate"):
            env["QROUTER_STATES"] = str(out / f"{tag}.f32")
            env["QROUTER_VALIDATE"] = "1"
        if mode == "adaptive":
            model = out / "router.bin" if cfg["stage"] == "validate" else work / "weights" / cfg["weights"]
            env["QROUTER_WEIGHTS"] = str(model)
    elif mode == "dspark-4" and cfg["stage"] == "verify":
        env = {"QROUTER_AUDIT": "1"}
    else:
        return {}
    env["QROUTER_EVENTS"] = str(out / f"{tag}.events")
    return env


def read_trace(path, with_states=False):
    path = Path(path)
    assert path.stat().st_size % EVENT.itemsize == 0
    events = np.fromfile(path, dtype=EVENT)
    if not with_states:
        return events
    state = path.with_suffix(".f32")
    assert state.stat().st_size == len(events)*D*K*4
    return events, np.memmap(state, mode="r", dtype="<f4", shape=(len(events), K*D))


def check_trace(events, mode, responses, shortlist):
    """Check ID spaces, accepted-prefix alignment, one-head execution and anchor positions."""
    assert events.size and np.all(np.diff(events["request"]) >= 0)
    assert events["request"].min() >= 0 and events["request"].max() < len(responses)
    assert np.all((events["chosen"] >= 0) & (events["chosen"] < 3))
    if mode != "adaptive":
        h = HEADS.index(int(mode[6:])) if mode.startswith("fixed-") else 2
        assert np.all(events["chosen"] == h)
    else:
        assert np.all(np.isfinite(events["score"])) and np.all(events["score"] > 0)
        assert np.all(events["score"].argmax(axis=1) == events["chosen"])
    for h, width in enumerate(HEADS):
        active = (events["chosen"] == h) | (mode == "teacher")
        ids = events["ids"][active, h]
        assert np.all(events["ids"][~active, h] == -1)
        assert np.all((ids >= 0) & (ids < V))
        if h < 2:
            assert np.isin(ids, shortlist[:width]).all()
    for rid, response in enumerate(responses):
        ev = events[events["request"] == rid]
        tokens, t = np.asarray(response["tokens"]), response["timings"]
        assert len(ev) == t.get("draft_rounds", 0), (rid, len(ev), t)
        if not len(ev):
            continue
        idx = ev["pos"] - t["prompt_n"]
        assert idx[0] == 0 and (idx >= 0).all() and (idx < len(tokens)).all(), (rid, idx, t)
        assert np.array_equal(tokens[idx], ev["anchor"]), rid
        for i, step in enumerate(np.diff(idx)):
            assert 1 <= step <= K + 1
            accepted = ev["ids"][i, ev["chosen"][i], :step-1]
            assert np.array_equal(accepted, tokens[idx[i]+1:idx[i+1]]), (rid, i)


def buckets(shortlist):
    band = np.full(V, 3, np.int32)
    band[shortlist] = 2
    band[shortlist[:4096]] = 1
    band[shortlist[:256]] = 0
    return band


def histogram(ids, band):
    ranks = band[ids]
    return np.concatenate([np.bincount(ranks[-n:], minlength=4) / min(len(ids), n)
                           for n in (1, 8, 32, len(ids))]).astype(np.float32)
