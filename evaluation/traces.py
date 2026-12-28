"""Validate the Qwen DSpark audit stream before measuring or labelling any rounds."""
from pathlib import Path

import numpy as np

K, D, V = 4, 2048, 151_936
LEXICAL = 123
INPUT = LEXICAL + 4 * D
HEADS = ("full", "fr32", "russian", "python", "spanish")
WIDTHS = (V, 32_768, 8_192, 8_192, 8_192)
ROUTED = ("once", "round", "general", "specialists")
EVENT = np.dtype([
    ("request", "<i4"), ("pos", "<i4"), ("anchor", "<i4"), ("chosen", "<i4"),
    ("ids", "<i4", (5, K)), ("score", "<f4", 5), ("decision_us", "<f4"),
])
assert EVENT.itemsize == 120


def env_for(work, mode, events=None, weights=None, *, states=False, verification="l4"):
    """Build the runtime environment from a named method. No filenames encode task labels."""
    if mode in HEADS + ROUTED + ("teacher",):
        env = {"QROUTER_MODE": mode, "QROUTER_VERIFICATION": verification,
               "QROUTER_LIST": str(work / "vocabularies")}
        if mode in ROUTED:
            if weights is None or not weights.is_file():
                raise FileNotFoundError(f"{mode} needs trained Qwen weights")
            env["QROUTER_WEIGHTS"] = str(weights)
        if states:
            env["QROUTER_STATES"] = str(events.with_suffix(".f32"))
    elif mode == "dspark-4" and events is not None:
        env = {"QROUTER_AUDIT": "1"}
    else:
        return {}
    if events is not None:
        env["QROUTER_EVENTS"] = str(events)
    return env


def read_trace(path, with_states=False):
    path = Path(path)
    if path.stat().st_size % EVENT.itemsize:
        raise ValueError(f"Partial event in {path}")
    events = np.fromfile(path, dtype=EVENT)
    if not with_states:
        return events
    state = path.with_suffix(".f32")
    # Last D floats are for independent CPU verification only. The network never sees them.
    if state.stat().st_size != len(events) * (INPUT + D) * 4:
        raise ValueError(f"Truncated or misaligned state stream: {state}")
    return events, np.memmap(state, mode="r", dtype="<f4", shape=(len(events), INPUT + D))


def vocabulary_ids(work):
    ids = [np.arange(V, dtype=np.int32)]
    for name, width in zip(HEADS[1:], WIDTHS[1:]):
        seq = np.fromfile(work / "vocabularies" / f"{name}.i32", dtype="<i4")
        if len(seq) != width or len(np.unique(seq)) != width or seq.min() < 0 or seq.max() >= V:
            raise ValueError(f"Invalid token IDs for {name}")
        ids.append(seq)
    if len({frozenset(s.tolist()) for s in ids[2:]}) != 3:
        raise ValueError("The three 8K vocabularies must differ by token membership")
    return ids


def check_trace(events, mode, responses, vocabularies):
    """Match every decision to an anchor and a verified contiguous output prefix."""
    assert events.size and (np.diff(events["request"]) >= 0).all()
    assert events["request"].min() >= 0 and events["request"].max() < len(responses)
    choices = events["chosen"]
    if mode in ROUTED:
        start, end = {"general": (0, 2), "specialists": (2, 5)}.get(mode, (0, 5))
        assert np.all((choices >= start) & (choices < end))
        scores = events["score"][:, start:end]
        assert np.isfinite(scores).all()
        # Utilities are logged as float32 after the actual float64 comparison.
        assert (scores.max(1) == scores[np.arange(len(scores)), choices - start]).all()
    else:
        assert (choices == (HEADS.index(mode) if mode in HEADS else 0)).all()
    for h, vocab in enumerate(vocabularies):
        active = (choices == h) | (mode == "teacher")
        ids = events["ids"][active, h]
        assert (events["ids"][~active, h] == -1).all()
        assert np.all((ids >= 0) & (ids < V))
        if h:
            assert np.isin(ids, vocab).all()
    for rid, response in enumerate(responses):
        ev = events[events["request"] == rid]
        tokens, t = np.asarray(response["tokens"]), response["timings"]
        assert len(ev) == t.get("draft_rounds", 0), (rid, len(ev), t)
        if not len(ev):
            continue
        if mode == "once":
            assert (ev["chosen"] == ev["chosen"][0]).all()
            assert (ev["score"] == ev["score"][0]).all()
        idx = ev["pos"] - t["prompt_n"]
        assert idx[0] == 0 and (idx >= 0).all() and (idx < len(tokens)).all(), (rid, idx, t)
        assert np.array_equal(tokens[idx], ev["anchor"]), rid
        for i, step in enumerate(np.diff(idx)):
            assert 1 <= step <= K + 1
            accepted = ev["ids"][i, ev["chosen"][i], :step-1]
            assert np.array_equal(accepted, tokens[idx[i]+1:idx[i+1]]), (rid, i)
