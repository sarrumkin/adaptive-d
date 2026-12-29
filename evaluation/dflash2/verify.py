"""Audit DFlash2 traces before training. Debug streams never enter the timed panels."""
from collections import defaultdict

import numpy as np

from evaluation.engine import DRAFT, TARGET
from evaluation.traces import D, HEADS, K, LEXICAL, V, WIDTHS, read_trace, vocabulary_ids
from evaluation.verify import lexical_features, lexicon, tensor, unpack
from .design import STOCK

T = 16
LATTICE = np.dtype([("ids", "<i4", (K, T)), ("scores", "<f4", (K, T, T))])


def walk(ids, scores):
    """Select the successor of the actual previous proposal, starting from the anchor."""
    path, pred = [], 0
    for j in range(K):
        pred = int(np.argmax(scores[j, pred]))
        path.append(int(ids[j, pred]))
    return path


def cpu_scores(anchor, ids, unary, states, prev, nxt, hidden):
    """Reconstruct S(previous, current) independently from the Q8_0 row tables."""
    past = np.vstack([np.full(T, anchor), ids[:-1]])
    a = unpack(prev[past.ravel()]).reshape(K, T, -1)
    b = unpack(nxt[ids.ravel()]).reshape(K, T, -1)
    gate = states @ hidden.T
    return ((a * gate[:, None, :]) @ b.transpose(0, 2, 1)) + unary[:, None, :]


def audit_selector(work, base, teacher, features):
    from gguf import GGUFReader

    qwen = GGUFReader(str(work / "models" / TARGET))
    draft = GGUFReader(str(work / "models" / DRAFT["dflash2"]))
    output = tensor(qwen, "token_embd.weight")
    prev = tensor(draft, "selector_predecessor.weight")
    nxt = tensor(draft, "selector_successor.weight")
    hidden = unpack(tensor(draft, "selector_hidden.weight"))
    samples = np.concatenate([np.flatnonzero(teacher["request"] == j)[:n]
                              for j, n in enumerate((2, 3, 2, 3, 2), 1)])
    assert len(samples) == 12
    heads = vocabulary_ids(work)
    trace = np.fromfile(base.with_suffix(".lattice"), dtype=LATTICE).reshape(len(teacher), len(HEADS))
    logits = np.fromfile(base.with_suffix(".logits"), dtype="<f4").reshape(len(samples), K*sum(WIDTHS))
    prof = np.fromfile(base.with_suffix(".profile"), dtype="<i8").reshape(len(teacher), len(HEADS)+1, 3)
    assert np.isfinite(logits).all() and np.isfinite(trace["scores"]).all()
    prof = prof[teacher["request"] > 0]
    medians = np.median(prof[:, :-1], axis=0)
    target_read, same, switch = prof[:, -1].T
    checks = []
    for ii, i in enumerate(samples):
        states = features[i, LEXICAL+D:].reshape(K, D)
        anchor = int(teacher["anchor"][i])
        full = logits[ii, :K*V].reshape(K, V)
        start = 0
        for h, vocab in enumerate(heads):
            native = logits[ii, start:start+K*len(vocab)].reshape(K, len(vocab))
            start += K*len(vocab)
            ids, scores = trace[i, h]["ids"], trace[i, h]["scores"]
            assert np.isin(ids, vocab).all() and all(len(set(row)) == T for row in ids)
            # A shortlist must be chosen from this vocabulary, not intersected
            # with Full's top-k. Equal logits can yield different valid sets.
            reference = full[:, vocab]
            np.testing.assert_allclose(native, reference, rtol=2e-5, atol=2e-5)
            unary = np.take_along_axis(full, ids, axis=1)
            best = np.sort(np.partition(reference, -T, axis=1)[:, -T:], axis=1)
            np.testing.assert_allclose(np.sort(unary, axis=1), best, rtol=2e-5, atol=2e-5)
            cpu_unary = (unpack(output[ids.ravel()]).reshape(K, T, D) * states[:, None, :]).sum(axis=2)
            reconstructed = cpu_scores(anchor, ids, cpu_unary, states, prev, nxt, hidden)
            # Metal's mixed precision matrix products can differ from the
            # explicit float32 dot products. The final IDs must be identical.
            np.testing.assert_allclose(cpu_unary, unary, rtol=5e-3, atol=5e-2)
            np.testing.assert_allclose(reconstructed, scores, rtol=5e-3, atol=5e-2)
            metal = teacher["ids"][i, h].tolist()
            cpu = walk(ids, reconstructed)
            assert walk(ids, scores) == metal
            checks.append(dict(index=int(i), request=int(teacher["request"][i]), head=HEADS[h],
                               anchor=anchor, out_of_list=anchor not in vocab,
                               metal=metal, cpu=cpu, projection_delta=float(np.max(np.abs(native-reference))),
                               unary_delta=float(np.max(np.abs(cpu_unary-unary))),
                               pair_delta=float(np.max(np.abs(reconstructed-scores)))))
    return dict(cpu_checks=checks, cpu_ids=K*len(checks),
                cpu_mismatches=sum(a != b for r in checks for a, b in zip(r["cpu"], r["metal"])),
                top16_sets_verified=K*len(checks), pair_scores_verified=K*T*T*len(checks),
                debug_probe_us=dict(n=len(prof), read_target=float(np.median(target_read)),
                                    same=float(np.median(same)), switch=float(np.median(switch)),
                                    median_paired_delta=float(np.median(switch-same))),
                profile_median_us={h: dict(zip(("projection", "through_top16", "through_selector"), t.tolist()))
                                   for h, t in zip(HEADS, medians)})


def verify(work, out, rows, prompts):
    by = defaultdict(list)
    for r in rows:
        by[r["mode"]].append(r)

    def path(name):
        return out / (by[name][0]["tag"] + ".events")

    stock = read_trace(path(STOCK))
    full = read_trace(path("full"))
    teacher, features = read_trace(path("teacher"), True)
    host, host_features = read_trace(path("teacher-host"), True)
    for k in ("request", "pos", "anchor", "ids"):
        np.testing.assert_array_equal(host[k], teacher[k])
    for candidate in (teacher, full):
        for k in ("request", "pos", "anchor"):
            np.testing.assert_array_equal(stock[k], candidate[k])
        np.testing.assert_array_equal(stock["ids"][:, 0], candidate["ids"][:, 0])
    for name in ("teacher", "teacher-host", "full"):
        for given, ref in zip(by[name], by[STOCK], strict=True):
            assert all(given[k] == ref[k] for k in ("id", "tokens", "stop"))
    state = slice(LEXICAL, LEXICAL+D)
    target_delta = float(np.max(np.abs(host_features[:, state]-features[:, state])))
    np.testing.assert_allclose(host_features[:, state], features[:, state], atol=1e-5, rtol=1e-5)
    assert np.isfinite(features).all()
    assert (np.linalg.norm(features[:, LEXICAL:].reshape(-1, D), axis=1) > 0).all()
    lexical_delta, lex = [], lexicon(work)
    for i in np.flatnonzero(teacher["request"] > 0):
        e = teacher[i]
        j = e["request"] - 1
        prompt = prompts[j]["tokens"]
        start = e["pos"] - len(prompt)
        lexical = lexical_features(lex, prompt, by["teacher"][j]["tokens"][:start+1])
        np.testing.assert_allclose(lexical, features[i, :LEXICAL], atol=2e-5, rtol=2e-5)
        lexical_delta.append(float(np.max(np.abs(features[i, :LEXICAL]-lexical))))
    result = audit_selector(work, path("teacher"), teacher, features)
    result.update(all_rounds=len(teacher), nonwarm_rounds=len(lexical_delta), full_proposal_mismatches=0,
                  lexical_max_abs=max(lexical_delta), target_max_abs=target_delta)
    return result


def selection_errors(out, rows, *, archived_events=None):
    """Partition rejected known positions into missing top-16 and selector failures."""
    by = defaultdict(list)
    for row in rows:
        if row["split"] == "cal":
            by[row["tag"]].append(row)
    counts = np.zeros((len(HEADS), K, 3), dtype=np.int64)
    if archived_events is None:
        # The complete scores are diagnostic only. Retain the compact candidate
        # sets so every membership and selector decision can be checked offline.
        candidates_by_tag = {tag: np.memmap(out / (tag + ".lattice"), mode="r", dtype=LATTICE)
                             ["ids"].reshape(-1, len(HEADS), K, T).copy() for tag in by}
        np.savez_compressed(out / "top16.npz", **candidates_by_tag)
    else:
        with np.load(out / "top16.npz", allow_pickle=False) as data:
            assert set(data.files) == set(by)
            candidates_by_tag = {tag: data[tag] for tag in by}
    for tag, batch in by.items():
        events = read_trace(out / (tag + ".events")) if archived_events is None else archived_events[tag]
        trace = candidates_by_tag[tag]
        assert trace.shape == (len(events), len(HEADS), K, T) and trace.dtype == np.dtype("<i4")
        assert (np.diff(np.sort(trace, axis=-1), axis=-1) > 0).all()
        assert ((events["ids"][..., None] == trace).any(axis=-1)).all()
        for i in np.flatnonzero(events["request"] > 0):
            e = events[i]
            response = batch[e["request"] - 1]
            j = e["pos"] + 1 - response["timings"]["prompt_n"]
            for h in range(len(HEADS)):
                candidates = trace[i, h]
                for slot, token in enumerate(response["tokens"][j:j+K]):
                    match = token == e["ids"][h, slot]
                    inside = token in candidates[slot]
                    assert not match or inside
                    counts[h, slot] += [1, inside, match]
                    if not match:
                        break
    return {h: [dict(positions=int(n), in_top16=int(inside), chosen=int(hit),
                     missing=int(n-inside), selector_miss=int(inside-hit)) for n, inside, hit in mat]
            for h, mat in zip(HEADS, counts)}
