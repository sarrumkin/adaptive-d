"""Reconstruct the lexicon features and proposal logits independently on CPU."""
import numpy as np

from .engine import DRAFT, TARGET
from .traces import D, HEADS, K, LEXICAL, V, read_trace, vocabulary_ids


def unpack(data):
    """Q8_0 row blocks contain one fp16 scale and 32 signed bytes."""
    blocks = np.ascontiguousarray(data).reshape(len(data), -1, 34)
    scale = np.ascontiguousarray(blocks[:, :, :2]).view("<f2").astype(np.float32)
    return (scale * blocks[:, :, 2:].view(np.int8)).reshape(len(data), -1)


def tensor(reader, name):
    t = next(t for t in reader.tensors if t.name == name)
    assert t.tensor_type.name == "Q8_0"
    return t.data


def lexicon(work):
    with (work / "vocabularies/lexicon.bin").open("rb") as stream:
        rank = np.fromfile(stream, "<f8", V)
        rows = np.fromfile(stream, "<f4", V * 17).reshape(V, 17)
        patterns = np.fromfile(stream, "S6", V)
        assert not stream.read(1)
    return rank, rows, patterns


def lexical_features(lex, prompt, answer):
    """Only tokens through the anchor are available. No teacher ID is used."""
    rank, rows, patterns = lex
    last, recent = answer[-1], answer[-16:]
    ranks, fr, es = rank[recent], rows[recent, 1], rows[recent, 4]
    means = [rows[seq].mean(0) for seq in
             (answer[-1:], answer[-4:], recent, answer[-64:], prompt, prompt[-32:])]
    repeated = []
    for n in (2, 3):
        repeated.append(any(answer[i:i+n] == answer[-n:] for i in range(len(answer)-n)))
    end = max((i + 1 for i, t in enumerate(answer) if t == 151668), default=0)
    direct = prompt[-4:] == [151667, 271, 151668, 271]
    fences = b"".join(patterns[t] for t in answer[end:]).count(b"```")
    phase = 0 if not direct and not end else (1 if not fences else 2 if fences % 2 else 3)
    head = [ranks[-1], ranks.mean(), len(answer) == 1, fr[-1], fr.mean(), es[-1], es.mean()]
    tail = [np.log(len(answer)), np.log(len(prompt)), last in prompt, last in answer[:-1],
            np.isin(recent, prompt).mean(), len(set(recent))/len(recent),
            ranks[-1] > np.log(32768), ranks.max(), *repeated, *np.eye(4)[phase]]
    return np.concatenate([head, *means, tail]).astype("<f4")


def verify(work, out, rows, prompts):
    from gguf import GGUFReader

    def trace(name, states=False):
        tag = next(r["tag"] for r in rows if r["mode"] == name)
        return read_trace(out / (tag + ".events"), states)

    stock = trace("dspark-4")
    full = trace("full")
    teacher, features = trace("teacher", True)
    host, host_features = trace("teacher-host", True)
    for key in ("request", "pos", "anchor", "ids"):
        np.testing.assert_array_equal(host[key], teacher[key])
    target_slice = slice(LEXICAL, LEXICAL + D)
    max_state_error = float(np.abs(features[:, target_slice] - host_features[:, target_slice]).max())
    np.testing.assert_allclose(features[:, target_slice], host_features[:, target_slice],
                               atol=1e-5, rtol=1e-5)
    print("host vs device target states maximum absolute error", max_state_error)
    for other in (full, teacher):
        for key in ("request", "pos", "anchor"):
            np.testing.assert_array_equal(stock[key], other[key])
        np.testing.assert_array_equal(stock["ids"][:, 0], other["ids"][:, 0])
    reference = {r["id"]: r for r in rows if r["mode"] == "dspark-4"}
    for r in rows:
        if r["mode"] in ("teacher", "teacher-host", "full"):
            assert all(r[k] == reference[r["id"]][k] for k in ("tokens", "stop"))
    assert any(r["timings"].get("draft_n", 0) > 0 for r in rows if r["mode"].startswith("ngram-"))
    inputs = {r["id"]: r["tokens"] for r in prompts}
    responses = [r for r in rows if r["mode"] == "teacher"]
    valid = np.flatnonzero(teacher["request"] > 0)
    lex = lexicon(work)
    errors = []
    assert len(valid) >= 12 and np.isfinite(features).all()
    for i in valid:
        e = teacher[i]
        answer = responses[e["request"] - 1]
        prompt = inputs[answer["id"]]
        index = e["pos"] - len(prompt)
        x = lexical_features(lex, prompt, answer["tokens"][:index+1])
        np.testing.assert_allclose(x, features[i, :LEXICAL], atol=2e-5, rtol=2e-5)
        errors.append(float(np.abs(x - features[i, :LEXICAL]).max()))
    states = features[:, LEXICAL:].reshape(-1, 1 + K, D)
    assert (np.linalg.norm(states[valid], axis=-1) > 0).all()
    target = GGUFReader(str(work / "models" / TARGET))
    draft = GGUFReader(str(work / "models" / DRAFT["dspark"]))
    output = tensor(target, "token_embd.weight")
    w1 = tensor(draft, "markov_w1.weight")
    w2 = tensor(draft, "markov_w2.weight")
    sample = valid[np.linspace(0, len(valid)-1, 12, dtype=int)]
    result = dict(nonwarm_rounds=len(valid), all_rounds=len(teacher), full_proposal_mismatches=0,
                  lexical_max_abs=max(errors), target_max_abs=max_state_error,
                  sampled_rows=sample.tolist(), cpu_checks=[])
    for h, ids in enumerate(vocabulary_ids(work)[1:], 1):
        proj, bias = unpack(output[ids]), unpack(w2[ids])
        for i in sample:
            token = int(teacher["anchor"][i])
            base = states[i, 1:] @ proj.T
            predicted, margins = [], []
            for slot in range(K):
                logits = base[slot] + bias @ unpack(w1[token:token+1])[0]
                token = int(ids[logits.argmax()])
                predicted.append(token)
                margins.append(float(logits.max() - np.partition(logits, -2)[-2]))
            gpu = teacher["ids"][i, h].tolist()
            result["cpu_checks"].append(dict(name=HEADS[h], index=int(i), cpu=predicted,
                                             metal=gpu, cpu_margins=margins))
    delta = sum(a != b for row in result["cpu_checks"] for a, b in zip(row["cpu"], row["metal"]))
    result.update(cpu_mismatches=delta, cpu_ids=K*len(result["cpu_checks"]))
    print("full vs stock exact proposal rounds", len(full), "CPU compact differences",
          delta, "/", result["cpu_ids"], "max lexical delta", max(errors))
    return result
