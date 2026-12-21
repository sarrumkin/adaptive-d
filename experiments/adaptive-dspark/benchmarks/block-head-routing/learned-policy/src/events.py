"""Convert aligned K4 teacher records to counterfactual labels and auditable features."""
from collections import Counter
import json
import sys
import time

import numpy as np

from common import STUDY, emit, read, sha, write
from controls import HEADS, load
from features import D, K, PHASES, Prefix, Confidence
from native import guard

ARCHIVE = "5e99ac8b-6249-49c5-8dde-31dd71067117"


def intervals(top, truth, masks):
    """Assume a common order of copied logits whenever the W1 input agrees.

    top: [N,4,16] full teacher ranking. truth: [N,4] continuation.
    Use known local rejections even beyond an unknown Markov transition to bound A.
    """
    assert top.shape == (*truth.shape, 16) and truth.shape[1] == K
    assert len(truth) > 0
    same = np.ones_like(truth, dtype=bool)
    same[:, 1:] = top[:, :-1, 0] == truth[:, :-1]
    result = []
    for mask in masks:
        kept = mask[top]
        first = np.take_along_axis(top, kept.argmax(-1)[..., None], axis=-1)[..., 0]
        ranked = same & kept.any(-1)
        available = mask[truth]
        yes = ranked & (first == truth)
        possible = available & (~ranked | yes)
        low = np.logical_and.accumulate(yes, axis=1).sum(1)
        high = np.logical_and.accumulate(possible, axis=1).sum(1)
        result.append(np.stack((low, high), axis=-1))
    y = np.stack(result, axis=1).astype("i1")
    assert (y[:, :, 0] <= y[:, :, 1]).all()
    assert (y[:, 0, 0] == y[:, 0, 1]).all()
    return y


def pilot_y(study, top, truth, masks):
    sys.path.insert(0, str(study.parent/"lfm-pilot"))
    from pilot import bounds
    return np.array([[bounds(t, v, masks[h]) for h in (0, 1, 4)]
                     for t, v in zip(top, truth, strict=True)], dtype="i1")


def anchor_rows(tokens, rows):
    pos = 0
    for start in range(0, len(rows), K):
        top = rows["top"][start:start+K]
        assert rows[start]["prev"] == tokens[pos]
        truth = tokens[pos+1:pos+K+1]
        accepted = 0
        while accepted < len(truth) and truth[accepted] == top[accepted, 0]:
            accepted += 1
        if len(tokens)-pos-1 >= K+1:
            yield start, pos, top, truth
        pos += 1+accepted


def audit_native(records, native, arrays):
    """Compare only at identical prompt IDs, anchor and four following target IDs."""
    index = {r["id"]: i for i, r in enumerate(records)}
    lookup = {(int(g), int(p)): j for j, (g, p) in enumerate(zip(
        arrays["group"], arrays["position"], strict=True))}
    assert len(lookup) == len(arrays["group"])
    stats = {h: Counter() for h in HEADS}
    misses = []
    for r in native:
        name = r["mode"]
        if name == "ar":
            continue
        h = HEADS.index(name)
        cell = stats[name]
        g = index[r["id"]]
        sample = records[g]
        assert sample["rendered_ids"] == r["prompt_ids"]
        cell["requests"] += 1
        if not r["valid_trace"]:
            cell["invalid_trace"] += 1
            continue
        pos = 0
        for a, k in r["native_cycles"]:
            cell["cycles"] += 1
            if (g, pos) in lookup and k == K:
                cell["shared_anchor_positions"] += 1
                end = pos+K+1
                if sample["tokens"][:end] == r["tokens"][:end]:
                    row = lookup[g, pos]
                    lo, hi = arrays["y"][row, h].tolist()
                    cell["checked"] += 1
                    cell["uncertain"] += int(lo != hi)
                    cell["different_lower"] += int(a != lo)
                    cell["outside_interval"] += int(not lo <= a <= hi)
                    if not lo <= a <= hi:
                        misses.append(dict(mode=name, id=r["id"], position=pos,
                                           native=a, bounds=[lo, hi]))
            pos += 1+a
    return dict(by_head=stats, discrepancies=misses)


def verify_maps(root, masks, calibration):
    """Read the actual d2t arrays of all four pruned Q8 models."""
    sys.path.insert(0, str(root/"experiments/drafter-pruning/model"))
    from calibration import setup
    from shortlist import GGUF
    _, _, paths = setup(root, calibration)
    for h, name in enumerate(HEADS):
        if name == "stock":
            continue
        model = GGUF(paths[name])
        item = model.by_name["d2t"]
        assert item["kind"] == 26 and item["dims"] == [int(masks[h].sum())]
        ids = np.fromfile(model.path, "<i4", count=item["dims"][0],
                          offset=model.data_start+item["offset"])
        assert np.array_equal(np.sort(ids), np.flatnonzero(masks[h]))


def original(root, key, cfg):
    if key == "archive":
        data = (root/STUDY).parents[2]/"dynaspec/data"
        return (root/"tmp/dynaspec-runs"/ARCHIVE, "train", data/"prepare/train.jsonl",
                read(data/"teacher/train-alignment.json"))
    folder = root/"tmp/vocab-k4"/cfg["traces"][key]
    return folder, key, folder/(key+"-prompts.jsonl"), read(folder/(key+"-audit.json"))


def pointwise(root, key, rows, data, prefix, pause):
    points = []
    summaries = []
    for g, row in enumerate(rows):
        if key == "archive":
            row.update(panel="chat", block=0, cap=64)
        ids = row["rendered_ids"]
        direct = key.startswith("direct_")
        assert ids[-3:] == [124901, 124902, 8] if direct else ids[-1] == 124901
        request = prefix.request(ids)
        begin, end = row["trace_start"], row["trace_end"]
        output = row["tokens"]
        phases = Counter()
        for start, pos, top, truth in anchor_rows(output, data[begin:end]):
            x, phase = prefix.build(request, output[:pos+1])
            phases[PHASES[phase]] += 1
            points.append((g, pos, begin+start, x, phase, top.copy(), truth))
        if direct:
            visible = output
        elif 124902 in output:
            visible = output[output.index(124902)+1:]
        else:
            visible = []
        text = prefix.tok.decode(visible, skip_special_tokens=True)
        before, fence, rest = text.partition(chr(96)*3)
        code = rest.partition(chr(96)*3)[0].partition("\n")[2]
        has_transition = bool(fence and any(t.isalpha() for t in before) and code.strip())
        summaries.append(dict(id=row["id"], panel=row["panel"], block=row["block"],
            has_transition=has_transition,
            cap=row["cap"], ids=len(output), stop=row["native_stop"], visible=bool(text.strip()),
            closed=124902 in output, fences=text.count(chr(96)*3), phases=phases,
            anchors=(end-begin)//K))
        pause()
    group, position, offset, lex, phase, top, truth = zip(*points)
    arrays = dict(group=np.asarray(group, "i4"), position=np.asarray(position, "i4"),
                  offset=np.asarray(offset, "i4"), lex=np.stack(lex), phase=np.asarray(phase, "i1"),
                  top=np.stack(top), truth=np.asarray(truth, "i4"))
    arrays["y"] = intervals(arrays["top"], arrays["truth"], prefix.masks)
    if key == "archive":
        old = pilot_y(root/STUDY, arrays["top"], arrays["truth"], prefix.masks)
        assert np.array_equal(old[..., 0], arrays["y"][:, [0, 1, 4], 0])
        assert (old[..., 1] >= arrays["y"][:, [0, 1, 4], 1]).all()
        expected = read((root/STUDY).parent/"lfm-pilot/summary.json")["splits"]["train"]
        assert len(old) == expected["included"] and old.sum(0).tolist() == expected["accepted"]
        arrays["pilot_y"] = old
    return arrays, summaries


def single(root, out, cfg, key, prefix, confidence, pause):
    from audit_alignment import audit
    from fit import traces
    directory, name, prompts, spec = original(root, key, cfg)
    path, source = directory/(name+".trace"), directory/(name+".jsonl")
    alignment = audit(prompts, source, path)
    assert all(v == spec[k] for k, v in alignment.items())
    data, rows = traces(path), load(source)
    arrays, summaries = pointwise(root, key, rows, data, prefix, pause)
    arrays["confidence"] = confidence(data, arrays["offset"], pause)
    y = arrays["y"]
    path_npz, path_meta = out/(key+".npz"), out/(key+".json")
    np.savez_compressed(path_npz, **arrays)
    write(path_meta, summaries)
    summary = dict(source=directory.name, sha256=sha(path_npz), metadata_sha256=sha(path_meta),
        alignment=alignment, n=len(y), accepted=y.sum(0).tolist(),
        uncertain=(y[..., 0] != y[..., 1]).sum(0).tolist(),
        phase_counts=np.bincount(arrays["phase"], minlength=len(PHASES)).tolist(),
        visible=sum(r["visible"] for r in summaries),
        fenced=sum(r["fences"] > 0 for r in summaries),
        full_fence=sum(r["fences"] >= 2 for r in summaries))
    if key == "cal":
        controls = out.parent/cfg["calibration"]
        assert sha(controls/"responses.jsonl") == read(controls/"summary.json")["responses_sha256"]
        result = audit_native(rows, load(controls/"responses.jsonl"), arrays)
        write(out/"audit-native.json", result)
        summary["native"] = result["by_head"]
        print("ALTERNATE HEAD AUDIT", json.dumps(result["by_head"]))
    return summary


def run(root, out, cfg):
    sys.path.insert(0, str((root/STUDY).parents[2]/"dynaspec/training"))
    from fit import DutyCycle
    guard(out)
    pace = DutyCycle()
    pace.target = cfg["active_fraction"]
    prefix = Prefix(root)
    confidence = Confidence(root)
    write(out/"schema.json", dict(heads=HEADS, phase=PHASES, lex=prefix.names, k=K, width=D,
        confidence=["logit_1", "hidden_component_2", "hidden_component_3"]))
    if "cal" in cfg["keys"]:
        verify_maps(root, prefix.masks, read(out.parent/cfg["calibration"]/"metadata.json")["stage"])
        prefix.export(out/"lexicon.npz", confidence, pace.tick)
        print("LOOKUP", sha(out/"lexicon.npz"))
    print("SUPPORTS", HEADS, prefix.masks.sum(1).tolist(), "columns", len(prefix.names))
    summary = {}
    for i, key in enumerate(cfg["keys"]):
        if i:
            guard(out)
            pace.last = time.perf_counter()
        s = single(root, out, cfg, key, prefix, confidence, pace.tick)
        summary[key] = s
        write(out/"summary.json", summary)
        print("LABELED", key, json.dumps(s))
        emit("labels", i+1, len(cfg["keys"]), "sources", anchors=sum(a["n"] for a in summary.values()))
        pace.tick(force=True)
    print("FINAL labels", json.dumps({k: dict(included=v["n"], visible=v["visible"],
          fenced=v["fenced"], uncertain=v["uncertain"], sha256=v["sha256"]) for k, v in summary.items()}))
