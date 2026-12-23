"""Verify the paired BOS probe from ORX snapshots, server traces and saved outputs."""
import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import tarfile

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"


def verify_inputs(rows):
    """Optional independent check against the local tokenizer and GGUF metadata."""
    from tokenizers import Tokenizer
    pruning = HERE.parents[4] / "experiments/drafter-pruning"
    sys.path.insert(0, str(pruning / "model"))
    from shortlist import GGUF

    assets = pruning / "local-assets"
    vocab = assets / "tokenizer.json"
    assert digest(vocab.read_bytes()) == "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41"
    tok = Tokenizer.from_file(str(vocab))
    model = GGUF(assets / "models/LFM2.5-2.6B-Q8_0.gguf")
    assert model.metadata["tokenizer.ggml.bos_token_id"] == 124894
    assert model.metadata["tokenizer.chat_template"].startswith("{{- bos_token -}}")
    assert tok.id_to_token(124894) == "<|startoftext|>"
    for r in rows:
        start = "<|startoftext|>" if r["bos"] else ""
        chat = (start + "<|im_start|>user\n" + r["prompt"]
                + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n")
        assert tok.decode(r["ids"], skip_special_tokens=False) == chat
        ids = r["tokens"][:-1] if r["native_stop"] == "eos" else r["tokens"]
        assert tok.decode(ids, skip_special_tokens=False) == r["text"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def evidence():
    run, = [r for r in json.loads((HERE / "runs.json").read_bytes()) if r["stage"] == "inputs"]
    assert run["answered"] and run["status"] == "done"
    assert run["config"]["stage"] == "template_check"
    for field in ("snapshot", "log"):
        assert digest((HERE / run[field]).read_bytes()) == run[field + "_sha256"]
    with tarfile.open(HERE / run["snapshot"]) as src:
        code = src.extractfile("template_check.py").read()
        assert code == (HERE / "src/template_check.py").read_bytes()
        assert json.load(src.extractfile("stage.json")) == run["config"]
        assert (HERE / "protocol.md").read_bytes().startswith(src.extractfile("protocol.md").read())
    examples, = [ast.literal_eval(node.value) for node in ast.parse(code).body
                 if isinstance(node, ast.Assign) and node.targets[0].id == "EXAMPLES"]
    lines = (HERE / run["log"]).read_text().splitlines()
    meta = json.loads(lines[0].removeprefix("LFM vocabulary K4 "))
    assert meta["run"] == run["run_id"] and meta["commit"] == run["commit"]
    assert meta["stage"] == run["config"] and meta["threads"] == "1" and meta["nice"] == 15
    final, = [json.loads(v.removeprefix("FINAL inputs ")) for v in lines if v.startswith("FINAL inputs ")]
    raw = gzip.decompress((DATA / "answers.jsonl.gz").read_bytes())
    assert digest(raw) == final["sha256"]
    rows = list(map(json.loads, raw.splitlines()))
    order = [(m, i, b) for m in ("ar", "stock") for i in range(8) for b in (i % 2, 1 - i % 2)]
    assert [(r["mode"], r["i"], r["bos"]) for r in rows] == order
    for r in rows:
        t, ids, tokens = r["timings"], r["ids"], r["tokens"]
        assert (r["prompt"], r["gold"]) == examples[r["i"]]
        assert r["concurrent"] == r["submitted"] == 1
        assert t["prompt_n"] == len(ids) and t["cache_n"] == 0
        assert t["predicted_n"] == len(tokens) and 1 <= len(tokens) <= 96
        assert (r["native_stop"] == "eos") == (tokens[-1] in (124895, 124900))
        assert r["native_stop"] == "eos" or (r["native_stop"] == "limit" and len(tokens) == 96)
        assert ids[-3:] == [124901, 124902, 8]
        assert r["hit"] == (r["text"].rsplit("</think>", 1)[-1].strip() == r["gold"])
    return rows, final


def verify_server(mode, rows):
    raw = gzip.decompress((DATA / (mode + ".log.gz")).read_bytes())
    log = raw.decode(errors="replace")
    cmd = json.loads(log.splitlines()[0].removeprefix("COMMAND "))
    assert cmd[cmd.index("-np")+1] == "1" and "n_slots = 1" in log
    assert cmd[cmd.index("--spec-type")+1] == ("none" if mode == "ar" else "draft-dspark")
    if mode == "stock":
        assert cmd[cmd.index("--spec-draft-n-max")+1] == "4"
        assert "adding speculative implementation 'draft-dspark'" in log
        assert "n_max=4, n_min=0, p_min=0.00" in log
        assert sum(r["timings"]["draft_cycles"] for r in rows) > 0
    else:
        assert all(r["timings"]["draft_cycles"] == 0 for r in rows)
    # Match the native eval counters and skip exactly one warm-up in each process.
    native = re.findall(r"print_timing:.*?\|\s+eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens", log)
    assert len(native) == len(rows) + 1
    for (ms, n), r in zip(native[1:], rows, strict=True):
        assert int(n) == len(r["tokens"]) and abs(float(ms) - r["timings"]["predicted_ms"]) < .011
    return digest(raw)


def summarize(rows, final):
    by_key = {(r["mode"], r["i"], r["bos"]): r for r in rows}
    pairs = [(by_key["ar", i, b], by_key["stock", i, b]) for i in range(8) for b in (0, 1)]
    for a, b in pairs:
        assert a["ids"] == b["ids"]
    mismatch = {k: sum(a[k] != b[k] for a, b in pairs) for k in ("tokens", "native_stop")}
    assert final["different"] == sum((a["tokens"], a["native_stop"]) != (b["tokens"], b["native_stop"])
                                     for a, b in pairs)
    results = {}
    for mode in ("ar", "stock"):
        s = [r for r in rows if r["mode"] == mode]
        metrics = {"server_sha256": verify_server(mode, s)}
        for b in (0, 1):
            sample = [by_key[mode, i, b] for i in range(8)]
            counted = sum(len(r["tokens"]) - 1 for r in sample)
            ms = sum(r["timings"]["predicted_ms"] for r in sample)
            exact = [r["i"] for r in sample if r["hit"]]
            tps = 1000 * counted / ms
            assert final[mode + str(b)] == dict(hits=len(exact), decode_tps=tps)
            metrics["bos" if b else "original"] = dict(
                n=len(sample), hits=len(exact), exact_indices=exact, counted=counted,
                seconds=ms / 1000, decode_tps=tps, mean_request_s=statistics.mean(r["seconds"] for r in sample),
                capped=sum(r["native_stop"] == "limit" for r in sample))
        for i in range(8):
            plain, bos = (by_key[mode, i, b] for b in (0, 1))
            assert plain["ids"][0] == 124899 and [124894] + plain["ids"] == bos["ids"]
        before = set(metrics["original"]["exact_indices"])
        after = set(metrics["bos"]["exact_indices"])
        metrics.update(gained=sorted(after-before), lost=sorted(before-after), delta=len(after)-len(before))
        results[mode] = metrics
    return dict(modes=results, ar_stock_pairs=len(pairs), mismatches=mismatch,
                ar_threshold_met=results["ar"]["delta"] >= 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the published aggregates")
    parser.add_argument("--assets", action="store_true", help="Verify model BOS, prompt and answer strings")
    args = parser.parse_args()
    rows, final = evidence()
    if args.assets:
        verify_inputs(rows)
    result = summarize(rows, final)
    if args.check:
        assert json.loads((HERE / "summary.json").read_bytes()) == result
    print(json.dumps(result, indent=2))
