"""Recompute paired decode throughput, exact outputs and acceptance from all 48 rows."""
import json
from pathlib import Path
import sys
import numpy as np
from benchmark import ORDERS

HERE = Path(__file__).resolve().parent
MODES = ("ar", "stock", "gazeta", "ru")

def read(path):
    return json.loads(path.read_bytes())

def analyze(raw, panel, russian, gazeta):
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    assert len(rows) == 48
    panel = panel["test"]
    rng = np.random.default_rng(20261203)
    sample = rng.integers(0, 12, size=(20000, 12))
    vocab = {"gazeta": set(gazeta["ids"]), "ru": set(russian)}
    shared = vocab["gazeta"] & vocab["ru"]
    shared_positions = 0
    bins = {m: [] for m in MODES}
    mismatches = {m: [] for m in MODES}
    for i, item in enumerate(panel):
        block = rows[4*i:4*i+4]
        assert [r["mode"] for r in block] == list(ORDERS[i % 4])
        ar = next(r for r in block if r["mode"] == "ar")
        content = ar["tokens"][:ar["content_tokens"]]
        shared_positions += sum(token in shared for token in content)
        for pos, r in enumerate(block):
            m, clock = r["mode"], r["timings"]
            ids = r["tokens"]
            assert r["index"] == i and r["line"] == item["line"] and r["position"] == pos
            assert len(item["ids"]) == r["prompt_length"] == clock["prompt_n"]
            assert r["submitted"] == r["concurrent"] == 1 and clock["cache_n"] == 0
            assert clock["predicted_n"] == len(ids) and 1 <= len(ids) <= 256
            assert r["native_stop"] in ("eos", "limit") and (ids[-1] in r["eos_ids"]) == (r["native_stop"] == "eos")
            assert r["native_stop"] == "eos" or len(ids) == 256
            assert clock["predicted_ms"] > 0 and r["seconds"] > 0
            if (ids, r["native_stop"]) != (ar["tokens"], ar["native_stop"]):
                mismatches[m].append(item["line"])
            bins[m].append([len(ids)-1, clock["predicted_ms"]/1000, r["seconds"], r["proposed"], r["accepted"],
                            sum(t in vocab[m] for t in content) if m in vocab else len(content), len(content),
                            int(r["native_stop"] == "eos")])
    metrics, per_article, bootstrap = {}, {}, {}
    for m in MODES:
        obs = np.array(bins[m])
        tokens, seconds, wall, proposed, accepted, covered, total, eos = obs.sum(axis=0)
        metrics[m] = dict(n=len(obs), counted_tokens=int(tokens), decode_s=seconds, decode_tps=tokens/seconds,
                          mean_client_s=wall/len(obs), proposed=int(proposed), accepted=int(accepted),
                          acceptance=(accepted/proposed if proposed else None), ar_mismatch_articles=mismatches[m],
                          eos=int(eos), length_limit=int(len(obs)-eos), covered_ar_positions=int(covered), ar_content_tokens=int(total))
        per_article[m] = obs[:, 0] / obs[:, 1]
        boot = obs[sample].sum(axis=1)
        bootstrap[m] = boot[:, 0] / boot[:, 1]
    comparisons = {}
    for a, b in (("ru","gazeta"), ("ru","stock"), ("gazeta","stock"), ("stock","ar")):
        interval = np.quantile(bootstrap[a] / bootstrap[b], [.025, .975]).tolist()
        comparisons[a + "/" + b] = dict(ratio=metrics[a]["decode_tps"]/metrics[b]["decode_tps"], interval95=interval,
                                         articles_faster=int(np.count_nonzero(per_article[a] > per_article[b])))
    return dict(modes=metrics, contrasts=comparisons, bootstrap_unit="article", draws=20000, seed=20261203,
                shared_ids=len(shared), shared_ar_positions=shared_positions)

if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv)>1 else HERE / "data/rows.jsonl"
    print(json.dumps(analyze(src, read(HERE / "inputs.json"), read(HERE.parent / "tatoeba-ru-ids.json"),
                             read(HERE.parents[2] / "data/export-vocabulary/freq-8192-ids.json")), indent=2))
