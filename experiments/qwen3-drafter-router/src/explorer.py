"""Build a self-contained, network-free reader of the measurements and responses."""
import argparse
import gzip
import json
from pathlib import Path

from audit import accepted_per_round, events_for, tag
from evidence import DATA, ROOT, read, rows_for
from fetch import sha

NAMES = {"ar": "Greedy AR", "dspark": "DSpark", "dflash2": "DFlash2", "eagle3": "EAGLE-3",
         "adaptive": "Роутер K4"}
FAMILY = {"translation": "Перевод", "qa": "Вопросы", "math": "Математика", "code": "Код"}
EXAMPLES = {
    "test": {"xquad-ru/57114e8d50c2381900b54a5f": "Верная фраза о КПД", "mgsm-ru/52": "Ошибка в расчёте времени"},
    "replication": {"mgsm-ru/114": "Два объяснения одного числа", "multiple-js/128": "Код на границе лимита"},
}


def title(mode):
    if mode in NAMES:
        return NAMES[mode]
    method, value = mode.split("-")
    if method == "fixed":
        return "Словарь " + f"{int(value):,}".replace(",", " ") + " K4"
    return NAMES[method] + " K" + value


def pack(inputs=None, split="test"):
    cfg = read(DATA / split / "stage.json")
    modes = cfg["modes"]
    directory = ROOT / "analysis" / ("replication" if split == "replication" else "")
    result = read(directory / "summary.json")
    evs = events_for(split)
    decoded = json.loads(gzip.decompress((directory / "decoded.json.gz").read_bytes()))
    quality = json.loads(gzip.decompress((directory / "scores.json.gz").read_bytes()))
    ranks = {k: 0 for k in modes}
    data, pool, cards = {}, {}, []
    for r in rows_for(split):
        mode, i, p = r["mode"], r["id"], r["rep"]
        text = decoded[mode][ranks[mode]]
        evaluation = quality[mode][ranks[mode]]
        assert all(evaluation[k] == r[k] for k in ("id", "block", "rep", "position", "stop"))
        ranks[mode] += 1
        entry = data.setdefault(i, {"id": i, "family": r["family"], "block": r["block"], "prompt_n":
                                   r["timings"]["prompt_n"], "passes": [{}, {}], "rounds": [[], []]})
        key = tuple(r["tokens"])
        if key not in pool:
            pool[key] = len(cards)
            cards.append([text, r["tokens"]])
        assert cards[pool[key]][0] == text
        t = r["timings"]
        entry["passes"][p][mode] = [pool[key], r["stop"], t["predicted_ms"], r["wall_s"],
                                     evaluation["scores"]]
        if mode != "adaptive":
            continue
        ev = evs[tag(r)]
        ev = ev[ev["request"] == r["position"] + 1]
        for n, e in zip(accepted_per_round(ev, r), ev):
            entry["rounds"][p].append([int(e["pos"] - t["prompt_n"]), int(e["chosen"]), int(n),
                                       *[round(float(x), 2) for x in e["score"]], int(e["decision_us"])])
    size = {"test": 120, "replication": 300}[split]
    assert len(data) == size and set(ranks.values()) == {2*size}
    fixed = result["primary"]["control"]
    prompts = {}
    if inputs:
        assert sha(inputs) == cfg["input_sha256"]
        prompts = {item["id"]: item["prompt"] for item in read(inputs)}
        assert list(prompts) == list(data)
    assert set(EXAMPLES[split]).issubset(data)
    return dict(modes={m: title(m) for m in modes}, families=FAMILY, fixed=fixed, cards=cards,
                examples=EXAMPLES[split],
                prompts=prompts, split=split, sha256=cfg["input_sha256"],
                panel=list(data.values()), metrics=result["methods"], comparison=result["comparison"][fixed],
                comparisons={"all": result["comparison"],
                             **{k: v["effects"] for k, v in result["subsets"].items()}},
                clusters=result.get("cluster_by_block"),
                splits={k: v["tps"] for k, v in result["subsets"].items()})


def panels(inputs=None):
    results = {"test": pack(inputs)}
    if (ROOT / "analysis/replication/summary.json").exists():
        extra = inputs.with_name("replication.json") if inputs else None
        results["replication"] = pack(extra, "replication")
        for key in ("modes", "fixed", "families"):
            assert results["test"][key] == results["replication"][key]
    return results


def write(payload, out):
    template = (ROOT / "report/explorer.template.html").read_text()
    assert template.count("__PAYLOAD__") == 1
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(template.replace("__PAYLOAD__", body.replace("<", "\\u003c").replace(">", "\\u003e")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "explorer.html")
    parser.add_argument("--inputs", type=Path, help="Include the locally restored prompts, for private use")
    args = parser.parse_args()
    if args.inputs and args.out.resolve() == ROOT / "explorer.html":
        parser.error("Choose a separate output path for the local version with prompts.")
    write(panels(args.inputs), args.out)
