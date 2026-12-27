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


def title(mode):
    if mode in NAMES:
        return NAMES[mode]
    method, value = mode.split("-")
    if method == "fixed":
        return "Словарь " + f"{int(value):,}".replace(",", " ") + " K4"
    return NAMES[method] + " K" + value


def pack(inputs=None):
    modes = read(DATA / "test/stage.json")["modes"]
    result = read(ROOT / "analysis/summary.json")
    evs = events_for("test")
    decoded = json.loads(gzip.decompress((ROOT / "analysis/decoded.json.gz").read_bytes()))
    quality = json.loads(gzip.decompress((ROOT / "analysis/scores.json.gz").read_bytes()))
    ranks = {k: 0 for k in modes}
    data, pool, cards = {}, {}, []
    for r in rows_for("test"):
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
    assert len(data) == 120 and set(ranks.values()) == {240}
    fixed = result["primary"]["control"]
    prompts = {}
    if inputs:
        assert sha(inputs) == read(DATA / "test/stage.json")["input_sha256"]
        prompts = {item["id"]: item["prompt"] for item in read(inputs)}
        assert list(prompts) == list(data)
    return dict(modes={m: title(m) for m in modes}, families=FAMILY, fixed=fixed, cards=cards,
                prompts=prompts,
                panel=list(data.values()), metrics=result["methods"], comparison=result["comparison"][fixed],
                splits={k: v["tps"] for k, v in result["subsets"].items()})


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
    write(pack(args.inputs), args.out)
