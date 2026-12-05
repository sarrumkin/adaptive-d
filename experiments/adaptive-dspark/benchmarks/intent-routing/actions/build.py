"""Materialize disjoint source groups, action prompts, gold metadata and dataset digests."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = ("en", "ru", "es")
ACTIONS = ("code", "explain", "math", "translate", "other")
DATA = HERE.parents[1] / "multidomain"


def table(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(name, value):
    path = HERE / name
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    templates = defaultdict(list)
    for row in table("templates.tsv"):
        templates[row["split"], row["action"]].append(row)
    result = defaultdict(list)
    for number, topic in enumerate(table("topics.tsv")):
        split = topic["split"]
        for i, action in enumerate(ACTIONS):
            variants = templates[split, action]
            template = variants[(number + i) % len(variants)]
            prog = ("Python", "JavaScript")[number % 2] if action == "code" else "-"
            for lang in LANGS:
                directive = template[lang].format(lang=prog, expr="`" + topic["expression"] + "`")
                dest = dict(en="ru", ru="es", es="en")[lang] if action == "translate" else lang
                if template["format"] in ("number","code"):
                    dest = "-"
                result[split].append(dict(id=f"{topic['group']}/{action}/{lang}", group=topic["group"],
                    language=lang, action=action, output_language=dest, programming_language=prog,
                    format=template["format"], prompt=directive + "\n\n" + topic[lang]))
    result["boundary"] = [dict(row, group=row["id"]) for row in table("boundary.tsv")]
    sys.path.insert(0, str(HERE.parents[2] / "src/multidomain"))
    from prepare_panel import draw
    external = draw(fresh_prefix="action-screen-41205/")
    action = dict(HumanEval="code", MultiPL="code", FLORES="translate", XQuAD="other", MGSM="math")
    for block in external:
        for item in block["items"]:
            cell = item["cell"]
            family = cell.split("-")[0]
            text = item["prompt"]
            if family in ("MultiPL", "HumanEval"):
                lang = "ru" if text.startswith("Нужна") else "en"
                dest, program, fmt = "-", ("Python" if family == "HumanEval" else "JavaScript"), "code"
            elif family == "FLORES":
                lang = { "T":"en", "G":"en", "П":"ru", "Ü":"de" }.get(text[0],"es")
                if text.startswith(("Traduce","Traducción")): lang="es"
                dest, program, fmt = cell.rsplit("-",1)[1], "-", "prose"
            else:
                lang = cell.rsplit("-",1)[1]
                fmt = "number" if cell == "MGSM-ru" else "prose"
                dest, program = ("-" if fmt == "number" else lang), "-"
            result["public"].append(dict(id=item["id"], group=str(block["block"]), cell=cell,
                source_group=str(item["source_group"]), language=lang, output_language=dest,
                programming_language=program, format=fmt, action=action[family], prompt=text))
    sizes = dict(train=240, dev=60, test=180, boundary=24, public=60)
    assert {k:len(v) for k,v in result.items()} == sizes
    rows = sum(result.values(), [])
    assert len({r["id"] for r in rows}) == len({r["prompt"] for r in rows}) == len(rows)
    groups = []
    for split in ("train","dev","test"):
        bucket = result[split]
        assert set(Counter((r["language"],r["action"]) for r in bucket).values()) == {sizes[split] // 15}
        assert set(Counter(r["group"] for r in bucket).values()) == {15}
        groups.append({r["group"] for r in bucket})
    assert sum(map(len,groups)) == len(set.union(*groups)) == 32
    assert Counter(r['expected'] for r in result['boundary']) == dict(stock=12,gazeta=4,spanish=4,python=4)
    assert set(Counter(r["cell"] for r in result["public"]).values()) == {6}
    # The source of a translated task is its article, HumanEval number or MGSM number.
    def key(r):
        family = r["cell"].split("-")[0]
        return ("HumanEval" if family=="MultiPL" else family,str(r["source_group"]))
    used = set()
    for name in ("panel.json","confirmation/panel.json","open-set/panel.json"):
        for block in json.loads((DATA/name).read_bytes()):
            used.update(key(r) for r in block["items"] if "source_group" in r)
    assert not used.intersection(map(key,result["public"]))
    digests = {name:save(name+".json", result[name]) for name in sizes}
    save("manifest.json",dict(counts=sizes,sha256=digests,grouping="scenario; public translations share a block",
        source_sha256={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in
                       ("topics.tsv","templates.tsv","boundary.tsv","rules.py")},
        public_sources="../../multidomain/sources.json",public_selection="action-screen-41205/"))
    print(sizes, digests)


if __name__ == "__main__":
    build()
