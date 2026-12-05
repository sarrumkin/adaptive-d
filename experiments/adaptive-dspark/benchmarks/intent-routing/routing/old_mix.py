"""Freeze the original-mix test prompts before the headroom gate is known."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent/"actions/public.json"
sys.path.insert(0,str(HERE.parents[2]/"src/multidomain"))
from prepare_panel import draw


def source(r):
    family = r["cell"].split("-")[0]
    return ("HumanEval" if family=="MultiPL" else family,str(r["source_group"]))


def build():
    external=json.loads(PUBLIC.read_bytes())
    blocks=draw(fresh_prefix="heldout-routing-41205/",exclude_items=external)
    seen=set(map(source,external))
    for filename in ("panel.json","open-set/panel.json","confirmation/panel.json"):
        path=HERE.parents[1]/"multidomain"/filename
        for b in json.loads(path.read_bytes()):
            seen.update(source(r) for r in b["items"] if "source_group" in r)
    for block in blocks:
        block["items"].sort(key=lambda r:hashlib.sha256(("order|41205|"+r["id"]).encode()).digest())
    rows=[r for b in blocks for r in b["items"]]
    assert len(rows)==len(set(r["id"] for r in rows))==60 and len(blocks)==6
    assert len({r["cell"] for r in rows})==10
    assert set(Counter(r["cell"] for r in rows).values())=={6}
    assert not seen.intersection(map(source,rows))
    assert len({source(r) for r in rows})==24
    return blocks


if __name__=="__main__":
    path=HERE/"old-mix.json"
    path.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+"\n")
    print(hashlib.sha256(path.read_bytes()).hexdigest())
