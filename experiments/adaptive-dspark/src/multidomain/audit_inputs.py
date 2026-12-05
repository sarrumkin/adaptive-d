"""Check normalized duplicates, source partitions and out-of-domain classifier decisions."""
import csv
import gzip
import json
from pathlib import Path
import re
import tarfile
import unicodedata
from router import CANDIDATES
from guarded import GuardedRouter,NEW_METHOD
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
ROOT=DATA.parents[3]
def norm(s):return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold()))
def audit():
    router=GuardedRouter(library=ROOT/"tmp/multidomain-input/langid.dylib")
    panel=[r for b in json.loads((DATA/"panel.json").read_bytes()) for r in b["items"]]
    fresh=[r for b in json.loads((DATA/"confirmation/panel.json").read_bytes()) for r in b["items"]]
    open_panel=[r for b in json.loads((DATA/"open-set/panel.json").read_bytes()) for r in b["items"]]
    families=("FLORES","XQuAD","MGSM","HumanEval","MultiPL-E")
    partitions={}
    for family in families:
        old={r["source_group"] for r in panel if r["cell"].startswith(family)}
        new={r["source_group"] for r in fresh if r["cell"].startswith(family)}
        third={r["source_group"] for r in open_panel if r["cell"].startswith(family)}
        assert not (old & new or old & third or new & third)
        partitions[family]=dict(primary_groups=len(old),confirmation_groups=len(new),open_groups=len(third),shared=0)
    with (DATA/"challenge.tsv").open() as f:challenge=[dict(expected=h,kind=k,prompt=s.replace("\\n","\n")) for h,k,s in csv.reader(f,delimiter="\t")]
    with (DATA/"validation.tsv").open() as f:validation=[dict(expected=h,kind=k,prompt=s.replace("\\n","\n")) for h,k,s in csv.reader(f,delimiter="\t")]
    train=[r[1] for r in csv.reader((DATA/"train.tsv").read_text().splitlines(),delimiter="\t")]
    cal=[i["prompt"] for b in json.loads((DATA/"calibration/panel.json").read_bytes()) for i in b["items"]]
    extra_dev=[r[1] for r in csv.reader((DATA/"open-set/development.tsv").read_text().splitlines(),delimiter="\t")]
    groups={k:{norm(t) for t in s} for k,s in dict(train=train,cal=cal,benchmark=[r["prompt"] for r in panel],challenge=[r["prompt"] for r in challenge],validation=[r["prompt"] for r in validation],confirmation=[r["prompt"] for r in fresh],open_development=extra_dev,open_test=[r["prompt"] for r in open_panel]).items()}
    assert all(not a&b for i,a in enumerate(groups.values()) for b in list(groups.values())[i+1:])
    for r in challenge+validation:r["outputs"]={m:router.predict(r["prompt"],m) for m in ("legacy",)+CANDIDATES+(NEW_METHOD,)}
    teacher=[json.loads(line)["text"] for line in (ROOT/"experiments/drafter-pruning/data/teacher.jsonl").read_text().splitlines()]
    ud=[s[9:] for s in (ROOT/"tmp/multidomain-input/es_gsd-ud-train.conllu").read_text().splitlines() if s.startswith("# text = ")]
    external=panel+fresh+open_panel
    chunks=[r["prompt"] for r in external]+[r["source_text"] for r in external if "source_text" in r]+[r["reference"] for r in external if r['cell'].startswith('FLORES')]
    # Tests exact normalized inclusion of the complete prompt/translation span, not single common words.
    head_text="\n".join(map(norm,teacher+ud))
    exact=[s for s in chunks if len(norm(s))>=35 and norm(s) in head_text]
    assert not exact
    return dict(unique_normalized={k:len(v) for k,v in groups.items()},external_source_groups=partitions,eligible_min_chars=35,head_text_exact_matches=exact,
                checked_against=dict(gazeta_teacher=len(teacher),spanish_ud=len(ud)),challenge=challenge,validation=validation)
if __name__=="__main__":print(json.dumps(audit(),ensure_ascii=False,indent=2))
