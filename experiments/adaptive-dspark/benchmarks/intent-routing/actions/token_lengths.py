"""Audit the shortlist encoder's 128-token input window, including training examples."""
import argparse
import hashlib
import json
from pathlib import Path
import tokenizers

HERE=Path(__file__).resolve().parent
REVISION="e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


def audit(snapshot):
    manifest=json.loads((HERE/"manifest.json").read_bytes())
    tokenizer_file=snapshot/"tokenizer.json"
    assert snapshot.name==REVISION
    tokenizer=tokenizers.Tokenizer.from_file(str(tokenizer_file))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    splits={}
    for split, expected in manifest["sha256"].items():
        path=HERE/(split+".json")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        panel=json.loads(path.read_bytes())
        lengths={r["id"]:len(tokenizer.encode(r["prompt"],add_special_tokens=True).ids) for r in panel}
        by_label={}
        for label in sorted({r["action"] for r in panel}):
            values=[lengths[r["id"]] for r in panel if r["action"]==label]
            by_label[label]=dict(n=len(values),over_128=sum(n>128 for n in values))
        splits[split]=dict(n=len(lengths),maximum=max(lengths.values()),by_action=by_label,
                           over_128={uid:n for uid,n in lengths.items() if n>128})
    return dict(model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                revision=REVISION,tokenizer_sha256=hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
                tokenizers=tokenizers.__version__,cap=128,includes_special_tokens=True,splits=splits)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path)
    result=audit(p.parse_args().snapshot)
    print(json.dumps(result,ensure_ascii=False,indent=2))
