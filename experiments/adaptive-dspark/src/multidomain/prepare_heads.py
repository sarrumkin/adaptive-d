"""Reproduce the Spanish output vocabulary from UD train and pack the three frozen heads."""
from pathlib import Path
import gzip
import hashlib
import json
import shutil
import sys
import numpy as np
from tokenizers import Tokenizer
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
ROOT = DATA.parents[3]
BASE = ROOT / "experiments/drafter-pruning"
sys.path.insert(0,str(BASE/"model"))
from shortlist import GGUF, digest, export_one
def prepare():
    cache = ROOT/"tmp/multidomain-input"
    dest = cache/"heads"
    dest.mkdir(exist_ok=True)
    for index in (1,2):
        shutil.copyfile(ROOT/f"tmp/adaptive-free-heads/{index}.bin",dest/f"{index}.bin")
    corpus = cache/"es_gsd-ud-train.conllu"
    texts = [line[9:] for line in corpus.read_text().splitlines() if line.startswith("# text = ")]
    tok = Tokenizer.from_file(str(BASE/"local-assets/tokenizer.json"))
    freq = np.zeros(tok.get_vocab_size(),np.int64)
    for start in range(0,len(texts),256):
        for item in tok.encode_batch(texts[start:start+256],add_special_tokens=False):
            np.add.at(freq,item.ids,1)
    special = json.loads(gzip.decompress((DATA.parent/"data/head-ids.json.gz").read_bytes()))["ru"][:5]
    ids = (special+[i for i in np.argsort(-freq,kind="stable").tolist() if i not in special])[:8192]
    base = BASE/"local-assets/models"
    gguf = dest/"spanish.gguf"
    info = export_one(GGUF(base/"LFM2.5-2.6B-DSpark-Q8_0.gguf"),GGUF(base/"LFM2.5-2.6B-Q8_0.gguf"),ids,gguf)
    model = GGUF(gguf)
    with gguf.open("rb") as f, (dest/"3.bin").open("wb") as out:
        for name in ("markov_w2.weight","output.weight","d2t"):
            t=model.by_name[name];f.seek(model.data_start+t["offset"]);out.write(f.read(t["length"]))
    prior=json.loads((DATA.parent/"adaptive-generation/heads.json").read_bytes())
    for name in prior: assert digest(dest/f"{prior[name]['id']}.bin")==prior[name]["sha256"]
    prior["spanish"] = dict(id=3,sha256=digest(dest/"3.bin"),source_gguf_sha256=info["sha256"],bytes=(dest/"3.bin").stat().st_size,
        training_url=json.loads((DATA/"sources.json").read_bytes())[corpus.name]["url"],training_sha256=digest(corpus),
        sentences=len(texts),tokens=int(freq.sum()),rows=8192,copied_exact=info["all_copied_rows_exact"])
    print(json.dumps(prior,indent=2))
if __name__=="__main__": prepare()
