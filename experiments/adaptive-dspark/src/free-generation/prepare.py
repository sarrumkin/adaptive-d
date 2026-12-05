"""Fit frozen output vocabularies and sample the test bank without target outputs."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tokenize
import numpy as np
from tokenizers import Tokenizer
from code_tasks import TASKS

DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "free-generation"
ROOT = DATA.parents[3]
BASE = ROOT / "experiments/drafter-pruning"
CACHE = ROOT / "tmp/open-generation-input"
sys.path.insert(0, str(BASE / "model"))
sys.path.insert(0, str(BASE / "transfer-audit/language"))
from shortlist import GGUF, digest, export_one, tokenizer_check
from check_language import parallel_sample, encoded

ARCHIVE = "Python-3.13.0.tar.xz"
SHA = "086de5882e3cb310d4dca48457522e2e48018ecd43da9cdf827f6a0759efb07d"
SEED = "free-generation-dspark-v1/"

def save(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")

def rank(key):
    return hashlib.sha256((SEED+key).encode()).digest()

def prompt(body):
    return "<|startoftext|><|im_start|>user\n"+body+"<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n"

def sample(tokenizer):
    questions=list(csv.DictReader((DATA/"questions.tsv").open(),delimiter="\t"))
    groups=sorted({q["family"] for q in questions})
    code_groups=sorted(TASKS, key=lambda g:rank("code-family/"+g))
    assert len(groups)==len(code_groups)==7
    blocks=[]
    for i,(family,code_family) in enumerate(zip(groups,code_groups,strict=True)):
        selected=sorted((q for q in questions if q["family"]==family),key=lambda q:rank(q["id"]))[:2]
        items=[]
        for q in selected:
            for lang,text in (("ru","Ответь по-русски в 3–4 предложениях.\n\n"+q["russian"]),
                              ("en","Answer in English in 3–4 sentences.\n\n"+q["english"])):
                items.append(dict(id=q["id"],family=family,task=lang,text=prompt(text)))
        selected_code=sorted(TASKS[code_family],key=lambda t:rank(t[0]))[:2]
        for sig,spec,cases in selected_code:
            name=sig.split("(")[0]
            text=prompt("Write the Python function "+sig+". "+spec+" Use Python built-ins only. Return only the function definition, without Markdown or explanation.")
            assert len(cases)==5 and all(len(args)==len(sig.split('(')[1][:-1].split(',')) for args,_ in cases)
            items.append(dict(id=name,family=code_family,task="python",text=text,cases=cases))
        items.sort(key=lambda r:rank("order/"+r["id"]+"/"+r["task"]))
        for r in items:r["ids"]=tokenizer.encode(r["text"],add_special_tokens=False).ids
        blocks.append(dict(block=i,items=items))
    return blocks

def file_sources():
    paths=[]; codes=[]
    with tarfile.open(CACHE/ARCHIVE) as ar:
        for m in sorted(ar.getmembers(),key=lambda m:m.name):
            p=PurePosixPath(m.name)
            if not m.isfile() or p.parts[:2]!=("Python-3.13.0","Lib") or p.suffix!=".py":continue
            if len(p.parts)!=3 and p.parts[2] not in ("collections","json","re","tomllib"):continue
            if any(part in ("test","tests") for part in p.parts):continue
            raw=ar.extractfile(m).read()
            encoding,_=tokenize.detect_encoding(io.BytesIO(raw).readline)
            paths.append({"path":m.name,"sha256":hashlib.sha256(raw).hexdigest()})
            codes.append(raw.decode(encoding))
    assert len(paths)>100
    return paths,codes

def main():
    assert digest(CACHE/ARCHIVE)==SHA
    tokpath=BASE/"local-assets/tokenizer.json"
    tok=Tokenizer.from_file(str(tokpath))
    save(DATA/"inputs.json",sample(tok))
    paths,corpus=file_sources()
    archive=BASE/"local-assets/Tatoeba/en-ru.txt.zip"
    pairs,_,_=parallel_sample(archive)
    sizes={}; counts={}
    for key,texts in (("python",corpus),("english",(r[2] for r in pairs))):
        freq=np.zeros(tok.get_vocab_size(),np.int64)
        for seq in encoded(tok,texts): np.add.at(freq,seq,1)
        sizes[key]=int(freq.sum());counts[key]=freq/freq.sum()
    stock=GGUF(BASE/"local-assets/models/LFM2.5-2.6B-DSpark-Q8_0.gguf")
    target=GGUF(BASE/"local-assets/models/LFM2.5-2.6B-Q8_0.gguf")
    assert tokenizer_check(stock,target)
    previous=json.loads(gzip.decompress((DATA.parent/"data/head-ids.json.gz").read_bytes()))
    special=previous["ru"][:5]
    ids={}
    for m,score in (("english",counts["english"]),("python",counts["python"]),("py_en",(counts["python"]+counts["english"])/2)):
        ids[m]=(special+[i for i in np.argsort(-score,kind="stable").tolist() if i not in special])[:8192]
    assert ids["english"]==previous["en"]
    heads={};(CACHE/"heads").mkdir(exist_ok=True)
    for m in ("python","py_en"):
        result=export_one(stock,target,ids[m],CACHE/"heads"/(m+".gguf"))
        heads[m]={k:result[k] for k in ("bytes","sha256","all_copied_rows_exact")}
    ids.update({k:previous[k] for k in ("gazeta","ru")})
    (DATA/"data/head-ids.json.gz").write_bytes(gzip.compress(json.dumps(ids,separators=(",",":")).encode(),mtime=0))
    save(DATA/"assets.json",dict(cpython_url="https://www.python.org/ftp/python/3.13.0/"+ARCHIVE,
         cpython_sha256=SHA,cpython_files=len(paths),files=paths,tatoeba_training_pairs=len(pairs),tatoeba_archive_sha256=digest(archive),
         tokenizer_sha256=digest(tokpath),tokens=sizes,weights=heads,inputs_sha256=digest(DATA/"inputs.json"),
         bank_sha256={"questions.tsv": digest(DATA / "questions.tsv"),
                      "code_tasks.py": digest(Path(__file__).with_name("code_tasks.py"))}))
if __name__=="__main__":main()
