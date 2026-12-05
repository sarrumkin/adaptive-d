"""Freeze paired inputs and export byte-verified 8k draft vocabularies."""
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[1] / "benchmarks"
ROOT = DATA.parents[2]
STUDY = DATA.parents[1] / "drafter-pruning"
CACHE = ROOT / "tmp/resident-head-input"
TATOEBA = STUDY / "local-assets/Tatoeba/en-ru.txt.zip"
sys.path.insert(0, str(STUDY / "transfer-audit/language"))
sys.path.insert(0, str(STUDY / "model"))
from check_language import parallel_sample, encoded, normalize
from shortlist import GGUF, export_one, digest, tokenizer_check

SOURCES = {
    "flores.tgz": ["https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz","b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"],
    "xquad.en.json": ["https://raw.githubusercontent.com/google-deepmind/xquad/7d30520c717524000f0d9d2f9c10a069acd9d285/xquad.en.json","e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29"],
    "xquad.ru.json": ["https://raw.githubusercontent.com/google-deepmind/xquad/7d30520c717524000f0d9d2f9c10a069acd9d285/xquad.ru.json","208d5b1aa154c52b1b5c5eda16281e455e8fd198cdb9af3f469f0d6037d973bf"],
}
HEADS = ("mix","en","ru")
LANGS = ("en","ru")
LABEL = {"en":"English","ru":"Russian"}
MODEL = "LFM2.5-2.6B-DSpark-shortlist-8192.gguf"

def save(file, value):
    file.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")

def rank(key):
    return hashlib.sha256(("resident-head-pilot-20261203/"+key).encode()).digest()

def prompt(task, lang, body):
    if task == "translate":
        instruction = f"Translate the following passage into {LABEL[lang]}. Return only the translation."
    else:
        instruction = f"Answer in {LABEL[lang]} using the shortest exact phrase from the passage. Return only the answer."
    return "<|startoftext|><|im_start|>user\n"+instruction+"\n\n"+body+"<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n"

def make_inputs(tok, train):
    seen = [{normalize(row[col]) for row in train} for col in (2,3)]
    def allowed(pair):
        return all(normalize(pair[ln]) not in seen[i] for i,ln in enumerate(LANGS))
    def length(x):
        return len(tok.encode(x,add_special_tokens=False).ids)
    used_urls=set()
    portions={}
    with tarfile.open(CACHE/"flores.tgz") as archive:
        def lines(name):
            return archive.extractfile("./flores200_dataset/"+name).read().decode().splitlines()
        for split,n in [("dev",3),("devtest",6)]:
            meta=list(csv.DictReader(lines("metadata_"+split+".tsv"),delimiter="\t"))
            texts={ln:lines(f"{split}/{code}.{split}") for ln,code in zip(LANGS,("eng_Latn","rus_Cyrl"))}
            assert all(len(meta)==len(v) for v in texts.values())
            candidates=[]
            for i in range(len(meta)-1):
                url=meta[i]["URL"]
                if meta[i+1]["URL"]!=url or not url:continue
                sentences=[{ln:texts[ln][j] for ln in LANGS} for j in (i,i+1)]
                if not all(allowed(x) for x in sentences):continue
                pair={ln:" ".join(x[ln] for x in sentences) for ln in LANGS}
                if all(24<=length(t)<=94 for t in pair.values()):
                    candidates.append((rank(split+url+str(i)),url,i,pair))
            items=[]
            for _,url,i,pair in sorted(candidates):
                if url in used_urls:continue
                used_urls.add(url)
                items.append([dict(task="translate",lang=ln,group=url,source=f"{split}:{i+1}-{i+2}",
                                   text=prompt("translate",ln,pair[other]),reference=pair[ln])
                              for ln,other in (("en","ru"),("ru","en"))])
                if len(items)==n:break
            assert len(items)==n
            portions[split]=items
    questions={}
    for ln in LANGS:
        records={}
        for art in json.loads((CACHE/f"xquad.{ln}.json").read_bytes())["data"]:
            for para in art["paragraphs"]:
                for qa in para["qas"]:
                    ans=qa["answers"][0]; ref=ans["text"]; pos=ans["answer_start"]
                    if para["context"][pos:pos+len(ref)]!=ref:continue
                    records[qa["id"]]=(art["title"],para["context"],qa["question"],ref)
        questions[ln]=records
    used_titles=set(); qitems=[]
    for qid in sorted(questions["en"].keys() & questions["ru"].keys(),key=rank):
        a,b=[questions[ln][qid] for ln in LANGS]
        if a[0]!=b[0] or a[0] in used_titles:continue
        if not (allowed(dict(en=a[1],ru=b[1])) and allowed(dict(en=a[2],ru=b[2]))):continue
        if not all(2<=len(re.findall(r"\w+",r[3]))<=16 and 45<=length(r[1])<=650 for r in (a,b)):continue
        used_titles.add(a[0])
        qitems.append([dict(task="qa",lang=ln,group=r[0],source=qid,
                            text=prompt("qa",ln,r[1]+"\n\nQuestion: "+r[2]),reference=r[3]) for ln,r in zip(LANGS,(a,b))])
        if len(qitems)==9:break
    assert len(qitems)==9
    blocks=[]
    for i, (tr,qa) in enumerate(zip(portions["dev"]+portions["devtest"], qitems,strict=True)):
        base=[tr[0],tr[1],qa[0],qa[1]]
        orders=[[0,1,2,3],[3,1,0,2],[1,0,3,2],[2,0,1,3]]
        items=[base[j] for j in orders[i%4]]
        for x in items: x["ids"]=tok.encode(x["text"],add_special_tokens=False).ids
        blocks.append(dict(block=i,split="cal" if i<3 else "test",items=items))
    return blocks

def prepare():
    for src,(_,sha) in SOURCES.items(): assert digest(CACHE/src)==sha
    tok=Tokenizer.from_file(str(STUDY/"local-assets/tokenizer.json"))
    train,_,_=parallel_sample(TATOEBA)
    save(DATA/"inputs.json",make_inputs(tok,train))
    stock=GGUF(STUDY/"local-assets/models/LFM2.5-2.6B-DSpark-Q8_0.gguf")
    target=GGUF(STUDY/"local-assets/models/LFM2.5-2.6B-Q8_0.gguf")
    assert tokenizer_check(stock,target)
    ru_original=json.loads((STUDY/"transfer-audit/language/tatoeba-ru-ids.json").read_bytes())
    mandatory=ru_original[:5]
    scores={}
    for ln,col in zip(LANGS,(2,3)):
        freq=np.zeros(tok.get_vocab_size(),np.int64)
        for seq in encoded(tok,(r[col] for r in train)):np.add.at(freq,seq,1)
        scores[ln]=freq/freq.sum()
    scores["mix"]=(scores["en"]+scores["ru"])/2
    out=CACHE/"heads";out.mkdir(exist_ok=True)
    records={}
    for i,key in enumerate(HEADS):
        order=np.argsort(-scores[key],kind="stable").tolist()
        ids=(mandatory+[x for x in order if x not in mandatory])[:8192]
        if key=="ru":assert ids==ru_original
        full=out/(key+".gguf")
        result=export_one(stock,target,ids,full); gg=GGUF(full)
        payload=out/f"{i}.bin"
        with full.open("rb") as f,payload.open("wb") as w:
            for name in ("markov_w2.weight","output.weight","d2t"):
                t=gg.by_name[name];f.seek(gg.data_start+t["offset"]);w.write(f.read(t["length"]))
        assert payload.stat().st_size==8192*(272+2176+4)
        records[key]=dict(gguf_sha256=result["sha256"],payload_sha256=digest(payload),size=payload.stat().st_size,
                          source_rows_verified=result["all_copied_rows_exact"])
    save(DATA/"assets.json",dict(sources=SOURCES,tatoeba_training_pairs=len(train),tatoeba_sha256=digest(TATOEBA),
                                 tokenizer_sha256=digest(STUDY/"local-assets/tokenizer.json"),target_sha256=digest(target.path),
                                 stock_sha256=digest(stock.path),heads=records,inputs_sha256=digest(DATA/"inputs.json")))
if __name__=="__main__":prepare()
