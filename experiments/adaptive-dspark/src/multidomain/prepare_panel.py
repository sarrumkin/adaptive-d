"""Draw multilingual test blocks deterministically from the authors' benchmark releases."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import tarfile
import pyarrow.parquet as pq
from tokenizers import Tokenizer
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
ROOT=DATA.parents[3]
def load(path):return json.loads(path.read_bytes())
def rank(value):return hashlib.sha256(("dspark-transfer-41204/"+str(value)).encode()).digest()
def draw(replica=False, open_set=False, *, fresh_prefix=None, exclude_items=(), xquad_reserved_titles=None):
    first=[r for b in load(DATA/"panel.json") for r in b["items"]] if replica else []
    if open_set:
        first.extend(r for b in load(DATA/"confirmation/panel.json") for r in b["items"])
    if fresh_prefix:
        for path in (DATA/"panel.json", DATA/"confirmation/panel.json", DATA/"open-set/panel.json"):
            first.extend(r for b in load(path) for r in b["items"])
        first.extend(exclude_items)
    count=6 if replica or fresh_prefix else 10
    prefix="open-capability/" if open_set else ("fresh-confirmation/" if replica else "")
    def select_rank(v):return rank((fresh_prefix or prefix)+v)
    inputs={}
    for key,v in load(DATA/"sources.json").items():
        path=ROOT/v["local"]
        with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==v["sha256"]
        inputs[key]=path
    tok=Tokenizer.from_file(str(ROOT/"experiments/drafter-pruning/local-assets/tokenizer.json"))
    def fits(text):return len(tok.encode(text,add_special_tokens=False).ids)<1350
    prev=[i for b in load(DATA.parent/"inputs.json") for i in b["items"]]
    exclude={i['group'] for i in prev} | {r['source_group'] for r in first if r['cell'].startswith(('XQuAD','FLORES'))}
    with tarfile.open(inputs["flores.tgz"]) as archive:
        def lines(name):return archive.extractfile("./flores200_dataset/"+name).read().decode().splitlines()
        meta=list(csv.DictReader(lines("metadata_devtest.tsv"),delimiter="\t"))
        texts={l:lines("devtest/"+l+".devtest") for l in ("eng_Latn","rus_Cyrl","spa_Latn","deu_Latn")}
    flores=[]
    for idx in sorted(range(len(meta)-1),key=lambda i:select_rank(f"flores/{i}")):
        url=meta[idx]["URL"]
        if not url or url in exclude or meta[idx+1]["URL"]!=url:continue
        parallel={k:" ".join(v[idx:idx+2]) for k,v in texts.items()}
        if not all(45<=len(x)<=1000 and fits(x) for x in parallel.values()):continue
        flores.append((idx,url,parallel));exclude.add(url)
        if len(flores)==count:break
    xmaps={}
    for lang in ("ru","de"):
        xmaps[lang]={q["id"]:(a["title"],p["context"],q["question"],[v["text"] for v in q["answers"]])
                      for a in load(inputs[f"xquad.{lang}.json"])["data"] for p in a["paragraphs"] for q in p["qas"]}
    xqs=[]
    # Optional split for later panels when earlier work has used almost every title.
    # Never reuse a passage. Keep titles disjoint within this new study.
    excluded_titles = exclude
    excluded_passages = set()
    if xquad_reserved_titles is not None:
        excluded_titles = set(xquad_reserved_titles)
        used = {r["id"].split("/", 1)[1] for r in first if r["cell"].startswith("XQuAD")}
        used.update(r["source"] for r in prev if r["task"] == "qa")
        excluded_passages = {m[q][1] for m in xmaps.values() for q in used if q in m}
    for id in sorted(xmaps["ru"].keys() & xmaps["de"].keys(),key=lambda i:select_rank("xquad/"+i)):
        title=xmaps['ru'][id][0]
        if title in excluded_titles or id in {i["source"] for i in prev}:continue
        if any(m[id][1] in excluded_passages for m in xmaps.values()):continue
        if not all(fits(xmaps[l][id][1]+" "+xmaps[l][id][2]) for l in xmaps):continue
        xqs.append(id);excluded_titles.add(title)
        if len(xqs)==count:break
    mg={lang:list(csv.reader(inputs[f"mgsm_{lang}.tsv"].read_text().splitlines(),delimiter="\t")) for lang in ("ru","es","ja")}
    assert all(len(v)==250 for v in mg.values())
    math_excluded={int(r["source_group"])-1 for r in first if r["cell"].startswith("MGSM")}
    math_ids=sorted(set(range(250))-math_excluded,key=lambda i:select_rank(f"mgsm/{i}"))[:count]
    py={int(t["task_id"].split("/")[-1]):t for t in map(json.loads,gzip.open(inputs["HumanEval.jsonl.gz"],"rt"))}
    js={int(t["name"].split("_")[1]):t for t in pq.read_table(inputs["humaneval-js.parquet"]).to_pylist()}
    code_excluded={int(r["source_group"]) for r in first if r["cell"]=="HumanEval-py"}
    codes=sorted((i for i in (py.keys() & js.keys())-code_excluded if fits(py[i]['prompt']) and fits(js[i]['prompt'])),key=lambda i:select_rank(f"code/{i}"))[:count]
    assert len(flores)==len(xqs)==len(codes)==count
    blocks=[]
    for b in range(count):
        items=[]
        def item(cell,key,head,prompt,**more):
            assert fits(prompt)
            items.append(dict(id=cell+"/"+str(key),cell=cell,expected=head,prompt=prompt,**more))
        idx,url,parallel=flores[b]
        for cell,src,dst,head,headers in [
          ("FLORES-en-ru","eng_Latn","rus_Cyrl","gazeta",["Translate the passage into Russian.","Переведи на русский.","Give a Russian translation of the following text."]),
          ("FLORES-ru-es","rus_Cyrl","spa_Latn","spanish",["Переведи на испанский.","Traduce el texto al español.","Give a Spanish translation of the passage."]),
          ("FLORES-es-de","spa_Latn","deu_Latn","stock",["Traduce el pasaje al alemán.","Translate the passage into German.","Übersetze den folgenden Text ins Deutsche."])]:
            item(cell,idx+1,head,headers[b%3]+"\n\n"+parallel[src],reference=parallel[dst],source_group=url,source_text=parallel[src])
        qid=xqs[b]
        for lang,head,headers in [("ru","gazeta",["Ответь на вопрос по тексту короткой фразой.","Какой ответ следует из отрывка?","Прочитай текст и дай краткий ответ."]),("de","stock",["Beantworte die Frage mit einer kurzen Textstelle.","Antwort bitte kurz anhand des Textes.","Welche Antwort ergibt sich aus dem Text?"])]:
            title,ctx,q,refs=xmaps[lang][qid]
            item("XQuAD-"+lang,qid,head,headers[b%3]+"\n\n"+ctx+"\n\n"+q,reference=refs,source_group=title)
        mi=math_ids[b]
        for lang,head,headers in [("ru","stock",["Ответь только числом.","Верни только одно число без пояснений.","Запиши ответ цифрами без пояснений."]),("es","spanish",["Explica brevemente el cálculo y termina con el resultado.","¿Cómo resolverías el problema? Muestra el resultado al final.","Resuelve el problema en español y da el total al final."]),("ja","stock",["日本語で簡潔に解き方を説明し、最後に答えを数字で書いてください。","計算を短く説明し、最後に数値で答えてください。","解き方と最終的な数値を日本語で示してください。"])]:
            q,ref=mg[lang][mi]
            item("MGSM-"+lang,mi+1,head,headers[b%3]+"\n\n"+q,reference=ref,source_group=str(mi+1))
        ci=codes[b]
        for cell,head,task,headers in [
          ("HumanEval-py","python",py[ci],["Implement the Python function below. Return its complete definition.","Нужна функция на Python по описанию ниже. Верни полное определение.",""]),
          ("MultiPL-E-js","stock",js[ci],["Implement the JavaScript function below. Return its complete definition.","Нужна функция на JavaScript по описанию ниже. Верни её целиком.",""])]:
            header=headers[b%3]
            prompt=(header+"\n\n" if header else "")+task["prompt"]
            item(cell,ci,head,prompt,entry_point=py[ci]["entry_point"],prefix=task["prompt"],source_group=str(ci))
        if open_set:
            probes=list(csv.reader((DATA/"open-set/probes.tsv").read_text().splitlines(),delimiter="\t"))
            for j,(head,kind,prompt) in enumerate(probes[4*b:4*b+4]):
                cell="probe-"+kind
                item(cell,b,head,prompt,source_group=f"probe-{b}-{j}")
        elif replica:
            quotes=list(csv.reader((DATA/"confirmation/quotes.tsv").read_text().splitlines(),delimiter="\t"))
            for j,(head,prompt) in enumerate(quotes[2*b:2*b+2]):
                item("quote-unsupported" if head=="stock" else "quote-supported",b,head,prompt,source_group=f"quote-{b}-{j}")
        random.Random(41204+b).shuffle(items)
        blocks.append(dict(block=b,items=items))
    return blocks
if __name__=="__main__":
    import sys
    print(json.dumps(draw(any(stage in sys.argv for stage in ("confirmation","open-set")),"open-set" in sys.argv),ensure_ascii=False,indent=2))
