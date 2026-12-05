"""Prompt-only routing. Fitting uses independently authored examples, never benchmark IDs."""
import csv
from collections import Counter
import math
from pathlib import Path
import re
import sys
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
legacy_source = Path(__file__).resolve().parents[1] / "adaptive-generation"
if (legacy_source / "adaptive.py").exists():
    sys.path.insert(0, str(legacy_source))
from adaptive import choose_head as legacy, chat_prompt
HEADS = {"stock":0,"gazeta":1,"python":2,"spanish":3}
CANDIDATES = ("rules","centroid","bayes","hybrid")
STOCK_FORMAT = re.compile(r"\b(?:json|yaml|csv|sql|javascript|typescript|rust|java|ruby|golang|csharp|html)\b|\bc\+\+|\bfunction\s+\w+\s*\(|=>|(?:только|лишь)\s+(?:одно\s+)?(?:число|цифр\w*)|(?:solo|sólo|únicamente)\s+(?:un\s+)?número|(?:only (?:one |a |the )?(?:number|integer|digits)|number only|true or false)|только\s+(?:да|код sql)")
OUTPUT_LANG = {
    "gazeta":re.compile(r"\b(?:in russian|into russian|to russian|al ruso|en ruso)\b|по[ -]русски|на русск(?:ом|ий)"),
    "spanish":re.compile(r"\b(?:in spanish|into spanish|to spanish|en español|al español)\b|по[ -]испански|на испанск(?:ом|ий)"),
    "stock":re.compile(r"\b(?:in|into|to) (?:german|french|english|chinese|japanese|ukrainian|portuguese|italian|polish)\b|на (?:немецк|украинск|английск|французск|японск|португальск|китайск|итальянск|польск)|по[ -](?:английски|немецки)|українською|auf deutsch|en (?:inglés|alemán|francés|japonés)|al (?:inglés|alemán)|日本語で")}
EXPLAIN = re.compile(r"объясни|поясни|что делает|без кода|что значит|what does|explain|without code|no code|expli(?:ca|que)|sin código")
PYTHON = re.compile(r"\bpython\d?\b|питон\w*|пайтон\w*")
IMPLEMENT = re.compile(r"функци\w*|скрипт\w*|реализ\w*|код\w*|implement\w*|function|script|solution|definition|code|función|código|implementa\w*")
ES_WORDS=set("el la los las una unos unas por qué para este esta qué cómo cuál cuando cuándo cuánto quiere tiene explica explica dame dime ejemplo respuesta cuántas cuántos puede puede hay hace personas después calcula escribe devuelve encuentra según pregunta responde texto del es son sus se más".split())
RU_WORDS=set("и в на с по как это почему что где для при из ты он она чем который какие нужно зачем можно есть будет два можно сколько что объясни расскажи назови ответь переведи опиши какой какая когда ответ".split())

def surface(prompt):
    # The leading instruction and signature precede any delimited context/document.
    first=prompt.strip().split("\n\n",1)[0].casefold()
    raw=first[:1200]
    clean=re.sub(r'`[^`]*`|“[^”]*”|«[^»]*»|"[^"\n]*"', " ", raw)
    return raw,clean

def constraints(prompt):
    raw,text=surface(prompt)
    explaining=bool(EXPLAIN.search(text))
    signature=bool(re.match(r"\s*(?:(?:from|import) [^\n]+\n\s*)*def\s+\w+\s*\(",raw))
    python=bool((signature or (PYTHON.search(text) and IMPLEMENT.search(text))) and not explaining)
    if STOCK_FORMAT.search(text) and not explaining:
        return "stock",False
    if python:
        return "python",True
    langs=[h for h,rx in OUTPUT_LANG.items() if rx.search(text)]
    if langs:
        return (langs[0] if len(langs)==1 else "stock"),False
    words=set(re.findall(r"[^\W\d_]+",text)); letters=sum(c.isalpha() for c in text)
    if re.search(r"[ієїґ]|\b(?:чому|вона|яка|для чого)\b",text):
        return "stock",False
    if len(re.findall(r"[а-яё]",text))>=.60*max(1,letters) and RU_WORDS & words:
        return "gazeta",False
    if len(words & ES_WORDS)>=2 or (("¿" in text or "¡" in text) and words & ES_WORDS):
        return "spanish",False
    return "stock",False

def features(prompt):
    _,text=surface(prompt)
    text=" ".join(re.findall(r"\w+|[^\w\s]",text))
    words=text.split()
    counts=Counter("w:"+w for w in words)
    for n in (3,4):
        counts.update(text[i:i+n] for i in range(len(text)-n+1))
    return counts

class Router:
    def __init__(self, path=None):
        path=path or DATA/"train.tsv"
        with Path(path).open() as f:
            training=[(h,features(t)) for h,t in csv.reader(f,delimiter="\t")]
        self.freq={h:Counter() for h in HEADS}
        df=Counter()
        for h,x in training:
            df.update(x.keys());self.freq[h].update(x)
        self.idf={k:math.log((1+len(training))/(1+n))+1 for k,n in df.items()}
        centers={h:Counter() for h in HEADS}
        for h,x in training: centers[h].update(self.vector(x))
        self.centers={h:self.normalize(x) for h,x in centers.items()}
        self.den={h:math.log(sum(freq.values())+len(df)) for h,freq in self.freq.items()}

    @staticmethod
    def normalize(x):
        norm=math.sqrt(sum(v*v for v in x.values())) or 1
        return {k:v/norm for k,v in x.items()}

    def vector(self,x):
        return self.normalize({k:(1+math.log(v))*self.idf[k] for k,v in x.items() if k in self.idf})

    def predict(self,prompt,method):
        if method=="legacy":return legacy(prompt)
        cap,_=constraints(prompt)
        if method=="rules":return cap
        if cap=="stock":return "stock"
        x=features(prompt)
        vec=self.vector(x)
        sims={h:sum(v*c.get(k,0) for k,v in vec.items()) for h,c in self.centers.items()}
        scores={h:sum(n*(math.log1p(self.freq[h][k])-self.den[h]) for k,n in x.items() if k in self.idf) for h in HEADS}
        centroid=sorted(sims,key=sims.get,reverse=True)
        a,b=centroid[:2]
        cosine=a if sims[a]>=.08 and sims[a]-sims[b]>=.015 else "stock"
        nb=max(scores,key=scores.get)
        if method=="centroid":return cap if cosine==cap else "stock"
        if method=="bayes":return cap if nb==cap else "stock"
        if method=="hybrid":return cap if cap in (nb,cosine) else "stock"
        raise ValueError(method)
