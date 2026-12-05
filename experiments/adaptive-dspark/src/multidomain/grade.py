"""Task diagnostics for the AR responses shared by exact modes. Model code runs in a read-only sandbox."""
import ast
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata
import pyarrow.parquet as pq
DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "multidomain"
ROOT=DATA.parents[3]
def normalize(text):
    return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",text).casefold()))
def char_counts(t,n):
    t="".join(t.split())
    return Counter(t[i:i+n] for i in range(len(t)-n+1))
def corpus_chrf(pairs):
    precision=[];recall=[]
    for n in range(1,7):
        a=b=c=0
        for answer,ref in pairs:
            got,want=char_counts(answer,n),char_counts(ref,n)
            c+=sum((got & want).values());a+=sum(got.values());b+=sum(want.values())
        if a and b:precision.append(c/a);recall.append(c/b)
    if not precision:return 0.
    p=sum(precision)/len(precision);r=sum(recall)/len(recall)
    return 100*5*p*r/(4*p+r) if p+r else 0.
def code_source(text,item):
    fenced=re.search(r"```(?:python3?|javascript|js)?[ \t]*\n(.*?)\n?[ \t]*```",text,re.S|re.I)
    code=(fenced.group(1) if fenced else text).rstrip()
    name=re.escape(item["entry_point"])
    if item["cell"]=="HumanEval-py":
        if re.search(rf"(?m)^def\s+{name}\s*\(",code):
            # Some tasks use annotations imported in the prefix.
            imports="\n".join(line for line in item["prefix"].splitlines() if line.startswith(("from ","import ")))
            return imports+"\n"+code
        return item["prefix"]+code
    if re.search(rf"\bfunction\s+{name}\s*\(|\b(?:const|let)\s+{name}\s*=",code):return code
    return item["prefix"]+code

def sandbox(command,stdin):
    # The child may read its runtime libraries. No home-directory or network access and no writable files.
    policy='(version 1)(allow default)(deny network*)(deny file-write*)(deny process-fork)(deny file-read-data (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp") (subpath "/private/var/folders"))'
    args=["/usr/bin/sandbox-exec","-p",policy]+command
    env={"PATH":"/usr/bin:/bin","LC_ALL":"C","HOME":"/var/empty"}
    try:
        p=subprocess.run(args,input=stdin,text=True,capture_output=True,timeout=4,cwd="/",env=env)
        errors=p.stderr.strip().splitlines()
        detail=next((line for line in errors if re.match(r"^(?:\w*(?:Error|Exception)|AssertionError)\b",line)),
                    next((line for line in reversed(errors) if line and not line.startswith("Node.js ")),""))
        return p.returncode==0 and "CHECK_COMPLETED" in p.stdout.splitlines(),detail[:230]
    except subprocess.TimeoutExpired:return False,"timeout"
def check_code(item,answer,source):
    code=code_source(answer,item);name=item["entry_point"]
    if item["cell"]=="HumanEval-py":
        try: tree=ast.parse(code)
        except SyntaxError:return dict(passed=False,detail="syntax")
        allowed_modules={"typing","math","collections","itertools","functools","re","string","statistics","heapq","operator","bisect","fractions","decimal"}
        for n in ast.walk(tree):
            if isinstance(n,ast.Import) and any(x.name not in allowed_modules for x in n.names):
                return dict(passed=False,detail="unsupported import")
            if isinstance(n,ast.ImportFrom) and (n.module not in allowed_modules or n.level):
                return dict(passed=False,detail="unsupported import")
            if isinstance(n,ast.Name) and (n.id.startswith("__") or n.id in {"open","eval","exec","compile","input","breakpoint","getattr","setattr","delattr","globals","locals","vars","help","exit","quit"}):
                return dict(passed=False,detail="unsupported builtin")
            if isinstance(n,ast.Attribute) and n.attr.startswith("_"):
                return dict(passed=False,detail="unsupported attribute")
        # Only the test driver gets the success marker and standard process entrypoint.
        prog=code+"\n"+source["test"]+f"\ncheck({name})\nprint('CHECK_COMPLETED')\n"
        ok,error=sandbox([str(Path(sys._base_executable).resolve()),"-I","-S","-B","-"],prog)
    else:
        if re.search(r"\b(?:require|import|process|globalThis|eval|Function|fetch|WebAssembly)\b",code):
            return dict(passed=False,detail="unsupported JS capability")
        js=code+"\n"+source["tests"]+"\nconsole.log('CHECK_COMPLETED');"
        ok,error=sandbox([str(Path(shutil.which("node")).resolve()),"--permission","--jitless","--input-type=commonjs","-"],js)
    return dict(passed=ok,detail="" if ok else error)
def score(stage=""):
    data=ROOT/"tmp/multidomain-input"
    py={t["task_id"].split("/")[-1]:t for t in map(json.loads,gzip.open(data/"HumanEval.jsonl.gz","rt"))}
    js={t["name"].split("_")[1]:t for t in pq.read_table(data/"humaneval-js.parquet").to_pylist()}
    folder=DATA/(stage or "data")
    panel=DATA/stage/"panel.json"
    rows={r["id"]:r for r in map(json.loads,(folder/"rows.jsonl").read_text().splitlines()) if r["mode"]=="ar"}
    items=[i for b in json.loads(panel.read_bytes()) for i in b["items"] if not i["cell"].startswith(("quote-","probe-"))]
    scored={};translations={};by_cell={}
    for i in items:
        cell=i["cell"];text=rows[i["id"]]["text"].strip()
        if cell.startswith("FLORES"):
            translations.setdefault(cell,[]).append((text,i["reference"]));continue
        if cell.startswith("MGSM"):
            numbers=re.findall(r"-?\d+(?:[.,]\d+)?",unicodedata.normalize("NFKC",text))
            ref=str(i["reference"]).strip()
            result=dict(passed=bool(numbers and numbers[-1]==ref),last_number=numbers[-1] if numbers else "",reference=ref)
        elif cell.startswith("XQuAD"):
            result=dict(passed=any(normalize(text)==normalize(v) for v in i["reference"]))
        else:
            result=check_code(i,text,(py if cell=="HumanEval-py" else js)[i['source_group']])
        scored[i["id"]]=result
        counted=by_cell.setdefault(cell,dict(passed=0,n=0));counted['passed']+=result['passed'];counted['n']+=1
    return dict(by_cell=by_cell,corpus_chrf2={k:corpus_chrf(p) for k,p in translations.items()},items=scored)
if __name__=="__main__":print(json.dumps(score(next((s for s in ("confirmation","open-set") if s in sys.argv),"")),ensure_ascii=False,indent=2))
