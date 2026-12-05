"""Measure resident vocabulary routing on matched live four-request queues."""
from pathlib import Path
import hashlib
import json
import random
import re
import sys
import time

FIXED = ("ar","stock","gazeta","mix","en","ru")
ROUTED = ("language","task")
HEAD = {"mix":0,"en":1,"ru":2}

def load(p):
    return json.loads(p.read_bytes())

def save(p, v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def kind(text):
    directive=text.split("user\n",1)[1].split("\n\n",1)[0]
    task = "translate" if directive.startswith("Translate the following passage into ") else "qa"
    lang = re.search(r"\b(English|Russian)\b",directive).group(1)
    return task+":"+("en" if lang=="English" else "ru")

def tps(rows):
    return 1000*sum(r["timings"]["predicted_n"]-1 for r in rows)/sum(r["timings"]["predicted_ms"] for r in rows)

def select(rows):
    def winner(options,group):
        return max(options,key=lambda m:tps([r for r in group if r["mode"]==m]))
    combinations=sorted({r["kind"] for r in rows})
    return {"fixed":winner(FIXED,rows),"map":{k:winner(HEAD,[r for r in rows if r["kind"]==k]) for k in combinations}}

def run(root, source, out):
    sys.path.insert(0,str(source))
    from transport import server,generate
    study=root/"experiments/drafter-pruning"; inputs=load(source/"pilot-inputs.json")
    assets=load(source/"pilot-assets.json");heads=root/"tmp/resident-head-input/heads"
    binary=root/"tmp/resident-head-build/bin/llama-server"
    target=study/"local-assets/models/LFM2.5-2.6B-Q8_0.gguf"
    models={"ar":None,"stock":study/"local-assets/models/LFM2.5-2.6B-DSpark-Q8_0.gguf",
            "gazeta":study/"weights/LFM2.5-2.6B-DSpark-shortlist-8192.gguf",**{m:heads/(m+".gguf") for m in HEAD}}
    assert sha(target)==assets["target_sha256"] and sha(models["stock"])==assets["stock_sha256"]
    assert sha(models["gazeta"])=="e314b25df6c8830ae4a94086072531c27b0688a16736b3a67017fb1cb83b9aae"
    assert sha(source/"pilot-inputs.json")==assets["inputs_sha256"]
    for m in HEAD:
        assert sha(models[m])==assets["heads"][m]["gguf_sha256"] and sha(heads/(str(HEAD[m])+".bin"))==assets["heads"][m]["payload_sha256"]
    build=load(source/"pilot-build.json")
    for f,h in build["binaries"].items(): assert sha(binary.parent/f)==h
    out.mkdir(parents=True,exist_ok=True)
    save(out/"environment.json",{"build":build,"assets":assets,"load_mode":"none","chip":"Apple M1 Pro","concurrent":1})
    warm=load(source/"warm.json")["ids"]
    rows=[];locked=None
    with (out/"rows.jsonl").open("x",buffering=1) as raw,(out/"queues.jsonl").open("x",buffering=1) as queues:
        for block in inputs:
            i=block["block"];split=block["split"]
            if split=="test" and locked is None:
                locked=select(rows);save(out/"selection.json",locked);print("SELECTION",json.dumps(locked),flush=True)
            modes=list(FIXED if split=="cal" else FIXED+ROUTED)
            random.Random(20261203+i).shuffle(modes)
            for position,mode in enumerate(modes):
                routed=mode in ROUTED
                draft=models["mix" if routed else mode]
                log=out/"servers"/f"{i}-{mode}.log"
                env={"LLAMA_DSPARK_NATIVE_D2T":"0"}
                if routed:env["DSPARK_VOCAB_DIR"]=str(heads)
                started=time.perf_counter()
                with server(binary,target,draft,log,depth=2,extra_args=("--load-mode","none"),extra_env=env) as api:
                    def ask(ids,cap,m):
                        def dispatch(endpoint,body):
                            if routed:body=dict(body,draft_vocab=HEAD[m])
                            return api(endpoint,body)
                        return generate(dispatch,ids,cap)
                    ask(warm,16,"mix")
                    warm_done=time.perf_counter()
                    expected=[0]
                    for item in block["items"]:
                        k=kind(item["text"])
                        assert k==item["task"]+":"+item["lang"]
                        head=mode
                        if mode=="language":head=k.split(":")[1]
                        if mode=="task":head=locked["map"][k]
                        r=ask(item["ids"],128,head)
                        if routed:expected.append(HEAD[head])
                        r.update(block=i,split=split,mode=mode,kind=k,source=item["source"],head=head)
                        rows.append(r);raw.write(json.dumps(r,ensure_ascii=False)+"\n")
                    end_use=time.perf_counter()
                    ask(warm,4,"mix")
                    restored=time.perf_counter()
                end=time.perf_counter()
                trace=log.read_text()
                if draft:assert f"loading draft model '{draft}'" in trace and "n_max=2," in trace
                transitions=[tuple(map(int,x)) for x in re.findall(r"resident_vocab from=(\d+) to=(\d+) bytes=(\d+) us=(\d+)",trace)]
                if routed:
                    expected.append(0)
                    assert [int(x) for x in re.findall(r"resident_vocab active=(\d+)",trace)]==expected
                    assert [(a,b) for a,b,_,_ in transitions]==[(a,b) for a,b in zip(expected,expected[1:]) if a!=b]
                else: assert not transitions
                queue=dict(block=i,split=split,mode=mode,position=position,full_s=end-started,startup_warm_s=warm_done-started,
                           requests_s=end_use-warm_done,restore_s=restored-end_use,shutdown_s=end-restored,switches=transitions)
                queues.write(json.dumps(queue)+"\n")
                print(f"MEASURE block={i} split={split} mode={mode} requests=4 decode_tps={tps(rows[-4:]):.4f} full_s={end-started:.4f} switches={len(transitions)}",flush=True)
    for m in FIXED+ROUTED:
        sub=[r for r in rows if r["split"]=="test" and r["mode"]==m]
        print(f"RESULT mode={m} requests={len(sub)} decode_tps={tps(sub):.5f}",flush=True)
