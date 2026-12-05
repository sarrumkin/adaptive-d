"""Run frozen prompts through the native one-slot engine. Save every response and lifecycle."""
from pathlib import Path
import json
import random
import re
import subprocess
import time
from router import CANDIDATES, HEADS, Router, chat_prompt
from guarded import GuardedRouter, NEW_METHOD
from transport import generate, server, sha

def decode_tps(rows):
    return sum(r["timings"]["predicted_n"]-1 for r in rows)*1000/sum(r["timings"]["predicted_ms"] for r in rows)

def complete(api,router,mode,prompt,cap):
    head=router.predict(prompt,mode) if router else (mode if mode in HEADS else "stock")
    ids=api("tokenize",dict(content=chat_prompt(prompt),add_special=False,parse_special=True))["tokens"]
    def dispatch(endpoint,body):
        if router:body=dict(body,draft_vocab=HEADS[head])
        return api(endpoint,body)
    row=generate(dispatch,ids,cap)
    row["head"]=head
    return row

def measure(root,src,out,extra_method=None,extra_factory=None):
    config=json.loads((src/"config.json").read_bytes())
    engine=json.loads((src/"engine.json").read_bytes())
    heads=json.loads((src/"heads.json").read_bytes())
    if "langid_sha256" in config:
        assert sha(root/"tmp/multidomain-input/langid.dylib")==config["langid_sha256"]
    blocks=json.loads((src/"panel.json").read_bytes())
    warm=json.loads((src/"warm.json").read_bytes())["ids"]
    binary=root/"tmp/multidomain-build/bin/llama-server"
    base=root/"experiments/drafter-pruning"; directory=root/"tmp/multidomain-input/heads"
    target=base/"local-assets/models/LFM2.5-2.6B-Q8_0.gguf"
    models={"ar":None,"stock":target.with_name("LFM2.5-2.6B-DSpark-Q8_0.gguf"),
            "gazeta":base/"weights/LFM2.5-2.6B-DSpark-shortlist-8192.gguf",
            "python":root/"tmp/open-generation-input/heads/python.gguf","spanish":directory/"spanish.gguf"}
    assert sha(target)==engine["target"] and sha(models["stock"])==engine["stock"]
    assert all(sha(binary.parent/name)==h for name,h in engine["bin"].items())
    assert all(sha(models[h])==info["source_gguf_sha256"] and sha(directory/f"{HEADS[h]}.bin")==info["sha256"] for h,info in heads.items())
    assert sha(src/"panel.json")==config["panel_sha"] and sha(src/"train.tsv")==config["training_sha"]
    modes=config["modes"].copy()
    random.Random(41204).shuffle(modes)
    out.mkdir(parents=True,exist_ok=True)
    env=dict(hardware=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),os=subprocess.check_output(["sw_vers"],text=True),power_start=subprocess.check_output(["pmset","-g","batt"],text=True),config=config)
    def save_env(): (out/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
    save_env();all_rows=[];step=0
    with (out/"rows.jsonl").open("x",buffering=1) as fr,(out/"queues.jsonl").open("x",buffering=1) as fq:
        for b in blocks:
            offset=b["block"]%len(modes)
            for pos,mode in enumerate(modes[offset:]+modes[:offset]):
                routed=mode in CANDIDATES+("legacy",NEW_METHOD) or mode==extra_method
                draft=models["stock" if routed else mode]
                log=out/"servers"/f"{b['block']}-{mode}.log"
                extra={"LLAMA_DSPARK_NATIVE_D2T":"0"}
                if routed:extra["DSPARK_ADAPTIVE_DIR"]=str(directory)
                start=time.perf_counter()
                router=GuardedRouter(src/"train.tsv",root/"tmp/multidomain-input/langid.dylib") if mode==NEW_METHOD else (Router(src/"train.tsv") if routed else None)
                if mode==extra_method:
                    router=extra_factory(src/"train.tsv",root/"tmp/multidomain-input/langid.dylib")
                with server(binary,target,draft,log,depth=2,extra_args=("--load-mode","none"),extra_env=extra) as api:
                    generate(api,warm,16)
                    ready=time.perf_counter();subset=[]
                    for item in b["items"]:
                        clock=time.perf_counter()
                        row=complete(api,router,mode,item["prompt"],128)
                        row["client_s"]=time.perf_counter()-clock
                        row.update(block=b["block"],mode=mode,id=item["id"],cell=item["cell"])
                        fr.write(json.dumps(row,ensure_ascii=False)+"\n");subset.append(row)
                    end_use=time.perf_counter()
                    generate(api,warm,4)
                    restored=time.perf_counter()
                end=time.perf_counter();trace=log.read_text()
                if draft:assert f"loading draft model '{draft}'" in trace and "n_max=2," in trace
                expected=[0]+[HEADS[r["head"]] for r in subset]+[0] if routed else []
                assert list(map(int,re.findall(r"adaptive_head active=(\d+)",trace)))==expected
                switches=[list(map(int,x)) for x in re.findall(r"adaptive_head from=(\d+) to=(\d+) us=(\d+)",trace)]
                assert [[a,b] for a,b,_ in switches]==[[a,b] for a,b in zip(expected,expected[1:]) if a!=b]
                queue=dict(block=b["block"],mode=mode,position=pos,n=len(subset),full_s=end-start,startup_s=ready-start,useful_s=end_use-ready,restore_s=restored-end_use,shutdown_s=end-restored,switches=switches)
                fq.write(json.dumps(queue)+"\n");all_rows.extend(subset);step+=1
                print("QUEUE "+json.dumps(dict(mode=mode,block=b["block"],tps=decode_tps(subset),full_s=queue["full_s"])),flush=True)
                print("::orx:: "+json.dumps(dict(phase="measure",step=step,of=len(modes)*len(blocks),unit="queues",row="queues",m=dict(mode=mode,block=b["block"],tps=round(decode_tps(subset),3),full_s=round(queue["full_s"],3)))),flush=True)
    for m in modes:
        rr=[r for r in all_rows if r["mode"]==m]
        print("RESULT "+json.dumps(dict(mode=m,n=len(rr),tps=decode_tps(rr))),flush=True)
    env["power_end"]=subprocess.check_output(["pmset","-g","batt"],text=True);save_env()
