"""Measure seven fixed vocabularies with balanced order and independent native logs."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

MODES=("ar","stock","gazeta","ru","en","python","py_en")
BASE_ORDER=list(MODES)
random.Random(20261203).shuffle(BASE_ORDER)

def order(block):
    return BASE_ORDER[block:]+BASE_ORDER[:block]

def raw(p):
    return json.loads(p.read_bytes())

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def tps(rows):
    return 1000*sum(r["timings"]["predicted_n"]-1 for r in rows)/sum(r["timings"]["predicted_ms"] for r in rows)

def run(root, src, out):
    sys.path.insert(0,str(src))
    from transport import server,generate
    assets=raw(src/"gen-assets.json")
    inputs=raw(src/"gen-inputs.json")
    warm=raw(src/"warm.json")["ids"]
    base=root/"experiments/drafter-pruning"
    target=base/"local-assets/models/LFM2.5-2.6B-Q8_0.gguf"
    binary=root/"tmp/resident-head-build/bin/llama-server"
    base_assets=raw(src/"pilot-assets.json")
    paths={"ar":None,"stock":base/"local-assets/models/LFM2.5-2.6B-DSpark-Q8_0.gguf","gazeta":base/"weights/LFM2.5-2.6B-DSpark-shortlist-8192.gguf"}
    paths.update({m:root/"tmp/resident-head-input/heads"/(m+".gguf") for m in ("ru","en")})
    paths.update({m:root/"tmp/open-generation-input/heads"/(m+".gguf") for m in ("python","py_en")})
    pins={"stock":base_assets["stock_sha256"],"gazeta":"e314b25df6c8830ae4a94086072531c27b0688a16736b3a67017fb1cb83b9aae",
          **{m:base_assets["heads"][m]["gguf_sha256"] for m in ("ru","en")},
          **{m:assets["weights"][m]["sha256"] for m in ("python","py_en")}}
    assert sha(target)==base_assets["target_sha256"] and sha(src/"gen-inputs.json")==assets["inputs_sha256"]
    assert all(sha(paths[m])==pin for m,pin in pins.items())
    build=raw(src/"pilot-build.json")
    assert all(sha(binary.parent/f)==h for f,h in build["binaries"].items())
    out.mkdir(parents=True,exist_ok=True)
    env=dict(weights=pins,build=build,chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
             ram_bytes=int(subprocess.check_output(["sysctl","-n","hw.memsize"],text=True)),
             power_start=subprocess.check_output(["pmset","-g","batt"],text=True),inputs=assets["inputs_sha256"])
    (out/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
    all_rows=[]
    with (out/"rows.jsonl").open("x",buffering=1) as stream:
        for b in inputs:
            i=b["block"]
            for pos,mode in enumerate(order(i)):
                log=out/"servers"/f"{i}-{mode}.log"
                draft=paths[mode]; subset=[]
                with server(binary,target,draft,log,depth=2,extra_args=("--load-mode","none"),extra_env={"LLAMA_DSPARK_NATIVE_D2T":"0"}) as api:
                    generate(api,warm,16)
                    for item in b["items"]:
                        check=api("tokenize",dict(content=item["text"],add_special=False,parse_special=True))
                        assert check["tokens"]==item["ids"]
                        r=generate(api,item["ids"],192)
                        r.update(block=i,position=pos,mode=mode,task=item["task"],id=item["id"])
                        stream.write(json.dumps(r,ensure_ascii=False)+"\n")
                        subset.append(r)
                if draft:
                    trace=log.read_text()
                    assert f"loading draft model '{draft}'" in trace and "n_max=2," in trace
                    assert sum(r["proposed"] for r in subset)>0
                all_rows.extend(subset)
                print(f"::orx:: phase=measure step={i*7+pos+1} of=49 unit=blocks",flush=True)
                print(f"BLOCK block={i} mode={mode} n=6 tps={tps(subset):.6f}",flush=True)
    for m in MODES:
        for task in ("ru","en","python"):
            group=[r for r in all_rows if r["mode"]==m and r["task"]==task]
            assert len(group)==14
            print(f"RESULT mode={m} task={task} n=14 tps={tps(group):.6f}",flush=True)
    env["power_end"]=subprocess.check_output(["pmset","-g","batt"],text=True)
    (out/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
