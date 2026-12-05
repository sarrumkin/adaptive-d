"""Two paired passes of fixed-head decoding. Store each accepted block with native logs."""
import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path
from adaptive import chat_prompt
from transport import generate, server, sha
from analyze import MODES, summarize

SLOTS = {"stock":0,"gazeta":1,"spanish":3,"python":2}
RESIDENT_WALK = [1,0,2,0,3,1,2,1,3,2,3,0]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def event(**kw):
    print("::orx:: " + json.dumps(kw), flush=True)


def power():
    return subprocess.check_output(["pmset","-g","batt"],text=True).strip()


class LostPower(RuntimeError):
    pass


def require_power():
    state=power()
    if "'AC Power'" not in state:
        raise LostPower(state)


def wait_power():
    try:
        require_power()
        return
    except LostPower as exc:
        print("WAIT_AC",exc,flush=True)
    while "'AC Power'" not in power():
        time.sleep(10)
    print("AC_READY",power(),flush=True)


def order_key(value):
    return hashlib.sha256(("order|41205|" + value).encode()).digest()


def run(root, src, out):
    out.mkdir(parents=True,exist_ok=False)
    event(phase="prepare",step=0,of=1)
    engine=json.loads((src/"engine.json").read_bytes())
    heads=json.loads((src/"heads.json").read_bytes())
    binary=root/"tmp/multidomain-build/bin/llama-server"
    weights=root/"experiments/drafter-pruning/local-assets/models"
    target=weights/"LFM2.5-2.6B-Q8_0.gguf"
    draft=weights/"LFM2.5-2.6B-DSpark-Q8_0.gguf"
    packs=root/"tmp/multidomain-input/heads"
    assert sha(target)==engine["target"] and sha(draft)==engine["stock"]
    assert all(sha(binary.parent/k)==v for k,v in engine["bin"].items())
    assert all(sha(packs/f"{v['id']}.bin")==v["sha256"] for v in heads.values())
    panels={p:json.loads((src/(p+".json")).read_bytes()) for p in ("calibration","test")}
    items=panels["calibration"]
    warm=json.loads((src/"warm.json").read_bytes())["ids"]
    assert len(items)==48 and len(panels["test"])==72
    env={"hardware":subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
         "platform":platform.platform(),"power_start":power(),"python":platform.python_version(),
         "passes":["A","B"],"cap":1024,"ctx":4096,"slot_count":1,"k":2,"modes":list(MODES),
         "panels":{p:sha(src/(p+".json")) for p in panels}}
    assert env["hardware"]=="Apple M1 Pro"
    save(out/"environment.json",env)
    print("CONFIG",json.dumps(env,ensure_ascii=False),flush=True)
    options=("--load-mode","none","-c","4096")
    with server(binary,target,None,out/"tokenize.log",extra_args=options) as api:
        tokenized={}
        for panel in panels.values():
            for it in panel:
                ids=api("tokenize",dict(content=chat_prompt(it["prompt"]),add_special=False,parse_special=True))["tokens"]
                assert 0<len(ids)<=4096-1024 and it["id"] not in tokenized
                tokenized[it["id"]]=ids
    save(out/"input-ids.json",tokenized)
    print("PREFLIGHT",len(tokenized),"prompts; max tokens",max(map(len,tokenized.values())),flush=True)
    event(phase="prepare",step=1,of=1)
    event(phase="power")
    wait_power()
    rows=[]
    for rep in ("A","B"):
        stage="pass_"+rep
        done=0
        event(phase=stage,step=0,of=240,unit="answers")
        for b in range(1,9):
            block=[v for v in items if v["block"]==b]
            assert len(block)==6 and block==sorted(block,key=lambda r:order_key(r["id"]))
            modes=sorted(MODES,key=order_key)
            offset=(b-1)%len(modes)
            modes=modes[offset:]+modes[:offset]
            if rep=="B":
                modes.reverse()
            attempt=0
            while True:
                wait_power()
                attempt+=1
                directory=out/f"{rep}-{b}-try{attempt}"
                directory.mkdir()
                pending=[]
                try:
                    for m in modes:
                        require_power()
                        log_path=directory/(m+".log")
                        using_draft=m!="ar"
                        active=SLOTS.get(m,0)
                        requested=[]
                        extra={"LLAMA_DSPARK_NATIVE_D2T":"0"}
                        if using_draft:
                            extra["DSPARK_ADAPTIVE_DIR"]=str(packs)
                        t0=time.perf_counter()
                        with server(binary,target,draft if using_draft else None,log_path,depth=2,
                                    extra_args=options,extra_env=extra) as api:
                            def ask(ids, cap, slot):
                                if using_draft:
                                    requested.append(slot)
                                def dispatch(endpoint,body):
                                    return api(endpoint,dict(body,draft_vocab=slot) if using_draft else body)
                                return generate(dispatch,ids,cap)
                            ask(warm,16,0)
                            if active:
                                ask(warm,16,active)
                            ready=time.perf_counter()
                            group=[]
                            for it in block:
                                require_power()
                                r=ask(tokenized[it["id"]],1024,active)
                                require_power()
                                r.update(id=it["id"],family=it["family"],block=b,mode=m,**{"pass":rep})
                                group.append(r)
                                measure=(r["timings"]["predicted_n"]-1)*1000/r["timings"]["predicted_ms"]
                                event(phase=stage,step=done+len(pending)+len(group),of=240,unit="answers",
                                      m={"decode_tps":round(measure,3),"block":b})
                            generation_end=time.perf_counter()
                            ask(warm,4,0)
                            restored=time.perf_counter()
                            if rep=="A" and m=="stock":
                                for slot in [1,2,3,0]+RESIDENT_WALK:
                                    ask(warm,4,slot)
                        require_power()
                        trace=log_path.read_text(errors="replace")
                        assert "n_ctx" in trace and "4096" in trace
                        if using_draft:
                            assert f"loading draft model '{draft}'" in trace and "n_max=2," in trace
                            observed=list(map(int,re.findall(r"adaptive_head active=(\d+)",trace)))
                            assert observed==requested,(observed,requested)
                        changes=[list(map(int,x)) for x in re.findall(r"adaptive_head from=(\d+) to=(\d+) us=(\d+)",trace)]
                        assert [c[:2] for c in changes]==[[a,z] for a,z in zip([0]+requested,requested) if a!=z]
                        save(directory/(m+".json"),dict(rows=group,requested=requested,changes_us=changes,
                             startup_s=ready-t0,useful_s=generation_end-ready,restore_s=restored-generation_end,
                             process_s=time.perf_counter()-t0))
                        pending.extend(group)
                    break
                except LostPower as exc:
                    (directory/"INVALID_POWER").write_text(str(exc))
                    print("RETRY_BLOCK",rep,b,str(exc),flush=True)
            rows.extend(pending)
            done+=len(pending)
            with (out/"rows.jsonl").open("a") as stream:
                for r in pending:
                    stream.write(json.dumps(r,ensure_ascii=False)+"\n")
            print("ACCEPT_BLOCK",rep,b,"complete",len(pending),flush=True)
    event(phase="analysis",step=0,of=1)
    result=summarize(rows,items)
    save(out/"summary.json",result)
    env["power_end"]=power()
    save(out/"environment.json",env)
    print("RESULT",json.dumps({k:result[k] for k in ("n","pooled","fixed","head_agreement","mismatch","ar_drift","passes")}),flush=True)
    primary=result["contrasts"]["selected_A"]
    print("PRIMARY",json.dumps(primary),flush=True)
    event(phase="analysis",step=1,of=1,m={"gain_pct":100*(primary["ratio"]-1),"exact_mismatches":len(result["mismatch"])})
