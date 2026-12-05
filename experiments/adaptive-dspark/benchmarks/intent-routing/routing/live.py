"""Time one full, serial queue in a fresh client and native server process."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import re
import sys
import time

from calibration import HEADROOM, HERE, WORKSPACE, chat_prompt, load_costs, load_trained, read, write
from decision import HEADS, SLOT, SecondsModel, choose_head
from portable import FastTextLanguage, describe_request, parse
from rules import predict as rule_action

sys.path.insert(0,str(HERE.parents[2]/"src/multidomain"))
sys.path.insert(0,str(WORKSPACE/"experiments/drafter-pruning/scripts"))
sys.path.insert(0,str(HEADROOM))
from measure import LostPower, order_key, require_power
from open_set import CapabilityRouter
from transport import generate, server

FIXED = ("ar", *HEADS)
INCUMBENTS = ("incumbent", "incumbent-math-stock")


def load_panel(mixture, block):
    if mixture=="old":
        group,=[b for b in read(HERE/"old-mix.json") if b["block"]==block]
        items=group["items"]
        cap=128
    else:
        filename={"calibration":"calibration.json","hard":"test.json"}[mixture]
        items=[r for r in read(HEADROOM/filename) if r["block"]==block]
        cap=1024
    assert len(items)==(10 if mixture=="old" else 6)
    assert items==sorted(items,key=lambda r:order_key(r["id"]))
    return items,cap


def build_router(mode, options, fold, workspace, stack):
    """Construct only this condition's classifier, detector and timing model."""
    if mode in FIXED:
        return lambda text,length,cap,current,loaded: (mode,{})
    if mode in INCUMBENTS:
        library=workspace/"tmp/multidomain-input/langid.dylib"
        if not library.is_file():
            raise FileNotFoundError(library)
        router=CapabilityRouter(HERE.parents[1]/"multidomain/train.tsv",library)
        def historical(text,length,cap,current,loaded):
            if mode=="incumbent-math-stock":
                parsed=parse(text,rule_action(text))
                if parsed.action=="math" and parsed.format=="prose":
                    return "stock",{}
            return router.predict(text,"open"),{}
        return historical

    variant=options["candidates"][mode]
    fitted=variant["blocks"][str(fold)] if fold is not None else variant
    predict=rule_action
    if variant["classifier"]=="setfit":
        encoder=Path.home()/".local/share/openresearch"/options["setfit"]["trained_encoder_location"]
        predict=load_trained(encoder,HERE.parent/"actions/data/setfit/linear.json")
    detector=None
    if variant["fasttext"]:
        assets=read(HERE/"fasttext.json")
        detector=FastTextLanguage(workspace/assets["local_binary"],workspace/assets["local_weights"])
        stack.callback(detector.close)
    model=SecondsModel(fitted["model"]) if variant["ridge"] else None
    costs=load_costs(fitted["switch_costs"] if fold is not None else options["full_A_switch_costs"])
    def portable(text,length,cap,current,loaded):
        req,allowed,simple=describe_request(text,length,cap,predict,detector,options["threshold"]["threshold"])
        seconds=model.predict(req) if model else None
        head=choose_head(allowed,current,loaded,seconds,costs) if model else simple
        return head,dict(features=asdict(req),allowed=list(allowed),predicted_decode_s=seconds)
    return portable


def verify_trace(trace, requested, draft):
    assert re.search(r"n_slots\s*=\s*1, n_ctx_slot\s*=\s*4096",trace)
    if draft:
        assert f"loading draft model '{draft}'" in trace and "n_max=2," in trace
    actual=[int(slot) for slot in re.findall(r"adaptive_head active=(\d+)",trace)]
    assert actual==requested,(actual,requested)
    changes=[list(map(int,p)) for p in re.findall(r"adaptive_head from=(\d+) to=(\d+) us=(\d+)",trace)]
    assert [c[:2] for c in changes]==[[a,b] for a,b in zip([0]+requested,requested) if a!=b]
    return changes


def measure_queue(workspace, options, mixture, block, mode, rep, out):
    items,cap=load_panel(mixture,block)
    fold=block if mixture=="calibration" else None
    weights=workspace/"experiments/drafter-pruning/local-assets/models"
    target=weights/"LFM2.5-2.6B-Q8_0.gguf"
    draft=None if mode=="ar" else weights/"LFM2.5-2.6B-DSpark-Q8_0.gguf"
    binary=workspace/"tmp/multidomain-build/bin/llama-server"
    env={"LLAMA_DSPARK_NATIVE_D2T":"0"}
    if draft:
        env["DSPARK_ADAPTIVE_DIR"]=str(workspace/"tmp/multidomain-input/heads")
    warm=read(HERE.parents[1]/"warm.json")["ids"]
    out.mkdir(parents=True,exist_ok=False)
    log=out/"server.log"
    rows=[]
    requested=[]
    current="stock"
    loaded={"stock"}
    require_power()
    start=time.perf_counter()
    with ExitStack() as stack:
        route=build_router(mode,options,fold,workspace,stack)
        api=stack.enter_context(server(binary,target,draft,log,depth=2,
            extra_args=("--load-mode","none","-c","4096"),extra_env=env))
        def ask(ids,limit,head):
            def dispatch(endpoint,body):
                if draft:
                    requested.append(SLOT[head])
                    body=dict(body,draft_vocab=SLOT[head])
                return api(endpoint,body)
            return generate(dispatch,ids,limit)
        ask(warm,16,"stock")
        ready=time.perf_counter()
        for item in items:
            require_power()
            client_start=time.perf_counter()
            text=item["prompt"]
            ids=api("tokenize",dict(content=chat_prompt(text),add_special=False,parse_special=True))["tokens"]
            if not 0<len(ids)<=4096-cap:
                raise ValueError(f"Input exceeds available context for {item['id']}")
            classify_start=time.perf_counter()
            head,features=route(text,len(ids),cap,current,loaded)
            generation_start=time.perf_counter()
            result=ask(ids,cap,head)
            client_end=time.perf_counter()
            rows.append(dict(result,**{"pass":rep},mode=mode,mixture=mixture,block=block,id=item["id"],
                family=item.get("family",item.get("cell")),head=head,input_ids=ids,decision=features,
                client_s=client_end-client_start,classify_s=generation_start-classify_start,
                tokenize_s=classify_start-client_start))
            current=head
            loaded.add(head)
        last_response=time.perf_counter()
        ask(warm,4,"stock")
        restored=time.perf_counter()
    end=time.perf_counter()
    require_power()
    changes=verify_trace(log.read_text(errors="replace"),requested,draft)
    if fold is not None:
        expected=options["candidates"][mode]["blocks"][str(block)]
        assert [r["id"] for r in rows]==expected["ids"]
        assert [r["head"] for r in rows]==expected["heads"]
    queue=dict(mixture=mixture,block=block,mode=mode,**{"pass":rep},n=len(rows),
               full_s=end-start,startup_s=ready-start,useful_s=last_response-ready,
               restore_s=restored-last_response,shutdown_s=end-restored,slots=requested,changes_us=changes)
    write(out/"rows.json",rows)
    write(out/"queue.json",queue)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("options",type=Path)
    p.add_argument("mixture",choices=["calibration","hard","old"])
    p.add_argument("block",type=int)
    p.add_argument("mode")
    p.add_argument("rep",choices=["A","B"])
    p.add_argument("out",type=Path)
    p.add_argument("--workspace",type=Path,default=WORKSPACE)
    args=p.parse_args()
    try:
        measure_queue(args.workspace,read(args.options),args.mixture,args.block,args.mode,args.rep,args.out)
    except LostPower as exc:
        print("INVALID_POWER",str(exc),flush=True)
        sys.exit(75)
