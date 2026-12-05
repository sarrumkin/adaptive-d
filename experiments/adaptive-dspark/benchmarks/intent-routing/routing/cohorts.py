"""Run paired live calibration or held-out queues using the immutable section 2 decision."""
import argparse
from pathlib import Path
import platform
import subprocess
import sys

from calibration import ACTIONS, HEADROOM, HERE, WORKSPACE, read, sha, write
from live import FIXED, INCUMBENTS, load_panel, order_key
from measure import event, power, wait_power


def verify_assets(workspace, options):
    engine=read(HERE.parents[1]/"multidomain/engine.json")
    heads=read(HERE.parents[1]/"multidomain/heads.json")
    incumbent=read(HERE.parents[1]/"multidomain/open-set/config.json")
    assets=read(HERE/"fasttext.json")
    weights=workspace/"experiments/drafter-pruning/local-assets/models"
    expected={
        weights/"LFM2.5-2.6B-Q8_0.gguf":engine["target"],
        weights/"LFM2.5-2.6B-DSpark-Q8_0.gguf":engine["stock"],
        workspace/"tmp/multidomain-input/langid.dylib":incumbent["langid_sha256"],
        HERE.parents[1]/"multidomain/train.tsv":incumbent["training_sha"],
        workspace/assets["local_binary"]:assets["binary_sha256"],
        workspace/assets["local_weights"]:assets["weights"]["sha256"],
    }
    for lib,digest in engine["bin"].items():
        expected[workspace/"tmp/multidomain-build/bin"/lib]=digest
    for head in heads.values():
        expected[workspace/"tmp/multidomain-input/heads"/f"{head['id']}.bin"]=head["sha256"]
    trained=options["setfit"]
    if trained:
        encoder=Path.home()/".local/share/openresearch"/trained["trained_encoder_location"]
        expected[encoder/"model.safetensors"]=trained["trained_encoder_sha256"]
        expected[ACTIONS/"data/setfit/linear.json"]=trained["linear_sha256"]
    for path,digest in expected.items():
        if sha(path)!=digest:
            raise ValueError(f"Unexpected asset contents: {path}")
    return {str(p):h for p,h in expected.items()}


def conditions(options, winner):
    """Keep distinct physical modes, retaining all roles even when they coincide."""
    classifier,lid,policy=winner.split("/")
    roles=dict(greedy="ar",stock="stock",best_fixed=options["fixed"],incumbent=INCUMBENTS[0],
               incumbent_math_stock=INCUMBENTS[1],simple="rules/no-lid/simple",winner=winner)
    if options["setfit"]:
        roles["change_classifier"]="/".join(["rules" if classifier=="setfit" else "setfit",lid,policy])
    roles["change_lid"]="/".join([classifier,"no-lid" if lid=="fasttext" else "fasttext",policy])
    roles["change_policy"]="/".join([classifier,lid,"simple" if policy=="ridge" else "ridge"])
    assert set(roles.values())<=set(FIXED)|set(INCUMBENTS)|set(options["candidates"])
    return roles


def measured_order(modes, block_index, rep):
    ordered=sorted(modes,key=order_key)
    offset=block_index%len(ordered)
    ordered=ordered[offset:]+ordered[:offset]
    return list(reversed(ordered)) if rep=="B" else ordered


def measure(workspace, options_path, out, mixture, blocks, modes):
    accepted=[]
    total=len(blocks)*len(modes)*2
    event(phase=mixture,step=0,of=total,unit="queues")
    for rep in ("A","B"):
        for index,block in enumerate(blocks):
            ids=[r["id"] for r in load_panel(mixture,block)[0]]
            attempt=0
            while True:
                wait_power()
                attempt+=1
                directory=out/f"{mixture}-{rep}-{block}-try{attempt}"
                directory.mkdir()
                pending=[]
                tokenized=None
                for position,mode in enumerate(measured_order(modes,index,rep)):
                    name=mode.replace("/","_")
                    queue_dir=directory/name
                    result=subprocess.run([sys.executable,"-u",str(HERE/"live.py"),str(options_path),mixture,
                        str(block),mode,rep,str(queue_dir),"--workspace",str(workspace)])
                    if result.returncode==75:
                        (directory/"INVALID_POWER").write_text(power()+"\n")
                        print("RETRY_BLOCK",mixture,rep,block,"power changed",flush=True)
                        break
                    result.check_returncode()
                    q=read(queue_dir/"queue.json")
                    rows=read(queue_dir/"rows.json")
                    assert [r["id"] for r in rows]==ids and q["n"]==len(ids)
                    ids_now=[r["input_ids"] for r in rows]
                    if tokenized is None:
                        tokenized=ids_now
                    assert tokenized==ids_now
                    pending.append(dict(q,position=position,evidence=str(queue_dir.relative_to(out))))
                else:
                    accepted.extend(pending)
                    print("ACCEPT_BLOCK",mixture,rep,block,"queues",len(pending),flush=True)
                    event(phase=mixture,step=len(accepted),of=total,unit="queues")
                    break
    assert len(accepted)==total
    write(out/(mixture+"-queues.json"),accepted)
    return accepted


def select(options, queues):
    near=options["within_half_percent"]
    if len(near)==1:
        assert not queues and near[0]==options["direct_winner"]
        return near[0],{}
    if not near:
        raise ValueError("No candidate passed the unsupported-format checks")
    totals={}
    keys={(rep,block) for rep in ("A","B") for block in range(1,9)}
    for mode in near:
        subset=[q for q in queues if q["mode"]==mode]
        assert len(subset)==len(keys) and {(q["pass"],q["block"]) for q in subset}==keys
        assert all(q["n"]==6 and q["full_s"]>0 for q in subset)
        totals[mode]=sum(q["full_s"] for q in subset)
    def rank(mode):
        cfg=options["candidates"][mode]
        return totals[mode],cfg["classifier"]!="rules",cfg["fasttext"],cfg["ridge"]
    return min(near,key=rank),totals


def main(args):
    options=read(args.options)
    speed=read(HEADROOM/"summary.json")
    head_run,=[r for r in read(HEADROOM/"runs.json") if r.get("answered")]
    assert speed["section2_speed_gate"] and options["headroom_source"]==head_run["run_id"]
    assert speed["fixed"]==options["fixed"]
    assert bool(options["setfit"])==read(ACTIONS/"summary.json")["qualified"]
    hardware=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    assert hardware=="Apple M1 Pro"
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    hashes=verify_assets(args.workspace,options)
    write(out/"environment.json",dict(hardware=hardware,platform=platform.platform(),power=power(),
          assets=hashes,options_sha256=sha(args.options),passes=["A","B"],threads=2,slots=1,batch=64))
    if args.phase=="calibration":
        near=options["within_half_percent"]
        if not near:
            write(out/"decision.json",dict(options_sha256=sha(args.options),winner=None,
                 reason="No portable candidate passed the unsupported-format checks"))
            return
        queues=measure(args.workspace,args.options,out,"calibration",range(1,9),near) if len(near)>1 else []
        winner,seconds=select(options,queues)
        write(out/"decision.json",dict(options_sha256=sha(args.options),winner=winner,live_tie_full_s=seconds,
              roles=conditions(options,winner)))
        return
    if args.decision is None:
        raise ValueError("Held-out evaluation requires a frozen calibration decision.")
    decision=read(args.decision)
    assert decision["options_sha256"]==sha(args.options) and decision["winner"] in options["within_half_percent"]
    assert decision["roles"]==conditions(options,decision["winner"])
    write(out/"decision.json",decision)
    modes=set(decision["roles"].values())
    measure(args.workspace,args.options,out,"hard",range(1,13),modes)
    measure(args.workspace,args.options,out,"old",range(6),modes)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["calibration","heldout"])
    p.add_argument("options",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--decision",type=Path)
    p.add_argument("--workspace",type=Path,default=WORKSPACE)
    main(p.parse_args())
