"""Generate and time live responses. One server per fixed (block, pass, mode) cell."""
import collections, json, os, shutil, time
from pathlib import Path
from common import emit, read, sha, write
from live_common import assets, serve, HEADS, fields, check_events
from reference import render
from calibration import WARM
from gentle import guard, pace, Pause
from transport import generate
HERE=Path(__file__).parent

def rate(rows):
    n=sum(len(r['tokens'])-1 for r in rows)
    ms=sum(r['timings']['predicted_ms'] for r in rows)
    return 1000*n/ms if n else 0.

def serialize(api,q,item):
    return render(api,item['prompt'],q['panel']=='legacy' or item.get('legacy',False))

def measure(resource,out,cfg,cell,queue,index,progress):
    mode=cell['mode']
    base=out/('c%04d'%index)
    state=guard(out,cool=False)
    initial=time.monotonic()
    overall=time.time_ns()
    rows=[]
    with serve(resource,mode,base) as api,base.with_suffix('.jsonl').open('x',buffering=1) as stream:
        load_s=time.monotonic()-initial
        warm=generate(api,render(api,WARM),24)
        warm_s=time.monotonic()-initial-load_s
        # Both endpoints used for chat rendering are outside HTTP response timers.
        items=[(q,r,serialize(api,q,r)) for q in queue for r in q['items']]
        assert all(len(ids)+q['cap']+5<2048 for q,r,ids in items)
        config_s=time.monotonic()-initial-load_s-warm_s
        first=pace(initial,cfg['active_fraction'])
        for q,item,ids in items:
            h=guard(out,cool=False,loaded=True)
            t=time.monotonic()
            start=time.time_ns()
            response=generate(api,ids,q['cap'])
            wait=pace(t,cfg['active_fraction'])
            row=dict(index=index,mode=mode,block=cell['block'],repetition=cell['repetition'],
                     slot=cell['slot'],panel=q['panel'],id=item['id'],cell=item['cell'],
                     cap=q['cap'],ids=ids,health=h,unix_ns=start,**response,**wait)
            rows.append(row)
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            progress(row,rows)
        tclose=time.monotonic()
    ended=time.monotonic()
    wall=ended-initial
    seconds=sum(r['seconds'] for r in rows)
    cooldown=first['cooldown_s']+sum(r['cooldown_s'] for r in rows)
    paused=sum(r['health']['pause_s'] for r in rows)
    if mode.startswith('res-'):
        events=fields(base.with_suffix('.events'))
        assert sum(e[0]==0 for e in events)==warm['timings']['draft_cycles']
        assert len(events)==warm['timings']['draft_cycles']+sum(r['timings']['draft_cycles'] for r in rows)
        for j,r in enumerate(rows):
            ev=[e for e in events if e[0]==j+1]
            check_events(r,ev)
            if mode!='res-augmented':
                assert all(HEADS[e[2]]==mode[4:] for e in ev)
            r['events']=[e[1:] for e in ev]
    timing=dict(**cell,index=index,unix_ns=overall,finished_ns=time.time_ns(),health=state,
                load_s=load_s,warm_s=warm_s,render_s=config_s,warm=warm,warm_pace=first,
                response_s=seconds,cooldown_s=cooldown,paused_s=paused,stop_s=ended-tclose,
                wall_s=wall,without_pauses_s=wall-paused-cooldown,n=len(rows),tps=rate(rows))
    return rows,timing

def report(rows):
    series=collections.defaultdict(list)
    for r in rows:
        series[r['panel'],r['mode']].append(r)
    result={}
    for (panel,mode),group in series.items():
        ref={(r['id'],r['repetition']):r for r in series.get((panel,'ar'),[])}
        metrics=dict(requests=len(group),ids=sum(len(r['tokens'])-1 for r in group),
                     seconds=sum(r['timings']['predicted_ms'] for r in group)/1000,
                     tps=rate(group),response_s=sum(r['seconds'] for r in group),
                     proposed=sum(r['proposed'] for r in group),accepted=sum(r['accepted'] for r in group),
                     cycles=sum(r['timings']['draft_cycles'] for r in group))
        if ref:
            assert len(ref)==len(group)
            for name in ('ids','tokens','native_stop'):
                metrics[name+'_diffs']=sum(r[name]!=ref[r['id'],r['repetition']][name] for r in group)
            assert metrics['ids_diffs']==0
        if mode.startswith('res-'):
            metrics['heads']=dict(collections.Counter(HEADS[e[1]] for r in group for e in r['events']))
            metrics['switches']=sum(a[1]!=b[1] for r in group for a,b in zip(r['events'],r['events'][1:]))
        result.setdefault(panel,{})[mode]=metrics
    return result

def run(root,out,cfg):
    assert cfg['active_fraction']==.28
    stage=cfg['phase']
    total=cfg['requests']
    emit(stage,0,total,'requests')
    resource=assets(root,cfg)
    queues=HERE/cfg['inputs']
    assert sha(queues)==cfg['inputs_sha256']
    by_block={(q['panel'],q['block']):q for q in read(queues)}
    assert sha(HERE/'order.json')==cfg['order_sha256']
    cells=read(HERE/'order.json')
    done=0
    def progress(r,rows):
        nonlocal done
        done+=1
        if stage=='pilot' or done%4==0 or done==total:
            emit(stage,done,total,'requests',tps=rate(rows),battery=r['health']['pct'],completed=index)
    collected=[]
    durations=[]
    for index,cell in enumerate(cells):
        queue=[by_block[p,cell['block']] for p in cell['panels']]
        print('BEGIN',index,cell,flush=True)
        dst=out/('c%04d.json'%index)
        reusable=cfg.get('completed',{}).get(str(index))
        if reusable:
            src=out.parent/reusable['run']
            assert sha(src/dst.name)==reusable['sha256']
            for file in src.glob(dst.stem+'.*'):
                shutil.copyfile(file,out/file.name)
            data=read(dst)
            rows,timing=data['rows'],data['timing']
            assert all(timing[k]==v for k,v in cell.items())
            assert [(r['panel'],r['id']) for r in rows]==[(q['panel'],i['id']) for q in queue for i in q['items']]
            done+=len(rows)
            print('RESTORED',index,reusable)
        else:
            previous_done=done
            attempt=0
            while True:
                try:
                    rows,timing=measure(resource,out,cfg,cell,queue,index,progress)
                    break
                except Pause as reason:
                    parked=out/'interrupted'/('c%04d-%d'%(index,attempt))
                    parked.mkdir(parents=True)
                    for file in out.glob(dst.stem+'.*'):
                        shutil.move(file,parked/file.name)
                    print('RELEASED',reason,'repeat whole cell after pause',index,'incomplete',done-previous_done,flush=True)
                    done=previous_done
                    attempt+=1
                    guard(out,cool=False)
            write(dst,dict(rows=rows,timing=timing))
        collected.extend(rows)
        durations.append(timing)
        print('COMPLETE',index,cell['mode'],len(rows),'decode TPS',round(rate(rows),4),'wall',round(timing['wall_s'],2),
              'events',sum(len(r.get('events',[])) for r in rows),'file',sha(dst),flush=True)
    assert done==len(collected)==total
    summary=report(collected)
    write(out/'measured.json',summary)
    write(out/'timing.json',durations)
    print('FINAL',stage,json.dumps(summary,ensure_ascii=False))
