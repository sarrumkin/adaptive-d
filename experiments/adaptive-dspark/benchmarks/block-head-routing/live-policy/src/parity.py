"""Audit only. Cycle starts stock, returns to all heads. Learned runs on its own trajectories."""
import json, time, collections
import numpy as np
from common import emit, read, sha, write, STUDY
from live_common import assets, serve, HEADS, fields, check_events
from reference import DEV, render
from router import Router
from calibration import WARM
from gentle import guard, pace
from transport import generate

def run(root,out,cfg):
    emit('cycle',0,30,'requests')
    resource=assets(root,cfg)
    ref=out.parent/cfg['reference_run']
    assert sha(ref/'reference.jsonl')==cfg['reference_sha256']
    refrows=[json.loads(line) for line in (ref/'reference.jsonl').read_text().splitlines()]
    native={(r['mode'],r['id']):r for r in refrows}
    expected=Router(root/STUDY,'augmented')
    result={'reference_run':ref.name,'requests':0,'id_diffs':0,'stop_diffs':0,'chain_diffs':0,
            'forced_chains':0,'decision_diffs':0,'feature_max_abs':0.,'expected_ids_max_abs':0.,
            'learned_chains':0,'switches':0,'after_reject':0,'verified_positions':0}
    learned=collections.Counter()
    for mode in ('cycle','augmented'):
        rows=[]
        base=out/mode
        active=mode=='augmented'
        n=6 if active else 30
        if active:
            emit('augmented',0,6,'requests',checked=result['forced_chains'],diffs=result['chain_diffs'])
        guard(out)
        t=time.monotonic()
        with serve(resource,'res-'+mode,base,audit=active) as api, base.with_suffix('.jsonl').open('x',buffering=1) as stream:
            warm=generate(api,render(api,WARM),24)
            write(out/(mode+'-warm.json'),warm)
            pace(t,cfg['active_fraction'])
            for i in range(n):
                name,prompt,key=DEV[i if active else i//5]
                target=native['ar',name]
                state=guard(out,cool=(i%5==0))
                t=time.monotonic()
                ids=render(api,prompt,name=='open')
                assert ids==target['ids']
                reply=generate(api,ids,cfg['cap'])
                pinned=HEADS[i%5] if not active else None
                r=dict(id=name,mode=mode,forced=pinned,ids=ids,health=state,**reply)
                rows.append(r)
                stream.write(json.dumps(r,ensure_ascii=False)+'\n')
                result['requests']+=1
                result['id_diffs']+=int(r['tokens']!=target['tokens'])
                result['stop_diffs']+=int(r['native_stop']!=target['native_stop'])
                print('PARITY',mode,i,name,pinned,r['timings']['draft_cycles'],r['native_stop'])
                emit(mode,i+1,n,'requests',checked=sum(z['timings']['draft_cycles'] for z in rows),
                     diffs=result['id_diffs']+result['stop_diffs']+result['chain_diffs'])
                pace(t,cfg['active_fraction'])
        events=fields(base.with_suffix('.events'))
        assert sum(e[0]==0 for e in events)==warm['timings']['draft_cycles']
        assert len(events)==warm['timings']['draft_cycles']+sum(r['timings']['draft_cycles'] for r in rows)
        if active:
            vec=np.fromfile(base.with_suffix('.audit'),dtype=[('x','<f4',(8315,)),('mu','<f8',(5,))])
            assert len(vec)==len(events)
        audit_rows=[]
        for i,r in enumerate(rows):
            ix=[j for j,e in enumerate(events) if e[0]==i+1]
            ev=[events[j] for j in ix]
            offsets=check_events(r,ev)
            result['verified_positions']+=len(ev)
            if not active:
                assert all(HEADS[e[2]]==r['forced'] for e in ev)
                chains=native[r['forced'],r['id']]['chains']
                assert len(chains)==len(ev), (r['id'],r['forced'],len(chains),len(ev))
                for k,(ch,e) in enumerate(zip(chains,ev,strict=True)):
                    result['forced_chains']+=1
                    if list(e[4:])!=ch:
                        result['chain_diffs']+=1
                        print('CHAIN MISMATCH',r['id'],r['forced'],k,ch,e[4:])
                continue
            expected.begin(r['ids'])
            for k,j in enumerate(ix):
                p=offsets[k]
                verified=r['tokens'][:p+1]
                x=vec['x'][j]
                check,_=expected.prefix.build(expected.request,verified)
                diff=float(np.abs(x[:123]-check).max())
                pred=expected.decide(verified,lfm=x[123:2171],shared=x[2171:].reshape(3,2048))
                mu=np.array([pred['expected_ids'][name] for name in HEADS])
                error=float(np.abs(mu-vec['mu'][j]).max())
                actual=HEADS[ev[k][2]]
                bad=pred['head']!=actual
                result['decision_diffs']+=int(bad)
                result['feature_max_abs']=max(diff,result['feature_max_abs'])
                result['expected_ids_max_abs']=max(error,result['expected_ids_max_abs'])
                if k:
                    result['switches']+=int(ev[k][2]!=ev[k-1][2])
                    result['after_reject']+=int(p-offsets[k-1]<5)
                learned[actual]+=1
                result['learned_chains']+=1
                audit_rows.append(dict(id=r['id'],pos=p,feature_error=diff,mu_error=error,expected=mu.tolist(),
                    observed=vec['mu'][j].tolist(),decision=actual,reference=pred['head']))
        if active:
            write(out/'audit.json',audit_rows)
    result['counts']=dict(learned)
    write(out/'parity.json',result)
    print('FINAL parity',json.dumps(result))
    assert result['requests']==36 and result['forced_chains']==593 and result['learned_chains']>0
    assert result['chain_diffs']==result['id_diffs']==result['stop_diffs']==result['decision_diffs']==0
    assert result['feature_max_abs']<1e-5 and result['expected_ids_max_abs']<1e-4
