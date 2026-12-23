"""Independently verify every recorded decision, including after rejected proposals."""
import collections, hashlib, json, struct, sys
import numpy as np
from evidence import HERE, archive

PREVIOUS=HERE.parent/'learned-policy'
sys.path.insert(0,str(PREVIOUS/'src'))
from router import Router
from controls import HEADS

WIDTHS=[128000,32768,8192,8192,8192]

def unpack(data,prefix,rows):
    events=list(struct.iter_unpack('<9i',data.raw(prefix+'.events')))
    warm=data.json(prefix+'-warm.json')['timings']['draft_cycles']
    assert [e[0] for e in events]==[0]*warm+[
        i for i,r in enumerate(rows,1) for _ in range(r['timings']['draft_cycles'])]
    return events,warm

def confirm(row,ev):
    tokens=row['tokens']
    offsets=[]
    for j,e in enumerate(ev):
        req,pos,h,n,anchor,*proposal=e
        assert 0<=h<5 and WIDTHS[h]==n and len(proposal)==4
        p=pos-len(row['ids'])
        assert p>=0 and anchor==tokens[p]
        if j==0:
            assert p==0
        else:
            k=offsets[-1]
            assert 0<=p-k-1<=4
            assert list(ev[j-1][5:5+p-k-1])==tokens[k+1:p]
        offsets.append(p)
    return offsets

def audit():
    with archive('reference') as (_,reference,record):
        raw=reference.raw('reference.jsonl')
        info=reference.json('reference-summary.json')
        assert info['sha256']==hashlib.sha256(raw).hexdigest()
        native={(r['mode'],r['id']):r for r in reference.jsonl('reference.jsonl')}
        assert len(native)==36
        for (_,key),r in native.items():
            for field in ('ids','tokens','native_stop'):
                assert r[field]==native['ar',key][field]
    with archive('build') as (code,data,build):
        build_info=data.json('build.json')
        assert build_info==json.loads((HERE/'engine/build.json').read_bytes())
        for name,value in build_info['changes'].items():
            assert hashlib.sha256(code.raw(name)).hexdigest()==value
            assert code.raw(name)==(HERE/'engine'/name).read_bytes()
        assert build_info['bundle']['heads']==list(HEADS)
        assert build_info['bundle']['sizes']==WIDTHS
    engine=Router(PREVIOUS,'augmented')
    with archive('parity') as (source,data,meta):
        assert meta['config']['reference_run']==record['run_id']
        assert meta['config']['build_run']==build['run_id']
        for name in ('features','policy','samples','router'):
            assert (PREVIOUS/'src'/(name+'.py')).read_bytes()==source.raw(name+'.py')
        summary=data.json('parity.json')
        assert summary['reference_run']==record['run_id']
        forced=choices=changes=after_reject=0
        mx=err=0.
        counts=collections.Counter()
        for stage in ('cycle','augmented'):
            rows=data.jsonl(stage+'.jsonl')
            events,warm=unpack(data,stage,rows)
            if stage=='augmented':
                state=np.frombuffer(data.raw(stage+'.audit'),dtype=[('x','<f4',(8315,)),('mu','<f8',(5,))])
                assert len(state)==len(events)
                assert np.isfinite(state['x']).all() and np.isfinite(state['mu']).all()
            for i,r in enumerate(rows,1):
                gold=native['ar',r['id']]
                assert all(gold[k]==r[k] for k in ('ids','tokens','native_stop'))
                ix=[j for j,e in enumerate(events) if e[0]==i]
                ev=[events[j] for j in ix]
                positions=confirm(r,ev)
                if stage=='cycle':
                    name=HEADS[(i-1)%5]
                    assert r['forced']==name and all(HEADS[e[2]]==name for e in ev)
                    assert [list(e[4:]) for e in ev]==native[name,r['id']]['chains']
                    forced+=len(ev)
                else:
                    engine.begin(r['ids'])
                    for j,k in enumerate(ix):
                        seen=r['tokens'][:positions[j]+1]
                        x=state[k]['x']
                        features,_=engine.prefix.build(engine.request,seen)
                        mx=max(mx,float(np.abs(x[:123]-features).max()))
                        pred=engine.decide(seen,lfm=x[123:2171],shared=x[2171:].reshape(3,2048))
                        choice=HEADS[ev[j][2]]
                        assert pred['head']==choice and pred['k']==4
                        mu=[pred['expected_ids'][key] for key in HEADS]
                        err=max(err,float(np.abs(mu-state[k]['mu']).max()))
                        counts[choice]+=1
                        choices+=1
                        if j:
                            changes+=int(ev[j][2]!=ev[j-1][2])
                            after_reject+=int(positions[j]-positions[j-1]<5)
        assert mx<1e-5 and err<1e-4
        assert summary['forced_chains']==forced==info['blocks']
        assert summary['learned_chains']==choices and summary['counts']==dict(counts)
        assert summary['switches']==changes and summary['after_reject']==after_reject
        assert all(summary[k]==0 for k in ('decision_diffs','chain_diffs','id_diffs','stop_diffs'))
        return summary

if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
