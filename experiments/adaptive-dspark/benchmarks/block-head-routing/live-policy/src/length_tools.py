"""Independent single-slot validation of the physical batches and trained length choices."""
import collections
import math
import struct
import numpy as np
from projection import monotone
from scheduler import allocations, schedule

COLUMNS=('request cycle policy pos anchor cap k wanted length accept_limit '
         'issued accepted last h start_us draft_us target_us '
         'graph_d logits_d build_d alloc_d reuse_d graph_t logits_t build_t alloc_t reuse_t '
         'previous_length mu').split()
COLUMNS.extend(f'{name}{j}' for name in ('id','raw','s') for j in range(4))
assert len(COLUMNS)==41
RECORD=struct.Struct('<%dd'%len(COLUMNS))
LIVE='res-augmented'


def records(raw):
    result=collections.defaultdict(list)
    for values in RECORD.iter_unpack(raw):
        row={key:(val if key=='mu' or key.startswith(('raw','s0','s1','s2','s3')) else int(val))
             for key,val in zip(COLUMNS,values)}
        assert all(math.isfinite(x) for x in values)
        assert row['cycle']==len(result[row['request']])
        result[row['request']].append(row)
    return result


def verify(r,items,prices=None,live=None):
    """Check all executed decisions. A zero-length draft still paid for a DSpark call."""
    tokens=r['tokens']
    assert r['prompt_length']==len(r['ids'])==r['timings']['prompt_n']
    assert r['timings']['predicted_n']==len(tokens)
    assert r['accepted']==sum(e['accepted'] for e in items)
    assert r['proposed']==sum(e['length'] for e in items)
    assert r['timings']['draft_cycles']==sum(e['length']>0 for e in items)
    if r['engine']=='ar':
        assert not items
        return
    if live is not None:
        assert len(live)==len(items)
    if not items:
        assert len(tokens)==1
        return
    z=np.asarray([[e[f'raw{i}'] for i in range(4)] for e in items])
    survival=np.asarray([[e[f's{i}'] for i in range(4)] for e in items])
    assert np.isfinite(z).all() and (z>=0).all() and (z<=1).all()
    if r['engine']==LIVE:
        np.testing.assert_allclose(survival,monotone(z),rtol=0,atol=1e-12)
        np.testing.assert_allclose(survival.sum(1)+1,[e['mu'] for e in items],rtol=0,atol=1e-12)
    else:
        np.testing.assert_allclose(survival,np.cumprod(z,axis=1),rtol=0,atol=1e-12)
    next_index=0
    prev=0
    for j,e in enumerate(items):
        assert e['policy']==r['policy'] and e['request']==r['request'] and e['cycle']==j
        k,l=e['k'],e['length']
        assert e['graph_d']==k and e['graph_t']==l+1 and e['logits_t']==l+1
        assert e['target_us']>0 and e['draft_us']>0 and e['previous_length']==prev
        assert e['pos']==len(r['ids'])+next_index and tokens[next_index]==e['anchor']
        assert e['cap']==r['cap']-next_index-2>0
        assert 0<=l<=k and e['accepted']+1==e['issued'] and e['accepted']<=min(e['accept_limit'],l)
        proposals=[e[f'id{i}'] for i in range(k)]
        if live is not None:
            v=live[j]
            assert (v[1],v[2],v[4],list(v[5:]))==(e['pos'],e['h'],e['anchor'],proposals)
        issued=proposals[:e['accepted']]+[e['last']]
        if e['accepted']<min(e['accept_limit'],l):
            assert e['last']!=proposals[e['accepted']]
        remain=len(tokens)-1-next_index
        assert tokens[next_index+1:next_index+1+len(issued)]==issued[:remain]
        next_index+=len(issued)
        if e['policy']==40:
            assert prices and len(prices)==5
            costs={n+1:prices[n-1]+(prices[-1] if prev and prev!=n else 0.)
                   for n in range(1,min(4,e['cap'])+1)}
            if r['engine']==LIVE:
                # The predictor emits an unconditional survival curve, not hazard rates.
                curve=np.minimum.accumulate(survival[j]).tolist()
                _,lengths,_=max(allocations([curve],costs),key=lambda a:a[2]/costs[a[0]])
            else:
                _,lengths,_=schedule([z[j].tolist()],costs)
            assert lengths==(l+1,),(r['id'],j,l,lengths)
        elif e['policy']==49:
            wanted=next((i for i,x in enumerate(z[j]) if x<float(np.float32(r['threshold']))),4)
            assert e['wanted']==wanted
        elif e['policy']==22:
            assert k==e['wanted']==2
        elif 41<=e['policy']<=44:
            assert e['wanted']==e['policy']-40 and k==4
        elif e['policy']==45:
            assert k==e['wanted']==4 and e['accept_limit']==2
        else:
            assert e['policy']>=100 and not e['accepted']
        assert l==min(e['cap'],e['wanted'])
        prev=l
    # A final plain AR token can be emitted at the cap, and an accepted EOS can
    # end a speculative block before its would-be bonus token.
    if next_index<len(tokens)-1:
        assert next_index==r['cap']-2 and len(tokens)==r['cap']
    if next_index>len(tokens)-1:
        assert r['native_stop']=='eos'


def metric(rows):
    n=sum(len(r['tokens'])-1 for r in rows)
    d=sum(r['timings']['predicted_ms'] for r in rows)/1000
    return n,d


def summarize(rows):
    n,d=metric(rows)
    events=[e for r in rows for e in r['rounds']]
    def freq(key,which=events):
        return dict(sorted(collections.Counter(str(e[key]) for e in which).items()))
    def total(key):
        return sum(e[key] for e in events)
    return dict(n=len(rows),counted=n,decode_s=d,tps=n/d if n else 0.,
                response_s=sum(r['seconds'] for r in rows),capped=sum(r['native_stop']=='limit' for r in rows),
                rounds=len(events),draft_rows=total('graph_d'),target_rows=total('graph_t'),
                proposed=total('length'),accepted=total('accepted'),k=freq('k'),verification=freq('length'),
                unconstrained=freq('length',[e for e in events if e['cap']>=4]),
                zero_length=sum(e['length']==0 for e in events),
                changes=sum(e['cycle']>0 and e['length']!=e['previous_length'] for e in events),
                heads=freq('h'),target_builds=sum(e['reuse_t']==0 for e in events),
                build_t_us=total('build_t'),alloc_t_us=total('alloc_t'),target_us=total('target_us'),
                build_d_us=total('build_d'),alloc_d_us=total('alloc_d'),draft_us=total('draft_us'),
                us_per_round=1e6*d/len(events) if events else None)


def aggregate(rows):
    groups=collections.defaultdict(list)
    for r in rows:
        groups[r['mode']].append(r)
    def key(r):return r['block'],r['repetition'],r['id'],r['cap']
    ar={key(r):r for r in rows if r['engine']=='ar'}
    assert len(ar)==sum(r['engine']=='ar' for r in rows)
    result={}
    for mode,group in groups.items():
        stats=summarize(group)
        if ar:
            assert all(key(r) in ar and ar[key(r)]['ids']==r['ids'] for r in group)
            stats.update(ar_token_diff=sum(r['tokens']!=ar[key(r)]['tokens'] for r in group),
                         ar_stop_diff=sum(r['native_stop']!=ar[key(r)]['native_stop'] for r in group))
        result[mode]=stats
    return result
