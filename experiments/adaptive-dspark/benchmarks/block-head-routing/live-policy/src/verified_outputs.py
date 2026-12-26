"""Exploratory analyses of existing Public and Russian data, without new generation."""
import argparse
from collections import Counter
import json

import numpy as np

from analyze_live import digest, load_run, pool
from evidence import HERE, archive
from workload import CELLS, FIXED, LEARNED


def identical(left, right):
    return left['tokens'] == right['tokens'] and left['native_stop'] == right['native_stop']


def paired(candidate, control):
    """Keep both passes and both language versions of each source function together."""
    blocks = sorted({r['block'] for r in candidate})
    def by_block(group):
        assert {r['block'] for r in group} == set(blocks)
        return [pool([r for r in group if r['block'] == b]) for b in blocks]
    x = np.column_stack((by_block(candidate), by_block(control)))
    def delta(v):
        return 100 * (v[...,0] * v[...,3] / (v[...,1] * v[...,2]) - 1)
    n = len(blocks)
    draws = np.random.default_rng(20261223).integers(n, size=(10000,n))
    gains = delta(x)
    return dict(blocks=n, wins=int((gains > 0).sum()), gain_pct=float(delta(x.sum(0))),
                interval_pct=np.percentile(delta(x[draws].sum(1)), [2.5,97.5]).tolist(),
                by_block_pct=dict(zip(map(str,blocks),gains.tolist())),
                omit_one_min_pct=float(delta(x.sum(0)-x).min()))


def speed(rows):
    tokens, seconds = pool(rows)
    return dict(tps=tokens/seconds, tokens=tokens, decode_s=seconds,
                mean_response_s=sum(r['seconds'] for r in rows)/len(rows))


def programming():
    cfg, raw, _ = load_run('test')
    assert cfg['selection']['public']['fixed'] == FIXED
    scores = (HERE/'test-quality.json').read_bytes()
    grades = json.loads(scores)['panels']['public']
    modes = ('ar', 'stock', FIXED, LEARNED)
    values = {(r['id'],r['repetition'],r['mode']): r for r in raw
              if r['cell'] in CELLS['code'] and r['mode'] in modes and r['panel']=='public'}
    ids = sorted({uid for uid,_,_ in values})
    assert len(ids)==24 and len(values)==24*2*len(modes)
    for uid in ids:
        for mode in ('ar',LEARNED):
            a,b = [values[uid,p,mode] for p in (0,1)]
            score = grades[mode]['items'][uid]
            assert identical(a,b) and not score['repeat_diff']
            assert score['capped']==(a['native_stop']=='limit')
            assert score['complete_pass']==(score['tests'] and score['declaration'])
        for p in (0,1):
            # The two controls need no separate grading when outputs are identical.
            assert all(identical(values[uid,p,m],values[uid,p,LEARNED]) for m in ('stock', FIXED))
    def passed(uid,mode='ar'):
        return grades[mode]['items'][uid]['complete_pass']
    def finished(uid):
        return values[uid,0,'ar']['native_stop']=='eos'
    def summarize(subset):
        groups = {m:[values[u,p,m] for p in (0,1) for u in subset] for m in modes}
        counts = {m:sum(passed(u,m) for u in subset) for m in ('ar',LEARNED)}
        diffs = {m:sum(not identical(a,b) for a,b in zip(groups['ar'],groups[m])) for m in modes[1:]}
        return dict(ids=subset, languages=dict(Counter(values[u,0,'ar']['cell'] for u in subset)),
                    passed=counts, ar_mismatches=diffs, speed={m:speed(g) for m,g in groups.items()},
                    contrasts={m:paired(groups[LEARNED],groups[m]) for m in (FIXED,'stock')})
    # Subset membership only uses AR checks. No filter on speed or candidate output.
    cases = dict(all_code=ids, ar_pass=[u for u in ids if passed(u)],
                 ar_pass_eos=[u for u in ids if passed(u) and finished(u)],
                 ar_other=[u for u in ids if not passed(u)])
    return dict(quality_sha256=digest(scores), **{k:summarize(us) for k,us in cases.items()})


def russian():
    # Allow hindsight over two measured fixed heads, at the same L4 as the router.
    with archive('russian-long') as (src, data, _):
        order = src.json('russian-long.json')['order']
        groups = {}
        for i,q in enumerate(order):
            g = {}
            for j,m in enumerate(q['modes']):
                r, = data.json(f'c{i*8+j:04d}.json')['rows']
                assert (r['id'],r['mode'],r['block'])==(q['id'],m,i)
                g[m] = r
            groups[q['id']] = g
    route, heads = 'round-l4', ('full','gazeta')
    def summarize(keys):
        best = {k:max(heads,key=lambda h:speed([groups[k][h]])['tps']) for k in keys}
        a = [groups[k][route] for k in keys]
        b = [groups[k][best[k]] for k in keys]
        return dict(fixed_choice=best, round_l4=speed(a), best_fixed=speed(b),
                    mismatches=sum(not identical(x,y) for x,y in zip(a,b)),contrast=paired(a,b))
    matched = [k for k,g in groups.items() if all(identical(g['ar'],g[h]) for h in (*heads,route))]
    return dict(all_tasks=summarize(groups), all_match_ar=summarize(matched))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save',action='store_true')
    args = parser.parse_args()
    result = dict(programming=programming(), russian=russian())
    path = HERE/'verified-outputs.json'
    payload = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if args.save:
        path.write_text(payload)
    else:
        assert path.read_text()==payload
    print(path.name, 'saved' if args.save else 'verified')
