"""Exploratory scope checks on the frozen model and existing live K4 measurements."""
from collections import Counter
import argparse
import gzip
import json

import numpy as np

from analyze_live import HEADS, compare, digest, load_run, pool
from evidence import HERE, archive
from workload import CELLS, FIXED, LEARNED


STUDY = HERE.parent / 'learned-policy'
TEXT = ('FLORES-en-ru', 'FLORES-ru-es', 'XQuAD-ru', 'MGSM-ru', 'MGSM-es')
OTHER_TEXT = ('FLORES-es-de', 'XQuAD-de', 'MGSM-ja')
CODE = CELLS['code']


def read(file):
    return json.loads(file.read_bytes())


def training():
    labels = STUDY / 'data/labels'
    model = read(STUDY / 'data/models/augmented/model.json')
    weights = STUDY / 'data/models/augmented/weights.npz'
    assert model == read(STUDY / 'decision.json')['candidates']['augmented']['model']
    assert read(labels / 'schema.json')['lex'][-4:] == ['reasoning','before','code','after']
    with np.load(weights) as w:
        assert np.all(w['scale'][119:123] > 0) and np.all(np.linalg.norm(w['a'][119:123], axis=1)>0)
    assert digest(weights.read_bytes()) == model['weights_sha256']
    info, prompts = {}, {}
    for subset in model['training']:
        metadata = read(labels / (subset+'.json'))
        with np.load(labels / (subset+'.npz')) as a:
            info[subset] = dict(examples=len(a['position']), max_output_cap=max(r['cap'] for r in metadata),
                                max_anchor_1based=int(a['position'].max())+1)
        if subset in ('train','direct_train'):
            with gzip.open(STUDY / 'data/teacher' / (subset+'-prompts.jsonl.gz'), 'rt') as f:
                rows = list(map(json.loads, f))
            assert [r['id'] for r in rows] == [r['id'] for r in metadata]
            mixed = [r for r in rows if r['panel']=='mixed' and r['id'].endswith('/ru')]
            prompts[subset] = {r['id']:r['prompt'] for r in mixed}
            assert all('функцию на Python' in r['prompt'] and 'разбери один пример' in r['prompt'] for r in mixed)
            info[subset].update(ru_mixed=len(mixed), ru_mixed_with_three_phases=sum(
                all(r['phases'].get(k,0) for k in ('before','code','after'))
                for r in metadata if r['id'] in prompts[subset]))
    assert prompts['train']==prompts['direct_train']
    assert sum(r['examples'] for r in info.values())==model['train_examples']
    return model['weights_sha256'], info


def long_check(info, weights):
    cfg, rows, _ = load_run('long-mixed')
    with archive('long-mixed') as (code,data,meta):
        assert data.json('build.json')['bundle']['weights']==cfg['weights_sha256']==weights
        assert b'int part=phase();' in code.raw('live-k4.cpp')
        assert b'x[i++]=part==j' in code.raw('live-k4.cpp')
        order = code.json('long-mixed.json')['order']
    limit = max(s['max_output_cap'] for s in info.values())
    slots = {m:[s['modes'].index(m)+1 for s in order] for m in order[0]['modes']}
    detail = {}
    for r in rows:
        if r['mode']!=LEARNED or r['repetition']!=0:
            continue
        repeat, = [v for v in rows if v['id']==r['id'] and v['mode']==LEARNED and v['repetition']==1]
        assert r['events']==repeat['events']
        positions = [e[0] - len(r['ids'])+1 for e in r['events']]
        detail[r['id']] = dict(rounds=len(positions), after_train_cap=sum(p>limit for p in positions),
                               first=HEADS[r['events'][0][1]])
    after=sum(v['after_train_cap'] for v in detail.values())
    n=sum(v['rounds'] for v in detail.values())
    return dict(order_1based=slots, one_pass=detail, run_id=meta['run_id'],
                after_cap=after, rounds=n, after_cap_pct=100*after/n)


def evaluate(rows, labels):
    groups = {m:[r for r in rows if r['mode']==m and r['cell'] in labels]
              for m in (FIXED,LEARNED,'stock')}
    routed = groups[LEARNED]
    n = len({r['block'] for r in routed})
    assert len(routed)==n*len(labels)*2
    rates, contrasts = {}, {}
    for mode, sample in groups.items():
        ids, seconds = pool(sample)
        rates[mode] = ids/seconds
        if mode!=LEARNED:
            contrasts[mode] = compare(groups,mode,bootstrap=n==12)
    identical = {(r['id'],r['repetition']):(r['tokens'],r['native_stop']) for r in routed}
    for sample in groups.values():
        assert all(identical[r['id'],r['repetition']]==(r['tokens'],r['native_stop']) for r in sample)
    return dict(prompts=len(routed)//2, blocks=n, cells=labels, tps=rates, comparisons=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    weights, info = training()
    summary = dict(training=info, long_mixed=long_check(info,weights))
    assert Counter(TEXT+OTHER_TEXT+CODE)==Counter(sum(CELLS.values(),()))
    for stage in ('cal','test'):
        cfg,rows,_=load_run(stage)
        assert cfg['weights_sha256']==weights and cfg['panels']==['public']
        summary[stage] = {k:evaluate(rows,labels) for k,labels in (
            ('ru_es',TEXT),('de_ja',OTHER_TEXT),('programming',CODE),
            ('ru_es_no_math',TEXT[:3]),('de_no_math',OTHER_TEXT[:2]))}
        summary[stage]['per_cell_pct'] = {c:evaluate(rows,(c,))['comparisons'][FIXED]['gain_pct']
                                          for c in TEXT+OTHER_TEXT+CODE}
        summary[stage]['run_id']=next(r['run_id'] for r in read(HERE/'runs.json') if r['stage']==stage)
    out=HERE/'generalization.json'
    payload=json.dumps(summary,indent=2,allow_nan=False)+'\n'
    if args.save:
        out.write_text(payload)
    else:
        assert out.read_text()==payload
    print(out.name,'saved' if args.save else 'verified')


if __name__=='__main__':
    main()
