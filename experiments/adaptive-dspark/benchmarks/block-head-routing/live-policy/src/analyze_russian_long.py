"""Recompute the eight paired comparisons from archived outputs and binary traces."""
import argparse
from collections import Counter
import hashlib
import json
import re
import struct
import numpy as np
from evidence import HERE, archive
from length_tools import LIVE, aggregate, metric, records, verify

NAME = 'russian-long'
DYN, L2, L4 = 'round-dynamic', 'round-l2', 'round-l4'
MODES = ('ar', 'stock', 'full', 'gazeta', 'once', L4, L2, DYN)
SLOT = {'full': 0, 'gazeta': 2, 'once': 7, L4: 5, L2: 5, DYN: 5}
HEADS = ['full', 'fr32', 'gazeta', 'python', 'spanish']
SIZES = [128000, 32768, 8192, 8192, 8192]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def same(a, b):
    return a['tokens'] == b['tokens'] and a['native_stop'] == b['native_stop']


def signature(r):
    return [tuple(e[k] for k in ('pos', 'anchor', 'h', 'id0', 'id1', 'id2', 'id3'))
            for e in r['rounds']]


def check_cell(data, path, r, prices):
    mode = r['mode']
    log = data.raw(path+'.log').decode(errors='replace')
    cmd = json.loads(log.splitlines()[0].removeprefix('COMMAND '))
    assert all(cmd[cmd.index(k)+1] == v for k, v in
               [('-c', '4096'), ('-np', '1'), ('-t', '1'), ('-ngl', '99')])
    assert 'n_slots = 1, n_ctx_slot = 4096' in log and log.count('launch_slot_: id  0') == 2
    assert log.count('truncated = 0') == 2
    ms, n = re.findall(r'\|\s+eval time =\s+([0-9.]+) ms /\s+(\d+) tokens', log)[-1]
    assert int(n) == len(r['tokens']) and abs(float(ms)-r['timings']['predicted_ms']) < .006
    assert r['concurrent'] == r['submitted'] == r['request'] == 1
    assert r['timings']['cache_n'] == 0 and r['content_tokens'] == len(r['tokens'])-1
    assert r['tokens'][-1] in r['eos_ids'] and r['native_stop'] == 'eos'
    assert r['policy'] == {L2:42, DYN:40}.get(mode, 44)
    assert ('LIVE_K4 mode=' in log) == (mode in SLOT)
    if mode == 'ar':
        assert '-md' not in cmd and r['engine'] == 'ar' and not r['rounds']
        verify(r, [])
        return
    assert cmd[cmd.index('--spec-draft-n-max')+1] == '4'
    events = records(data.raw(path+'.len.events'))[1]
    actions = None
    if mode in SLOT:
        assert f'LIVE_K4 mode={SLOT[mode]} device=MTL0' in log
        actions = [x for x in struct.iter_unpack('<10i', data.raw(path+'.events')) if x[0] == 1]
        assert len(actions) == len(events) > 0
        calls = [x[-1] for x in actions]
        assert calls == r['decisions']
        expected = list(range(1, len(events)+1)) if SLOT[mode] == 5 else [int(mode == 'once')]*len(events)
        assert calls == expected
        if mode in ('full', 'gazeta', 'once'):
            head = actions[0][2] if mode == 'once' else SLOT[mode]
            assert all(x[2] == head for x in actions)
        for e, a in zip(events, actions):
            assert (e['pos'], e['anchor']) == (a[1], a[4]) and SIZES[a[2]] == a[3]
            assert [e[f'id{i}'] for i in range(4)] == list(a[5:9])
            if e['h'] == -1:
                assert mode in ('full', 'gazeta') or (mode == 'once' and e['cycle'] > 0)
                assert e['mu'] == 0 and all(e[f'raw{i}'] == e[f's{i}'] == 0 for i in range(4))
                e['h'] = a[2]
            assert e['h'] == a[2]
    assert events == r['rounds']
    if mode in (DYN, L2, L4, 'stock'):
        # Includes independent allocation for every dynamic round.
        verify(r, events, prices, [a[:-1] for a in actions] if actions else None)
    else:
        assert r['proposed'] == sum(e['length'] for e in events)
        assert r['accepted'] == sum(e['accepted'] for e in events)
    for e in events:
        pos = e['pos']-len(r['ids'])
        assert r['tokens'][pos] == e['anchor'] and e['k'] == e['graph_d'] == 4
        assert e['graph_t'] == e['logits_t'] == e['length']+1
        assert e['policy'] == r['policy'] and e['length'] == min(e['cap'], e['wanted'])
        if mode != DYN:
            assert e['wanted'] == (2 if mode == L2 else 4)
        issued = [e[f'id{i}'] for i in range(e['accepted'])]+[e['last']]
        assert r['tokens'][pos+1:pos+1+len(issued)] == issued[:len(r['tokens'])-pos-1]


def load():
    with archive(NAME) as (src, data, meta):
        cfg = meta['config']
        log = (HERE / meta['log']).read_text()
        assert meta['commit'] in log and cfg['active_fraction'] == .28
        for name in ('scheduler.py', 'projection.py'):
            assert src.raw(name) == (HERE / 'src' / name).read_bytes()
        for name, folder, key in [('russian-long.json', 'data', 'inputs_sha256'),
                                  ('russian-long-protocol.md', '', 'protocol_sha256')]:
            raw = src.raw(name)
            assert raw == (HERE / folder / name).read_bytes() and digest(raw) == cfg[key]
        design = src.json('russian-long.json')
        assert data.json('build.json')['bundle']['sha256'] == cfg['bundle_sha256']
        for stage, key in [('fixed_l', 'fixed_l'), ('cal', 'fixed_vocab')]:
            with archive(stage) as (_, old, previous):
                assert previous['run_id'] == cfg[key]['run'] and digest(old.raw('measured.json')) == cfg[key]['sha']
                cal = old.json('measured.json')
                if stage == 'cal':
                    assert all(cal['public']['res-stock']['tps'] >= cal['public']['res-'+h]['tps'] for h in HEADS[1:])
                else:
                    series = [cal[f'{LIVE}-{p}'] for p in range(41,45)]
                    assert np.argmax([r['tps'] for r in series]) == 1
                    np.testing.assert_allclose([1e6*r['decode_s']/r['rounds'] for r in series], cfg['prices'][LIVE][:4])
        sums = re.findall(r'^COMPLETE \d+ (?!dev ).* ([0-9a-f]{64})$', log, re.M)
        assert len(sums) == 64 == cfg['requests']
        assert all(set(col) == set(MODES) for col in zip(*(q['modes'] for q in design['order'])))
        groups = {}
        last = 0
        for block, (spec, item) in enumerate(zip(design['order'], design['items'], strict=True)):
            uid = item['id']
            assert uid == spec['id'] and set(spec['modes']) == set(MODES)
            group = groups[uid] = {}
            for slot, mode in enumerate(spec['modes']):
                index = block*8+slot
                path = f'c{index:04d}'
                raw = data.raw(path+'.json')
                assert digest(raw) == sums[index]
                cell = json.loads(raw)
                assert last <= cell['unix_ns'] < cell['finished_ns']
                last = cell['finished_ns']
                r, = cell['rows']
                assert data.jsonl(path+'.jsonl') == [{k:v for k,v in r.items() if k not in ('rounds','decisions')}]
                assert (r['id'],r['mode'],r['block'],r['slot'],r['server']) == (uid,mode,block,slot,index)
                assert r['cap'] == 3584 and len(r['ids']) == item['prompt_tokens']
                assert r['ids'][0] == 124894 and r['ids'][-3:] == [124901,124902,8]
                check_cell(data, path, r, cfg['prices'][LIVE])
                group[mode] = r
            assert all(r['ids'] == group['ar']['ids'] for r in group.values())
            assert len({signature(group[m])[0] for m in ['once', L4, L2, DYN]}) == 1
        rows = [r for g in groups.values() for r in g.values()]
        total = aggregate(rows)
        expected = data.json('comparison.json')
        assert total == data.json('measured.json') == json.loads(log.split('FINAL TPS ')[-1].splitlines()[0])
        assert expected == json.loads(log.split('FINAL CONTRASTS ')[-1].splitlines()[0])
    return groups, total, expected


def contrast(groups, a, b):
    x, y = [np.array([metric([g[m]]) for g in groups.values()]) for m in (a, b)]
    def pct(x, y):
        return 100*((x[...,0]/x[...,1])/(y[...,0]/y[...,1])-1)
    draws = np.random.default_rng(20261225).integers(0, len(groups), (10000, len(groups)))
    # Each row of weights resamples a whole prompt with all modes together.
    weights = np.array([np.bincount(d, minlength=len(groups)) for d in draws])
    each = pct(x,y)
    return dict(pct=float(pct(x.sum(0),y.sum(0))), wins=int((each>0).sum()),
                by_task=dict(zip(groups,each.tolist())),
                interval=np.quantile(pct(weights@x,weights@y),[.025,.975]).tolist(),
                leave_one_out=pct(x.sum(0)-x, y.sum(0)-y).tolist(),
                mismatches=sum(not same(g[a],g[b]) for g in groups.values()))


def analyze(groups, total, expected):
    pairs = {}
    for pair in [*expected, 'round-l2_vs_round-l4', 'round-l2_vs_stock', 'round-dynamic_vs_once']:
        a,b = pair.split('_vs_')
        stats = pairs[pair] = contrast(groups,a,b)
        if pair in expected:
            for k,v in stats.items():
                if k == 'by_task':
                    assert v == expected[pair][k]
                else:
                    np.testing.assert_allclose(v, expected[pair][k], atol=1e-10,rtol=0)
        exact = {uid:g for uid,g in groups.items() if same(g['ar'],g[a]) and same(g['ar'],g[b])}
        stats['ar_matched_only'] = dict(n=len(exact),pct=contrast(exact,a,b)['pct'])
    tasks, texts, aa = {}, [], {}
    for uid,g in groups.items():
        answers = {}
        info = {}
        for m in MODES:
            r = g[m]
            n,d = metric([r])
            heads = [e['h'] for e in r['rounds']]
            ar = g['ar']['tokens']
            first_diff = next((i+1 for i,(u,v) in enumerate(zip(ar,r['tokens'])) if u!=v),None)
            info[m] = dict(tps=n/d, response_s=r['seconds'], tokens=r['content_tokens'],
                           stop=r['native_stop'], first_diff_ar=first_diff,
                           switches=sum(u!=v for u,v in zip(heads,heads[1:])),
                           heads=dict(Counter(HEADS[h] for h in heads if h>=0)),
                           lengths=dict(Counter(e['length'] for e in r['rounds'] if e['cap']>=4)))
            answers.setdefault(r['text'],[]).append(m)
        for text, modes in answers.items():
            texts.append(dict(id=uid,modes=modes,text=text))
        head = HEADS[g['once']['rounds'][0]['h']]
        if head in g and signature(g['once']) == signature(g[head]):
            assert same(g['once'], g[head])
            aa[uid] = head
        tasks[uid] = info
    def rate(rows):
        n,d = metric(rows)
        return n/d
    diagnostic = dict(fixed=aa)
    if aa:
        once = rate([groups[u]['once'] for u in aa])
        fixed = rate([groups[u][m] for u,m in aa.items()])
        diagnostic.update(once=once, fixed_tps=fixed, pct=100*(once/fixed-1),
                          by_task={u:100*(tasks[u]['once']['tps']/tasks[u][m]['tps']-1) for u,m in aa.items()})
    return dict(total=total, comparisons=pairs, tasks=tasks, duplicate_proposals=diagnostic), texts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    result, answers = analyze(*load())
    for name,obj in [('russian-long.json',result), ('data/russian-long-answers.json',answers)]:
        path = HERE / name
        raw = json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        if args.write:
            path.write_text(raw)
        else:
            assert json.loads(raw) == json.loads(path.read_bytes())
    print('Verified',len(result['tasks']),'tasks,',len(answers),'distinct answers,',
          sum(m['rounds'] for m in result['total'].values()),'rounds.')
