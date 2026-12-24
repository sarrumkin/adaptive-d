"""Reconstruct trained length decisions and shape experiments from preserved ORX files."""
import argparse, collections, hashlib, json, statistics, struct
from pathlib import Path
import numpy as np
from evidence import HERE,archive
from length_tools import LIVE,aggregate,metric,records,verify


def digest(b):
    return hashlib.sha256(b).hexdigest()


def audit_selection(cfg,source):
    """Reconstruct the vocabulary, controls, costs and selected policy without test outputs."""
    phase=cfg['phase']
    native=cfg['native']
    with archive('cal') as (_,data,_):
        baseline=data.json('measured.json')['public']
        assert native==max(('stock','fr32','gazeta','python','spanish'),key=lambda h:baseline[h]['tps'])
    with archive('build') as (_,data,_):
        assert data.json('bundle.json')['sha256']==cfg['bundle_sha256']
    stages=['geometry','fixed_l','adaptive_l','held_l']
    for j in range(1,stages.index(phase)+1):
        parent=stages[j-1]
        with archive(parent) as (_,data,meta):
            assert meta['config']['depth_inputs']==cfg['depth_inputs']
            assert meta['config']['length_patch']==cfg['length_patch']
            assert meta['config']['depth_header']==cfg['depth_header']
            assert cfg[stages[j]+'_parent']==dict(run=meta['run_id'],sha=digest(data.raw('measured.json')))
            if parent=='geometry':
                assert cfg['depth_build']==meta['run_id'] and digest(data.raw('build.json'))==cfg['depth_sha256']
                assert cfg['penalty']==source.json('shape-prices.json')==json.loads(
                    (HERE/'geometry.json').read_bytes())['penalty_us']
            elif parent=='fixed_l':
                totals=data.json('measured.json')
                for engine in (native,LIVE):
                    options={m:totals[f'{engine}-{m}'] for m in range(41,45)}
                    assert cfg['winners'][engine]==max(options,key=lambda m:options[m]['tps'])
                    adjusted=[]
                    for opt in reversed(list(options.values())):
                        price=1e6*opt['decode_s']/opt['rounds']
                        if adjusted and price>=.99*min(adjusted):
                            price=max(price,min(adjusted))
                        adjusted.insert(0,price)
                    assert cfg['prices'][engine]==adjusted+[cfg['penalty'][engine]]
                    assert (engine in cfg['adaptive'])==(min(adjusted)<adjusted[-1])
                labels={0:f'{native}-44',**{v:f'{native}-p{v}' for v in (.25,.5,.75)}}
                assert cfg['threshold']==max(labels,key=lambda v:totals[labels[v]]['tps'])
            elif parent=='adaptive_l':
                totals=data.json('measured.json')
                assert cfg['preferred']==max(cfg['adaptive'],key=lambda x:totals[x+'-40']['tps'])
                assert all(meta['config'][k]==cfg[k] for k in ('prices','threshold','winners','adaptive'))


def read_run(name):
    with archive(name) as (source,saved,meta):
        cfg=meta['config']
        assert cfg['stage']=='length_run' and cfg['active_fraction']==.28
        for item in meta.get('excluded',[]):
            assert item['file'].startswith('interrupted/') and digest(saved.raw(item['file']))==item['sha256']
        assert digest(source.raw('length-order.json'))==cfg['order_sha256']
        assert digest(source.raw(cfg['inputs']))==cfg['inputs_sha256']
        for k,checksum in cfg['depth_inputs'].items():
            assert digest(source.raw('depth-'+k+'.json'))==checksum
        for file in ('scheduler.py','projection.py','length_tools.py'):
            assert source.raw(file)==(Path(__file__).parent/file).read_bytes()
        assert digest(source.raw('live-depth.h'))==cfg['depth_header']
        assert digest(source.raw('length.patch'))==cfg['length_patch']
        audit_selection(cfg,source)
        programs=source.json('length-order.json')
        prompts={r['id']:r for b in source.json(cfg['inputs']) for r in b['items']}
        log=(HERE/meta['log']).read_text().splitlines()
        checks={int(f[1]):f[-1] for l in log if l.startswith('COMPLETE ') and (f:=l.split())}
        assert len(checks)==len(programs)
        all_rows=[]
        prev=0
        for i,c in enumerate(programs):
            prefix=f'c{i:04d}'
            data=saved.raw(prefix+'.json')
            assert digest(data)==checks[i]
            engine=c['engine']
            parsed=json.loads(data)
            assert parsed['unix_ns']>=prev and parsed['finished_ns']>parsed['unix_ns']
            assert abs((parsed['finished_ns']-parsed['unix_ns'])/1e9-parsed['wall_s'])<1.
            prev=parsed['finished_ns']
            rows=parsed['rows']
            assert saved.jsonl(prefix+'.jsonl')==[{k:v for k,v in r.items() if k!='rounds'} for r in rows]
            server=saved.raw(prefix+'.log').decode(errors='replace')
            cmd=json.loads(server.splitlines()[0].removeprefix('COMMAND '))
            def param(k):
                return cmd[cmd.index(k)+1]
            assert all(param(k)=='1' for k in ('-np','-t','-tb'))
            assert param('-c')=='2048' and param('-ngl')=='99'
            assert 'n_slots = 1' in server and server.count('launch_slot_: id  0')==len(rows)+1
            if engine!='ar':
                assert param('--spec-type')=='draft-dspark' and param('--spec-draft-n-max')=='4'
                assert float(param('--spec-draft-p-min'))==c['threshold']
                assert 'LFM_LENGTH n=%d columns=41'%(len(rows)+1) in server
                trace=records(saved.raw(prefix+'.len.events'))
                assert set(trace).issubset(range(1+len(rows)))
            else:
                assert param('--spec-type')=='none'
                trace={}
            if engine==LIVE:
                assert 'LIVE_K4 mode=5 device=MTL0' in server
                actions=list(struct.iter_unpack('<9i',saved.raw(prefix+'.events')))
            else:
                assert 'LIVE_K4 mode=' not in server
            for j,(r,spec) in enumerate(zip(rows,c['requests'],strict=True),1):
                assert all(r[k]==v for k,v in spec.items())
                assert r['engine']==engine and r['server']==i and r['request']==j
                assert r['submitted']==r['concurrent']==1 and r['timings']['cache_n']==0
                assert r['timings']['predicted_ms']/1000<=r['seconds']+.1
                assert r['health']['ac'] or r['health']['pct']>25
                assert not r['health']['throttled'] and r['health']['pressure']<4
                assert r['cooldown_s']>=r['work_s']*(1/.28-1)-.001
                assert r['ids'][0]==(124899 if prompts[r['id']].get('legacy') else 124894)
                assert (r['tokens'][-1] in (124895,124900))==(r['native_stop']=='eos')
                assert r['native_stop']=='eos' or (r['native_stop']=='limit' and len(r['tokens'])==r['cap'])
                assert r['rounds']==trace.get(j,[])
                live=[a for a in actions if a[0]==j] if engine==LIVE else None
                verify(r,r['rounds'],cfg.get('prices',{}).get(engine),live)
                all_rows.append(r)
        assert len(all_rows)==cfg['requests']
        if cfg['phase']!='geometry':
            count=12 if cfg['phase']=='held_l' else 6
            assert {r['block'] for r in all_rows}==set(range(count)) and len(prompts)==count*3
            assert all(r['cap']==128 for r in all_rows)
            for b in range(count):
                phases=[list(dict.fromkeys(r['mode'] for r in all_rows if r['block']==b and r['repetition']==j))
                        for j in (0,1)]
                assert phases[0]==phases[1][::-1]
            assert len({(r['mode'],r['id'],r['repetition']) for r in all_rows})==len(all_rows)
        result=aggregate(all_rows)
        if cfg['phase']!='geometry':
            assert all(m['n']==6*count for m in result.values())
        prefix='FINAL '+cfg['phase']+' '
        final,=[json.loads(line[len(prefix):]) for line in log if line.startswith(prefix)]
        assert result==saved.json('measured.json')==final
    return cfg,all_rows,result


def aligned(a,b):
    if a['ids']!=b['ids']:
        raise AssertionError('Mismatched inputs')
    first=None
    compared=0
    for j,(l,r) in enumerate(zip(a['rounds'],b['rounds'])):
        for key in ('pos','anchor','id0','id1','h','issued','accepted','last'):
            if l[key]!=r[key]:
                first=dict(cycle=j,field=key,cap_value=l[key],compact_value=r[key])
                break
        if first:
            break
        compared+=1
    equal=(a['tokens'],a['native_stop'],len(a['rounds']))==(b['tokens'],b['native_stop'],len(b['rounds']))
    return dict(engine=a['engine'],prompt=a['id'],repetition=a['repetition'],matched_cycles=compared,
                first_difference=first,same_output=equal)


def paired_work(rows):
    """Matched full and short calls on a common prefix. Positive time saved favors short."""
    index={(r['engine'],r['id'],r['repetition'],r['policy']):r for r in rows}
    pairs=collections.defaultdict(list)
    for r in rows:
        p=r['policy']
        if p not in (45,101) or (p==101 and r['engine']==LIVE):
            continue
        h=r['engine']
        control=index[h,r['id'],r['repetition'],42 if p==45 else 104]
        assert r['ids']==control['ids']
        for i,(a,b) in enumerate(zip(r['rounds'],control['rounds'])):
            if a['cap']<4 or b['cap']<4:
                continue
            n=a['pos']-len(r['ids'])+1
            if a['pos']!=b['pos'] or r['tokens'][:n]!=control['tokens'][:n]:
                break
            assert (a['k'],a['graph_t'],b['k'],b['graph_t'])==((4,5,4,3) if p==45 else (4,3,2,3))
            if p==45 and (a['id0'],a['id1'],a['h'])!=(b['id0'],b['id1'],b['h']):
                break
            sample={'prompt':r['id'],'repetition':r['repetition']}
            for entry in ('target_us','draft_us'):
                sample[entry]=(a[entry],b[entry])
            if i+1<min(len(r['rounds']),len(control['rounds'])):
                sample['round_us']=(r['rounds'][i+1]['start_us']-a['start_us'],
                                    control['rounds'][i+1]['start_us']-b['start_us'])
            pairs[h+('-L' if p==45 else '-K')].append(sample)
    out={}
    for tag,group in pairs.items():
        out[tag]={}
        for k in ('target_us','draft_us','round_us'):
            by=collections.defaultdict(list)
            for r in group:
                if k in r:
                    u,v=r[k]
                    assert min(u,v)>0
                    by[r['prompt']].append(u-v)
            pairs_k=[r[k] for r in group if k in r]
            if not pairs_k:
                continue
            out[tag][k]=dict(n=len(pairs_k),prompts=len(by),
                full_mean=statistics.mean(u for u,v in pairs_k),
                short_mean=statistics.mean(v for u,v in pairs_k),
                paired_median_saved=statistics.median(u-v for u,v in pairs_k),
                mean_saved_by_prompt={task:statistics.mean(vals) for task,vals in by.items()})
    return out


def geometry(rows,winner):
    by_key={(r['engine'],r['id'],r['repetition'],r['policy']):r for r in rows}
    pairs=[aligned(r,by_key[r['engine'],r['id'],r['repetition'],42]) for r in rows if r['policy']==45]
    transition={}
    prices={}
    for h in (winner,LIVE):
        for factor,plans in [('L',[100,101,102,103]),('K',[101,104,105,106])]:
            if factor=='K' and h==LIVE:
                continue
            q={(r['id'],r['policy']):r for r in rows if r['engine']==h and r['policy'] in plans}
            prompts=sorted({k[0] for k in q})
            assert len(prompts)==6
            traces=[]
            unequal=0
            for task in prompts:
                for alternating in plans[2:]:
                    ch=q[task,alternating]
                    for j,e in enumerate(ch['rounds'][:-1]):
                        if not j or e['cap']<4:
                            continue
                        k='length' if factor=='L' else 'k'
                        assert e[k]!=ch['rounds'][j-1][k]
                        base=q[task,plans[0] if e[k]==4 else plans[1]]
                        if j+1>=len(base['rounds']):
                            unequal+=1
                            continue
                        old=base['rounds'][j]
                        assert base['ids']==ch['ids'] and old[k]==base['rounds'][j-1][k]==e[k]
                        assert old['length']==e['length'] and old['k']==e['k']
                        p=e['pos']-len(ch['ids'])+1
                        if old['pos']!=e['pos'] or base['tokens'][:p]!=ch['tokens'][:p]:
                            unequal+=1
                            continue
                        t=ch['rounds'][j+1]['start_us']-e['start_us']
                        b=base['rounds'][j+1]['start_us']-old['start_us']
                        assert min(t,b)>0
                        traces.append(dict(prompt=task,now=e[k],step=t-b,draft=e['draft_us']-old['draft_us'],
                            target=e['target_us']-old['target_us'],**{m:e[m]-old[m] for m in
                            ('build_t','alloc_t','reuse_t','build_d','alloc_d','reuse_d')}))
            def summarize(t):
                return dict(n=len(t),**{field:statistics.median(r[field] for r in t)
                                         for field in ('step','draft','target','build_t','alloc_t','reuse_t',
                                                       'build_d','alloc_d','reuse_d')})
            transition[h+'-'+factor]=dict(all=summarize(traces),unmatched=unequal,
                to2=summarize([r for r in traces if r['now']==2]),
                to4=summarize([r for r in traces if r['now']==4]))
            if factor=='L':
                prices[h]=max(0.,summarize(traces)['step'])
    agreements=[]
    for r in rows:
        if r['engine']!=winner or r['policy']!=101:
            continue
        k2=by_key[winner,r['id'],0,104]
        for x,y in zip(r['rounds'],k2['rounds']):
            if x['cap']<4:
                continue
            if x['pos']!=y['pos'] or r['tokens'][:x['cycle']+1]!=k2['tokens'][:y['cycle']+1]:
                break
            agreements.append((x['id0']==y['id0'],x['id1']==y['id1']))
    return dict(cap_vs_compact=pairs,transitions=transition,penalty_us=prices,paired_cost_us=paired_work(rows),
                same_draft_pair=sum(all(pair) for pair in agreements),compared_draft_pairs=len(agreements),
                same_draft_first=sum(x for x,y in agreements),same_draft_second=sum(y for x,y in agreements))


def calibration(rows):
    by=collections.defaultdict(list)
    for r in rows:
        if r['policy']!=44:
            continue
        for e in r['rounds']:
            if e['cap']<4:
                continue
            for i in range(4):
                if e['pos']-len(r['ids'])+1+i>=len(r['tokens']):
                    break
                by[r['engine'],e['h'],i+1].append((e[f's{i}'],float(e['accepted']>i)))
    return {f'{h}/{head}/{i}':dict(n=len(a),forecast=statistics.mean(p for p,y in a),
            observed=statistics.mean(y for p,y in a),brier=statistics.mean((p-y)**2 for p,y in a))
            for (h,head,i),a in by.items()}


def held(cfg,rows,summary):
    groups=collections.defaultdict(list)
    for r in rows:
        groups[r['mode']].append(r)
    samples=np.random.default_rng(20261223).integers(0,12,size=(10000,12))
    effects={}
    for h in cfg['adaptive']:
        routed=h+'-40'
        fixed=h+'-'+str(cfg['winners'][h])
        controls=[fixed,h+'-44','stock-44','ar']
        if h==cfg['native'] and cfg['threshold']:
            controls.append(h+'-p'+str(cfg['threshold']))
        def block(m):
            assert len(groups[m])==72
            return np.array([metric([r for r in groups[m] if r['block']==b]) for b in range(12)])
        a=block(routed)
        gains={}
        for m in dict.fromkeys(controls):
            b=block(m)
            def effect(x,y):
                return 100*(x[...,0]*y[...,1]/(x[...,1]*y[...,0])-1)
            dist=effect(a[samples].sum(1),b[samples].sum(1))
            delta=effect(a.sum(0),b.sum(0))
            changes=effect(a,b)
            initial=np.percentile(dist,[2.5,97.5])
            exact=all(summary[k]['ar_token_diff']==summary[k]['ar_stop_diff']==0 for k in (m,routed))
            gains[m]=dict(gain_pct=float(delta),ci95_pct=initial.tolist(),wins=int((changes>0).sum()),
                          block_change_pct=changes.tolist(),exact_vs_ar=exact,
                          speed_target_met=bool(delta>=3 and initial[0]>0))
        changed=sum(a['h']!=b['h'] for row in groups[routed] for a,b in zip(row['rounds'],row['rounds'][1:]))
        dynamic=len(summary[routed]['unconstrained'])>1
        passed=dynamic and (h!=LIVE or changed>0) and gains[fixed]['speed_target_met'] and gains[fixed]['exact_vs_ar']
        effects[h]=dict(fixed=fixed,contrasts=gains,real_length_changes=dynamic,head_changes=changed,success=passed)
    return effects


def breakdown(rows):
    """Report differences on matched controls and pooled decode rates per workload."""
    groups=collections.defaultdict(list)
    def key(r):
        return (r['block'],r['repetition'],r['id'],r['cap'])
    stock={key(r):r for r in rows if r['mode']=='stock-44'}
    greedy={key(r):r for r in rows if r['engine']=='ar'}
    for r in rows:
        groups[r['mode']].append(r)
    result={}
    for mode,samples in groups.items():
        lookup={key(r):r for r in samples}
        assert len(lookup)==len(samples)
        tasks=collections.defaultdict(list)
        for r in samples:
            tasks[r['id'].split('/')[0]].append(r)
        by_task={}
        for label,sub in tasks.items():
            n,d=metric(sub)
            by_task[label]=dict(n=len(sub),counted=n,decode_s=d,tps=n/d if n else 0.)
        comparisons={}
        for control,base in [('ar',greedy),('stock-44',stock)]:
            if not (lookup.keys()<=base.keys()):
                continue
            assert all(base[k]['ids']==r['ids'] for k,r in lookup.items())
            comparisons[control]=dict(n=len(samples),token_diff=sum(base[k]['tokens']!=r['tokens']
                for k,r in lookup.items()),stop_diff=sum(base[k]['native_stop']!=r['native_stop']
                for k,r in lookup.items()),different_prompts=sorted({r['id'] for k,r in lookup.items()
                if any(base[k][field]!=r[field] for field in ('tokens','native_stop'))}))
        result[mode]=dict(controls=comparisons,by_task=by_task,off_ac=sum(not r['health']['ac'] for r in samples))
    return result


def audit(name):
    cfg,rows,metrics=read_run(name)
    result=dict(requests=len(rows),metrics=metrics,phase=cfg['phase'],native=cfg['native'])
    if cfg['phase']=='geometry':
        result.update(geometry(rows,cfg['native']))
    elif cfg['phase']=='fixed_l':
        result['calibration']=calibration(rows)
        pooled={}
        for key,d in result['calibration'].items():
            engine,_,position=key.split('/')
            group=pooled.setdefault(engine+'/'+position,dict(n=0,forecast=0.,observed=0.,brier=0.))
            group['n']+=d['n']
            for field in ('forecast','observed','brier'):
                group[field]+=d[field]*d['n']
        for group in pooled.values():
            for field in ('forecast','observed','brier'):
                group[field]/=group['n']
        result['calibration_by_position']=pooled
    elif cfg['phase']=='held_l':
        result.update(preferred=cfg['preferred'],effects=held(cfg,rows,metrics))
    result['detail']=breakdown(rows)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage')
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    text=json.dumps(audit(args.stage),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.save:
        (HERE/(args.stage+'.json')).write_text(text)
    else:
        print(text,end='')
