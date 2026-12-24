"""Audit live server responses and recompute pooled rates and paired block intervals."""
import argparse, collections, hashlib, json, statistics, struct
from pathlib import Path
import numpy as np
from evidence import HERE,archive
from audit_live import HEADS,confirm

def digest(data):
    return hashlib.sha256(data).hexdigest()

def recorded_selection(cfg):
    """Rebuild both winners from the exact calibration consumed by the held-out node."""
    manifest=json.loads((HERE/'runs.json').read_bytes())
    entry,=[r for r in manifest if r['run_id']==cfg['calibration']]
    with archive(entry['stage']) as (source,saved,meta):
        assert meta['config']['phase']=='cal' and meta['config']['panels']==cfg['panels']
        assert digest(saved.raw('measured.json'))==cfg['calibration_sha256']
        measures=saved.json('measured.json')
    return {p:{key:max(names,key=lambda m:measures[p][m]['tps']) for key,names in
                 [('native',HEADS),('fixed',['res-'+h for h in HEADS])]} for p in cfg['panels']}

def verify_schedule(cfg,order):
    """Independently reconstruct the rotation, both passes, and panel-specific mode sets."""
    if cfg['phase']=='test':
        selected=recorded_selection(cfg)
        assert selected==cfg['selection']
        modes={p:list(dict.fromkeys(['ar','stock','fr32',s['native'],s['fixed'],'res-augmented']))
               for p,s in selected.items()}
        blocks=12
    else:
        assert cfg['phase']=='cal'
        modes={p:['ar','stock','fr32','res-fr32','res-augmented','gazeta','python','spanish',
                  'res-stock','res-gazeta','res-python','res-spanish'] for p in cfg['panels']}
        blocks=6
    combined=list(dict.fromkeys(m for family in modes.values() for m in family))
    expected=[]
    for b in range(blocks):
        forward=[combined[(b+i)%len(combined)] for i in range(len(combined))]
        for rep in range(2):
            for slot,mode in enumerate(forward[::1-2*rep]):
                panels=[p for p,subset in modes.items() if mode in subset]
                expected.append(dict(mode=mode,block=b,repetition=rep,slot=slot,panels=panels))
    assert expected==order

def validate_server(log,mode,n):
    cmd=json.loads(log.splitlines()[0].removeprefix('COMMAND '))
    def param(key):
        return cmd[cmd.index(key)+1]
    assert all(param(k)=='1' for k in ('-np','-t','-tb'))
    assert param('-c')=='2048' and param('-ngl')=='99'
    assert param('--spec-type')==('none' if mode=='ar' else 'draft-dspark')
    assert log.count('launch_slot_: id  0')==n+1 and 'n_slots = 1' in log
    if mode!='ar':
        assert all(param(k)=='1' for k in ('-td','-tbd'))
        assert param('--spec-draft-n-max')=='4' and param('--spec-draft-p-min')=='0'
    if mode.startswith('res-'):
        index=(*HEADS,'augmented','cycle','once').index(mode[4:])
        assert f'LIVE_K4 mode={index} device=MTL0 rows=128000,32768,8192,8192,8192 K=4 L=4 audit=0' in log
    else:
        assert 'LIVE_K4 mode=' not in log

def load_run(name,tokenizer=None):
    rows,times=[],[]
    with archive(name) as (source,saved,meta):
        cfg=meta['config']
        long_mixed=cfg['stage']=='long_mixed'
        assert cfg['stage']=='measure' or long_mixed
        assert cfg['active_fraction']==.28
        assert digest(source.raw('order.json'))==cfg['order_sha256']
        assert digest(source.raw(cfg['inputs']))==cfg['inputs_sha256']
        order=source.json('order.json')
        queues={(q['panel'],q['block']):q for q in source.json(cfg['inputs'])}
        log=(HERE/meta['log']).read_text().splitlines()
        complete={int(a[1]):a for line in log if line.startswith('COMPLETE ') and (a:=line.split())}
        assert len(complete)==len(order)
        prefix='FINAL '+cfg['phase']+' '
        final,=[json.loads(line[len(prefix):]) for line in log if line.startswith(prefix)]
        assert final==saved.json('measured.json')
        for f in meta.get('excluded',[]):
            assert f['file'].startswith('interrupted/') and digest(saved.raw(f['file']))==f['sha256']
        if long_mixed:
            assert digest(source.raw('long-mixed.json'))==cfg['design_sha256']
            assert source.raw('long-mixed.json')==(HERE/'data/long-mixed.json').read_bytes()
            design=source.json('long-mixed.json')
            assert cfg['selection']['public']['fixed']==design['calibrated_fixed']=='res-stock'
            assert cfg['selection']==recorded_selection(dict(cfg,panels=['public']))
            q=design['panel']
            assert cfg['panels']==[q] and len(queues)==2 and len(order)==18
            expected=[]
            for rep,spec in enumerate(design['order']):
                queue=queues[q,rep]
                assert queue['cap']==design['max_new_tokens']==1792
                assert [r['id'] for r in queue['items']]==spec['prompts']
                assert {r['id']:r['prompt'] for r in queue['items']}=={r['id']:r['prompt'] for r in design['items']}
                expected.extend(dict(block=rep,repetition=rep,slot=i,mode=m,panels=[q])
                                for i,m in enumerate(spec['modes']))
            assert order==expected
        elif cfg['phase'] in ('cal','test'):
            locked=json.loads((HERE/'data/fresh.json').read_bytes())
            assert cfg['inputs_sha256']==locked['queues'][cfg['phase']]
            verify_schedule(cfg,order)
        previous=0
        for i,spec in enumerate(order):
            name=f'c{i:04d}'
            captured=(saved.raw(name+'.events') if spec['mode'].startswith('res-') else None)
            raw=saved.raw(name+'.json')
            assert digest(raw)==complete[i][-1]
            data=json.loads(raw)
            t=data['timing']
            cell=data['rows']
            assert all(t[k]==v for k,v in spec.items())
            assert t['index']==i and t['n']==len(cell)
            items=[(queues[p,spec['block']],r) for p in spec['panels'] for r in queues[p,spec['block']]['items']]
            mode=spec['mode']
            assert complete[i][2:4]==[mode,str(len(items))]
            assert saved.jsonl(name+'.jsonl')==[{k:v for k,v in r.items() if k not in ('events','decisions')} for r in cell]
            validate_server(saved.raw(name+'.log').decode(errors='replace'),mode,len(items))
            assert t['unix_ns']>=previous and t['finished_ns']>t['unix_ns']
            assert abs((t['finished_ns']-t['unix_ns'])/1e9-t['wall_s'])<1., (name,'clock discontinuity')
            previous=t['finished_ns']
            if mode.startswith('res-'):
                events=list(struct.iter_unpack('<10i' if long_mixed else '<9i',captured))
                warm=t['warm']['timings']['draft_cycles']
                assert [e[0] for e in events]==[0]*warm+[
                    j for j,r in enumerate(cell,1) for _ in range(r['timings']['draft_cycles'])]
            end=t['unix_ns']
            for j,(r,(q,item)) in enumerate(zip(cell,items,strict=True),1):
                assert r['unix_ns']>=end and r['seconds']>0
                end=r['unix_ns']+int(r['seconds']*1e9)
                assert r['submitted']==r['concurrent']==1
                assert r['cooldown_s']>=r['work_s']*(1/.28-1)-.001
                assert r['health']['ac'] or r['health']['pct']>25
                assert not r['health']['throttled'] and r['health']['pressure']<4
                assert r['id']==item['id'] and r['cell']==item['cell']
                assert r['panel']==q['panel'] and r['cap']==q['cap']
                assert all(r[k]==spec[k] for k in ('block','slot','repetition','mode'))
                timing=r['timings']
                assert timing['predicted_ms']/1000<=r['seconds']+.1, (name,r['id'],'incompatible timers')
                assert r['prompt_length']==len(r['ids'])==timing['prompt_n'] and timing['cache_n']==0
                assert len(r['tokens'])==timing['predicted_n']<=r['cap']
                assert (r['tokens'][-1] in (124895,124900))==(r['native_stop']=='eos')
                assert r['native_stop']=='eos' or (r['native_stop']=='limit' and len(r['tokens'])==r['cap'])
                legacy=q['panel']=='legacy' or item.get('legacy',False)
                assert r['ids'].count(124894)==int(not legacy)
                assert r['ids'][0]==(124899 if legacy else 124894)
                assert (r['ids'][-1]==124901 if legacy else r['ids'][-3:]==[124901,124902,8])
                if tokenizer:
                    prefix='' if legacy else '<|startoftext|>'
                    suffix='' if legacy else '</think>\n\n'
                    chat=prefix+'<|im_start|>user\n'+item['prompt']+'<|im_end|>\n<|im_start|>assistant\n<think>'+suffix
                    assert tokenizer.decode(r['ids'],skip_special_tokens=False)==chat
                    tail=r['tokens'][:r['content_tokens']]
                    assert tokenizer.decode(tail,skip_special_tokens=False)==r['text']
                if mode.startswith('res-'):
                    ev=[e for e in events if e[0]==j]
                    if long_mixed:
                        calls=[e[-1] for e in ev]
                        assert calls==r['decisions'] and calls
                        assert calls==(list(range(1,len(ev)+1)) if mode=='res-augmented'
                                      else [int(mode=='res-once')]*len(ev))
                        ev=[e[:-1] for e in ev]
                    assert [list(e[1:]) for e in ev]==r['events']
                    confirm(r,ev)
                    lengths=verification_lengths(r)
                    assert all(1<=n<=4 for n in lengths) and sum(lengths)==r['proposed']
                    if mode=='res-once':
                        assert len({e[2] for e in ev})==1
                    elif mode!='res-augmented':
                        assert all(HEADS[e[2]]==mode[4:] for e in ev)
                assert r['proposed']<=4*timing['draft_cycles'] and 0<=r['accepted']<=r['proposed']
            assert abs(sum(r['seconds'] for r in cell)-t['response_s'])<1e-6
            rows.extend(cell)
            times.append(t)
        assert len(rows)==cfg['requests']
        assert times==saved.json('timing.json')
        for panel in cfg['panels']:
            sample=[r for r in rows if r['panel']==panel]
            assert len({(r['mode'],r['repetition'],r['id']) for r in sample})==len(sample)
            assert set(final[panel])=={r['mode'] for r in sample}
            for m,reported in final[panel].items():
                group=[r for r in sample if r['mode']==m]
                n,d=pool(group)
                assert (len(group),n,d)==(reported['requests'],reported['ids'],reported['seconds'])
                assert abs(reported['tps']-(n/d if n else 0.))<1e-8
                assert sum(r['seconds'] for r in group)==reported['response_s']
        return cfg,rows,times

def verification_lengths(row):
    # b11201 reserves one ID for the next correction / bonus. Context cannot bind
    # because every rendered input plus its cap and five positions fits in 2048.
    prompt=len(row['ids'])
    return [min(4,row['cap']-(e[0]-prompt)-2) for e in row['events']]

def pool(rows):
    n=sum(len(r['tokens'])-1 for r in rows)
    d=sum(r['timings']['predicted_ms'] for r in rows)/1000.
    return n,d

def summarize(rows,refs):
    n,d=pool(rows)
    def key(r):
        return (r['panel'],r['block'],r['repetition'],r['id'])
    assert all(r['ids']==refs['ar'][key(r)]['ids'] for r in rows)
    durations=[r['seconds'] for r in rows]
    metrics=dict(n=len(rows),counted=n,decode_s=d,tps=n/d if n else 0.,response_s=sum(durations),
                 mean_s=statistics.mean(durations),median_s=statistics.median(durations),
                 p95_s=float(np.quantile(durations,.95)),capped=sum(r['native_stop']=='limit' for r in rows),
                 proposed=sum(r['proposed'] for r in rows),accepted=sum(r['accepted'] for r in rows),
                 cycles=sum(r['timings']['draft_cycles'] for r in rows))
    for mode,group in refs.items():
        metrics[mode+'_token_mismatch']=sum(r['tokens']!=group[key(r)]['tokens'] for r in rows)
        metrics[mode+'_stop_mismatch']=sum(r['native_stop']!=group[key(r)]['native_stop'] for r in rows)
    if 'events' in rows[0]:
        metrics.update(heads=dict(collections.Counter(HEADS[e[1]] for r in rows for e in r['events'])),
            draft_lengths={4:metrics['cycles']},
            verification_lengths=dict(collections.Counter(n for r in rows for n in verification_lengths(r))),
            projected_rows_per_matrix=sum(e[2]*4 for r in rows for e in r['events']),
            switches=sum(a[1]!=b[1] for r in rows for a,b in zip(r['events'],r['events'][1:])),
            answers_switching=sum(len({e[1] for e in r['events']})>1 for r in rows))
    return metrics

def compare(groups,baseline,bootstrap):
    def blocks(group):
        return {b:pool([r for r in group if r['block']==b]) for b in sorted({r['block'] for r in group})}
    a=blocks(groups['res-augmented'])
    b=blocks(groups[baseline])
    assert a.keys()==b.keys()
    samples=np.asarray([[*a[k],*b[k]] for k in a])
    def delta(p):
        return (p[...,0]*p[...,3]/(p[...,1]*p[...,2])-1)*100
    changes=delta(samples)
    ratio=float(delta(samples.sum(0)))
    result=dict(gain_pct=ratio,block_gains_pct=changes.tolist(),wins=int((changes>0).sum()))
    if bootstrap:
        assert len(a)==12
        picks=np.random.default_rng(20261223).integers(0,12,size=(10000,12))
        dist=delta(samples[picks].sum(1))
        result['ci95_pct']=np.percentile(dist,[2.5,97.5]).tolist()
    return result

def analyze(cfg,rows,times):
    results={}
    for panel in cfg['panels']:
        part=[r for r in rows if r['panel']==panel]
        groups={mode:[r for r in part if r['mode']==mode] for mode in sorted({r['mode'] for r in part})}
        refs={m:{(r['panel'],r['block'],r['repetition'],r['id']):r for r in groups[m]} for m in ['ar','stock']}
        assert len({len(v) for v in groups.values()})==1
        modes={m:summarize(g,refs) for m,g in groups.items()}
        result=dict(modes=modes,comparisons={m:compare(groups,m,cfg['phase']=='test')
                                            for m in groups if m!='res-augmented'})
        if cfg['phase']=='cal':
            families=[('native',HEADS),('fixed',['res-'+h for h in HEADS])]
            result['selection']={k:max(choices,key=lambda m:modes[m]['tps']) for k,choices in families}
            if panel=='public':
                # One power interruption occurred during block 0, pass 0. The registered
                # comparison includes that pass. Drop it symmetrically only for sensitivity.
                sensitivity={}
                for m,observations in groups.items():
                    filtered=[r for r in observations if (r['block'],r['repetition'])!=(0,0)]
                    assert len(filtered)==110
                    n,seconds=pool(filtered)
                    sensitivity[m]=n/seconds
                result['without_first_pass_block_0']=dict(tps=sensitivity,
                    selection={k:max(choices,key=sensitivity.get) for k,choices in families})
        elif cfg['phase']=='test':
            result['selection']=cfg['selection'][panel]
            routed=modes['res-augmented']
            result['checks']={}
            for label,base in cfg['selection'][panel].items():
                compare_to=result['comparisons'][base]
                clean=all(modes[m][key]==0 for m in ('res-augmented',base)
                          for key in ('ar_token_mismatch','ar_stop_mismatch'))
                result['checks'][label]=dict(
                    control=base,exact_vs_ar=clean,real_switches=routed['switches']>0,
                    meets_speed_target=compare_to['gain_pct']>=3 and compare_to['ci95_pct'][0]>0,
                    success=clean and routed['switches']>0 and compare_to['gain_pct']>=3 and compare_to['ci95_pct'][0]>0)
        result['tasks']={task:{m:summarize([r for r in g if r['cell']==task],refs)
                                  for m,g in groups.items()} for task in sorted({r['cell'] for r in part})}
        results[panel]=result
    queues={m:dict(cells=len(t),**{key:sum(r[key] for r in t)
        for key in ('load_s','warm_s','render_s','response_s','stop_s','wall_s','cooldown_s','paused_s','without_pauses_s')})
        for m in sorted({r['mode'] for r in times}) if (t:=[r for r in times if r['mode']==m])}
    return dict(phase=cfg['phase'],responses=len(rows),queues=queues,panels=results)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='+')
    parser.add_argument('--verify-tokenizer',action='store_true')
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    tok=None
    if args.verify_tokenizer:
        from tokenizers import Tokenizer
        path=HERE.parents[4]/'experiments/drafter-pruning/local-assets/tokenizer.json'
        assert digest(path.read_bytes())==json.loads((HERE/'data/fresh.json').read_bytes())['tokenizer']
        tok=Tokenizer.from_file(str(path))
    for name in args.stage:
        result=analyze(*load_run(name,tok))
        encoded=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        if args.save:
            (HERE/(name+'.json')).write_text(encoded)
        else:
            print(encoded,end='')

if __name__=='__main__':
    main()
