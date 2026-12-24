"""Recompute the queue threshold and audit startup, return and measured queue cost."""
import argparse, json, math, statistics, struct, tarfile
from analyze_live import digest, validate_server, pool, verification_lengths, confirm
from evidence import archive, HERE, metadata, ReadTar


def prediction():
    with archive('cal') as (_,data,meta):
        cal=data.json('measured.json')['public']
        times=data.json('timing.json')
        info=dict(calibration=meta['run_id'],calibration_sha256=digest(data.raw('measured.json')),
                  timings_sha256=digest(data.raw('timing.json')))
    baseline=max(['stock','fr32','gazeta','python','spanish'],key=lambda x:cal[x]['tps'])
    candidate='res-augmented'
    delta=cal[baseline]['response_s']/120-cal[candidate]['response_s']/120
    extra=0.
    for mode in (baseline,candidate):
        selected=[s for s in times if s['mode']==mode]
        assert len(selected)==12 and cal[mode]['requests']==120
        extra+=statistics.mean(s['load_s']+s['warm_s']+s['stop_s'] for s in selected)
    q=extra/delta if delta>0 else None
    lengths=[math.floor(q*.5),math.ceil(q*1.5)] if q else [10]
    jobs=[]
    for group in range(2):
        for n in (lengths if group==0 else lengths[::-1]):
            first=(group==0)==(n==lengths[0])
            for action in (['stay','switch'] if first else ['switch','stay']):
                jobs.append(dict(n=n,start=60*group,group=group,action=action))
    return dict(**info,native=baseline,candidate=candidate,threshold_requests=q,
                delta_response_s=delta,roundtrip_s=extra,lengths=lengths,order=jobs)


def load_test(plan):
    with archive('test') as (code,data,meta):
        # The forecast, sequence and queue lengths must have been fixed *before* this run.
        assert code.json('switch.json')==plan
        order=code.json('order.json')
        prompts=[i['id'] for q in code.json('test.json') if q['panel']=='public' for i in q['items']]
        assert len(set(prompts))==len(prompts)==120
        ar={}
        files={}
        for i,spec in enumerate(order):
            if spec['mode']=='ar' and spec['repetition']==0:
                name=f'c{i:04d}.json'
                raw=data.raw(name)
                files[name]=digest(raw)
                for r in json.loads(raw)['rows']:
                    assert r['mode']=='ar' and r['repetition']==0 and r['panel']=='public'
                    ar[r['id']]=r
        assert set(ar)==set(prompts) and len(files)==12
        return prompts,ar,dict(test_run=meta['run_id'],test_sha256=digest(data.raw('measured.json')),
            switch_sha256=digest(code.raw('switch.json')),inputs_sha256=digest(code.raw('test.json')),
            ar_files=files)


def output(row):
    return tuple(row['tokens']),row['native_stop']

def recovery(cfg,saved):
    """Audit the original run even though two queues could not be timed."""
    origin=metadata('switching-interrupted')
    frozen=cfg['restore_group_0']
    assert not origin['answered'] and origin['run_id']==frozen['run']
    with tarfile.open(HERE/origin['evidence']) as tar:
        old=ReadTar(tar)
        assert digest(old.raw('measured.json'))==frozen['sha256']
        for path,sha in frozen['files'].items():
            assert digest(saved.raw(path))==sha==digest(old.raw(path))
        times=old.json('measured.json')
        drift=[(y['unix_ns']-x['unix_ns'])/1e9-x['elapsed_s'] for x,y in zip(times,times[1:])]
        assert all(abs(d)<1 for d in drift[:4])
        gaps=[]
        over=[]
        for i in range(len(times)):
            rows=old.json(f'c{i:03d}.json')['rows']
            for x,y in zip(rows,rows[1:]):
                t=(y['unix_ns']-x['unix_ns'])/1e9-x['work_s']-x['cooldown_s']
                if t>1:
                    gaps.append(dict(queue=i,after=x['id'],gap_s=t))
            for x in rows:
                seconds=x['timings']['predicted_ms']/1000
                if seconds>x['seconds']+.1:
                    over.append(dict(queue=i,id=x['id'],server_s=seconds,http_s=x['seconds']))
        assert {g['queue'] for g in gaps}=={5,7} and {g['queue'] for g in over}=={7}
    return dict(first_run=origin['run_id'],retained_queues=[0,1,2,3],replaced_queues=[4,5,6,7],
                elapsed_to_next_start_minus_monotonic_s=drift,request_gaps=gaps,invalid_timers=over)


def queue(i,saved,plan,job,prompts,ar):
    prefix=f'c{i:03d}'
    record=saved.json(prefix+'.json')
    assert record['job']==job
    if job['group']==1:
        assert abs((record['finished_ns']-record['unix_ns'])/1e9-record['elapsed_s'])<1.
    base,candidate=plan['native'],plan['candidate']
    switch=job['action']=='switch'
    mode=candidate if switch else base
    steps=[('start',base,0),('candidate',candidate,job['n']),('return',base,1)] if switch else [
        ('start',base,job['n']+1)]
    for s,(label,expected,n) in zip(record['sessions'],steps,strict=True):
        assert (s['step'],s['mode'],s['log'])==(label,expected,prefix+'-'+label)
        validate_server(saved.raw(s['log']+'.log').decode(errors='replace'),expected,n)
        assert s['load_s']>0 and s['warm_s']>0 and s['stop_s']>=0
    rows=record['rows']
    assert len(rows)==job['n']
    if switch:
        events=list(struct.iter_unpack('<9i',saved.raw(prefix+'-candidate.events')))
        warm=record['sessions'][1]['warm']['timings']['draft_cycles']
        assert [e[0] for e in events]==[0]*warm+[
            j for j,r in enumerate(rows,1) for _ in range(r['timings']['draft_cycles'])]
    different_ids,different_stops,switches=0,0,0
    differing_prompts=[]
    for j,row in enumerate(rows):
        task=prompts[(job['start']+j)%120]
        assert row['mode']==mode and row['id']==task and row['ids']==ar[task]['ids']
        assert row['cap']==512 and len(row['tokens'])==row['timings']['predicted_n']<=512
        assert row['submitted']==row['concurrent']==1 and row['timings']['cache_n']==0
        assert row['timings']['predicted_ms']/1000<=row['seconds']+.1
        if switch:
            ev=[e for e in events if e[0]==j+1]
            assert [list(e[1:]) for e in ev]==row['events']
            confirm(row,ev)
            assert sum(verification_lengths(row))==row['proposed']
            switches+=sum(a[2]!=b[2] for a,b in zip(ev,ev[1:]))
        different_ids+=row['tokens']!=ar[task]['tokens']
        different_stops+=row['native_stop']!=ar[task]['native_stop']
        if output(row)!=output(ar[task]):
            differing_prompts.append(task)
    assert different_ids==record['ids_mismatch'] and different_stops==record['stop_mismatch']
    guards=record['guards']
    assert len(guards)==2*len(steps)+len(rows)+1
    assert all(g['pressure']<4 and not g['throttled'] and (g['ac'] or g['pct']>25) for g in guards)
    paced=record['sessions']+rows+[record['end_probe']]
    assert all(t['cooldown_s']>=t['work_s']*(1/.28-1)-.001 for t in paced)
    assert sum(t['cooldown_s'] for t in paced)==record['cooldown_s']
    assert sum(g['pause_s'] for g in guards)==record['guard_s']
    n,d=pool(rows)
    assert abs(record['tps']-(n/d if n else 0))<1e-8
    active=record['elapsed_s']-record['cooldown_s']-record['guard_s']
    assert 0<active==record['without_pauses_s']
    trial={k:v for k,v in record.items() if k not in ('sessions','rows','end_probe','guards')}
    saved_result=trial.copy()
    trial.update(switches=switches,counted=n,decode_s=d,response_s=sum(r['seconds'] for r in rows),
                 differing_prompts=differing_prompts,requests_off_ac=sum(not r['health']['ac'] for r in rows),
                 battery_at_start=guards[0]['pct'],battery_at_end=guards[-1]['pct'],
                 starts=len(steps),**{k:sum(s[k] for s in record['sessions']) for k in ('load_s','warm_s','stop_s')})
    probe=record['end_probe']
    trial['probe_s']=probe['seconds']
    trial['activation_s']=sum(trial[k] for k in ('load_s','warm_s','stop_s'))
    assert all(r['submitted']==r['concurrent']==1 and r['timings']['cache_n']==0
               for r in [probe]+[s['warm'] for s in record['sessions']])
    assert active>=sum(trial[k] for k in ('response_s','load_s','warm_s','stop_s'))+probe['seconds']
    return saved_result,trial,(tuple(probe['ids']),output(probe)),[output(r) for r in rows]


def audit(name):
    plan=prediction()
    prompts,ar,test=load_test(plan)
    with archive(name) as (code,saved,meta):
        cfg=meta['config']
        assert cfg['stage']=='switching' and cfg['active_fraction']==.28
        assert all(cfg[k]==v for k,v in test.items()) and code.json('switch.json')==plan
        assert digest(code.raw('switch.json'))==cfg['switch_sha256']
        assert digest(code.raw('test.json'))==cfg['inputs_sha256']
        audit_recovery=recovery(cfg,saved)
        raw=[queue(i,saved,plan,job,prompts,ar) for i,job in enumerate(plan['order'])]
        assert cfg['requests']==sum(1+j['n'] for j in plan['order'])
        measured=saved.json('measured.json')
        log=(HERE/meta['log']).read_text().splitlines()
        final,=[json.loads(line.removeprefix('FINAL roundtrip ')) for line in log if line.startswith('FINAL roundtrip ')]
        assert measured==[row[0] for row in raw]==final
    assert len({r[2] for r in raw})==1
    sessions={(t['job']['n'],t['job']['action'],t['job']['group']):(t,outputs) for _,t,_,outputs in raw}
    findings={}
    for n in plan['lengths']:
        study={}
        for action in ('stay','switch'):
            pairs=[sessions[n,action,g][0] for g in range(2)]
            totals={k:sum(row[k] for row in pairs) for k in (
                'elapsed_s','without_pauses_s','cooldown_s','guard_s','counted','decode_s','response_s',
                'load_s','warm_s','stop_s','activation_s','probe_s','starts','switches','ids_mismatch',
                'stop_mismatch','requests_off_ac')}
            totals['tps']=totals['counted']/totals['decode_s'] if totals['counted'] else None
            study[action]=totals
        study['requests_per_arm']=n*2
        study['unique_prompts']=len({prompts[(60*g+j)%120] for g in range(2) for j in range(n)})
        study['paired_output_differences']=sum(
            a!=b for g in range(2) for a,b in zip(sessions[n,'stay',g][1],sessions[n,'switch',g][1],strict=True))
        stay,switch=study['stay'],study['switch']
        benefit=stay['response_s']-switch['response_s']
        cost=switch['activation_s']-stay['activation_s']
        net=stay['without_pauses_s']-switch['without_pauses_s']
        study['pair_totals_s']=dict(saved_serving_requests=benefit,extra_start_warm_shutdown=cost,
                                  extra_end_probe_and_other=benefit-cost-net,net_saving_without_pauses=net)
        for key in ('elapsed_s','without_pauses_s'):
            factor=study['stay'][key]/study['switch'][key]
            study[key]=dict(stay_over_switch=factor,seconds_saved=study['stay'][key]-study['switch'][key],
                            paired_savings_s=[sessions[n,'stay',g][0][key]-sessions[n,'switch',g][0][key] for g in range(2)],
                            predicted_faster=bool(plan['threshold_requests'] and n>plan['threshold_requests']),
                            observed_faster=factor>1)
        findings[n]=study
    return dict(plan=plan,recovery=audit_recovery,verified_end_probes=len(raw),queues=[r[1] for r in raw],lengths=findings)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',default='switching')
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    text=json.dumps(audit(args.stage),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.save:
        (HERE/(args.stage+'.json')).write_text(text)
    else:
        print(text,end='')
