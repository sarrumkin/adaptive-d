"""Audit target logits on two originally mismatching prefixes, with isolated shape controls."""
import argparse, json, struct
from evidence import HERE, archive
from analyze_live import digest, validate_server, confirm


def read_log(line):
    parts=line.split()
    assert len(parts)==12 and parts[0]=='K4DIFF'
    p,q,row,token,proposed=map(int,parts[1:6])
    one,two=int(parts[6]),int(parts[8])
    x,y=float(parts[10]),float(parts[11])
    return dict(p=p,q=q,row=row,token=token,proposed=proposed,top=one,second=two,
                top_logit=float(parts[7]),second_logit=float(parts[9]),
                logit_a=x,logit_b=y,gap=x-y)


def audit_prefix(which,source,saved,cfg,final):
    js=which=='test'
    p,n,a,b=(313,47,25,26) if js else (152,134,962,24)
    fixed='res-stock' if js else 'res-fr32'
    cases={'ar':('ar',512,0),'stock':('stock',512,0),'pinned':(fixed,512,0),
           'learned':('res-augmented',512,0),'last1':('ar',p+1,0),
           'last5-a':('ar',p+1,1),'last5-b':('ar',p+1,2),'aligned':('ar',p+1-(2 if js else 1),3)}
    info=cfg['probes'][which]
    reference={}
    with archive(which) as (_,data,origin):
        assert origin['run_id']==info['run']
        for filename,checksum in info['matched'].items():
            assert digest(data.raw(filename))==checksum
            row,=[r for r in data.json(filename)['rows'] if r['id']==info['id'] and r['repetition']==0]
            reference[row['mode']]=row
        ar=reference['ar']
        assert len(ar['ids'])==n and ar['tokens'][p]==a and len(reference)==4
        assert all(r['tokens'][:p]==ar['tokens'][:p] for r in reference.values())
        assert all(r['tokens'][p]==b for k,r in reference.items() if k!='ar')
        if js:
            chains=[reference[mode]['tokens'][p:p+4] for mode in ('ar','stock')]
        else:
            chains=[]
            for mode in ('res-fr32','res-spanish'):
                i,=[j for j,t in enumerate(data.json('timing.json')) if t['block']==2 and t['repetition']==0 and t['mode']==mode]
                row,=[r for r in data.json(f'c{i:04d}.json')['rows'] if r['id']==info['id']]
                chain,=[e[4:] for e in row['events'] if e[0]==n+p-1 and e[3]==ar['tokens'][p-1]]
                chains.append(chain)
        for tail in chains:
            assert len(tail)==4 and (','.join(map(str,tail))).encode() in source.raw('margin.patch')
    summary={}
    for label,(mode,cap,extra) in cases.items():
        key=which+'-'+label
        r=saved.json(key+'.json')
        log=saved.raw(key+'.log').decode(errors='replace')
        validate_server(log,mode,1)
        expected=1 if label=='ar' else 5
        assert ('K4RESERVE %d %d'%(expected,expected)) in log.splitlines()
        assert (r['case'],r['mode'],r['cap'],r['shape_control'])==(key,mode,cap,extra)
        assert r['submitted']==r['concurrent']==1 and r['ids']==ar['ids']
        assert r['tokens'][:min(p,cap)]==ar['tokens'][:min(p,cap)]
        if cap==512:
            assert all(r[k]==reference[mode][k] for k in ('tokens','native_stop'))
        else:
            assert r['native_stop']=='limit' and len(r['tokens'])==cap
        records=[read_log(line) for line in log.splitlines() if line.startswith('K4DIFF ')]
        if extra==3:
            records[-1]['before']=[list(map(int,s.split()[1:])) for s in log.splitlines() if s.startswith('K4BEFORE ')]
        assert records==r['records']
        obs=records[-1]
        assert obs['p']==p and obs['token']==(-1 if extra==3 else r['tokens'][p])
        assert obs['top_logit']>=obs['second_logit']
        if extra==3:
            assert obs['row']==(2 if js else 1) and obs['q']==5
            match,=[e for e in reference['res-augmented']['events'] if e[0]==p+n-1-obs['row']]
            assert match[4+obs['row']]==obs['proposed']
            assert (','.join(map(str,match[4:]))).encode() in source.raw('margin.patch')
            assert [v[2] for v in obs['before']]==match[4:4+obs['row']]
        elif mode=='ar':
            assert obs['q']==(5 if extra else 1) and obs['row']==0 and obs['proposed']==-1
        if mode.startswith('res-'):
            events=list(struct.iter_unpack('<9i',saved.raw(key+'.events')))
            tested=[e for e in events if e[0]==1]
            confirm(r,tested)
            pos=p-1-obs['row']+len(r['ids'])
            matched,=[e for e in tested if e[1]==pos]
            assert matched[5+obs['row']]==obs['proposed']
        if {obs['top'],obs['second']}=={a,b}:
            assert abs(obs['gap'])==obs['top_logit']-obs['second_logit']
        assert obs==final[key]
        summary[label]=obs
    native=[summary[k] for k in ('ar','stock','pinned','learned')]
    short=summary['last1']
    wide=[summary[k] for k in ('last5-a','last5-b')]
    return dict(id=info['id'],confirmed_generated_prefix=p,input_ids=n,token_a=a,token_b=b,observations=summary,
                near_tie=all({z['top'],z['second']}=={a,b} and abs(z['gap'])<=.02 for z in native)
                         and len({z['top'] for z in native})==2,
                returned_non_argmax=[k for k,z in summary.items() if z['token']>=0 and z['top']!=z['token']],
                aligned_prefix_ok=all(x==y for j,x,y in summary['aligned']['before']),
                aligned_reproduces=summary['aligned']['top']==summary['learned']['top'],
                last1_reproduced=short['token']==summary['ar']['token'],
                isolated_change_sufficient=all(z['top']==summary['stock']['top']!=short['top'] for z in wide),
                same_two_logits_for_both_suffixes=all(wide[0][k]==wide[1][k] for k in ('logit_a','logit_b')))


def audit(name):
    with archive(name) as (source,saved,meta), archive('build') as (_,build,_):
        cfg=meta['config']
        assert cfg['stage']=='margin' and digest(source.raw('margin.patch'))==cfg['margin_patch']
        binary=saved.json('build.json')
        assert binary['changes']['margin.patch']==cfg['margin_patch']
        assert binary['bundle']['sha256']==cfg['bundle_sha256']==build.json('bundle.json')['sha256']
        lib='libllama-server-impl.dylib'
        assert binary['engine'][lib]!=build.json('build.json')['engine'][lib]
        compact=saved.json('margins.json')
        log=(HERE/meta['log']).read_text().splitlines()
        final,=[json.loads(line.removeprefix('FINAL margins ')) for line in log if line.startswith('FINAL margins ')]
        assert compact==final and len(final)==cfg['requests']==16
        return {key:audit_prefix(key,source,saved,cfg,final) for key in ('cal','test')}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',default='margin')
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    text=json.dumps(audit(args.stage),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.save:
        (HERE/(args.stage+'.json')).write_text(text)
    else:
        print(text,end='')
