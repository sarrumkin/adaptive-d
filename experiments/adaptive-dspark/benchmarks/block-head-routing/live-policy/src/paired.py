"""Descriptive sensitivity to output mismatches, and the two factors of observed TPS."""
import argparse
from collections import Counter
import json
from analyze_live import load_run, pool, verification_lengths, HEADS
from evidence import HERE
from first_difference import divergence


ROUTER='res-augmented'


def outcome(r):
    return tuple(r['tokens']),r['native_stop']


def costs(rows):
    n,seconds=pool(rows)
    cycles=sum(r['timings']['draft_cycles'] for r in rows)
    proposed=sum(r['proposed'] for r in rows)
    accepted=sum(r['accepted'] for r in rows)
    result=dict(requests=len(rows),counted=n,decode_s=seconds,tps=n/seconds if n else 0.,
                cycles=cycles,accepted=accepted,proposed=proposed)
    if cycles:
        result.update(ids_per_cycle=n/cycles,cycles_per_second=cycles/seconds,
                      acceptance=accepted/proposed)
        assert abs(result['ids_per_cycle']*result['cycles_per_second']-result['tps'])<1e-8
    if cycles and 'events' in rows[0]:
        rows_per_matrix=0
        head_counts,transitions=Counter(),Counter()
        for row in rows:
            events=row['events']
            assert len(events)==row['timings']['draft_cycles']
            assert sum(verification_lengths(row))==row['proposed']
            head_counts.update(HEADS[e[1]] for e in events)
            transitions.update(HEADS[a[1]]+'->'+HEADS[b[1]] for a,b in zip(events,events[1:])
                               if a[1]!=b[1])
            rows_per_matrix+=4*sum(e[2] for e in events)
        result.update(heads=dict(head_counts),transitions=dict(transitions),
                      switches=sum(transitions.values()),rows_per_matrix=rows_per_matrix,
                      projected_fraction_vs_full=rows_per_matrix/(cycles*4*128000))
    return result


def compare(rows,selection):
    def index(mode):
        return {(r['id'],r['repetition']):r for r in rows if r['mode']==mode}
    modes=sorted({r['mode'] for r in rows})
    groups={m:index(m) for m in modes}
    assert len(rows)==len(groups)*len(groups['ar'])
    prompts=sorted({r['id'] for r in rows})
    keys={(task,rep) for task in prompts for rep in (0,1)}
    assert all(g.keys()==keys for g in groups.values())
    baselines=list(dict.fromkeys(['ar',selection['native'],selection['fixed']]))
    same=[task for task in prompts if len({
        outcome(groups[m][task,rep]) for m in [*baselines,ROUTER] for rep in (0,1)})==1]
    result=dict(repeat_mismatches={},router_diffs={},unique_prompts=len(prompts),
                identical_prompts=len(same),excluded_from_sensitivity=sorted(set(prompts)-set(same)))
    for m in modes:
        result['repeat_mismatches'][m]=[t for t in prompts if outcome(groups[m][t,0])!=outcome(groups[m][t,1])]
    for m in dict.fromkeys([*baselines,'stock','fr32']):
        errors=[]
        for key in sorted(keys):
            base,routed=groups[m][key],groups[ROUTER][key]
            if outcome(base)==outcome(routed):
                continue
            d=divergence(base,routed)
            errors.append(dict(id=key[0],rep=key[1],index=d['index'],control_token=d['ar'],
                               router_token=d['observed'],control_stop=d['stop_ar'],router_stop=d['stop'],
                               control_length=d['len_ar'],router_length=d['length']))
        result['router_diffs'][m]=errors
    result['all']={m:costs(list(g.values())) for m,g in groups.items()}
    paired={m:costs([r for (task,_),r in groups[m].items() if task in same])
            for m in [*baselines,ROUTER]}
    assert len({r['counted'] for r in paired.values()})==1
    result['identical_only']=paired
    result['identical_gain_pct']={m:100*(paired[ROUTER]['tps']/paired[m]['tps']-1)
                                  for m in baselines if paired[m]['tps']}
    # Descriptive only. Drop the same block/pass for all arms if any request
    # was submitted off AC. This never changes the primary summary or choice.
    affected=sorted({(r['block'],r['repetition']) for r in rows if not r['health']['ac']})
    if affected and len(affected)<len({(r['block'],r['repetition']) for r in rows}):
        pooled={}
        for m,g in groups.items():
            subset=[r for r in g.values() if (r['block'],r['repetition']) not in affected]
            n,d=pool(subset)
            pooled[m]=dict(requests=len(subset),counted=n,decode_s=d,tps=n/d if n else 0.)
        result['ac_sensitivity']=dict(omitted=affected,
            off_ac={m:sum(not r['health']['ac'] for r in g.values()) for m,g in groups.items()},
            modes=pooled,gain_pct={m:100*(pooled[ROUTER]['tps']/pooled[m]['tps']-1)
                                   for m in baselines if pooled[m]['tps']})
    return result


def audit(stage):
    cfg,rows,_=load_run(stage)
    summary=json.loads((HERE/(stage+'.json')).read_bytes())
    panels={}
    for panel in cfg['panels']:
        values=summary['panels'][panel]
        result=compare([r for r in rows if r['panel']==panel],values['selection'])
        for m,stats in result['all'].items():
            for key in ('tps','counted','cycles','accepted','proposed'):
                assert stats[key]==values['modes'][m][key]
            if 'switches' in stats:
                assert stats['switches']==values['modes'][m]['switches']
                assert stats['rows_per_matrix']==values['modes'][m]['projected_rows_per_matrix']
        panels[panel]=result
    return panels


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage')
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    text=json.dumps(audit(args.stage),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.save:
        (HERE/(args.stage+'-paired.json')).write_text(text)
    else:
        print(text,end='')
