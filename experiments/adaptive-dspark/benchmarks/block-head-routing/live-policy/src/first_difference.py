"""Audit first differing token on verified outputs. Never infer speed from this comparison."""
import argparse, json, sys
from pathlib import Path
from evidence import archive

def divergence(ar,r,limit=None):
    assert ar['ids']==r['ids']
    left=ar['tokens'][:limit]
    right=r['tokens'][:limit]
    p=next((i for i,(l,v) in enumerate(zip(left,right)) if l!=v),min(len(left),len(right)))
    if left==right and (limit is not None or ar['native_stop']==r['native_stop']):
        return None
    diff=dict(index=p,ar=left[p] if p<len(left) else None,observed=right[p] if p<len(right) else None,
              stop_ar=ar['native_stop'],stop=r['native_stop'],len_ar=len(ar['tokens']),length=len(r['tokens']))
    if r.get('events') and p:
        previous=next((e for e in reversed(r['events']) if e[0]-len(r['ids'])<p),None)
        if previous:
            anchor=previous[0]-len(r['ids'])
            relative=p-anchor-1
            q=min(4,r['cap']-anchor-2)
            if 0<=relative<=q:
                assert previous[4:4+relative]==right[anchor+1:p]
                proposed=previous[4+relative] if relative<q else None
                diff.update(anchor=anchor,head=previous[1],proposed=proposed,
                            decision=('bonus' if proposed is None else 'accepted' if proposed==diff['observed'] else 'corrected'))
    return diff

def find(rows,mode=None,task=None,limit=None,panel=None):
    def key(r):return r['panel'],r['id'],r['repetition']
    ar={key(r):r for r in rows if r['mode']=='ar'}
    out=[]
    for r in rows:
        if r['mode']=='ar' or key(r) not in ar:
            continue
        if mode and mode!=r['mode'] or task and task!=r['id'] or panel and panel!=r['panel']:
            continue
        pair=dict(panel=r['panel'],id=r['id'],mode=r['mode'],repetition=r['repetition'])
        out.append(dict(**pair,difference=divergence(ar[key(r)],r,limit)))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--folder',type=Path)
    source.add_argument('--stage')
    p.add_argument('--mode')
    p.add_argument('--id')
    p.add_argument('--limit',type=int)
    p.add_argument('--panel')
    p.add_argument('--expect-equal',action='store_true')
    arg=p.parse_args()
    if arg.folder:
        rows=[r for f in sorted(arg.folder.glob('c????.json')) for r in json.loads(f.read_bytes())['rows']]
    else:
        with archive(arg.stage) as (code,data,record):
            rows=[r for i,_ in enumerate(code.json('order.json')) for r in data.json(f'c{i:04d}.json')['rows']]
    pairs=find(rows,arg.mode,arg.id,arg.limit,arg.panel)
    if not pairs:
        raise SystemExit('No matching pairs')
    bad=[r for r in pairs if r['difference']]
    print(f'{len(bad)}/{len(pairs)} different')
    for r in bad:
        print(json.dumps(r,ensure_ascii=False))
    if arg.expect_equal and bad:
        raise SystemExit(1)
