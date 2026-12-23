"""Cross-check live hidden states against the pre-existing DSpark reference trace path.

The compact manifest stores one SHA-256 per group of four hidden vectors in the
original run. The actual live vectors are in the parity evidence. Recreate
the manifest from the five original DYTRACE1 files with --extract PATH.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from audit_live import HEADS
from evidence import HERE,archive

MANIFEST=HERE/'data/native-taps.json'
DTYPE=np.dtype([('pos','<i4'),('anchor','<i4'),('top1','<i4'),('h','<f4',(2048,))])

def digest(contents):
    return hashlib.sha256(contents).hexdigest()

def extract(folder):
    with archive('reference') as (_,data,record):
        native=data.jsonl('reference.jsonl')
    manifest=dict(run_id=record['run_id'],layout='DYTRACE1, h[p-1], h0:h3, four little-endian f32[2048]',files={})
    for mode in HEADS:
        path=folder/(mode+'.trace')
        raw=path.read_bytes()
        assert struct.unpack_from('<8sII',raw)==(b'DYTRACE1',2048,1)
        trace=np.frombuffer(raw,offset=16,dtype=DTYPE).reshape(-1,4)
        sample=[r for r in native if r['mode']==mode]
        warm=len(trace)-sum(len(r['chains']) for r in sample)
        assert warm>0
        j=warm
        parts={}
        for row in sample:
            fingerprints=[]
            for chain in row['chains']:
                block=trace[j]
                assert block['pos'].tolist()==[0,1,2,3]
                assert block['anchor'].tolist()==chain[:-1] and block['top1'].tolist()==chain[1:]
                fingerprints.append(digest(block['h'].tobytes()))
                j+=1
            parts[row['id']]=fingerprints
        assert j==len(trace)
        manifest['files'][mode]=dict(sha256=digest(raw),warm_blocks=warm,blocks=parts)
    return manifest

def compare(manifest):
    with archive('reference') as (_,ref,record):
        assert record['run_id']==manifest['run_id']
        native=ref.jsonl('reference.jsonl')
    with archive('parity') as (_,live,record):
        events=list(struct.iter_unpack('<9i',live.raw('augmented.events')))
        vectors=np.frombuffer(live.raw('augmented.audit'),dtype=[('x','<f4',(8315,)),('mu','<f8',(5,))])
        rows=live.jsonl('augmented.jsonl')
    assert len(vectors)==len(events)
    by_id={r['id']:r for r in rows}
    states=collections.defaultdict(dict)
    for r in native:
        if r['mode']=='ar':
            continue
        assert r['tokens']==by_id[r['id']]['tokens'] and r['ids']==by_id[r['id']]['ids']
        fingerprints=manifest['files'][r['mode']]['blocks'][r['id']]
        offset=0
        for j,(chain,fp) in enumerate(zip(r['chains'],fingerprints,strict=True)):
            assert chain[0]==r['tokens'][offset]
            states[r['id'],offset][r['mode']]=(fp,chain)
            if j+1==len(fingerprints):
                break
            # Reconstruct the verified anchor independently by matching the
            # greedily accepted prefix, then taking the correction or bonus.
            length=min(4,96-offset-2)
            accepted=0
            for proposed in chain[1:1+length]:
                if r['tokens'][offset+accepted+1]!=proposed:
                    break
                accepted+=1
            offset+=1+accepted
    counts=collections.Counter()
    for i,rec in enumerate(events):
        request,p,h,width,anchor,*ids=rec
        if request==0:
            continue
        row=rows[request-1]
        offset=p-len(row['ids'])
        assert row['tokens'][offset]==anchor
        matches=states[row['id'],offset]
        counts['decisions']+=1
        counts['with_reference']+=int(bool(matches))
        fp=digest(vectors['x'][i,123:].tobytes())
        for mode,(reference,chain) in matches.items():
            counts['common_prefixes']+=1
            counts['same_vectors']+=int(reference==fp)
            if mode==HEADS[h]:
                counts['common_head']+=1
                counts['same_chain']+=int(chain==[anchor,*ids])
    assert counts['decisions']==counts['with_reference']==81
    assert counts['common_prefixes']==counts['same_vectors']==354
    assert counts['common_head']==counts['same_chain']==76
    return dict(counts)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',type=Path)
    opt=parser.parse_args()
    if opt.extract:
        raw=extract(opt.extract)
        encoded=json.dumps(raw,indent=2)+'\n'
        if MANIFEST.exists():
            assert encoded==MANIFEST.read_text()
        else:
            MANIFEST.write_text(encoded)
    print(json.dumps(compare(json.loads(MANIFEST.read_bytes())),indent=2))
