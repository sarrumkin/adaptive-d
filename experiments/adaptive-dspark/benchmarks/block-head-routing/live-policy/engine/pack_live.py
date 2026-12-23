"""Freeze the original NumPy policy and the exact native Q8 blocks, in network order."""
import json, sys
from pathlib import Path
import numpy as np
from common import STUDY, read, sha, write
from calibration import setup

HEADS=('stock','fr32','gazeta','python','spanish')
SIZES=(128000,32768,8192,8192,8192)

def pack(root,out,cfg):
    sys.path.insert(0,str(root/'experiments/drafter-pruning/model'))
    from shortlist import GGUF
    _,target,models=setup(root,cfg)
    tgt=GGUF(target)
    dft=GGUF(models['stock'])
    study=root/STUDY
    decision=read(study/'decision.json')
    spec=decision['candidates']['augmented']['model']
    assert spec['architecture']=='mlp' and spec['features']=='shared' and spec['objective']=='retention'
    p=spec['policy']
    assert p['heads']==list(range(5))
    weights=study/'data/models/augmented/weights.npz'
    table=study/'data/labels/lexicon.npz'
    assert sha(weights)==cfg['weights_sha256']==spec['weights_sha256']
    assert sha(table)==cfg['lexicon_sha256']==decision['lexicon_sha256']
    assert sha(study/'decision.json')==cfg['decision_sha256']
    def bind(m,name,w,h,t):
        i=m.by_name[name]
        assert i['dims']==([w,h] if t==8 else [h]) and i['kind']==t
        width=w*34//32 if t==8 else 4
        return np.memmap(m.path,mode='r',dtype='u1',offset=m.data_start+i['offset'],shape=(h,width))
    w1=bind(dft,'markov_w1.weight',256,128000,8)
    base=bind(tgt,'token_embd.weight',2048,128000,8)
    bias=bind(dft,'markov_w2.weight',256,128000,8)
    path=out/'live.bin'
    with np.load(weights) as w, np.load(table) as t, path.open('wb') as f:
        f.write(b'LFMK4v01')
        np.array(p['prices']+[p['lambda']],'<f8').tofile(f)
        for key,shape in zip(('mean','std','scale','a','b','c','d'),[(8315,)]*3+[(8315,64),(64,),(64,36),(36,)],strict=True):
            assert w[key].shape==shape and w[key].dtype=='<f4' and np.isfinite(w[key]).all()
            w[key].tofile(f)
        t['rank'].astype('<f8').tofile(f)
        rows=np.column_stack((t['rank'],t['masks'][1:].T,t['indicators'])).astype('<f4')
        assert rows.shape==(128000,17)
        rows.tofile(f)
        pattern=t['patterns'][t['piece']]
        assert max(map(len,pattern))<=5
        pattern.astype('S6').tofile(f)
        for h in range(1,len(HEADS)):
            n=SIZES[h]
            g=GGUF(models[HEADS[h]])
            ids=bind(g,'d2t',1,n,26).view('<i4')[:,0]
            assert np.array_equal(np.sort(ids),np.flatnonzero(t['masks'][h]))
            assert np.array_equal(bind(g,'markov_w1.weight',256,128000,8),w1)
            ids.tofile(f)
            for name,width,ref in [('output.weight',2048,base),('markov_w2.weight',256,bias)]:
                data=bind(g,name,width,n,8)
                for i in range(0,n,512):
                    assert np.array_equal(data[i:i+512],ref[ids[i:i+512]])
                data.tofile(f)
            print('row parity',HEADS[h],n,'both Q8 projections + W1 + ids',flush=True)
    result=dict(heads=HEADS,sizes=SIZES,policy=p,weights=sha(weights),table=sha(table),
                sha256=sha(path),nbytes=path.stat().st_size)
    write(out/'bundle.json',result)
    return result
