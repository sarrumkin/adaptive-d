"""Make GGUFs and independently check the on-disk global token IDs and packed rows."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent


def verify(draft_path,target_path,path,ids):
    from shortlist import GGUF
    target,draft,model=map(GGUF,(target_path,draft_path,path))
    assert model.metadata==draft.metadata and set(model.by_name)==set(draft.by_name)|{'output.weight','d2t'}
    assert 'output.weight' not in target.by_name, 'This export requires tied target embeddings'
    def start(g,n):return g.data_start+g.by_name[n]['offset']
    with target.path.open('rb') as tf,draft.path.open('rb') as df,model.path.open('rb') as mf:
        with mmap.mmap(tf.fileno(),0,access=mmap.ACCESS_READ) as T,mmap.mmap(df.fileno(),0,access=mmap.ACCESS_READ) as D,mmap.mmap(mf.fileno(),0,access=mmap.ACCESS_READ) as M:
            for n,info in draft.by_name.items():
                if n=='markov_w2.weight':continue
                assert info['dims']==model.by_name[n]['dims'] and info['kind']==model.by_name[n]['kind']
                # Compare the original tensor payload, excluding end-of-file padding.
                length=info['length']
                pos,other=start(draft,n),start(model,n)
                assert D[pos:pos+length]==M[other:other+length],n
            assert list(struct.unpack_from('<'+str(len(ids))+'i',M,start(model,'d2t')))==ids
            for src,buf,original,n,width in [(target,T,'token_embd.weight','output.weight',2176),(draft,D,'markov_w2.weight','markov_w2.weight',272)]:
                base,dest=start(src,original),start(model,n)
                for i,global_id in enumerate(ids):
                    a=base+global_id*width; b=dest+i*width
                    assert buf[a:a+width]==M[b:b+width],(n,i,global_id)


if __name__=='__main__':
    from shortlist import export,digest
    root=Path((HERE/'workspace.txt').read_text().strip())
    os.nice(12)
    cfg=json.loads((HERE/'export-config.json').read_text())
    study=root/'experiments/dspark-round-cost/lfm-llama-k3-training'
    out=study/'data'/os.environ['ORX_RUN_ID']
    weights=out/'models' if cfg.get('keep_weights_in_run') else root/'tmp/lfm-trained-drafts'/os.environ['ORX_RUN_ID']
    out.mkdir(parents=True,exist_ok=True)
    target=Path(cfg['target']).expanduser();draft=Path(cfg['draft']).expanduser()
    assert digest(target)==cfg['target_sha256'] and digest(draft)==cfg['draft_sha256']
    result={}
    for method,meta in cfg['lists'].items():
        ids=study/'data'/cfg['vocab_run']/meta['id_file'];assert digest(ids)==meta['sha256']
        folder=weights/method;size=meta['size']
        export(SimpleNamespace(draft=draft,target=target,ids=ids,sizes=[size],output_dir=folder))
        entry=json.loads((folder/'export.json').read_text())
        item=entry['results'][str(size)];actual=json.loads((folder/f'actual-ids-{size}.json').read_text())
        verify(draft,target,Path(item['path']),actual['ids'])
        if cfg.get('expected_sha256') and item['sha256'] != cfg['expected_sha256']:
            raise ValueError('Rebuilt GGUF differs from the drafter selected by native TPS')
        (out/(method+'-ids.json')).write_text(json.dumps(actual,separators=(',',':'))+'\n')
        result[method]=dict(path=item['path'],sha256=item['sha256'],size=size,all_rows_verified=True,
                            effective_ids_sha256=digest(out/(method+'-ids.json')),source_ids_sha256=digest(ids))
        print('::orx:: '+json.dumps(dict(phase='export',step=len(result),of=len(cfg['lists']),m=dict(rows=size))),flush=True)
    (out/'summary.json').write_text(json.dumps(dict(config=cfg,models=result),indent=2)+'\n')
    print('SUMMARY',json.dumps(result),flush=True)
