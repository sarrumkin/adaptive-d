"""Freeze the fresh K4 blocks with the original sampling functions and split rule."""
import gzip, json, os, sys
from pathlib import Path
from common import STUDY, read, sha, write

def chat(p,shard):
    assert sha(shard)==p.SHARD
    root=p.DYNA/'benchmark/inputs'
    spec,code=([json.loads(r) for r in gzip.open(root/(name+'.jsonl.gz'),'rt')]
               for name in ('SpecBench','HumanEval'))
    blocked={p.norm(t) for r in spec for t in r['turns']}
    for r in code:
        blocked.add(p.norm(r['prompt']))
        blocked.add(p.norm(r['prompt']+r.get('canonical_solution','')))
    ids,seen,fold=set(),set(),[]
    for batch in p.pq.ParquetFile(shard).iter_batches(batch_size=128,columns=['prompt_id','messages'],use_threads=False):
        for r in batch.to_pylist():
            id_=str(r['prompt_id'])
            messages=r['messages']
            assert messages[0]['role']=='user'
            text=messages[0]['content'].strip()
            key=p.norm(text)
            if not key or key in seen or id_ in ids:
                continue
            ids.add(id_)
            seen.add(key)
            if (int(p.digest(id_)[:16],16)%5==0 and 8<=len(text)<=1500
                and not any(p.norm(m['content']) in blocked for m in messages)):
                fold.append(dict(id=id_,prompt=text))
                if len(fold)==192+18*8:
                    assert fold[:64]==p.jsonl(p.PREP/'cal.jsonl')
                    assert fold[64:192]==p.ultrachat(shard)
                    return fold[192:]
    raise ValueError('Need more chat prompts')

def new_public(p):
    old=read(p.SOURCES/'actions/public.json')+p.rows(p.SOURCES/'routing/old-mix.json')
    for s in ('panel.json','confirmation/panel.json','open-set/panel.json'):
        old.extend(p.rows(p.BENCH/'multidomain'/s))
    seen={p.source(r) for r in old if 'source_group' in r and not r['cell'].startswith('XQuAD')}
    for items in p.public_blocks():
        old.extend(items)
        seen.update(map(p.source,items))
    for split in ('cal','test-a','test-b'):
        titles={g for fam,g in seen if fam=='XQuAD'}
        for b in p.draw(fresh_prefix='lfm-live-20261223/'+split+'/',exclude_items=old,xquad_reserved_titles=titles):
            items=b['items']
            groups=set(map(p.source,items))
            assert len(items)==len({r['cell'] for r in items})==10
            assert len(groups)==4 and groups.isdisjoint(seen)
            old.extend(items)
            seen.update(groups)
            yield items

def prepare(root,out):
    sys.path.insert(0,str(root/STUDY))
    import panel as p
    tokenizer=root/'experiments/drafter-pruning/local-assets/tokenizer.json'
    assert sha(tokenizer)==p.TOKENIZER
    tok=p.Tokenizer.from_file(str(tokenizer))
    shard=root/'tmp/dynaspec-training/train_sft.parquet'
    chat_rows=chat(p,shard)
    headers=[
        ('py','Return only the complete Python function definition in one fenced code block.'),
        ('ru','Сначала по-русски кратко опиши решение. Затем приведи полную функцию на Python '
              'в блоке кода. Закончи одним примером по-русски.'),
        ('es','Describe brevemente la solución en español. A continuación incluye la función '
              'completa de Python en un bloque de código. Termina con un ejemplo en español.')]
    previous=p.build(shard)
    assert p.manifest(previous)==p.read(p.HERE/'queues.json')
    unique={p.norm(r['prompt']) for q in previous for r in q['items']}
    uid={r['id'] for q in previous for r in q['items']}
    hashes={}
    queues={'cal':[],'test':[]}
    for i,items in enumerate(new_public(p)):
        split,b=('cal',i) if i<6 else ('test',i-6)
        code=next(r for r in items if r['cell']=='HumanEval-py')
        variants=[dict(id=code['id']+'/'+lang,cell='mixed-'+lang,entry_point=code['entry_point'],
                       source_group=code['source_group'],prompt=header+'\n\n'+code['prefix']) for lang,header in headers]
        items=[{k:v for k,v in r.items() if k!='expected'} for r in items]
        mixed=variants[i%3:]+variants[:i%3]
        chat_items=[dict(**r,cell='UltraChat') for r in chat_rows[i*8:i*8+8]]
        for name,rows,cap in [('public',items,512),('chat',chat_items,256),('mixed',mixed,512),('legacy',items,128)]:
            for r in rows:
                key=p.norm(r['prompt'])
                if name!='legacy':
                    assert key not in unique and r['id'] not in uid
                    uid.add(r['id'])
                    unique.add(key)
                text='<|im_start|>user\n'+r['prompt']+'<|im_end|>\n<|im_start|>assistant\n<think>'
                if name!='legacy':
                    text='<|startoftext|>'+text+'</think>\n\n'
                ids=tok.encode(text,add_special_tokens=False).ids
                assert len(ids)+cap+5<2048 and ids.count(124894)==int(name!='legacy')
                assert ids[-1:]==[124901] if name=='legacy' else ids[-3:]==[124901,124902,8]
            queues[split].append(dict(panel=name,block=b,cap=cap,items=rows))
    for split,count in [('cal',6),('test',12)]:
        path=out/(split+'.json')
        write(path,queues[split])
        assert len(queues[split])==count*4 and sum(len(q['items']) for q in queues[split])==count*31
        hashes[split]=sha(path)
    write(out/'fresh.json',dict(queues=hashes,shard=p.SHARD,tokenizer=p.TOKENIZER,previous=sha(p.HERE/'queues.json'),
                                sample_fn=sha(p.ADAPTIVE/'src/multidomain/prepare_panel.py'),
                                previous_script=sha(p.HERE/'panel.py')))
    print('FROZEN',hashes)
    return hashes

if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
