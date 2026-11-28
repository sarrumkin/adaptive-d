"""Fit a draft output vocabulary with unigram and prefix-coverage objectives on train."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

V = 128000
FORCED = (124895, 124900)
SIZES = (8192, 16384)


def sha_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prefix_score(windows, mass, kept):
    return float((np.cumprod(kept[windows], axis=1) * mass[:, None]).sum())


def fit_prefix(windows, mass, ranked, size):
    """Propose token exchanges by exact single-token marginals; check the joint objective."""
    kept = np.zeros(V, dtype=bool)
    kept[ranked[:size]] = True
    score = prefix_score(windows, mass, kept)
    history = [score]
    for _ in range(8):
        value = np.zeros(V)
        for end in (1, 2, 3):
            for i in range(end):
                ids = windows[:, i]
                valid = np.ones(len(ids), dtype=bool)
                for j in range(end):
                    if i != j:
                        other = windows[:, j]
                        valid &= kept[other] | (other == ids)
                        if j < i:
                            valid &= other != ids
                value += np.bincount(ids[valid], weights=mass[valid], minlength=V)
        old = np.flatnonzero(kept)
        old = old[~np.isin(old, FORCED)]
        new = np.flatnonzero(~kept)
        removals = old[np.lexsort((-old, value[old]))]
        additions = new[np.lexsort((new, -value[new]))]
        for n in (256, 128, 64, 32, 16, 8, 4, 2, 1):
            count = min(n, np.sum(value[additions[:n]] > value[removals[:n]]))
            if not count:
                continue
            proposed = kept.copy()
            proposed[removals[:count]] = False
            proposed[additions[:count]] = True
            trial = prefix_score(windows, mass, proposed)
            if trial > score + 1e-12:
                kept, score = proposed, trial
                history.append(score)
                break
        else:
            break
    assert kept.sum() == size and all(kept[list(FORCED)])
    return ranked[kept[ranked]], history


def fit(root, here, out, emit):
    excluded = json.loads((here/'exclude.json').read_text())
    banned_url, banned_text = set(excluded['urls']), set(excluded['prefix_sha256'])
    tokenizer_path = Path.home()/'models/specdecode-platform-mlx/LiquidAI--LFM2.5-2.6B-MLX-bf16/tokenizer.json'
    assert sha_file(tokenizer_path) == '695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    teacher_path = root/'experiments/russian-dspark/lfm-gazeta/data/800fbb09-87e0-4f14-a182-9e6c2415939d/teacher.jsonl'
    assert sha_file(teacher_path) == '2da0bd26bc91592673f91197c07e0ac094e2736e2e2eec8ce25dad0db307e93d'
    teacher = [json.loads(l) for l in teacher_path.read_text().splitlines()]
    count = [np.zeros(V, dtype=np.int64) for _ in range(2)]
    triples = [[], []]
    def observe(ids, family, keep_windows):
        count[family] += np.bincount(ids, minlength=V)
        if keep_windows:
            a = np.asarray(ids, dtype=np.int32)
            if len(a) >= 4:
                triples[family].append(np.lib.stride_tricks.sliding_window_view(a[1:],3)[::3].copy())
    for r in teacher:
        observe(r['tokens'][:r['content_tokens']],1,True)
    assert len(teacher)==96
    corpus = root/'tmp/gazeta-v2/gazeta_train.jsonl'
    digest=hashlib.sha256()
    seen=used=0
    batch=[]
    def consume(batch):
        for (i,_), enc in zip(batch,tokenizer.encode_batch([t for _,t in batch],add_special_tokens=False)):
            observe(enc.ids,0,i%8==0)
    with corpus.open('rb') as f:
        for raw in f:
            digest.update(raw); seen+=1; r=json.loads(raw)
            if r['url'] in banned_url or hashlib.sha256(r['text'][:2000].encode()).hexdigest() in banned_text:continue
            batch.append((seen,r['summary']));used+=1
            if len(batch)==128:
                consume(batch);batch=[]
                if used%4096==0:emit('corpus',used,0)
        if batch:consume(batch)
    assert digest.hexdigest()=='678ce0eab9b3026c9f3388c6f8b2e5a48c84590819e175a462cf15749bc0c60e'
    emit('corpus',seen,seen)
    freq=.7*count[0]/count[0].sum()+.3*count[1]/count[1].sum()
    rank=np.lexsort((np.arange(V),-freq));rank=np.r_[FORCED,rank[~np.isin(rank,FORCED)]]
    windows=[np.concatenate(x) for x in triples]
    mass=np.concatenate([np.full(len(x),w/len(x)) for w,x in zip((.7,.3),windows)])
    values=np.concatenate(windows)
    stats={}
    def save(name,ids):
        assert len(set(ids)) == len(ids)
        destination=out/(name+'.json')
        destination.write_text(json.dumps([int(i) for i in ids],separators=(',',':'))+'\n')
        kept=np.zeros(V,dtype=bool);kept[ids]=True
        stats[name]=dict(size=len(ids), id_file=destination.name, sha256=sha_file(destination),
                         train_mean_prefix=prefix_score(values,mass,kept),
                         teacher_token_coverage=float(count[1][ids].sum()/count[1].sum()),
                         editorial_token_coverage=float(count[0][ids].sum()/count[0].sum()))
    for i,n in enumerate(SIZES,1):
        save('freq-'+str(n),rank[:n])
        fitted,history=fit_prefix(values,mass,rank,n)
        name='prefix-'+str(n);save(name,fitted);stats[name]['objective_trace']=history
        save('index-'+str(n),np.r_[FORCED,np.arange(n-len(FORCED))])
        emit('fit',i,len(SIZES))
    result=dict(teacher_articles=len(teacher),editorial_articles=used,editorial_excluded=seen-used,
                corpus_sha256=digest.hexdigest(),teacher_sha256=sha_file(teacher_path),
                teacher_tokens=int(count[1].sum()),editorial_tokens=int(count[0].sum()),
                sampled_teacher_windows=len(windows[1]),sampled_editorial_windows=len(windows[0]),models=stats)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('SUMMARY',json.dumps(result),flush=True)
