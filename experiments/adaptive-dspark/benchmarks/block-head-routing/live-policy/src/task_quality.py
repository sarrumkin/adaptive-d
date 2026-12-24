"""Evaluate content separately from greedy parity. Reuse the multilingual study's sandbox and tests."""
from collections import defaultdict
import argparse, ctypes, gzip, hashlib, json
from pathlib import Path
import re, shutil, subprocess, sys, unicodedata
import pyarrow.parquet as pq
from evidence import HERE,archive
from analyze_live import load_run

ROOT=HERE.parents[4]
GLOBAL=HERE.parents[1]/'multidomain'
sys.path.insert(0,str(HERE.parents[2]/'src/multidomain'))
from grade import check_code, corpus_chrf, normalize

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def resources():
    inputs=json.loads((GLOBAL/'sources.json').read_bytes())
    def file(key):
        path=ROOT/inputs[key]['local']
        assert sha(path)==inputs[key]['sha256']
        return path
    names={'HumanEval-py':'HumanEval.jsonl.gz','MultiPL-E-js':'humaneval-js.parquet'}
    python={r['task_id'].split('/')[-1]:r for r in map(json.loads,gzip.open(file(names['HumanEval-py']),'rt'))}
    js={r['name'].split('_')[1]:r for r in pq.read_table(file(names['MultiPL-E-js']),use_threads=False).to_pylist()}
    lang=ROOT/'tmp/multidomain-input/langid.dylib'
    assert sha(lang)==json.loads((GLOBAL/'config.json').read_bytes())['langid_sha256']
    score=ctypes.CDLL(str(lang)).ds_language_score
    score.argtypes=[ctypes.c_char_p,ctypes.c_char_p]
    score.restype=ctypes.c_double
    assert score('Die Bibliothek hat heute und morgen geöffnet.'.encode(),b'de')>0
    return {'HumanEval-py':python,'MultiPL-E-js':js},score,dict(
        tests_sha256={k:inputs[k]['sha256'] for k in names.values()},
        grader_sha256=sha(HERE.parents[2]/'src/multidomain/grade.py'),
        langid_sha256=sha(lang),node=subprocess.check_output([shutil.which('node'),'--version'],text=True).strip(),
        python=sys.version,os=subprocess.check_output(['/usr/bin/sw_vers','-productVersion'],text=True).strip())

def visible(row):
    # The corrected prompt already ended the reasoning section. A legacy response
    # remains hidden until its first closing tag. Preserve raw IDs for TPS.
    text=row['text']
    if row['panel']=='legacy':
        text=text.partition('</think>')[2]
    return text.strip()

def grade_item(item,text,sources,lang,py_items):
    family=item['cell']
    if family.startswith('FLORES-'):
        language=family.split('-')[-1]
        confidence=lang(text.encode(),language.encode()) if text else 0.
        return dict(language=language,dominant=confidence>0,confidence=confidence)
    if family.startswith('XQuAD-'):
        answer=normalize(text)
        refs=[normalize(v) for v in item['reference']]
        return dict(exact=bool(answer) and answer in refs,contains=any(
            ' '+ref+' ' in ' '+answer+' ' for ref in refs if ref))
    if family.startswith('MGSM-'):
        numbers=re.findall(r'-?\d+(?:[.,]\d+)?',unicodedata.normalize('NFKC',text))
        ref=str(item['reference']).strip()
        result=dict(last_number=numbers[-1] if numbers else '',target=ref,
                    correct=bool(numbers and numbers[-1]==ref),contains=ref in numbers,
                    exact=unicodedata.normalize('NFKC',text)==ref)
        if family in ('MGSM-es','MGSM-ja'):
            language=family.split('-')[-1]
            result['dominant']=bool(text) and lang(text.encode(),language.encode())>0
        return result
    if family=='UltraChat':
        return {}
    prompt=py_items[item['source_group']] if family.startswith('mixed-') else item
    task=prompt['cell']
    name=re.escape(prompt['entry_point'])
    fenced=re.search(r'```(?:python3?|javascript|js)?[ \t]*\n(.*?)\n?[ \t]*```',text,re.S|re.I)
    code=(fenced.group(1) if fenced else text).rstrip()
    pattern=(rf'(?m)^def\s+{name}\s*\(' if task=='HumanEval-py' else
             rf'\bfunction\s+{name}\s*\(|\b(?:const|let)\s+{name}\s*=')
    full=bool(re.search(pattern,code))
    source=sources[task][prompt['source_group']]
    tested=check_code(prompt,text,source) if text else dict(passed=False,detail='no visible answer')
    result=dict(declaration=full,fenced=bool(fenced),tests=bool(tested['passed']),
                complete_pass=bool(full and tested['passed']),detail=tested['detail'])
    if family=='mixed-py':
        result['only_one_block']=bool(fenced and fenced.span()==(0,len(text)) and text.count('```')==2)
    if family in ('mixed-ru','mixed-es'):
        # A matching language after the code is only a format check. It cannot
        # certify that this was a valid example of using the function.
        language=family.split('-')[-1]
        before=text[:fenced.start()].strip() if fenced else ''
        after=text[fenced.end():].strip() if fenced else ''
        result.update(prefix_language=bool(before) and lang(before.encode(),language.encode())>0,
                      suffix_language=bool(after) and lang(after.encode(),language.encode())>0)
    return result

def summarize(scores,translations):
    keys=sorted({k for r in scores for k,v in r.items() if isinstance(v,bool)})
    result=dict(n=len(scores),**{k:sum(r.get(k,False) for r in scores) for k in keys})
    if translations:
        result['chrf2']=corpus_chrf(translations)
    return result

def analyze(name):
    cfg,rows,_=load_run(name)
    assert cfg['phase'] in ('test','cal')
    with archive(name) as (source,_,_):
        prompts={(q['panel'],r['id']):r for q in source.json(cfg['inputs']) for r in q['items']}
    py_items={item['source_group']:item for (p,_),item in prompts.items() if p=='public' and item['cell']=='HumanEval-py'}
    sources,lang,meta=resources()
    cache={}
    summary={}
    for panel in cfg['panels']:
        summary[panel]={}
        for mode in ('ar','res-augmented'):
            selected=[r for r in rows if r['panel']==panel and r['mode']==mode]
            first=[r for r in selected if r['repetition']==0]
            second={r['id']:r for r in selected if r['repetition']==1}
            assert len(first)==len(second)
            results={}
            by_task=defaultdict(list)
            translations=defaultdict(list)
            for row in first:
                item=prompts[panel,row['id']]
                text=visible(row)
                key=panel,row['id'],text
                if key not in cache:
                    cache[key]=grade_item(item,text,sources,lang,py_items)
                score=dict(**cache[key],visible=bool(text),capped=row['native_stop']=='limit',
                           repeat_diff=any(row[k]!=second[row['id']][k] for k in ('tokens','native_stop')))
                results[row['id']]=score
                by_task[item['cell']].append(score)
                if item['cell'].startswith('FLORES-'):
                    translations[item['cell']].append((text,item['reference']))
            summary[panel][mode]=dict(n=len(first),by_task={k:summarize(v,translations[k]) for k,v in by_task.items()},
                items=results)
    return dict(meta=meta,panels=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage')
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    text=json.dumps(analyze(args.stage),indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if args.save:
        (HERE/(args.stage+'-quality.json')).write_text(text)
    else:
        print(text,end='')
