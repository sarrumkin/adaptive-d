"""Audit the two-prompt trial against raw ORX timings, proposals and completions."""
import argparse
from collections import Counter
import json
import math
import re
import struct
import sys
from tokenizers import Tokenizer
from analyze_live import digest, load_run, pool, validate_server
from audit_live import confirm, HEADS
from evidence import HERE, archive

ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE.parents[2] / 'src/multidomain'))
from grade import check_code

ONCE = 'res-once'
ROUND = 'res-augmented'
FIXED = tuple('res-' + h for h in HEADS)
DATA = HERE / 'data/long-mixed.json'
STAGE = 'long-mixed'
FENCE = re.compile(r'(?im)^[ \t]*```(?:python3?|py)?[ \t]*\n(.*?)^[ \t]*```[ \t]*$', re.S)


def verify_setup():
    with archive(STAGE) as (source, data, meta):
        cfg = meta['config']
        assert digest(source.raw('long-mixed-protocol.md')) == cfg['protocol_sha256']
        assert source.raw('long-mixed-protocol.md') == (HERE / 'long-mixed-protocol.md').read_bytes()
        assert source.raw('long-mixed.json') == DATA.read_bytes()
        build = data.json('build.json')
        assert build['bundle'] == json.loads((HERE / 'engine/build.json').read_bytes())['bundle']
        for name, value in build['changes'].items():
            assert digest(source.raw(name)) == value
        log = (HERE / meta['log']).read_text().splitlines()
        assert any(line.startswith('PASS predictor counter resets') for line in log)
        final, = [json.loads(line.removeprefix('FINAL once-vs-round ')) for line in log
                  if line.startswith('FINAL once-vs-round ')]
        assert final == data.json('comparison.json')
        # Verify the separate warmup and the counter reset on all three dev inputs.
        first = {}
        for i, mode in enumerate((ONCE, ROUND)):
            base = f'verify/c{i:04d}'
            dev = data.json(base + '.json')
            validate_server(data.raw(base + '.log').decode(errors='replace'), mode, 3)
            events = list(struct.iter_unpack('<10i', data.raw(base + '.events')))
            assert dev['timing']['mode'] == mode
            assert [r['id'] for r in dev['rows']] == ['name', 'spanish', 'mixed']
            first[mode] = []
            for j, r in enumerate([dev['timing']['warm'], *dev['rows']]):
                chunk = [e for e in events if e[0] == j]
                n = r['timings']['draft_cycles']
                assert n == len(chunk) > 0
                assert [e[-1] for e in chunk] == ([1]*n if mode == ONCE else list(range(1, n+1)))
                if mode == ONCE:
                    assert len({e[2] for e in chunk}) == 1
                if j:
                    confirm(r, [e[:-1] for e in chunk])
                    first[mode].append(chunk[0][1:-1])
        assert first[ONCE] == first[ROUND]
    return meta, final


def grade_python(item, code):
    # Reuse the existing restricted Python runner, including AST checks and process isolation.
    problem = dict(entry_point=item['entry_point'], prefix='', cell='HumanEval-py')
    results = []
    for case in item['tests']:
        test = 'def check(f):\n    assert f(*%r) == %r' % (case['args'], case['expected'])
        results.append(check_code(problem, code, dict(test=test)))
    return dict(passed=sum(r['passed'] for r in results), total=len(results),
                errors={i+1: r['detail'] for i, r in enumerate(results) if not r['passed']})


def token_boundary(tok, ids, prefix):
    """Count the original tokens required to cover a prefix, even with split UTF-8 bytes."""
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if tok.decode(ids[:mid], skip_special_tokens=False).startswith(prefix):
            hi = mid
        else:
            lo = mid + 1
    assert tok.decode(ids[:lo], skip_special_tokens=False).startswith(prefix)
    return lo


def content(tok, row, item):
    text = row['text']
    ids = row['tokens'][:row['content_tokens']]
    assert tok.decode(ids, skip_special_tokens=False) == text
    fences = list(FENCE.finditer(text))
    stats = dict(answer_tokens=len(ids), stop=row['native_stop'], complete_blocks=len(fences),
                 text_sha256=digest(text.encode()), long_mixed=False)
    if len(fences) != 1 or text.count('```') != 2:
        return stats
    block = fences[0]
    parts = dict(before=text[:block.start()], code=block[1], after=text[block.end():])
    counts = {k: len(tok.encode(v.strip(), add_special_tokens=False).ids) for k,v in parts.items()}
    prose = counts['before'] + counts['after']
    start, end = [token_boundary(tok, ids, text[:pos]) for pos in block.span()]
    stats.update(tokens_by_part=counts, prose_tokens=prose, code_interval=[start, end],
                 cyrillic_words=len(re.findall(r'[а-яёА-ЯЁ]+', parts['before']+' '+parts['after'])),
                 alphabetic_words=len(re.findall(r'[^\W\d_]+(?:[-_][^\W\d_]+)*',
                                                 parts['before']+' '+parts['after'])),
                 tests=grade_python(item, block[1]),
                 long_mixed=row['native_stop']=='eos' and len(ids)>=1024 and prose>=800
                 and min(counts['before'], counts['after'])>=250)
    return stats


def routing(row, quality):
    events = row['events']
    heads = [HEADS[e[1]] for e in events]
    positions = [e[0] - len(row['ids']) for e in events]
    result = dict(first=heads[0], decisions=row['decisions'][-1],
                  switches=sum(a!=b for a,b in zip(heads,heads[1:])), heads=dict(Counter(heads)))
    if 'code_interval' in quality:
        start, end = quality['code_interval']
        parts = {}
        for name, lo, hi in [('before',0,start),('code',start,end),('after',end,len(row['tokens']))]:
            idx = [i for i,p in enumerate(positions) if lo<=p<hi]
            part_heads = [heads[i] for i in idx]
            parts[name] = dict(rounds=len(idx), heads=dict(Counter(part_heads)),
                               first=part_heads[0] if idx else None, last=part_heads[-1] if idx else None)
        assert sum(p['rounds'] for p in parts.values()) == len(events)
        result['by_anchor'] = parts
    return result


def metrics(rows):
    n, seconds = pool(rows)
    cycles = sum(r['timings']['draft_cycles'] for r in rows)
    proposed = sum(r['proposed'] for r in rows)
    accepted = sum(r['accepted'] for r in rows)
    return dict(answers=len(rows), counted=n, decode_s=seconds, tps=n/seconds,
                mean_response_s=sum(r['seconds'] for r in rows)/len(rows),
                ms_per_cycle=1000*seconds/cycles if cycles else None,
                cycles=cycles, proposed=proposed, accepted=accepted,
                acceptance=accepted/proposed if proposed else None,
                ids_per_cycle=n/cycles if cycles else None,
                switches=sum(sum(x[1]!=y[1] for x,y in zip(r['events'],r['events'][1:]))
                             for r in rows if 'events' in r))


def compare(rows):
    groups = {mode: [r for r in rows if r['mode']==mode] for mode in sorted({r['mode'] for r in rows})}
    stats = {mode:metrics(group) for mode,group in groups.items()}
    best = max(FIXED,key=lambda m:stats[m]['tps'])
    return dict(modes=stats, best_fixed=best,
                once_vs_gazeta_pct=100*(stats[ONCE]['tps']/stats['res-gazeta']['tps']-1),
                mean_response_saved_s={m:v['mean_response_s']-stats[ROUND]['mean_response_s']
                                       for m,v in stats.items() if m!=ROUND},
                round_gains_pct={m:100*(stats[ROUND]['tps']/v['tps']-1) for m,v in stats.items() if m!=ROUND})


def paired_checks(pairs, items):
    """Keep repeated timing data separate from distinct decoding paths."""
    checks = []
    for task in items:
        for rep in (0, 1):
            sample = {m:pairs[task,rep,m] for m in (ONCE,ROUND,'res-stock','res-gazeta')}
            once, router = sample[ONCE], sample[ROUND]
            head = HEADS[once['events'][0][1]]
            checks.append(dict(prompt=task, repetition=rep, selected=head,
                once_same_full_trace_as_selected_fixed=once['events']==pairs[task,rep,'res-'+head]['events'],
                round_trace_repeated=router['events']==pairs[task,1-rep,ROUND]['events'],
                round_gains_pct={m:100*(metrics([router])['tps']/metrics([sample[m]])['tps']-1)
                                 for m in (ONCE,'res-stock')},
                once_vs_gazeta_pct=100*(metrics([once])['tps']/metrics([sample['res-gazeta']])['tps']-1)))
    return checks


def phase_counts(details, rep):
    """Aggregate anchors, never attributing individual round times to parts of an answer."""
    result = {}
    for mode in (ONCE, ROUND, 'res-stock'):
        selected = [d['routing'] for d in details if d['mode']==mode and d['repetition']==rep]
        if not all('by_anchor' in r for r in selected):
            return None
        summary = {}
        for part in ('before','code','after'):
            heads = Counter()
            for r in selected:
                heads.update(r['by_anchor'][part]['heads'])
            summary[part] = dict(rounds=sum(heads.values()), heads=dict(heads))
        result[mode] = summary
    return result


def assess(rows, tok, design):
    items = {t['id']:t for t in design['items']}
    modes = design['order'][0]['modes']
    pairs = {(r['id'],r['repetition'],r['mode']):r for r in rows}
    assert len(pairs)==len(rows)==36
    answers, outputs, details = {}, {}, []
    comparisons = {m:{k:dict(ids=0, stop=0, pairs=0) for k in ('ar','stock',ONCE)} for m in modes}
    for task, item in items.items():
        for rep in (0,1):
            sample = {m:pairs[task,rep,m] for m in modes}
            assert sample[ONCE]['events'][0] == sample[ROUND]['events'][0]
            for mode,r in sample.items():
                assert r['ids']==sample['ar']['ids']
                key = digest(json.dumps([task,r['tokens'],r['native_stop']]).encode())[:16]
                if key not in answers:
                    answers[key] = content(tok,r,item)
                    outputs[key] = dict(prompt=task, text=r['text'])
                result = dict(prompt=task, repetition=rep, mode=mode, output=key,
                              tps=metrics([r])['tps'], response_s=r['seconds'])
                if 'events' in r:
                    result['routing']=routing(r,answers[key])
                details.append(result)
                for base,counters in comparisons[mode].items():
                    counters['pairs'] += 1
                    counters['ids'] += int(r['tokens']!=sample[base]['tokens'])
                    counters['stop'] += int(r['native_stop']!=sample[base]['native_stop'])
    tasks={task:compare([r for r in rows if r['id']==task]) for task in items}
    passes=[compare([r for r in rows if r['repetition']==rep]) for rep in (0,1)]
    overall=compare(rows)
    hindsight=metrics([r for r in rows if r['mode']==tasks[r['id']]['best_fixed']])
    return dict(overall=overall, by_task=tasks, passes=passes, hindsight=hindsight,
                paired_checks=paired_checks(pairs,items), anchors=[phase_counts(details,i) for i in (0,1)],
                on_ac=sum(r['health']['ac'] for r in rows),
                round_vs_hindsight_pct=100*(overall['modes'][ROUND]['tps']/hindsight['tps']-1),
                differences=comparisons, quality=answers, responses=details), outputs


def render_answers(outputs):
    lines = ['# Длинные ответы с кодом', '',
             '[Проверка ответов и результаты](../long-mixed-results.md) · '
             '[Два промпта и тесты](long-mixed.json) · [Исходные записи](orx/long-mixed/evidence.tar.gz)', '',
             'Показан каждый уникальный ответ один раз. Сохранены ошибки модели. '
             'Для отображения изменён уровень заголовков и убраны пробелы в конце строк.', '']
    for key, result in outputs.items():
        lines += [f"## {result['prompt']} · {key}", '']
        for line in result['text'].splitlines():
            lines.append(('##' if line.startswith('#') else '') + line.rstrip())
        lines.append('')
    return '\n'.join(lines).rstrip()+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    meta, final=verify_setup()
    path=ROOT/'experiments/drafter-pruning/local-assets/tokenizer.json'
    assert digest(path.read_bytes())==meta['config']['tokenizer']
    tok=Tokenizer.from_file(str(path))
    cfg, rows, times=load_run(STAGE,tok)
    assert len(times)==18 and cfg==meta['config']
    result, outputs=assess(rows,tok,json.loads(DATA.read_text()))
    for label, saved in final.items():
        recomputed=result['overall'] if label=='overall' else result['by_task'][label]
        for mode, rate in saved['tps'].items():
            assert math.isclose(recomputed['modes'][mode]['tps'],rate,rel_tol=1e-10)
        assert math.isclose(recomputed['round_gains_pct'][ONCE],saved['round_vs_once_pct'],abs_tol=1e-9)
    summary=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    for path, data in ((HERE/'long-mixed-results.json',summary),
                       (HERE/'data/long-mixed-answers.md',render_answers(outputs))):
        if args.save:
            path.write_text(data)
        else:
            assert path.read_text()==data
        print(path.name,'saved' if args.save else 'verified')


if __name__=='__main__':
    main()
