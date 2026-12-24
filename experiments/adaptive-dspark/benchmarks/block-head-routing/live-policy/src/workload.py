"""Reconstruct the Public K4 task mix and export only the measured user messages."""
import argparse
import json
import math
from collections import Counter

import numpy as np

from analyze_live import compare, load_run, pool
from evidence import HERE, archive


CELLS = {
    'translation': ('FLORES-en-ru', 'FLORES-ru-es', 'FLORES-es-de'),
    'reading': ('XQuAD-ru', 'XQuAD-de'),
    'math': ('MGSM-ru', 'MGSM-es', 'MGSM-ja'),
    'code': ('HumanEval-py', 'MultiPL-E-js'),
}
MODES = ('ar', 'fr32', 'stock', 'res-stock', 'res-augmented')
FIXED, LEARNED = MODES[-2:]


def catalog(queues):
    """Keep order and instructions. Trim trailing blanks for Markdown display only."""
    doc = ['# Все 120 промптов Public при K4', '',
           '[Состав выборки и результаты](../results.md#состав-тестовых-заданий) · '
           '[Снимок входов ORX](orx/test/source.tar.gz)', '',
           'Порядок внутри блоков совпадает с подачей модели. Приведено содержимое '
           'пользовательских сообщений до применения шаблона чата. Нумерация блоков '
           'в таблице начинается с 1, поле `block` в ORX начинается с 0. Для показа убраны '
           'пробелы в конце строк. Оригиналы находятся в `test.json` внутри снимка ORX, '
           'поле `panel` равно `public`.', '']
    all_cells = {cell for members in CELLS.values() for cell in members}
    sources = set()
    prompts = {}
    headers = Counter()
    for b, q in enumerate(queues):
        assert q['block'] == b and q['cap'] == 512
        by_cell = {item['cell']: item for item in q['items']}
        assert set(by_cell) == all_cells and len(q['items']) == 10
        for family, members in CELLS.items():
            group = [by_cell[cell] for cell in members]
            key, = {item['id'].split('/', 1)[1] for item in group}
            assert len({item['source_group'] for item in group}) == 1
            assert (family, key) not in sources
            sources.add((family, key))
            if family == 'code':
                assert len({item['entry_point'] for item in group}) == 1
                for item in group:
                    p = item['prompt'].strip()
                    if p == item['prefix'].strip():
                        label = 'prefix_only'
                    elif p.startswith('Implement the '):
                        label = 'en'
                    else:
                        assert p.startswith('Нужна функция на ')
                        label = 'ru'
                    headers[label] += 1
            if family == 'math':
                assert len({item['reference'] for item in group}) == 1
        doc.extend([f'## Блок {b+1}', ''])
        for j, item in enumerate(q['items'], 1):
            key = item['id']
            assert key not in prompts and '~~~' not in item['prompt']
            prompts[key] = item['prompt']
            display = '\n'.join(line.rstrip(' \t') for line in item['prompt'].split('\n'))
            doc.extend([f'### {b+1}.{j} · {key}', '', '~~~text', display, '~~~', ''])
    assert len(queues) == 12 and len(sources) == 48
    assert len(prompts) == len(set(prompts.values())) == 120
    return '\n'.join(doc), prompts, len(sources), dict(headers)


def totals(rows):
    stats = {}
    arms = {}
    for mode in MODES:
        arms[mode] = group = [r for r in rows if r['mode'] == mode]
        n, seconds = pool(group)
        stats[mode] = dict(tps=n / seconds, decode_s=seconds, counted=n,
                           capped=sum(r['native_stop'] == 'limit' for r in group))
    control, router = stats[FIXED], stats[LEARNED]
    ids = sorted({r['id'] for r in rows})
    contrasts = {}
    for mode in (FIXED, 'stock'):
        paired = compare(arms, mode, bootstrap=True)
        # Count a prompt once, pooling the two passes. No resampling by prompt.
        wins = 0
        for uid in ids:
            a, b = [pool([r for r in arms[m] if r['id'] == uid]) for m in (LEARNED, mode)]
            assert a[0] == b[0] and a[0] > 0
            wins += a[1] < b[1]
        contrasts[mode] = dict(gain_pct=paired['gain_pct'], ci95_pct=paired['ci95_pct'],
                               block_wins=paired['wins'], prompt_wins=wins)
    return dict(prompts=len(ids), modes=stats, comparisons=contrasts,
                gain_pct=100 * (router['tps'] / control['tps'] - 1),
                saved_s=control['decode_s'] - router['decode_s'])


def direct_start(times, reference):
    """Compare one server per 10 prompts. No switch to or from another mode."""
    cells = {(t['block'], t['repetition'], t['mode']): t for t in times}
    assert len(cells) == len(times) == 12 * 2 * len(MODES)
    for t in times:
        assert t['n'] == 10 and t['load_s'] > 0 and t['warm_s'] > 0
        assert math.isclose(t['wall_s'] - t['cooldown_s'] - t['paused_s'], t['without_pauses_s'])
        assert t['without_pauses_s'] >= sum(t[k] for k in ('load_s', 'warm_s', 'render_s', 'response_s', 'stop_s'))
    picks = np.random.default_rng(20261223).integers(0, 12, size=(10000, 12))
    result = {}
    for key in ('response_s', 'without_pauses_s', 'wall_s'):
        # Keep both repetitions, the task mix and the paired modes in the same block.
        seconds = {m: np.array([sum(cells[b, rep, m][key] for rep in (0, 1))
                                for b in range(12)]) for m in MODES}
        assert all(math.isclose(float(v.sum()), reference[m][key]) for m, v in seconds.items())
        router = seconds[LEARNED]
        contrasts = {}
        for mode in ('stock', FIXED):
            base = seconds[mode]
            reduction = 100 * (1 - router[picks].sum(1) / base[picks].sum(1))
            contrasts[mode] = dict(mean_saved_s=float((base - router).sum() / 24),
                                   time_reduction_pct=float(100 * (1 - router.sum() / base.sum())),
                                   ci95_pct=np.percentile(reduction, [2.5, 97.5]).tolist(),
                                   block_wins=int((router < base).sum()))
        result[key] = dict(mean_s_per_10={m: float(v.sum() / 24) for m, v in seconds.items()},
                           comparisons=contrasts)
    return result


def reconstruct():
    cfg, rows, times = load_run('test')
    assert cfg['panels'] == ['public'] and cfg['selection']['public']['fixed'] == FIXED
    with archive('test') as (source, _, meta):
        queues = [q for q in source.json(cfg['inputs']) if q['panel'] == 'public']
        doc, prompts, n_sources, headers = catalog(queues)
    observed = {(r['id'], r['mode'], r['repetition']): r for r in rows}
    assert len(observed) == len(rows) == 1200
    for key in prompts:
        cells = [observed[key, m, rep] for m in MODES for rep in (0, 1)]
        assert all(r['ids'] == cells[0]['ids'] for r in cells)
        for rep in (0, 1):
            a, b = observed[key, FIXED, rep], observed[key, LEARNED, rep]
            assert (a['tokens'], a['native_stop']) == (b['tokens'], b['native_stop'])
            stock = observed[key, 'stock', rep]
            assert (stock['tokens'], stock['native_stop']) == (b['tokens'], b['native_stop'])

    full = totals(rows)
    test = json.loads((HERE / 'test.json').read_bytes())
    reference = test['panels']['public']['modes']
    for mode in MODES:
        for key, value in full['modes'][mode].items():
            assert math.isclose(value, reference[mode][key], rel_tol=1e-10)
    groups = {f: totals([r for r in rows if r['cell'] in cells]) for f, cells in CELLS.items()}
    assert sum(g['prompts'] for g in groups.values()) == full['prompts']
    assert math.isclose(sum(g['saved_s'] for g in groups.values()), full['saved_s'])
    for group in groups.values():
        group['token_share_pct'] = 100 * group['modes'][LEARNED]['counted'] / full['modes'][LEARNED]['counted']
        group['share_of_net_time_saved_pct'] = 100 * group['saved_s'] / full['saved_s']
    noncode = totals([r for r in rows if r['cell'] not in CELLS['code']])
    summary = dict(run_id=meta['run_id'], blocks=len(queues), source_tasks=n_sources,
                   code_instruction_counts=headers, repetitions=2, fixed=FIXED, router=LEARNED,
                   all=full, families=groups, descriptive_without_code=noncode,
                   direct_start=direct_start(times, test['queues']))
    return {HERE / 'test-workload.json': json.dumps(summary, indent=2, allow_nan=False) + '\n',
            HERE / 'data/test-prompts.md': doc}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true', help='Recreate the summary and prompt catalog.')
    args = parser.parse_args()
    for path, content in reconstruct().items():
        if args.save:
            path.write_text(content, encoding='utf-8')
        else:
            assert path.read_text(encoding='utf-8') == content, path
        print(path.name, 'saved' if args.save else 'verified')
