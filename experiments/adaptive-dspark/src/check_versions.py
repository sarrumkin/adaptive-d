"""Rebuild the version comparison from recorded requests. No model or ORX required."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'benchmarks'
LIVE = BENCH / 'block-head-routing/live-policy'
TRAINING = LIVE.parent / 'learned-policy'
MODEL = TRAINING / 'data/models/augmented'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder, stage=None):
    info = read(folder / 'runs.json')
    if stage is not None:
        info, = (r for r in info if r['stage'] == stage)
    assert info['status'] == 'done' and info['command'] == 'python3 run.py'
    assert (folder / info['log']).stat().st_size
    return info


def before_request(folder, stage=None):
    """Select the original test split and exclude separate classification probes."""
    info = manifest(folder, stage)
    lines = (folder / info['rows']).read_bytes().splitlines()
    assert len(lines) == info['measured_requests'] == info['planned_requests']
    selected = [r for r in map(json.loads, lines) if r.get('split', 'test') == 'test'
                and not r.get('cell', '').startswith(('quote-', 'probe-'))]
    directory = folder if stage in (None, 'external') else folder / stage
    summary = read(directory / 'summary.json')
    if 'test' in summary:
        scores = summary['test']
    else:
        section = 'benchmarks' if stage in ('confirmation', 'open-set') else 'all'
        scores = summary['stats'][section]
    return selected, scores


def per_round(stage):
    """Only final top-level cells count. Keep interrupted cells and warmups out."""
    info = manifest(LIVE, stage)
    assert info['answered']
    for name in ('snapshot', 'log', 'evidence'):
        assert sha(LIVE / info[name]) == info[name + '_sha256']
    cfg = info['config']
    assert cfg['weights_sha256'] == sha(MODEL / 'weights.npz') == read(MODEL / 'model.json')['weights_sha256']
    assert cfg['lexicon_sha256'] == sha(TRAINING / 'data/labels/lexicon.npz')
    assert cfg['decision_sha256'] == sha(TRAINING / 'decision.json')
    with tarfile.open(LIVE / info['snapshot']) as source:
        assert json.load(source.extractfile('stage.json')) == cfg
    rows = []
    with tarfile.open(LIVE / info['evidence']) as data:
        meta = json.load(data.extractfile('metadata.json'))
        assert (meta['run'], meta['commit'], meta['stage']) == (info['run_id'], info['commit'], cfg)
        scores = json.load(data.extractfile('measured.json'))
        for f in data:
            if re.fullmatch(r'c[0-9]{4}\.json', f.name):
                rows.extend(json.load(data.extractfile(f))['rows'])
    assert len(rows) == cfg['requests']
    if stage in ('cal', 'test', 'long-mixed'):
        panel, = cfg['panels']
        scores = scores[panel]
    return rows, scores


def summarize(rows, scores):
    groups = defaultdict(dict)
    for r in rows:
        key = (r['block'], r.get('repetition', 0), r.get('task'), r.get('cell'),
               r.get('id', r.get('kind')), r.get('source'))
        group = groups[r['mode']]
        assert key not in group
        assert r['submitted'] == r['concurrent'] == 1
        assert len(r['tokens']) == r['timings']['predicted_n']
        group[key] = r
    ref = groups['ar']
    assert ref and groups.keys() == scores.keys()
    result = {}
    for mode, group in groups.items():
        assert group.keys() == ref.keys()
        for key, r in group.items():
            for field in ('ids', 'cap', 'prompt_length'):
                assert r.get(field) == ref[key].get(field), (mode, key, field)
        n = len(group)
        tokens = sum(len(r['tokens']) - 1 for r in group.values())
        secs = sum(r['timings']['predicted_ms'] for r in group.values()) / 1000
        client = sum(r['client_s'] if 'client_s' in r else r['seconds'] for r in group.values()) / n
        assert math.isclose(tokens / secs, scores[mode]['tps'], rel_tol=1e-10)
        diffs = [sum(r[field] != ref[k][field] for k, r in group.items()) for field in ('tokens', 'native_stop')]
        result[mode] = tokens / secs, client, n, diffs
    return result


def number(x, sign=False):
    return format(x, '+.2f' if sign else '.2f').replace('.', ',').replace('-', '−')


def breakdown(stats):
    lines = [
        '| Режим на русской выборке | Decode TPS | К предыдущей строке | Что изменили |',
        '|---|---:|---:|---|',
    ]
    previous = None
    for mode, name, change in [
        ('stock', 'Штатный DSpark K4', 'Исходный режим'),
        ('full', 'Полный словарь L4', 'Перешли на реализацию со сменными головами, закрепили полный словарь'),
        ('round-l4', 'v2.0 Round L4', 'Включили выбор словаря на каждом раунде'),
        ('round-l2', 'v2.0 Round L2', 'Сократили проверку до двух предложений'),
        ('round-dynamic', 'v2.1 Dynamic', 'Разрешили планировщику выбирать L'),
    ]:
        rate = stats[mode][0]
        delta = '—' if previous is None else number(100 * (rate / previous - 1), True) + '%'
        lines.append(f'| {name} | {number(rate)} | {delta} | {change} |')
        previous = rate
    return '\n'.join(lines)


def tables():
    lines = [
        '| Версия и режим | Выборка | Ответов | TPS | Контроль | TPS контроля | Разница | Ответ, с | ID / стоп |',
        '|---|---|---:|---:|---|---:|---:|---:|---:|'
    ]

    def row(version, panel, mode, baseline, label):
        rate, latency, count, (ids, stops) = stats[mode]
        control = stats[baseline][0]
        delta = number(100 * (rate / control - 1), True)
        lines.append(f'| {version} | {panel} | {count} | {number(rate)} | {label} | {number(control)} '
                     f'| {delta}% | {number(latency)} | {ids} / {stops} |')

    stats = summarize(*before_request(BENCH))
    row('v1.0 language', 'EN/RU', 'language', 'mix', 'MIX')
    row('v1.1 task', 'EN/RU', 'task', 'mix', 'MIX')
    row('v1.1 task', 'EN/RU', 'task', 'language', 'v1.0')
    stats = summarize(*before_request(BENCH / 'adaptive-generation'))
    row('v1.1 adaptive', 'Вопросы и код', 'adaptive', 'stock', 'Штатный K2')
    row('v1.1 adaptive', 'Вопросы и код', 'adaptive', 'locked', 'Закреплённый полный')
    stats = summarize(*before_request(BENCH / 'multidomain', 'external'))
    row('v1.1 legacy', 'Внешняя', 'legacy', 'stock', 'Штатный K2')
    for mode in ('rules', 'centroid', 'bayes', 'hybrid', 'guarded'):
        row('v1.2 ' + mode, 'Внешняя', mode, 'stock', 'Штатный K2')
    for mode in ('centroid', 'guarded'):
        row('v1.2 ' + mode, 'Внешняя', mode, 'legacy', 'v1.1 legacy')
    stats = summarize(*before_request(BENCH / 'multidomain', 'confirmation'))
    row('v1.2 quoted', 'Подтверждение', 'quoted', 'stock', 'Штатный K2')
    stats = summarize(*before_request(BENCH / 'multidomain', 'open-set'))
    row('v1.2 open', 'Открытый набор', 'open', 'stock', 'Штатный K2')
    heads = summarize(*per_round('cal'))
    fixed = ['res-stock', 'res-fr32', 'res-gazeta', 'res-python', 'res-spanish']
    assert max(fixed, key=lambda mode: heads[mode][0]) == 'res-stock'
    stats = summarize(*per_round('test'))
    row('v2.0 Round L4', 'Public', 'res-augmented', 'res-stock', 'Полный L4')
    row('v2.0 Round L4', 'Public', 'res-augmented', 'stock', 'Штатный K4')
    stats = summarize(*per_round('long-mixed'))
    row('v2.0 Round L4', 'Текст с Python', 'res-augmented', 'res-stock', 'Полный L4')
    row('v2.0 Round L4', 'Текст с Python', 'res-augmented', 'res-once', 'Once L4')
    calibrated = summarize(*per_round('fixed_l'))
    assert max(range(1, 5), key=lambda k: calibrated[f'res-augmented-4{k}'][0]) == 2
    assert max(range(1, 5), key=lambda k: calibrated[f'stock-4{k}'][0]) == 3
    stats = summarize(*per_round('russian-long'))
    names = {'round-l4': 'v2.0 Round L4', 'round-l2': 'v2.0 Round L2', 'round-dynamic': 'v2.1 Dynamic'}
    for mode, control, label in [
        ('round-l4', 'full', 'Полный L4'),
        ('round-l4', 'gazeta', 'Gazeta L4'),
        ('round-l4', 'once', 'Once L4'),
        ('round-l2', 'round-l4', 'Round L4'),
        ('round-dynamic', 'round-l2', 'Round L2'),
        ('round-dynamic', 'round-l4', 'Round L4'),
        ('round-dynamic', 'stock', 'Штатный K4'),
    ]:
        row(names[mode], 'Русский без кода', mode, control, label)
    return {'versions': '\n'.join(lines), 'breakdown': breakdown(stats)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--print-table', nargs='?', const='versions', choices=['versions', 'breakdown'])
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O so the consistency checks are enabled.')
    expected = tables()
    if args.print_table:
        print(expected[args.print_table])
    else:
        for key, path in [('versions', 'docs/results.md'), ('breakdown', 'README.md')]:
            doc = (ROOT / path).read_text(encoding='utf-8')
            start, end = f'<!-- {key}:begin -->', f'<!-- {key}:end -->'
            assert doc.count(start) == doc.count(end) == 1
            if doc.split(start)[1].split(end)[0].strip() != expected[key]:
                raise SystemExit(f'{path} differs from the records. Inspect --print-table {key}.')
        print('Verified both tables, AR comparisons, frozen router, fixed vocabulary and length controls.')
