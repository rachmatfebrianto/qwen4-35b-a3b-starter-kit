#!/usr/bin/env python3
"""Derive public-safe historical aggregates from the preserved private research workspace."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


PROJECT = 'qwen4-35b-a3b-starter-kit'
RUNTIME = '6e57182938fdf4a0a201d12efadef3534b8bed4d'
BASE = '20261220-223541'
CACHE = 'expert-20261221-080339'
SHARE = 'cpu-share-20261221-085842'
OS = 'os-tuning-20261221-105917'
WARM = 'warmup-20261221-121349'
STATIC = 'static-benchmark-20261221-142818'
MIXED = '20261221-130358'
MIXED_STATIC = '20261221-155346'
LONG = '20261221-170441'
LONG_SMOKE = '20261221-165903-smoke'
QUANT = ('Q2_K', 'Q4_K_M')
PROFILES = tuple(f'{q}-S{n}' for q in QUANT for n in (0, 1))
CATEGORIES = ('reasoning', 'instruction', 'json', 'python', 'sql', 'systems', 'retrieval')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_runs(root):
    runs = {}
    for path in sorted((root / 'results').glob('*/metadata.json')):
        meta = read_json(path)
        if meta['status'] != 'complete':
            continue
        require(meta['revision'] == RUNTIME, 'Unexpected historical runtime revision')
        args = meta['command']

        def option(name, fallback):
            return args[args.index(name) + 1] if name in args else fallback

        config = {
            'backend': {'alder-lake-cpu': 'cpu', 'coffee-lake-cpu': 'cpu',
                        'coffee-lake-hybrid': 'hybrid'}[meta['profile']],
            'quant': meta['quant'], 'threads': int(option('-t', 0)),
            'context_tokens': int(meta['context']), 'cache_mib': int(option('--moe-cache-mib', 0)),
            'cpu_share': float(option('--moe-cache-cpu-share', 0)),
            'static_blocks': 40 - int(option('--n-cpu-moe', 40)),
        }
        require(config['quant'] in QUANT, 'Unexpected quantization')
        run = path.parent.name
        stamp = datetime.strptime(run.split('-', 1)[0], '%Y%m%dT%H%M%S%fZ').replace(tzinfo=timezone.utc)
        individual = []
        for row in read_csv(path.with_name('samples.csv')):
            repeat = int(row['repeat'])
            workload = {'short': 'short', 'long': 'long'}[row['workload']]
            individual.append({**config, 'run': run, 'workload': workload, 'repeat': repeat,
                               **measurements(row)})
        require(individual and len({(r['workload'], r['repeat']) for r in individual})
                == len(individual), 'Duplicate or empty measured sample set')
        runs[run] = (stamp, config, individual, meta.get('workload_warmups', []))
    return runs


def measurements(row):
    result = {key: float(row[key]) for key in ('prefill_tok_s', 'decode_tok_s', 'wall_seconds')}
    require(all(math.isfinite(v) and v >= 0 for v in result.values()), 'Invalid recorded measurement')
    return result


def cohort(root, runs, name):
    """Resolve successful runs using explicit IDs or a unique UTC interval and matching settings."""
    events = read_csv(root / 'telemetry' / name / 'events.csv')
    output = []
    used = set()
    start = None
    for event in events:
        status = event.get('event', event.get('status'))
        if status == 'START':
            start = datetime.fromisoformat(event['timestamp'])
            continue
        require(status == 'SUCCESS', f'Unexpected cohort event in {name}: {status}')
        if event.get('run'):
            candidates = [event['run']]
        else:
            require(start is not None, f'Missing START in {name}')
            stop = datetime.fromisoformat(event['timestamp']) + timedelta(seconds=1)
            candidates = [run for run, (stamp, cfg, _, _) in runs.items()
                          if start <= stamp < stop and cfg['quant'] == event['quant']
                          and ('profile' not in event or
                               cfg['backend'] == event['profile'].rsplit('-', 1)[-1])
                          and ('threads' not in event or cfg['threads'] == int(event['threads']))
                          and ('context' not in event or cfg['context_tokens'] == int(event['context']))
                          and ('expert_cache' not in event or cfg['cache_mib'] == int(event['expert_cache']))
                          and ('cpu_share' not in event or cfg['cpu_share'] == float(event['cpu_share']))]
        require(len(candidates) == 1 and candidates[0] not in used, f'Ambiguous run in {name}')
        run = candidates[0]
        used.add(run)
        _, cfg, samples, warmups = runs[run]
        require(cfg['quant'] == event['quant'], 'Event and sample quantizations differ')
        extra = {}
        if name == OS:
            extra = {'os_case': event['case'], 'swappiness': int(event['swappiness']),
                     'governor': event['governor']}
            require(extra['os_case'] in ('A', 'B', 'C', 'D')
                    and extra['governor'] in ('powersave', 'performance'), 'Unknown OS setting')
        if name == WARM:
            count = int(event['warmup'])
            require(len(warmups) == 2 * count, 'Warmup metadata count mismatch')
            extra = {'workload_warmups': count}
        if name == STATIC:
            require(cfg['static_blocks'] == int(event['static_blocks'])
                    and cfg['cache_mib'] == int(event['cache_mib']), 'Static event and flags differ')
            extra = {'placement_case': event['case'], 'peak_vram_mib': float(event['peak_vram_mib'])}
            require(restricted_key(extra['placement_case']), 'Bad placement case')
        for item in samples:
            row = {**item, **extra}
            if name == WARM:
                row['workload_warmup_seconds'] = sum(
                    float(w['wall_seconds']) for w in warmups if w['workload'] == item['workload'])
            output.append(row)
        start = None
    return output


def restricted_key(value):
    return value.isascii() and value.replace('_', '').replace('-', '').isalnum()


def aggregate(rows, dimensions):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in dimensions)].append(row)
    output = []
    for key, samples in sorted(groups.items()):
        latency = sorted(r['wall_seconds'] for r in samples)
        record = dict(zip(dimensions, key))
        record.update(
            runs=len({r['run'] for r in samples}), requests=len(samples),
            median_prefill_tok_s=round(statistics.median(r['prefill_tok_s'] for r in samples), 6),
            median_decode_tok_s=round(statistics.median(r['decode_tok_s'] for r in samples), 6),
            median_wall_seconds=round(statistics.median(latency), 6),
            p95_wall_seconds=round(latency[math.ceil(.95 * len(latency)) - 1], 6),
        )
        if 'peak_vram_mib' in samples[0]:
            record['peak_sampled_vram_mib'] = max(r['peak_vram_mib'] for r in samples)
        if 'workload_warmup_seconds' in samples[0]:
            by_run = {r['run']: r['workload_warmup_seconds'] for r in samples}
            record['median_workload_warmup_seconds'] = round(statistics.median(by_run.values()), 6)
        if 'evaluated_tokens' in samples[0]:
            record['min_evaluated_tokens'] = min(r['evaluated_tokens'] for r in samples)
            record['max_evaluated_tokens'] = max(r['evaluated_tokens'] for r in samples)
            record['truncated_requests'] = sum(r['truncated'] for r in samples)
        output.append(record)
    return output


def read_standalone(root, directory, label):
    result = []
    used = set()
    path = root / directory / label
    completed = {r['session'] for r in read_csv(path / 'events.csv')
                 if r.get('status', r.get('event')) == 'SUCCESS'}
    for row in read_csv(path / 'samples.csv'):
        if row['session'] not in completed:
            continue
        require(row['quant'] in QUANT and restricted_key(row['session']), 'Invalid standalone identity')
        run = (label, row['session'])
        repeat = int(row.get('position', row.get('repeat', 0)))
        require((run, repeat) not in used, 'Duplicate standalone measurement')
        used.add((run, repeat))
        data = {'run': run, 'quant': row['quant'], 'threads': 6, 'context_tokens': 32768,
                'cache_mib': 3072, 'cpu_share': 0.0, **measurements(row)}
        if directory == 'long-context-results':
            require(row['placement'] in ('S0', 'S1') and row['truncated_reported'] in ('True', 'False'),
                    'Unknown long-context status')
            data.update(experiment='matrix' if label == LONG else 'smoke',
                        static_blocks=int(row['placement'][1]), target_tokens=int(row['target_tokens']),
                        evaluated_tokens=int(row['prompt_tokens_evaluated']),
                        truncated=row['truncated_reported'] == 'True')
        else:
            require(row['case'] in ('M1', 'M2', 'M3', 'M4')
                    and row['workload'] in ('short', 'long', 'agent', 'coding', 'database',
                                            'python', 'reasoning', 'systems'), 'Unknown mixed workload')
            data.update(experiment='mixed-static' if label == MIXED_STATIC else 'mixed',
                        static_blocks=int(row.get('static_blocks', 0)), case=row['case'],
                        workload='diverse' if row['case'] == 'M4' else row['workload'])
        result.append(data)
    return result



METRIC_COLUMNS = {
    'functional_pass': ('passed', 'total'),
    'semantic_pass': ('passed', 'total'),
    'strict_format_pass': ('passed', 'total'),
    'sql_recorded_pass': ('passed', 'total'),
    'sql_reproduced_pass': ('passed', 'total'),
    'semantic_task_success': ('passed', 'total'),
    'strict_task_success': ('passed', 'total'),
    'reference_checks': ('passed', 'total'),
    'rubric_points': ('earned', 'possible'),
}


def metric_rows(summary):
    groups = [
        (('all', category), summary['by_category'][category]) for category in CATEGORIES
    ]
    groups.append((('all', 'all'), summary['overall']))
    groups += [((p, 'all'), summary['by_profile'][p]) for p in PROFILES]
    groups += [((p, c), summary['by_profile_category'][p][c]) for p in PROFILES for c in CATEGORIES]
    quality = []
    for (profile, category), scores in groups:
        for metric, (count_key, total_key) in METRIC_COLUMNS.items():
            if metric in scores and scores[metric][total_key]:
                count, total = scores[metric][count_key], scores[metric][total_key]
                require(type(count) is type(total) is int and 0 <= count <= total,
                        'Invalid score values in quality report')
                quality.append(dict(profile=profile, category=category, metric=metric,
                                    numerator=count, denominator=total, responses=scores['responses']))
    for key in ('exact_final_answer', 'exact_reasoning', 'both'):
        count, total = summary['pairs'][key], summary['pairs']['total']
        require(type(count) is type(total) is int and 0 <= count <= total, 'Invalid pair counts')
        quality.append(dict(profile='S0-vs-S1', category='all', metric=key,
                            numerator=count, denominator=total, responses=2 * total))
    return quality


def curate(workspace, score_file):
    alder_root = workspace / 'alder-lake' / PROJECT
    coffee_root = workspace / 'coffee-lake' / PROJECT
    alder = [row for _, _, rows, _ in read_runs(alder_root).values() for row in rows]
    runs = read_runs(coffee_root)
    coffee = {name: cohort(coffee_root, runs, name)
              for name in (BASE, CACHE, SHARE, OS, WARM, STATIC)}
    mixed = read_standalone(coffee_root, 'mixed-results', MIXED)
    mixed_static = read_standalone(coffee_root, 'mixed-static-results', MIXED_STATIC)
    long = read_standalone(coffee_root, 'long-context-results', LONG)
    long_smoke = read_standalone(coffee_root, 'long-context-results', LONG_SMOKE)
    require(len(alder) == 90 and len(runs) == 130 and sum(len(r[2]) for r in runs.values()) == 1076,
            'Historical completed population does not match the research ledger')
    require([len(mixed), len(mixed_static), len(long), len(long_smoke)] == [160, 320, 144, 1],
            'Standalone sample counts differ from the ledger')
    require(len(coffee[OS]) == 160 and len(coffee[STATIC]) == 320,
            'OS or static cohort sample count mismatch')
    summary = read_json(score_file)
    require(summary['full_evaluation']['unique_profile_case_pairs'] == 288, 'Missing quality records')
    specs = {}

    def add(name, data, count, source, config, method, limits):
        require(bool(data), f'Empty dataset: {name}')
        specs[name + '.csv'] = (data, count, source, config, method, limits)

    hardware = ('backend', 'quant', 'threads', 'context_tokens', 'cache_mib', 'cpu_share', 'static_blocks')
    core = (*hardware, 'workload')
    stats = 'Group measured rows and recompute medians and nearest-rank p95.'
    timing_limit = 'Historical controlled workloads; excludes warmups and incomplete runs.'
    add('alder-lake-cpu', aggregate(alder, core), len(alder), 'Alder Lake results/*/{metadata,samples}',
        'CPU; Q2_K/Q4_K_M; thread and allocated context sweep', stats, timing_limit)
    for name, key in [('coffee-lake-baseline', BASE), ('dynamic-expert-cache', CACHE),
                      ('expert-cpu-share', SHARE)]:
        rows = coffee[key]
        add(name, aggregate(rows, core), len(rows), f'Coffee Lake telemetry/{key}/events.csv + results/',
            'CPU/hybrid baseline or hybrid sweep; measured settings in each row',
            'Join unique run by UTC event interval and matching CLI configuration. ' + stats,
            timing_limit + ' Cache budgets and CPU share do not measure expert residency.')

    os_rows = coffee[OS]
    add('os-tuning', aggregate(os_rows, (*core, 'os_case', 'swappiness', 'governor')), len(os_rows),
        f'Coffee Lake telemetry/{OS}/events.csv + results/', 'Two rounds, four OS settings',
        'Join successful event run IDs. ' + stats, 'Historical Linux experiment; no host tuning advice.')
    pos_rows = [{**r, 'grouping': 'absolute', 'position': r['repeat'] + (5 if r['workload'] == 'long' else 0)}
                for r in os_rows]
    ph_rows = [{**r, 'grouping': 'workload_phase', 'position': 'first' if r['repeat'] == 1 else 'later'}
               for r in os_rows]
    add('request-position-latency', aggregate(pos_rows + ph_rows, (*core, 'grouping', 'position')),
        len(os_rows), f'Coffee Lake telemetry/{OS} and diagnostic-coffee-request-sequence log',
        'Pooled OS cases; five measured short then five long per run',
        'Project each sample once per view. Absolute positions are 1â€“10; phase is within each workload.',
        'Views overlap. First-call latency is observational.')
    add('workload-warmup', aggregate(coffee[WARM], (*core, 'workload_warmups')), len(coffee[WARM]),
        f'Coffee Lake telemetry/{WARM}/events.csv + results metadata and samples',
        'Two rounds; Q2_K/Q4_K_M; 0/1/2 added warmups per workload',
        'Join by run ID; keep warmup duration outside measured rows.', timing_limit)
    static = aggregate(coffee[STATIC], (*core, 'placement_case'))
    add('static-expert-placement', static, len(coffee[STATIC]),
        f'Coffee Lake telemetry/{STATIC}/events.csv + original results samples',
        'Two rounds; archived placement/cache cases at 32,768 allocation',
        'Join raw run IDs once; max sampled VRAM from events; median request rates.',
        'Source static mirror is a derivative. No direct cache-hit or residency metric.')
    standalone = ('experiment', 'quant', 'threads', 'context_tokens', 'cache_mib', 'cpu_share',
                  'static_blocks')
    mix = aggregate(mixed + mixed_static, (*standalone, 'case', 'workload'))
    add('mixed-workloads', mix, len(mixed) + len(mixed_static),
        f'Coffee Lake mixed-results/{MIXED} and mixed-static-results/{MIXED_STATIC} samples.csv',
        'M1â€“M4 request sequences; S0/S1 where tested', stats,
        'Keep mixed experiments distinct. Repeated and diverse workloads are separate.')
    add('actual-long-context', aggregate(long + long_smoke, (*standalone, 'target_tokens')),
        len(long) + len(long_smoke), f'Coffee Lake long-context-results/{LONG} and {LONG_SMOKE} samples.csv',
        'Six target input lengths; matrix plus distinct 2,048-token smoke',
        stats + ' Include observed range and count of reported truncations.',
        'Allocated capacity differs from evaluated tokens. No general retrieval or truncation guarantee.')
    add('quality-summary', metric_rows(summary), 288, 'Original and recovery quality archives + 01D + 02C grading',
        '72 cases for each of four profiles; 19 recovery cases', 'Project allowlisted category and profile counts.',
        'Many metrics overlap. Descriptive success criteria and subjective rubric are workload-specific.')

    presets = []
    for preset, quant, blocks in (('coffee-general', 'Q2_K', 0), ('coffee-performance', 'Q2_K', 1),
                                  ('coffee-higher-precision', 'Q4_K_M', 1)):
        profile = f'{quant}-S{blocks}'
        short, = (r for r in static if r['quant'] == quant and r['placement_case'] == f'S{blocks}'
                  and r['workload'] == 'short' and r['cache_mib'] == 3072)
        diverse, = (r for r in mix if r['experiment'] == 'mixed-static' and r['quant'] == quant
                    and r['static_blocks'] == blocks and r['case'] == 'M4')
        grade = summary['by_profile'][profile]
        presets.append(dict(preset=preset, quant=quant, threads=6, context_tokens=32768,
                            cache_mib=3072, cpu_share=0.0, static_blocks=blocks,
                            short_requests=short['requests'], short_median_decode_tok_s=short['median_decode_tok_s'],
                            diverse_requests=diverse['requests'], diverse_median_decode_tok_s=diverse['median_decode_tok_s'],
                            quality_cases=grade['responses'],
                            semantic_success=grade['semantic_task_success']['passed'],
                            strict_success=grade['strict_task_success']['passed']))
    add('recommended-profiles', presets, 'separate short/diverse/quality denominators',
        'Static benchmark S0/S1 + mixed-static M4 + independently reconciled quality profiles',
        'Three explicitly selectable Coffee Lake presets', 'Join historical evidence by quantization and static blocks.',
        'Historical evidence ranks workloads, not integrated release throughput or general intelligence.')
    return specs


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--quality-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    datasets = curate(args.workspace, args.quality_summary)
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in datasets) or (args.manifest and args.manifest.exists()):
        parser.error('Curation output already exists; use a fresh output location.')
    manifest = []
    for name, (rows, count, source, config, method, limits) in datasets.items():
        path = args.output / name
        write_csv(path, rows)
        manifest.append(dict(dataset=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             rows=len(rows), distinct_source_requests=count, source_reference=source,
                             configuration=config, derivation=method, limitations=limits))
    if args.manifest:
        write_csv(args.manifest, manifest)
    for r in manifest:
        print(f"{r['dataset']}: {r['rows']} rows; source requests: {r['distinct_source_requests']}")


if __name__ == '__main__':
    main()
