"""Public orchestration for the bundled Table 3 protocol and EOS/rule-A reducer.

Each benchmark has 128 sealed prompts, run as four groups of 32. Throughput and
timing omit each request's first decode round; tau retains it. Hit and conditional
tau use the pre-drafted outcome flag on steady rounds. Repeated reads of a group
are averaged before pooling groups, so repeats do not increase its weight.
"""
import argparse
import csv
import json
from math import isclose
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from . import protocol
from .analyze import aggregate, per_prompt, percentile
from .rule_a import rule_a
from jetspec.engines.jetspec_plus_plus.launch import runner
from jetspec.engines.jetspec_plus_plus.runtime.round_timing import VERIFY_DEVICE_FIELDS

ROOT = Path(__file__).resolve().parents[3] / 'jetspec/engines/jetspec_plus_plus'
MODELS = {'qwen3-8b': '8b', 'qwen3.8-27b': '27b'}
PAPER_ARMS = {'8b': ('AR', 'DS', 'JetSpec++'), '27b': ('AR', 'DS', 'JetSpec++')}
# Arms outside the paper population, which run only when named.
OPTIONAL_ARMS = {'8b': ('DS-TP2',), '27b': ()}
NAMES = {'DS': 'DSpark', 'DS-TP2': 'DSpark TP2'}
BASELINES = {'8b': {'dspark': 'DS'}, '27b': {'dspark': 'DS'}}
OPTIONAL_BASELINES = {'8b': {'dspark-tp2': 'DS-TP2'}, '27b': {}}
METHOD_ARMS = {'8b': 'JetSpec++', '27b': 'JetSpec++'}
OFFSETS = (0, 32, 64, 96)
WEIGHTS = dict(tok_s='steady_ms', tau='rounds', round='steady_rounds',
               verify='verify_rounds', hit='cache_rounds',
               tau_hit='hit_rounds', tau_miss='miss_rounds',
               target_verify_device_ms_mean='steady_rounds')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--host-values', type=Path)
    p.add_argument('--artifacts-dir', type=Path)
    p.add_argument('--devices', default='0,1')
    p.add_argument('--cpu-pin', choices=('auto', 'off'), default='auto',
                   help='CPU affinity for each rank (default: auto)')
    p.add_argument('--hardware', metavar='PROFILE', help='use one hardware profile for all arms')
    p.add_argument('--benchmarks', default='gsm8k,math500')
    p.add_argument('--baselines', default='dspark',
                   help='comma-separated baselines beside AR and JetSpec++: dspark, dspark-tp2 '
                        '(8B: DSpark with the target tensor-parallel over both GPUs), '
                        'or all for the paper population')
    p.add_argument('--arms', help='comma-separated protocol arm names, overriding --baselines; AR is always included')
    p.add_argument('--verify-cut', action='append', default=[], choices=protocol.VERIFY_CUTS,
                   help='enable a shared 8B verify cut on DSpark and JetSpec++ (repeatable)')
    p.add_argument('--offsets', default='0,32,64,96',
                   help='prompt groups to read; fewer than four prints per-group values without pooling')
    p.add_argument('--assets', choices=('release',), default='release', help='public release checkpoints')
    p.add_argument('--output-dir', type=Path, default=Path('bench/outputs/jetspec_plus_plus_table3'))
    p.add_argument('--resolve-only', action='store_true', help='print config and launch plans on CPU, without weights')
    p.add_argument('--reduce-only', action='store_true', help='validate and reduce existing group outputs')
    p.add_argument('--resume', action='store_true',
                   help='keep groups under --output-dir that already validate; run only the rest')
    return p


def jobs(args):
    model = MODELS[args.model]
    if args.arms:
        arms = args.arms.split(',')
    else:
        names = {**BASELINES[model], **OPTIONAL_BASELINES[model]}
        chosen = list(BASELINES[model]) if args.baselines == 'all' else args.baselines.split(',')
        if set(chosen) - set(names):
            raise ValueError('baselines must be selected from ' + ','.join(names) + ' or all')
        arms = ['AR', *(names[name] for name in chosen), METHOD_ARMS[model]]
    known = PAPER_ARMS[model] + OPTIONAL_ARMS[model]
    if set(arms) - set(known):
        raise ValueError('arms must be selected from ' + ','.join(known))
    protocol.validate_verify_cut_selection(model, arms, args.verify_cut)
    benchmarks = args.benchmarks.split(',')
    if not benchmarks or set(benchmarks) - {'gsm8k', 'math500'} or len(set(benchmarks)) != len(benchmarks):
        raise ValueError('benchmarks must be distinct gsm8k,math500 names')
    devices = args.devices.split(',')
    if len(devices) != 2 or len(set(devices)) != 2 or not all(d.isdigit() for d in devices):
        raise ValueError('--devices requires two distinct GPU indices')
    offsets = [int(o) for o in args.offsets.split(',')]
    if set(offsets) - set(OFFSETS) or len(set(offsets)) != len(offsets):
        raise ValueError('offsets must be distinct values from 0,32,64,96')
    cuda_arch = None
    if args.hardware is not None:
        cuda_arch = protocol.hardware_cuda_arch(args.hardware)
        if model == '27b' and cuda_arch != '10.0':
            raise ValueError(f'Qwen3.8-27B Table 3 requires an sm100 hardware profile, got {args.hardware!r}')
    elif model == '8b':
        if args.host_values is not None:
            cuda_arch = runner.load_host_values(args.host_values)['cuda_arch']
        elif args.reduce_only:
            # AR is always selected. Recover the architecture bound to the saved command.
            saved = args.output_dir / benchmarks[0] / 'AR' / f'p{offsets[0]:03d}' / 'plan.json'
            if saved.is_file():
                plan = json.loads(saved.read_text())
                cuda_arch = plan['runtime_recipe']['environment'].get('SSD_CUDA_ARCH')
                args.hardware = plan.get('hardware_profile')
        if cuda_arch == '10.0' and args.hardware is None:
            args.hardware = protocol.sm100_host_profile()
        if cuda_arch is None and not (args.resolve_only or args.reduce_only):
            raise ValueError('8B requires --hardware or cuda_arch in --host-values to select the GPU settings')
    elif args.host_values is not None:
        host_arch = runner.load_host_values(args.host_values)['cuda_arch']
        protocol.validate_cuda_arch(host_arch)
        if host_arch == '8.0':
            raise ValueError('Qwen3.8-27B Table 3 requires an sm100 hardware profile')
    protocol.validate_cuda_arch(cuda_arch)
    args._cuda_arch = cuda_arch
    for dataset in benchmarks:
        for arm in known:
            if arm not in arms and arm != 'AR':
                continue
            for offset in offsets:
                job = dict(model=model, dataset=dataset, arm=arm, offset=offset,
                           devices=args.devices if protocol.gpus(model, arm) == 2 else devices[0])
                if args.verify_cut and arm in protocol.VERIFY_CUT_ARMS:
                    job['verify_cuts'] = list(dict.fromkeys(args.verify_cut))
                if protocol.draft_preset(job, cuda_arch):
                    job['tuned_draft'] = True
                yield job


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sealed_source(model, dataset, tokenizer=None):
    from bench.jetspec_plus_plus.dataloader import pinned_prompts
    path = pinned_prompts(protocol.SOURCES[model], dataset)
    assert protocol.sha256(path) == protocol.HASHES[model][dataset], 'SEALED_SOURCE_SHA'
    source = json.loads(path.read_text())
    assert [r['index'] for r in source['prompts']] == list(range(128)), 'SEALED_SOURCE_INDICES'
    if tokenizer is not None:
        assert all(tokenizer.encode(r['text'], add_special_tokens=False) == r['token_ids']
                   for r in source['prompts']), 'TOKEN_IDENTITY'
    return source


def prepare(job, directory, args, *, write_prompts=True):
    directory.mkdir(parents=True, exist_ok=True)
    source = sealed_source(job['model'], job['dataset'])
    group = protocol.select_group(source, job['offset'], 32, protocol.HASHES[job['model']][job['dataset']])
    prompts = directory / 'prompts.json'
    if write_prompts and not args.reduce_only:
        write_json(prompts, group)
    record = protocol.read_record(job, directory / 'read.json', args.output_dir / 'compiler-cache',
                                  cpu_pin=args.cpu_pin, hardware=args.hardware,
                                  cuda_arch=getattr(args, '_cuda_arch', None))
    recipe = record['recipe']
    lookahead = max(runner.MIN_LOOKAHEAD, int(recipe['environment'].get('JETSPEC_BLOCK_SIZE_READ', '16')))
    needed = max(len(p['token_ids']) for p in group['prompts']) + 2048 + lookahead
    capacity = max(runner.MAX_MODEL_LEN_FLOOR, -(-needed // runner.KV_BLOCK_SIZE) * runner.KV_BLOCK_SIZE)
    argv = protocol.build_argv(job, directory, prompts, capacity, record, args)
    return source, argv


def set_aside(directory):
    """Move a group's earlier reader outputs to invalid/<n>/; the reader refuses to overwrite them."""
    paths = sorted(directory.glob('read.json*'))
    if not paths:
        return None
    n = 1
    while (directory / 'invalid' / str(n)).exists():
        n += 1
    target = directory / 'invalid' / str(n)
    target.mkdir(parents=True)
    for path in paths + [p for p in (directory / 'read.log', directory / 'validated-reads.json') if p.exists()]:
        path.replace(target / path.name)
    return target


def launch_plan(job, argv, *, hardware=None, cuda_arch=None):
    args = runner._parser().parse_args(argv[3:])
    record = protocol.read_record(job, args.output_json, args.cache_root,
                                  cpu_pin=args.cpu_pin, hardware=hardware, cuda_arch=cuda_arch)
    plan = dict(**job, composition=record, runtime_recipe=record['recipe'], argv=argv)
    if hardware is not None:
        plan['hardware_profile'] = hardware
    return plan


def reduce_rows(rows):
    """Apply the backend's rule A, then retain the paper's sufficient statistics."""
    cut = rule_a([dict(token_ids=r['output_token_ids']) for r in rows], rows,
                 tokens=rows[0]['token_cap'])
    rows, stats = cut['rows'], cut['stats']
    steady = [v for r in rows for v in r['round_ms_values'][1:]]
    verify = [v for r in rows for v in r.get('paper_verify_host_ms_values', r['verify_host_ms_values'])[1:]
              if v is not None]
    cache = [v for r in rows for v in r.get('cache_hit_values', [])[1:]]
    split = [(h, c) for r in rows for h, c in zip(r.get('cache_hit_values', [])[1:],
                                                 r['credited_tokens_values'][1:])]
    hits = sum(bool(h) for h, _ in split)
    misses = len(split) - hits
    values = dict(tok_s=cut['tok_s'], tau=cut['tau'], round=cut['round_mean_ms'],
                  verify=cut['verify_mean_ms'], hit=cut['cache_hit'],
                  tau_hit=sum(c for h, c in split if h)/hits if hits else None,
                  tau_miss=sum(c for h, c in split if not h)/misses if misses else None)
    device_samples = {}
    for field in VERIFY_DEVICE_FIELDS:
        samples = [v for r in rows for v in r.get(f'{field}_values', [])[1:]]
        if samples:
            assert len(samples) == len(steady) and None not in samples, 'VERIFY_DEVICE_STEADY_COVERAGE'
        device_samples[field] = samples
        values[f'{field}_p50'] = percentile(samples, .5)
    device_verify = device_samples['target_verify_device_ms']
    device_mean = mean(device_verify) if device_verify else None
    values['target_verify_device_ms_mean'] = device_mean
    values['exposed_device'] = values['round'] - device_mean if device_mean is not None else None
    weights = dict(rounds=stats['rounds'], steady_ms=sum(r['steady_ms'] for r in rows),
                   steady_rounds=len(steady), verify_rounds=len(verify), cache_rounds=len(cache),
                   hit_rounds=hits, miss_rounds=misses)
    return dict(values=values, weights=weights, loop_count=cut['loop_count'],
                verify_device_samples=device_samples)


def reduce_directory(directory, job, source, *, requested_plan=None):
    output = directory / 'read.json'
    plan = json.loads((directory/'plan.json').read_text())
    if requested_plan is not None:
        protocol.validate_saved_plan(plan, requested_plan)
    record = plan['composition']
    cuda_arch = record['recipe']['cuda_arch']
    if plan.get('hardware_profile') is None and 'SSD_CUDA_ARCH' not in record['environment']:
        # Legacy plans and the sealed 27B plans can take their architecture from the host.
        saved_args = runner._parser().parse_args(plan['argv'][3:])
        requested_args = runner._parser().parse_args(requested_plan['argv'][3:]) if requested_plan else None
        host_values = (requested_args.host_values if requested_args else None) or saved_args.host_values
        if host_values is not None and Path(host_values).is_file():
            cuda_arch = runner.resolve_cuda_arch(record['recipe'], runner.load_host_values(host_values))
    campaign_path = Path(str(output) + '.campaign.json')
    campaign = json.loads(campaign_path.read_text())
    receipt = protocol.validate_read(output, directory/'read.log', job, directory/'prompts.json',
                                     source, record, campaign=campaign, cuda_arch=cuda_arch)
    saved_path = directory / 'validated-reads.json'
    if saved_path.exists():
        saved = json.loads(saved_path.read_text())[0]
        assert protocol.sha256(output) == saved['output_sha256'], 'OUTPUT_RECEIPT_SHA'
        assert protocol.sha256(campaign_path) == saved['campaign_sha256'], 'CAMPAIGN_RECEIPT_SHA'
    raw = json.loads(output.read_text())
    measured = campaign['reads'][0]['measured']
    populations = json.loads(Path(str(output) + '.populations.json').read_text())['populations']
    rows = per_prompt(campaign['resolved_condition']['method'], raw['outputs'], measured['metrics'],
                       populations, receipt['original_indices'], 2048,
                       campaign['resolved_condition']['eos_token_ids'],
                       chain_lite=measured.get('chain', {}).get('anatomy_lite'))
    eos = aggregate(rows)
    native = measured
    assert abs(eos['tps_pooled']/native.get('tps_eos_stopped',native.get('tps_pooled'))-1) < 1e-10, 'NATIVE_TPS_MISMATCH'
    assert abs(eos['tau_eos']/native.get('tau_eos_stopped',native.get('tau_eos'))-1) < 1e-10, 'NATIVE_TAU_MISMATCH'
    result = dict(**job, **reduce_rows(rows), receipt=receipt)
    values = result['values']
    values.update(measured.get('chain', {}).get('segment_events', {}))
    values['verify_host'] = values['verify']
    values['verify'] = values['target_verify_device_ms_mean']
    write_json(directory/'validated-reads.json', [receipt])
    return result


def weighted_median(samples):
    if not samples:
        return None
    samples = sorted(samples)
    half = sum(weight for _, weight in samples) / 2
    cumulative = 0
    for i, (value, weight) in enumerate(samples):
        cumulative += weight
        if isclose(cumulative, half, rel_tol=1e-12):
            return (value + samples[i+1][0]) / 2
        if cumulative > half:
            return value


def pool(reads):
    result = []
    for model, dataset, arm in dict.fromkeys((r['model'], r['dataset'], r['arm']) for r in reads):
        arm_reads = [r for r in reads if (r['model'],r['dataset'],r['arm']) == (model,dataset,arm)]
        offsets = {r['offset'] for r in arm_reads}
        if offsets != set(OFFSETS):
            raise ValueError(f'incomplete population: {model}/{dataset}/{arm}: {sorted(offsets)}')
        groups = []
        device_samples = {field: [] for field in VERIFY_DEVICE_FIELDS}
        for offset in OFFSETS:
            runs = [r for r in arm_reads if r['offset'] == offset]
            if not runs:
                raise ValueError(f'incomplete population: {model}/{dataset}/{arm}/{offset}')
            # Keep the original host means for the host-based statistics.
            group_values = [dict(r['values'], verify=r['values'].get('verify_host', r['values']['verify']),
                                 target_verify_device_ms_mean=r['values'].get('target_verify_device_ms_mean'))
                            for r in runs]
            groups.append(dict(values={k: mean(vs) if (vs := [v[k] for v in group_values if v[k] is not None]) else None
                                        for k in WEIGHTS},
                               weights={k: mean(r['weights'][k] for r in runs) for k in set(WEIGHTS.values())}))
            for field, samples in device_samples.items():
                samples.extend((v, 1 / len(runs)) for r in runs
                               for v in r.get('verify_device_samples', {}).get(field, ()))
        values = {}
        for key, weight in WEIGHTS.items():
            pairs = [(g['values'][key], g['weights'][weight]) for g in groups
                     if g['values'][key] is not None and g['weights'][weight]]
            values[key] = sum(v*w for v,w in pairs)/sum(w for _,w in pairs) if pairs else None
        values['exposed'] = values['round'] - values['verify'] if values['verify'] is not None else None
        # Round and device means must cover the same steady-round population.
        if any(r['weights']['steady_rounds'] and r['values'].get('target_verify_device_ms_mean') is None
               for r in arm_reads):
            values['target_verify_device_ms_mean'] = None
        device_mean = values['target_verify_device_ms_mean']
        values['exposed_device'] = values['round'] - device_mean if device_mean is not None else None
        for field, samples in device_samples.items():
            complete = all(len(r.get('verify_device_samples', {}).get(field, ()))
                           == r['weights']['steady_rounds'] for r in arm_reads)
            values[f'{field}_p50'] = weighted_median(samples) if complete else None
        values['verify_host'] = values['verify']
        values['verify'] = device_mean
        result.append(dict(model=model, dataset=dataset, arm=arm,
                           gpus=protocol.gpus(model, arm), **values))
    for row in result:
        ar = next(r for r in result if (r['model'],r['dataset'],r['arm']) == (row['model'],row['dataset'],'AR'))
        row['speedup'] = row['tok_s']/ar['tok_s']
    return result


def formatted(row):
    def cell(key, digits=2, scale=1):
        return 'N/A' if row[key] is None else f'{row[key]*scale:.{digits}f}'
    return [row['model'], row['dataset'], NAMES.get(row['arm'], row['arm']), str(row['gpus']),
            f"{cell('tok_s',1)} ({cell('speedup')}x)", cell('tau'),
            cell('hit',1,100) + ('%' if row['hit'] is not None else ''),
            cell('tau_hit'), cell('tau_miss'), cell('round'), cell('verify'),
            cell('verify_host'), cell('exposed_device')]


def main(argv=None):
    args = parser().parse_args(argv)
    if not args.resolve_only and not args.reduce_only and args.host_values is None:
        parser().error('--host-values is required for execution')
    return run(args)


def run(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plans, reads = [], []
    repo = ROOT.parents[2]
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               PYTHONPATH=os.pathsep.join(filter(None, [str(repo), os.environ.get('PYTHONPATH')])))
    for job in jobs(args):
        directory = output / job['dataset'] / job['arm'] / f"p{job['offset']:03d}"
        resume = args.resume and not args.resolve_only and (directory/'read.json').exists()
        source, command = prepare(job, directory, args, write_prompts=not resume)
        plan = launch_plan(job, command, hardware=args.hardware, cuda_arch=args._cuda_arch)
        plans.append(plan)
        if args.resolve_only:
            if not args.reduce_only:
                write_json(directory/'plan.json', plan)
            print(json.dumps(plan, sort_keys=True))
            continue
        if args.reduce_only:
            reads.append(reduce_directory(directory, job, source, requested_plan=plan))
            continue
        done = None
        if resume:
            try:
                done = reduce_directory(directory, job, source, requested_plan=plan)
            except protocol.ReadSettingsMismatch:
                raise
            except (AssertionError, KeyError, OSError, ValueError) as error:
                print(f"RERUN {job['dataset']} {job['arm']} p{job['offset']:03d}: {error}", flush=True)
        if done is None:
            if args.resume:
                set_aside(directory)
            if resume:
                prepare(job, directory, args)
            write_json(directory/'plan.json', plan)
            for attempt in (1, 2):
                with (directory/'read.log').open('w') as log:
                    rc = subprocess.run([sys.executable, '-m', 'bench.jetspec_plus_plus.paper.read',
                                         str(directory/'plan.json')], cwd=repo, stdout=log, stderr=subprocess.STDOUT,
                                        env=env).returncode
                if rc == 0:
                    break
                if attempt == 2:
                    raise subprocess.CalledProcessError(rc, command)
                # A cold compiler cache can push a pinned pair's warmup past the NCCL first-receive
                # timeout. The kernels it compiled stay in the shared cache, so one rerun starts warm.
                (directory/'read.log').replace(directory/'read.failed.log')
                set_aside(directory)
                print(f"RETRY {job['dataset']} {job['arm']} p{job['offset']:03d}: exit {rc}", flush=True)
        reads.append(done or reduce_directory(directory, job, source))
    write_json(output/'plans.json', plans)
    if args.resolve_only:
        return 0
    if sorted(int(o) for o in args.offsets.split(',')) != list(OFFSETS):
        # A subset check: per-group values only, since the paper pools all four groups.
        write_json(output/'groups.json', reads)
        for read in reads:
            print(read['dataset'], NAMES.get(read['arm'], read['arm']), f"p{read['offset']:03d}",
                  f"gpus={protocol.gpus(read['model'], read['arm'])}",
                  json.dumps({k: round(v, 3) for k, v in read['values'].items() if v is not None}))
        return 0
    table = pool(reads)
    write_json(output/'table3.json', dict(reads=reads, rows=table))
    with (output/'table3.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print('model | benchmark | method | GPUs | tok/s (speedup) | tau | hit | tau_hit | tau_miss | round | verify | verify host | beyond verify')
    for row in table:
        print(' | '.join(formatted(row)))
    return 0
