"""Sealed Table 3 groups and public serving configurations."""
import hashlib
import json
from pathlib import Path
import platform
import re
import sys

from bench.jetspec_plus_plus.dataloader import PINNED_PROMPTS, PROMPTS
from jetspec.engines.jetspec_plus_plus.draft.method.config import canonical_json, config_hash, load
from jetspec.engines.jetspec_plus_plus.launch import cli, entry, runner
from jetspec.engines.jetspec_plus_plus.launch.draft_settings import ENGINE_PRESETS
from jetspec.engines.jetspec_plus_plus.runtime.env import _effective
from jetspec.engines.jetspec_plus_plus.runtime.launch_env import ENV_FIELDS, TARGET_FORWARD, environment_name
from bench.jetspec_plus_plus.analysis.eos_stop import stop_lengths

ROOT = Path(__file__).resolve().parents[3] / 'jetspec/engines/jetspec_plus_plus'
INPUTS = Path(__file__).resolve().parents[1] / 'prompts'
SEALS = json.loads((INPUTS / 'seals.json').read_text())
SOURCES = {'8b': '8b', '27b': '27b-sys'}
PROMPT_KEYS = {model: {dataset: f'{source}/prompts_{dataset}128.json'
                      for dataset in ('gsm8k', 'math500')}
              for model, source in SOURCES.items()}
HASHES = {model: {dataset: SEALS[key] for dataset, key in sources.items()}
          for model, sources in PROMPT_KEYS.items()}
ARMS = {
    '8b': {'AR': ('ar', 'ar-graphed', 'one_gpu'),
           'DS': ('blockhead', 'blockhead15-800k-graphed', 'one_gpu'),
           'JetSpec++': ('jetspecpp', None, 'pair'),
           # Optional, outside the paper population: the DSpark recipe with the target
           # tensor-parallel over both GPUs and the block head on rank 0.
           'DS-TP2': ('blockhead', 'blockhead15-800k-graphed', 'tp2')},
    '27b': {'AR': ('ar', 'ar-hybrid27b-graphed', 'one_gpu'),
            'DS': ('blockhead', 'blockhead27b-800k-e6-graphed-sm100', 'one_gpu'),
            'JetSpec++': ('jetspecpp', None, 'pair')}}
# Table 3 tuning by model and arm. The hybrid arms replay the upstream presets.
TUNING = {
    '8b': {
        'AR': ('target_forward', 'cuda_arch', 'ar_device', 'ar_embedgather', 'ar_width_one'),
        'DS': ('target_forward', 'cuda_arch', 'ds_draft', 'staging', 'taps', 'verify_cuts'),
        'DS-TP2': ('target_forward', 'cuda_arch', 'ds_draft', 'staging', 'taps', 'verify_cuts'),
        'JetSpec++': ('cuda_arch', 'reference', 'staging', 'taps', 'verify_cuts', 'qwen3-8b-draft-sm100'),
    },
    '27b': {
        'AR': ('hybrid_flashinfer',),
        'DS': ('hybrid_flashinfer',),
        'JetSpec++': ('j3r3',),
    },
}
WIDTH_ONE_AR = dict(JETSPEC_VERIFY_W1_TRTLLM_DECODE='1', JETSPEC_TARGET_W1_GEMV='1',
                    JETSPEC_TARGET_W1_PDL='1')
AR_DEVICE = dict(JETSPEC_AR_VERIFY_DEVICE='1', JETSPEC_VERIFY_STAGE_DEVICE='1')
EOS_IDS = {'8b': {151643, 151645}, '27b': {248044, 248046}}
# The speculative arms share the N=1 device verifier.
VERIFY_STAGING_OFF = dict.fromkeys((
    'JETSPEC_VERIFY_STAGE_HOST', 'JETSPEC_VERIFY_STAGE_BLOB', 'JETSPEC_VERIFY_STAGE_BLOB_FAST',
    'JETSPEC_VERIFY_STAGE_EARLY', 'JETSPEC_VERIFY_INPUT_DIRECT', 'JETSPEC_VERIFY_PLAN_REUSE',
    'JETSPEC_VERIFY_PLAN_LEAN'), '0')
REFERENCE_STAGING = dict(VERIFY_STAGING_OFF, JETSPEC_VERIFY_STAGE_DEVICE='1')
HOST_VERIFY_STAGING = dict(JETSPEC_VERIFY_STAGE_DEVICE='0', JETSPEC_VERIFY_STAGE_HOST='1',
                           JETSPEC_VERIFY_STAGE_BLOB='1', JETSPEC_VERIFY_STAGE_BLOB_FAST='0',
                           JETSPEC_VERIFY_STAGE_EARLY='1',
                           JETSPEC_VERIFY_PLAN_REUSE='1', JETSPEC_VERIFY_PLAN_LEAN='1')
# The dense speculative arms use the target model's FlashInfer forward.
REFERENCE_VERIFY = {'8b': dict(REFERENCE_STAGING, SSD_ATTENTION_BACKEND='flashinfer')}
# Each speculative arm verifies on its own N=1 device path.
VERIFY_DEVICE = {'DS': 'SSD_VERIFY_DEVICE', 'DS-TP2': 'SSD_VERIFY_DEVICE',
                 'JetSpec++': 'JETSPEC_VERIFY_DEVICE'}
# The 8B cuts share the target forward. The embedding gather requires TP=1.
VERIFY_CUT_ARMS = tuple(arm for arm, groups in TUNING['8b'].items() if 'verify_cuts' in groups)
VERIFY_CUTS = {'embedgather': 'JETSPEC_VERIFY_CUT_EMBEDGATHER',
               'glue8b': 'JETSPEC_VERIFY_CUT_GLUE8B'}
JETSPEC_DEFAULT_HARDWARE = 'gb200-pair'
# DSpark runs its optimized draft kernels.
DS_DRAFT_KERNELS = dict(JETSPEC_BLOCKHEAD_ATTN_LEN='1', JETSPEC_BLOCKHEAD_GLUE_LEAN='1',
                        JETSPEC_BLOCKHEAD_QKV_FUSED='1', JETSPEC_BLOCKHEAD_LMHEAD_KN='1',
                        JETSPEC_BLOCKHEAD_MARKOV_FUSED='1')
# A tensor-parallel target sums its TP partial outputs with the custom all-reduce, which beat
# NCCL at the 16-row verify on an A100 NVLink pair.
TP2_SETTINGS = dict(JETSPEC_TP_CUSTOM_ALLREDUCE='1')


def tuning(job):
    return TUNING[job['model']][job['arm']]


def gpus(model, arm):
    """The GPU count of an arm: the JetSpec++ pair and the tensor-parallel target take two."""
    return 2 if ARMS[model][arm][2] in ('pair', 'tp2') else 1


def placement_settings(job):
    """The engine settings that the arm's placement adds."""
    return dict(TP2_SETTINGS) if ARMS[job['model']][job['arm']][2] == 'tp2' else {}


def baseline_settings(job):
    """The engine settings a tuned baseline adds to its sealed recipe."""
    groups = tuning(job)
    if 'ar_device' in groups:
        return AR_DEVICE.copy()
    if 'ds_draft' not in groups:
        return {}
    return {VERIFY_DEVICE[job['arm']]: '1', **DS_DRAFT_KERNELS, **REFERENCE_STAGING,
            'JETSPEC_VERIFY_PLAN_REUSE': '1', **placement_settings(job)}


def verify_staging_overrides(job, cuda_arch):
    """Use host staging for 8B speculative arms on A100."""
    if cuda_arch == '8.0' and 'staging' in tuning(job):
        return dict(HOST_VERIFY_STAGING, JETSPEC_VERIFY_INPUT_DIRECT=str(int(job['arm'] != 'DS-TP2')))
    return {}


def completed_taps_settings(job):
    # The 8B speculative arms use taps for drafting. Table 3 does not dump them.
    if 'taps' in tuning(job):
        return {'JETSPEC_COMPLETED_TAPS_DUMP_ONLY': '1'}
    return {}


def setting_field(name):
    """The engine_settings leaf that an engine environment name binds."""
    return ENV_FIELDS['engine'][name].split('.', 1)[1]


def validate_verify_cut_selection(model, arms, cuts):
    if cuts and model != '8b':
        raise ValueError('verify cuts require 8B')
    if 'embedgather' in cuts and 'DS-TP2' in arms:
        raise ValueError('--verify-cut embedgather requires TP=1; DS-TP2 uses TP=2')


def verify_cut_settings(job):
    """Return the shared target-forward cuts for this read."""
    cuts = job.get('verify_cuts', ())
    groups = tuning(job)
    validate_verify_cut_selection(job['model'], (job['arm'],), cuts)
    if cuts and 'verify_cuts' not in groups:
        raise ValueError('shared verify cuts require an 8B speculative arm')
    if 'ar_embedgather' in groups:
        # The width-one graph runs target verify and has no taps to fold.
        return {VERIFY_CUTS['embedgather']: '1'}
    return {VERIFY_CUTS[cut]: '1' for cut in cuts}


def sm100_host_profile():
    machine = platform.machine()
    if machine not in ('aarch64', 'x86_64'):
        raise ValueError(f'unknown sm100 host machine {machine!r}; select --hardware')
    family = cli.kernel_family('10.0', machine)
    return 'gb200-pair' if family == 'sm100-aarch64' else 'b200-pair'


def hardware_cuda_arch(hardware):
    profile = load(ROOT / 'config', 'hardware', hardware)
    cuda_arch = profile.get('hardware_settings', {}).get('cuda_arch')
    if cuda_arch is None:
        gpu = profile.get('gpu')
        cuda_arch = {'a100': '8.0', 'b200': '10.0', 'gb200': '10.0'}.get(gpu)
        if cuda_arch is None:
            raise ValueError(f'hardware profile {hardware!r} has no CUDA architecture for GPU {gpu!r}')
    return cuda_arch


def validate_cuda_arch(cuda_arch):
    if cuda_arch not in (None, '8.0', '10.0'):
        raise ValueError(f'Table 3 supports CUDA architectures 8.0 and 10.0, got {cuda_arch!r}')


def draft_preset(job, cuda_arch):
    if cuda_arch is None:
        return None
    for name in tuning(job):
        if ENGINE_PRESETS.get(name, {}).get('cuda_arch') == cuda_arch:
            return name
    return None


def read_record(job, output, cache_root, *, cpu_pin='auto', hardware=None, cuda_arch=None):
    """Resolve the JetSpec++ composition or a sealed baseline recipe."""
    method, recipe, placement = ARMS[job['model']][job['arm']]
    groups = tuning(job)
    cut_settings = verify_cut_settings(job)
    if cuda_arch is None and hardware is not None:
        cuda_arch = hardware_cuda_arch(hardware)
    validate_cuda_arch(cuda_arch)
    if job['model'] == '8b' and hardware is None and cuda_arch == '10.0':
        hardware = sm100_host_profile()
    if method == 'jetspecpp':
        engine = 'fast-sm100'
        if 'reference' in groups:
            engine = 'fast-sm80' if cuda_arch == '8.0' else 'reference'
        names = dict(method='jetspecpp-j1r1-b16-floor4',
                     model='qwen3.8-27b-p2-cal28' if 'j3r3' in groups else 'qwen3-8b-release',
                     engine=engine, hardware='a100-pair' if engine == 'fast-sm80' else JETSPEC_DEFAULT_HARDWARE,
                     benchmark='gsm8k-128')
        launch, overrides = None, []
        if 'j3r3' in groups:
            overrides += ['method.schedule.j=3', 'method.schedule.r=3']
    else:
        rows = json.loads((ROOT / 'launch/recipe-index.json').read_text())['rows']
        row = next(r for r in rows if r.get('launch', {}).get('name') == recipe)
        names, launch, overrides = row['names'], row['launch'], list(row['overrides'])
        # A sealed baseline replays its named recipe, so the engine never looks for
        # composed metadata, which baseline families do not have.
        overrides.append('engine.recipe=' + json.dumps(recipe))
        if 'hybrid_flashinfer' in groups:
            # The sealed hybrid baselines predate the model-wide norm and snapshot defaults.
            for field in ('hybrid_fused_norm', 'hybrid_fast_snapshot'):
                value = row['environment'].get(environment_name('engine', 'engine_settings.' + field), '0')
                overrides.append(f'engine.engine_settings.{field}={json.dumps(value)}')
    engine_settings = {**baseline_settings(job), **cut_settings,
                       **verify_staging_overrides(job, cuda_arch),
                       **completed_taps_settings(job)}
    if ('ar_width_one' in groups and cuda_arch == '10.0'
            and engine_settings.get('JETSPEC_AR_VERIFY_DEVICE') == '1'):
        engine_settings.update(WIDTH_ONE_AR)
    overrides += [f'engine.engine_settings.{setting_field(name)}={json.dumps(value)}'
                  for name, value in engine_settings.items()]
    if preset := draft_preset(job, cuda_arch):
        names = dict(names, engine=preset)
    if hardware is not None:
        names = dict(names, hardware=hardware)
    if cuda_arch is not None:
        overrides.append('hardware.hardware_settings.cuda_arch=' + json.dumps(cuda_arch))
    overrides += ['hardware.placement=' + json.dumps(placement),
                  'hardware.devices=' + json.dumps(list(range(gpus(job['model'], job['arm'])))),
                  'hardware.cpu_pin=' + json.dumps(cpu_pin),
                  'benchmark.count=32', 'benchmark.cap=2048', 'benchmark.stop_at_eos=true',
                  'benchmark.temperature=0', 'benchmark.seed=0', 'benchmark.repeats=1']
    overrides += ['benchmark.dataset=' + json.dumps(job['dataset']),
                  'benchmark.offset=' + json.dumps(job['offset']),
                  'benchmark.prompt_files=' + json.dumps([dict(
                      file=PINNED_PROMPTS[SOURCES[job['model']], job['dataset']],
                      sha256=HASHES[job['model']][job['dataset']],
                      count=128, turn=1, temperature=0)])]
    record = entry.resolve_read(names, overrides, root=ROOT / 'config', prompts_root=PROMPTS, launch=launch,
                                output=str(output), sequential_prompts=True,
                                cache_root=str(cache_root), wire_records='off')
    if method != 'jetspecpp':
        # Baselines replay their recorded environments, including thread caps.
        resolved = record['environment']
        environment = dict(row['environment'])
        forward = (tuple(environment_name('engine', 'engine_settings.' + field) for field in TARGET_FORWARD)
                   if 'target_forward' in groups else ())
        environment.update({name: resolved[name] for name in [*forward, *engine_settings]
                            if name in resolved})
        record['recipe']['environment'] = environment
        record['environment'] = dict(environment)
    if cuda_arch is not None:
        name = environment_name('hardware', 'hardware_settings.cuda_arch')
        record['recipe']['cuda_arch'] = cuda_arch
        for environment in (record['environment'], record['recipe']['environment']):
            if 'cuda_arch' in groups:
                environment[name] = cuda_arch
            else:
                # Keep the named hardware profile in metadata and replay the upstream environment.
                environment.pop(name, None)
    return record


def build_argv(job, run, prompts, capacity, record, args):
    recipe = record['recipe']
    argv = [sys.executable, '-m', 'jetspec.engines.jetspec_plus_plus.launch.runner',
            '--method', recipe['method'], '--recipe', recipe['name'], '--regime', 'graphed',
            '--placement', ARMS[job['model']][job['arm']][2], '--devices', job['devices'],
            '--dataset', job['dataset'], '--prompts-json', str(prompts), '--count', '32',
            '--batch', '1', '--sequential-prompts', '--tokens', '2048', '--stop-at-eos', 'on',
            '--temperature', '0', '--seed', '0', '--repeats', '1',
            '--cache-root', str((args.output_dir / 'compiler-cache').resolve()),
            '--wire-records', 'off', '--cpu-pin', record['config']['hardware']['cpu_pin'],
            '--max-model-len', str(capacity), '--child-wall-seconds', '2400',
            '--output-json', str(run / 'read.json'), '--knob', 'SSD_SHARED_GPU_KV_UTILIZATION=0.10']
    if job['model'] == '8b':
        argv += ['--knob', 'JETSPEC_ANATOMY_LITE=1']
    if args.host_values:
        argv += ['--host-values', str(args.host_values.resolve())]
    if args.artifacts_dir:
        argv += ['--artifacts-dir', str(args.artifacts_dir.resolve())]
    if recipe['method'] == 'jetspecpp':
        argv += ['--draft-deadline', 'on']
    if job['model'] == '27b':
        argv += ['--knob', 'JETSPEC_ANATOMY_LITE=1']
    if 'hybrid_flashinfer' in tuning(job):
        argv += ['--knob', 'JETSPEC_HYBRID_VERIFY_FLASHINFER=1']
    return argv


def launch_record(record):
    """Resolve the sealed Table 3 recipe's staging setting for the live target."""
    config = record['config']
    engine = config['engine']
    settings = engine.get('engine_settings', {})
    field = 'verify_stage_device'
    if config['model']['target']['family'] != 'hybrid' or settings.get(field) != '1':
        return record
    # The sealed plan preserves the reference preset. Stateful targets use the
    # unfused staging path, so all launch records carry the effective value.
    name = environment_name('engine', 'engine_settings.' + field)
    engine = dict(engine, engine_settings={**settings, field: '0'})
    config = dict(config, engine=engine)
    recipe = record['recipe']
    recipe = dict(recipe, environment={**recipe['environment'], name: '0'})
    return dict(record, config=config, canonical_json=canonical_json(config),
                config_sha256=config_hash(config), recipe=recipe,
                environment={**record['environment'], name: '0'})


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_group(original, offset, count, source_sha):
    if len(original['prompts']) != 128 or offset < 0 or offset + count > 128:
        raise ValueError('invalid sealed population or group bounds')
    rows = [dict(row, index=i, original_index=row['index'])
            for i, row in enumerate(original['prompts'][offset:offset + count])]
    group = dict(original, count=count, prompts=rows, source_sha256=source_sha,
                 original_prompt_offset=offset)
    validate_group(group, original, offset, count)
    return group


def validate_group(group, original, offset, count):
    assert len(group['prompts']) == count and group['count'] == count
    indices = []
    for i, (row, source) in enumerate(zip(group['prompts'], original['prompts'][offset:offset + count])):
        assert row['index'] == i and row['original_index'] == source['index'] == offset + i
        assert row['text'] == source['text'] and row['token_ids'] == source['token_ids'], 'SOURCE_IDENTITY'
        indices.append(row['original_index'])
    assert indices == list(range(offset, offset + count))
    return indices


def validate_coverage(receipts, arm, dataset, model=None):
    indices = [i for r in receipts if r['arm'] == arm and r['dataset'] == dataset
               and (model is None or r.get('model') == model)
               and not r['audit'] for i in r['original_indices']]
    assert sorted(indices) == list(range(128)), 'NON_BIJECTIVE_COVERAGE'
    return sorted(indices)


def eos_region_events(outputs, metrics, text, tokens, eos, indices, capacity_total, *,
                      late_candidate_keys=(), draft_host_fast=False):
    """Use the EOS reducer's prefill-excluded credit frontier for every event."""
    stops = [max(0, n-1) for n in stop_lengths(outputs, eos, tokens=tokens)]
    records = metrics.get('jetspec_round_records', [])
    progress = [0] * len(outputs)
    locations, sequences, events = {}, {}, []
    counts = dict(ar_steps_inside_eos=0, ar_steps_after_eos=0,
                  capacity_fallback_inside_eos=0, capacity_fallback_after_eos=0)

    def event(kind, record, index, before):
        region = 'inside_eos' if before < stops[index] else 'after_eos'
        counts[f'{kind}_{region}'] += 1
        events.append(dict(kind=kind, region=region, original_index=indices[index],
            seq_id=record['seq_id'], round=record.get('round'),
            candidate_round=record.get('candidate_round'), completion_before=before,
            eos_stopped_decode_tokens=stops[index],
            chain_redraft_timeout=bool(record.get('chain_redraft_timeout')),
            fallback_wait_ms=record.get('fallback_wait_ms')))

    for record in records:
        index = int(record['prompt_index'])
        assert 0 <= index < len(outputs), 'EVENT_PROMPT_ALIGNMENT'
        before = progress[index]
        round_id = record.get('candidate_round')
        if round_id is None:
            round_id = record['round']
        key = (record['seq_id'], round_id)
        assert key not in locations, 'DUPLICATE_EVENT_ROUND'
        locations[key] = (record, index, before)
        sequences[record['seq_id']] = (index, int(record['round']))
        # Pinned chain: a delivered redraft is full verification even though its
        # decision remains "miss". A miss/late without delivery is the AR valve.
        assert record['decision'] in ('hit', 'miss', 'late'), 'UNKNOWN_VERIFY_DECISION'
        # A timed-out round can still commit more than the correction. The engine then counts
        # it as full verification with no AR step, so it is not the AR valve.
        late_full = bool(record.get('chain_redraft_timeout')) and int(record['accepted_len']) > 1
        is_ar = record['decision'] != 'hit' and not record.get('fallback') and not late_full
        if is_ar:
            assert int(record['accepted_len']) == 1, 'AR_EVENT_WIDTH'
            event('ar_steps', record, index, before)
        progress[index] += int(record['accepted_len'])
    assert counts['ar_steps_inside_eos'] + counts['ar_steps_after_eos'] == metrics['jetspec_ar_steps'], 'AR_EVENT_ALIGNMENT'
    assert sum(bool(r.get('chain_redraft_timeout')) for r in records) == metrics.get('jetspec_chain_redraft_missing', 0), 'REDRAFT_EVENT_ALIGNMENT'
    publication_keys = runner.chain_late_publication_keys(metrics, late_candidate_keys,
                                                         draft_host_fast=draft_host_fast)
    fallbacks = runner.chain_phase_records(text, 'CHAIN_FALLBACK ', late_candidate_keys=publication_keys)
    capacity = [row for row in fallbacks if row['reason'] == 'capacity']
    assert len(capacity) == capacity_total, 'CAPACITY_EVENT_ALIGNMENT'
    for row in capacity:
        location = locations.get((row['seq_id'], row['round']))
        if location:
            record, index, before = location
        else:
            # A publication can outlive its final verify round. Only credit an
            # unmatched later publication after the observed EOS frontier.
            assert row['seq_id'] in sequences, 'CAPACITY_EVENT_UNASSIGNED'
            index, last_round = sequences[row['seq_id']]
            before = progress[index]
            assert row['round'] > last_round and before >= stops[index], 'CAPACITY_EVENT_UNASSIGNED'
            record = dict(row, candidate_round=row['round'])
        event('capacity_fallback', record, index, before)
    return dict(counts, ar_steps=int(metrics['jetspec_ar_steps']),
                capacity_fallback=capacity_total, eos_region_events=events,
                gate='EOS_REGION_2026-10-07')


def validate_verify_cuts(job, env, settings):
    """Every enabled verify cut must match the campaign selection and the resolved config."""
    selected = verify_cut_settings(job)
    selected_fields = {setting_field(name) for name in selected}
    cuts = sorted({name for name, value in env.items()
                   if name.startswith('JETSPEC_VERIFY_CUT_') and value != '0' and name not in selected}
                  | {field for field, value in settings.items()
                     if field.startswith('verify_cut_') and value not in (None, '0')
                     and field not in selected_fields})
    assert not cuts, ('VERIFY_CUT', cuts)
    for name, value in selected.items():
        field = setting_field(name)
        assert env.get(name) == value == settings.get(field), (
            'VERIFY_CUT', name, env.get(name), settings.get(field), value)


class ReadSettingsMismatch(ValueError):
    """A saved read belongs to a different Table 3 selection."""


def validate_saved_plan(saved, requested):
    for key in ('model', 'dataset', 'arm', 'offset', 'devices', 'hardware_profile', 'tuned_draft'):
        if saved.get(key) != requested.get(key):
            raise ReadSettingsMismatch(f"saved plan {key}={saved.get(key)!r}, requested {requested.get(key)!r}")
    if set(saved.get('verify_cuts', ())) != set(requested.get('verify_cuts', ())):
        raise ReadSettingsMismatch('saved plan verify_cuts differ from the requested plan')
    previous = saved['composition']
    current = requested['composition']
    for key, expected in current['config'].items():
        if previous['config'].get(key) != expected:
            raise ReadSettingsMismatch(f'saved plan config.{key} differs from the requested plan')
    if (previous['config'] != current['config']
            or previous['config_sha256'] != current['config_sha256']
            or previous['recipe'] != current['recipe']
            or saved['runtime_recipe'] != requested['runtime_recipe']):
        raise ReadSettingsMismatch('saved plan composition or runtime recipe differs from the requested plan')


def validate_read_settings(campaign, job, record, *, cuda_arch=None):
    config = record['config']
    if campaign.get('config') != config or campaign.get('config_sha256') != record['config_sha256']:
        raise ReadSettingsMismatch('campaign config differs from the saved plan')
    condition = campaign['resolved_condition']
    cpu_pin = condition.get('cpu_pin', {}).get('mode')
    expected_pin = config['hardware']['cpu_pin']
    if cpu_pin != expected_pin:
        raise ReadSettingsMismatch(f'campaign cpu_pin={cpu_pin!r}, plan selects {expected_pin!r}')
    recipe = record['recipe']
    env = condition['environment']
    expected_arch = cuda_arch or recipe['cuda_arch']
    if env.get('SSD_CUDA_ARCH') != expected_arch:
        raise ReadSettingsMismatch(f"campaign SSD_CUDA_ARCH={env.get('SSD_CUDA_ARCH')!r}, "
                                   f"plan selects {expected_arch!r}")
    names = set(baseline_settings(job)) | completed_taps_settings(job).keys()
    if 'ar_width_one' in tuning(job):
        names.update(WIDTH_ONE_AR)
    if job['arm'] == 'AR':
        names.add('JETSPEC_AR_VERIFY_DEVICE')
    elif job['arm'] == 'JetSpec++':
        names.update(REFERENCE_STAGING)
        for preset in ENGINE_PRESETS.values():
            names.update(environment_name('engine', 'engine_settings.' + field)
                         for field in preset.get('engine_settings', ()))
    if job['arm'] in VERIFY_DEVICE and 'staging' not in tuning(job):
        names.update((*REFERENCE_STAGING, VERIFY_DEVICE[job['arm']], 'SSD_ATTENTION_BACKEND'))
    for name in sorted(names):
        expected = _effective(recipe['environment'], name)
        actual = _effective(env, name)
        if actual != expected:
            raise ReadSettingsMismatch(f'campaign {name}={actual!r}, plan selects {expected!r}')
    settings = config['engine'].get('engine_settings', {})
    try:
        validate_verify_cuts(job, env, settings)
    except AssertionError as error:
        raise ReadSettingsMismatch(str(error)) from error


# Decline reasons that mean the device, the library or an error, not a shape outside a kernel's table.
DEVICE_DECLINE = re.compile(r'sm_count|lt_version|lt_status_\d+|capability|no_cuda|Error|Exception|import')


def validate_draft_launches(text, settings):
    """Require positive runtime evidence for each planned draft launch setting.

    Each kernel declines the shapes outside its qualification table by design (for example a 15-row query); those
    site declines stay in the log. A decline whose reason names the device, the library version or an error means
    that the run did not compute what its plan says, and invalidates the read.
    """
    from jetspec.engines.jetspec_plus_plus.runtime.read_log import log_lines

    # These settings report their runtime decision after load or graph capture.
    expected = {name for name in (
        'draft_mlp_fused', 'draft_mlp_tail', 'draft_mlp_pdl', 'draft_mlp_tile_kn',
        'draft_trim_mlpnorm', 'draft_trim_adapter', 'draft_trim_jpass', 'draft_prelaunch_device',
        'draft_smallm_kn', 'draft_smallm_slab', 'draft_adapter_qk_batched', 'draft_select_bound',
        'adapter_direct_attention',
    ) if settings.get(name) == '1'}
    engaged = set()
    for line in log_lines(text):
        kind, _, payload = line.partition(' ')
        if kind not in ('TRIM_DECLINED', 'TRIM_ENGAGED'):
            continue
        fields = dict(word.split('=', 1) for word in payload.split() if '=' in word)
        setting = fields.get('setting', '')
        if settings.get(setting) != '1':
            continue
        expected.add(setting)
        reasons = ' '.join(fields.get(key, '') for key in ('reason', 'declined', 'declines'))
        if 'record_failed' in fields or DEVICE_DECLINE.search(reasons):
            raise ReadSettingsMismatch(f'plan enables {setting}, read reported {line}')
        if kind == 'TRIM_ENGAGED':
            sites = any(fields.get(key) not in (None, '', 'none') for key in ('sites', 'site', 'kernels'))
            counts = (fields.get(key, '') for key in ('count', 'shapes', 'weights'))
            if sites or any(value.isdecimal() and int(value) > 0 for value in counts):
                engaged.add(setting)
    if missing := expected - engaged:
        raise ReadSettingsMismatch('missing positive draft launch records for ' + ', '.join(sorted(missing)))


def validate_read(output, log, job, prompts, original, record, *, campaign=None, cuda_arch=None):
    if campaign is None:
        campaign = json.loads(Path(str(output) + '.campaign.json').read_text())
    record = launch_record(record)
    validate_read_settings(campaign, job, record, cuda_arch=cuda_arch)
    group = json.loads(prompts.read_text())
    indices = validate_group(group, original, job['offset'], 32)
    assert group['source_sha256'] == HASHES[job['model']][job['dataset']]
    benchmark = record['config']['benchmark']
    assert benchmark['dataset'] == job['dataset'], 'RECORD_DATASET'
    assert benchmark['offset'] == job['offset'], 'RECORD_OFFSET'
    assert benchmark['count'] == 32, 'RECORD_COUNT'
    prompt = next(p for p in benchmark['prompt_files']
                  if p['temperature'] == benchmark['temperature'])
    assert prompt['sha256'] == HASHES[job['model']][job['dataset']], 'RECORD_PROMPT_SHA'
    prompt_file = PROMPTS / prompt['file']
    assert prompt_file.is_file(), 'RECORD_PROMPT_FILE'
    assert sha256(prompt_file) == HASHES[job['model']][job['dataset']], 'RECORD_PROMPT_FILE_SHA'
    raw = json.loads(output.read_text())
    condition = campaign['resolved_condition']
    recipe = record['recipe']
    for key, expected in dict(count=32, tokens=2048, temperature=0, seed=0,
                              stop_at_eos='on', sequential_prompts=True,
                              prompts_sha256=sha256(prompts), method=recipe['method'],
                              recipe=recipe['name'], regime='graphed',
                              placement=ARMS[job['model']][job['arm']][2]).items():
        assert condition[key] == expected, (key, condition[key], expected)
    eos = EOS_IDS[job['model']]
    assert set(condition['eos_token_ids']) == eos, 'EOS_IDENTITY'
    env = condition['environment']
    assert env['SSD_SHARED_GPU_KV_UTILIZATION'] == '0.10'
    assert len(raw['outputs']) == 32
    assert all(1 <= len(row['token_ids']) <= 2048 for row in raw['outputs'])
    text = log.read_text()
    if job['arm'] == 'JetSpec++':
        validate_draft_launches(text, record['config']['engine']['engine_settings'])
    assert 'SERVE_READ_COMPLETE' in text and 'Traceback (most recent call last)' not in text
    assert not re.search(r'HYBRID_VERIFY_LOGIT_AUDIT .*violations=[1-9]', text), 'AUDIT_VIOLATION'
    measured = campaign['reads'][0]['measured']
    metrics = measured['metrics']
    receipt = dict(**job, audit=False, count=32, tokens=2048, original_indices=indices,
                   source_sha256=HASHES[job['model']][job['dataset']],
                   output=str(output), output_sha256=sha256(output),
                   campaign_sha256=sha256(Path(str(output) + '.campaign.json')))
    groups = tuning(job)
    if 'staging' in groups:
        # The dense speculative arms launched the reference verify and its placement settings, in the
        # environment that the ranks read and in the config that selects their kernels.
        settings = record['config']['engine'].get('engine_settings', {})
        expected = {**REFERENCE_VERIFY[job['model']], **placement_settings(job),
                    **completed_taps_settings(job)}
        expected.update({name: recipe['environment'][name] for name in REFERENCE_STAGING})
        for name, value in expected.items():
            assert env.get(name) == value == settings.get(setting_field(name)), (
                'REFERENCE_VERIFY', name, env.get(name), settings.get(setting_field(name)))
        device = VERIFY_DEVICE[job['arm']]
        assert env.get(device) == '1' == settings.get(setting_field(device)), (
            'VERIFY_DEVICE', device, env.get(device), settings.get(setting_field(device)))
    elif job['arm'] in VERIFY_DEVICE:
        assert _effective(env, 'JETSPEC_VERIFY_STAGE_DEVICE') == '0', 'HYBRID_FUSED_STAGING'
        assert env.get(VERIFY_DEVICE[job['arm']]) == '1', 'VERIFY_DEVICE'
    if recipe['method'] == 'jetspecpp':
        assert condition.get('bundle_artifact') == recipe['bundle_artifact'], 'ARTIFACT_IDENTITY'
        assert campaign['reads'][0]['manifest']['thresholds_sha256'] == recipe['thresholds_sha256']
        assert env['JETSPEC_CHAIN_MISS_REDRAFT'] == '1'
        assert env['JETSPEC_ROWS_RULE_CAP'] == '4'
        assert env['JETSPEC_CHAIN_FIXED_CONFIG'] == ('J3-R3' if 'j3r3' in groups else 'J1-R1')
        # Both presets keep device verify. JETSPEC_VERIFY_REFERENCE=1 selects host verify.
        assert env.get('JETSPEC_VERIFY_REFERENCE', '0') == '0', 'HOST_VERIFY_REFUSED'
        receipt.update(eos_region_events(raw['outputs'], metrics, text, 2048, eos, indices,
                                         measured['chain']['capacity_fallback'],
                                         late_candidate_keys=runner.chain_late_candidate_keys(metrics, env),
                                         draft_host_fast=env.get('JETSPEC_DRAFT_HOST_FAST') == '1'))
        assert receipt['ar_steps_inside_eos'] == 0, 'NONZERO_AR_STEPS_INSIDE_EOS'
        assert receipt['capacity_fallback_inside_eos'] == 0, 'CAPACITY_FALLBACK_INSIDE_EOS'
    return receipt
