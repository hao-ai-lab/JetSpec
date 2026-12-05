"""Compose the closed serving and training schemas on CPU."""
from copy import deepcopy
from pathlib import Path

from jetspec.engines.jetspec_plus_plus.draft.method.config import CATEGORIES, Schema, compose, flatten, validate, validate_fields
from jetspec.engines.jetspec_plus_plus.draft.method.config_schemas import METHOD_SCHEMA, MODEL_SCHEMA, method_concurrency_settings
from jetspec.engines.jetspec_plus_plus.draft.method.schema_extensions import training_schemas, require_training_schemas
from jetspec.engines.jetspec_plus_plus.runtime.config_schemas import (ENGINE_SCHEMA, HARDWARE_SCHEMA, BENCHMARK_SCHEMA,
                                          BATCH_DEFAULTS, concurrency_settings)

ROOT = next((parent for parent in Path(__file__).resolve().parents
             if (parent / 'artifacts/manifest.json').is_file()), Path.cwd())


def schemas():
    extensions = training_schemas()
    result = {}
    for category, serving in zip(CATEGORIES, (METHOD_SCHEMA, MODEL_SCHEMA, ENGINE_SCHEMA,
                                             HARDWARE_SCHEMA, BENCHMARK_SCHEMA)):
        training = extensions.get(category, Schema({}))
        if set(serving.fields) & set(training.fields):
            raise ValueError(f'duplicate consumer schema keys in {category}')
        result[category] = Schema({**serving.fields, **training.fields}, serving.required,
                                  serving.checks + training.checks, serving.atomic + training.atomic)
    return result


def _concurrency_rows(config, overrides):
    """Apply the smallest bucket >= concurrency; explicit settings keep precedence.

    Above the largest bucket leave the entry unchanged, so its capacity check
    retains its existing error. Tables never enter the resolved identity.
    """
    named = [override.partition('=')[0] for override in overrides]
    concurrency = config['benchmark'].get('concurrency', BATCH_DEFAULTS[('benchmark', 'concurrency')])
    for category, schema, rule in (('method', METHOD_SCHEMA, method_concurrency_settings),
                                   ('engine', ENGINE_SCHEMA, concurrency_settings)):
        if 'concurrency_settings' not in config[category]:
            continue
        table = config[category].pop('concurrency_settings')
        if rule(table) is False:
            raise ValueError(f'{category}.concurrency_settings has invalid type or value')
        validate_fields({'concurrency': concurrency}, BENCHMARK_SCHEMA.fields, (), 'benchmark')
        key = min((int(key) for key in table if int(key) >= concurrency), default=None)
        if key is None:
            continue
        for path, value in flatten(table[str(key)], atomic=schema.atomic).items():
            field = f'{category}.{path}'
            if any(field == name or field.startswith(name + '.') or name.startswith(field + '.')
                   for name in named):
                continue
            *parents, leaf = path.split('.')
            payload = config[category]
            for part in parents:
                payload = payload.setdefault(part, {})
            payload[leaf] = deepcopy(value)
    return config


def resolve(names, overrides=(), *, root=ROOT / 'config', preset_hardware=None):
    from .draft_settings import expand_engine_preset
    preset_name = names['engine']
    names, overrides, preset_arch = expand_engine_preset(names, tuple(overrides), root, preset_hardware=preset_hardware)
    config = _concurrency_rows(compose(root, names, overrides), overrides)
    require_training_schemas(config)
    settings = config['method'].get('method_settings', {})
    for key in ('draft_context_window', 'draft_context_sink', 'draft_context_window_mode'):
        if key in settings:
            raise ValueError(f'method.method_settings.{key} is supported by the offline reader only')
    validate(config, schemas())
    if preset_arch is not None:
        hardware = config['hardware']
        gpu_arch = {'a100': '8.0', 'b200': '10.0', 'gb200': '10.0'}.get(hardware['gpu'])
        arch = hardware.get('hardware_settings', {}).get('cuda_arch') or gpu_arch
        if gpu_arch != preset_arch or arch != preset_arch:
            raise ValueError(f'{preset_name} requires CUDA architecture {preset_arch} on a qualified GPU, '
                             f"got {hardware['gpu']} with {arch}")
    from jetspec.engines.jetspec_plus_plus.runtime.launch_env import execution_settings, release_recipe
    recipe = release_recipe(config)
    if recipe is not None:
        config['engine']['recipe'] = recipe
    settings = execution_settings(config)
    if settings:
        config['engine']['engine_settings'] = settings
    for category, field in (('model', 'model_execution'), ('method', 'method_execution')):
        config[category].pop(field, None)
    validate(config, schemas())
    # New optional defaults must not change the identity of existing reads.
    for (category, key), default in BATCH_DEFAULTS.items():
        if config[category].get(key) == default:
            config[category].pop(key, None)
    return config
