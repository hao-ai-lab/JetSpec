"""Expand named engine presets into a base engine and its setting overrides."""
import json
from pathlib import Path


CONFIG = Path(__file__).resolve().parents[1] / 'config'
ENGINE_PRESETS = json.loads((CONFIG / 'engine-presets.json').read_text())


def expand_engine_preset(names, overrides, root, *, preset_hardware=None):
    if Path(root) == CONFIG:
        presets = ENGINE_PRESETS
    else:
        path = Path(root) / 'engine-presets.json'
        presets = json.loads(path.read_text()) if path.is_file() else {}
    name = names.get('engine')
    if not isinstance(name, str) or name not in presets:
        return names, overrides, None
    preset = presets[name]
    source = presets[preset.get('settings_from', name)]
    settings = source['engine_settings']
    hardware = preset_hardware if preset_hardware is not None else names.get('hardware')
    excluded = set(source.get('exclude_by_hardware', {}).get(hardware, ())) if isinstance(hardware, str) else set()
    explicit = {override.partition('=')[0] for override in overrides}
    if 'engine.engine_settings' not in explicit:
        overrides += tuple(f'engine.engine_settings.{key}={json.dumps(value)}'
                           for key, value in settings.items()
                           if key not in excluded and f'engine.engine_settings.{key}' not in explicit)
    return dict(names, engine=preset['base']), overrides, source.get('cuda_arch')
