"""Public JSON configuration loading, validation, and pipeline compilation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .io import read, write
from . import plugins, runtime as runtime_helpers

SCHEMA_VERSION = 1
DEFAULT_RUNTIME_REL = 'configs/runtime.local.json'
DEFAULT_HARNESS = 'native'
CODEX_HARNESSES = ('codex', 'native')
DEFAULT_HARNESSES = {
    'codex': ['codex-acp'],
    'omp': ['omp', 'acp'],
    'claude': ['claude-agent-acp'],
    'opencode': ['opencode', 'acp'],
}
DEFAULT_MINIMUM_MODEL = 'gpt-6.3-astra'
DEFAULT_GEOMETRY_MODEL = 'gpt-6.3-astra'
DEFAULT_SHELL_MODEL = 'gpt-6.3-astra'
DEFAULT_APPEARANCE_MODEL = 'gpt-6.3-astra'
PARALLEL_RECOMMENDED_MODEL = 'gpt-6.3-astra'
DEFAULT_COVERAGE_MODE = 'parallel'
DEFAULT_PARALLEL_WORKERS = 6
DEFAULT_REFINEMENT_ROUNDS = 1
GEOMETRY_FEEDBACK_DEFAULTS = {
    'view_candidates_per_object': 5,
    'diagnostic_views_per_object': 3,
    'auto_image_limit': 12,
}
GEOMETRY_ROTATE_DEFAULTS = {
    'context_rotate_tokens': 200_000,
    'episode_rotate_tokens': 200_000,
}
DEFAULT_OBJECT_COVERAGE = 'all'
REASONING_EFFORTS = ('low', 'medium', 'high', 'xhigh')
SERVICE_TIERS = ('default', 'fast')
COVERAGE_MODES = ('agent', 'parallel')
OBJECT_COVERAGE_LEVELS = ('all', 'main')


def geometry_feedback(config: dict) -> dict:
    return {key: config.get(key, default) for key, default in GEOMETRY_FEEDBACK_DEFAULTS.items()}


def parallel_mode_warning(model: str | None = None, harness: str = DEFAULT_HARNESS) -> str:
    """Return the standard cost/experimental warning for parallel coverage mode."""
    base = (
        "geometry.coverage_mode='parallel' is EXPERIMENTAL and significantly more expensive "
        "in tokens/API cost than single-agent ('agent') or Minimum Mode."
    )
    if harness not in CODEX_HARNESSES:
        return base
    base += f" Prefer '{PARALLEL_RECOMMENDED_MODEL}' for parallel quality and token efficiency"
    if model and model != PARALLEL_RECOMMENDED_MODEL:
        return f"{base} (currently configured: '{model}')."
    return f'{base}.'

_ENV_PATTERN = re.compile(r'\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)')

_RUNTIME_KEYS = frozenset({
    'schema_version', 'python', 'blender', 'workbench_blender', 'gpu', 'gpus', 'threads',
    'service_tier', 'pi3x', 'sam3', 'appearance_metrics', 'gpu_lock', 'plugins', 'harnesses',
})
_PI3X_KEYS = frozenset({'python', 'repo', 'checkpoint'})
_SAM3_KEYS = frozenset({'python', 'checkpoint'})
_METRICS_KEYS = frozenset({'python', 'HF_HOME', 'TORCH_HOME'})

_RUN_KEYS = frozenset({
    'schema_version', 'name', 'out', 'runtime', 'input', 'harness',
    'geometry', 'appearance', 'minimum', 'export_browser', 'plugins',
})
_AGENT_KEYS = frozenset({'harness', 'model', 'reasoning_effort'})
_STAGE_KEYS = _AGENT_KEYS | {'enabled', 'task_instructions', 'token_budget'}
_MINIMUM_KEYS = _STAGE_KEYS | {'rounds', 'timeout_seconds'}
_INPUT_KEYS = frozenset({'video', 'frames', 'cameras', 'pi3x', 'reference', 'source_scene'})
_GEOMETRY_KEYS = frozenset({
    *GEOMETRY_FEEDBACK_DEFAULTS,
    *GEOMETRY_ROTATE_DEFAULTS,
    *_STAGE_KEYS, 'workers', 'merge', 'source_inventory_reasoning_effort',
    'small_object_reasoning_effort', 'merge_reasoning_effort', 'coverage_mode', 'parallel_workers', 'object_coverage',
    'max_refinement_rounds', 'shell_stage', 'geometry_agent_mode',
    'model_budget', 'geometry_deadline_unix', 'initial_candidate', 'workbench_device',
})
_SHELL_KEYS = frozenset({
    *_AGENT_KEYS, 'enabled', 'record', 'review_reasoning_effort',
    'save_raw_candidates', 'repair_seed', 'recovery_attempts',
})
_APPEARANCE_KEYS = _STAGE_KEYS | {'joint_fit', 'review_views'}
_EXPORT_KEYS = frozenset({'enabled', 'bake_lighting', 'bake_indirect', 'no_albedo_bake', 'static', 'out'})


def _is_int(value) -> bool:
    return type(value) is int


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def expand_str(value: str) -> str:
    """Expand ``~`` and ``${ENV_VAR}`` / ``$ENV_VAR`` in a string."""
    return os.path.expandvars(os.path.expanduser(value))


def unresolved_env_vars(value: str) -> list[str]:
    """Return any ``$VAR`` or ``${VAR}`` placeholders remaining after expansion."""
    return _ENV_PATTERN.findall(value)


def resolve_path(root: Path, value: str, *, follow_symlinks: bool = True, is_executable: bool = False) -> tuple[str, list[str]]:
    """Expand env/tilde and resolve against ``root`` (or PATH for bare executables).

    Returns ``(resolved_str, unresolved_vars)``.
    """
    expanded = expand_str(value.strip())
    unresolved = unresolved_env_vars(expanded)
    if unresolved:
        return expanded, unresolved
    if is_executable and '/' not in expanded and os.sep not in expanded:
        found = shutil.which(expanded)
        if found:
            return found, []
        return expanded, []
    candidate = Path(expanded)
    if not candidate.is_absolute():
        candidate = Path(root).resolve() / candidate
    if follow_symlinks:
        return str(candidate.resolve()), []
    return os.path.abspath(str(candidate)), []


def _check_unknown_keys(mapping: dict, allowed: frozenset[str], context: str, errors: list[str]) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        errors.append(f'{context}: unknown field(s): {", ".join(unknown)}')


def _check_executable(label: str, value: str, errors: list[str]) -> None:
    path = Path(value)
    if not path.is_file():
        errors.append(f'{label}: executable not found at {value}')
    elif not os.access(path, os.X_OK):
        errors.append(f'{label}: file is not executable: {value}')


def probe_tools() -> dict:
    """Detect local helper binaries and available CUDA GPU indices."""
    gpus: list[int] = []
    if shutil.which('nvidia-smi'):
        try:
            proc = subprocess.run(
                ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    token = line.strip()
                    if token.isdigit():
                        gpus.append(int(token))
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        'codex': shutil.which('codex'),
        'harnesses': [name for name, cmd in DEFAULT_HARNESSES.items() if shutil.which(cmd[0])],
        'node': shutil.which('node'),
        'gpus': gpus,
    }


def detect_runtime(root: Path | None = None) -> dict:
    """Auto-detect a machine-local runtime profile with sensible defaults."""
    tools = probe_tools()
    blender = os.environ.get('BLENDER_BIN') or shutil.which('blender') or ''
    available = runtime_helpers.visible_gpus(tools['gpus'])
    gpu = available[0] if available else 0
    profile: dict = {
        'schema_version': SCHEMA_VERSION,
        'python': sys.executable,
        'blender': blender,
        'gpu': gpu,
        'threads': None,
    }
    if os.environ.get('PI3X_PYTHON') or os.environ.get('PI3X_REPO') or os.environ.get('PI3X_CHECKPOINT'):
        profile['pi3x'] = {
            'python': os.environ.get('PI3X_PYTHON', sys.executable),
            'repo': os.environ.get('PI3X_REPO', ''),
            'checkpoint': os.environ.get('PI3X_CHECKPOINT') or None,
        }
    if os.environ.get('SAM3_PYTHON') or os.environ.get('SAM3_CHECKPOINT'):
        profile['sam3'] = {
            'python': os.environ.get('SAM3_PYTHON', ''),
            'checkpoint': os.environ.get('SAM3_CHECKPOINT', ''),
        }
    return profile


def resolve_runtime_path(root: Path, spec: str | Path | None = None) -> Path:
    """Resolve a runtime path or profile name relative to ``root``."""
    root = Path(root).resolve()
    if spec is None:
        local = root / DEFAULT_RUNTIME_REL
        if local.is_file():
            return local
        fallback = root / 'configs/runtime.json'
        return fallback if fallback.is_file() else local
    raw = str(spec).strip()
    expanded = expand_str(raw)
    if '/' in expanded or '\\' in expanded or expanded.endswith('.json'):
        p = Path(expanded)
        return p if p.is_absolute() else (root / p)
    for candidate in (
        root / 'configs' / f'{expanded}.local.json',
        root / 'configs' / f'{expanded}.json',
        root / 'configs' / f'runtime.{expanded}.json',
    ):
        if candidate.is_file():
            return candidate
    return root / 'configs' / f'{expanded}.local.json'


def validate_runtime(runtime: dict, root: Path, *, check_exists: bool = True) -> tuple[dict, list[str], list[str]]:
    """Validate and resolve a runtime profile. Returns ``(resolved, errors, warnings)``."""
    root = Path(root).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(runtime, dict):
        return {}, ['runtime must be a JSON object'], warnings

    _check_unknown_keys(runtime, _RUNTIME_KEYS, 'runtime', errors)
    if type(runtime.get('schema_version')) is not int or runtime['schema_version'] != SCHEMA_VERSION:
        errors.append(f'runtime.schema_version must be {SCHEMA_VERSION}')

    resolved: dict = {
        'schema_version': SCHEMA_VERSION,
        'harnesses': {name: list(argv) for name, argv in DEFAULT_HARNESSES.items()},
    }
    commands = runtime.get('harnesses', {})
    if not isinstance(commands, dict):
        errors.append('runtime.harnesses: must be an object mapping names to ACP commands')
    else:
        for name, argv in commands.items():
            if name == 'native':
                errors.append('runtime.harnesses.native: reserved for the native Codex CLI')
            elif not _is_nonempty_str(name) or name != name.strip():
                errors.append('runtime.harnesses: expected a nonempty name without surrounding whitespace')
            elif not isinstance(argv, list) or not argv or not all(_is_nonempty_str(arg) for arg in argv):
                errors.append(f'runtime.harnesses.{name}: expected an array of command and argument strings')
            else:
                command = expand_str(argv[0])
                if unresolved_env_vars(command):
                    errors.append(f'runtime.harnesses.{name}: unresolved environment variable in executable')
                if '/' in command and not Path(command).is_absolute():
                    command = str(root / command)
                resolved['harnesses'][name] = [command, *argv[1:]]

    # Keep the venv Python symlink when resolving executables.
    for field, follow in (('python', False), ('blender', True), ('workbench_blender', True)):
        val = runtime.get(field)
        if field == 'workbench_blender' and val is None:
            continue
        if not _is_nonempty_str(val):
            errors.append(f'runtime.{field}: required nonempty path or executable name')
            continue
        rpath, unresolved = resolve_path(root, val, follow_symlinks=follow, is_executable=True)
        resolved[field] = rpath
        if unresolved:
            errors.append(f'runtime.{field}: unresolved environment variable(s): {", ".join(unresolved)}')
        elif check_exists:
            _check_executable(f'runtime.{field}', rpath, errors)

    # GPU / threads
    gpu = runtime.get('gpu', 0)
    if not _is_int(gpu) or gpu < 0:
        errors.append('runtime.gpu: must be a nonnegative integer')
    else:
        resolved['gpu'] = gpu

    if 'gpus' in runtime and runtime['gpus'] is not None:
        gpus = runtime['gpus']
        if (not isinstance(gpus, list) or not gpus
                or any(not _is_int(g) or g < 0 for g in gpus)
                or len(set(gpus)) != len(gpus)):
            errors.append('runtime.gpus: must be a nonempty list of distinct nonnegative integers')
        else:
            resolved['gpus'] = list(gpus)

    threads = runtime.get('threads')
    if threads is not None and (not _is_int(threads) or threads < 1):
        errors.append('runtime.threads: must be null or a positive integer')
    else:
        resolved['threads'] = threads

    if 'service_tier' in runtime and runtime['service_tier'] is not None:
        tier = runtime['service_tier']
        if tier not in SERVICE_TIERS:
            errors.append(f'runtime.service_tier: must be null or one of {", ".join(SERVICE_TIERS)}')
        else:
            resolved['service_tier'] = tier

    if runtime.get('gpu_lock') is not None:
        if not _is_nonempty_str(runtime['gpu_lock']):
            errors.append('runtime.gpu_lock: must be null or a nonempty path')
        else:
            rpath, unresolved = resolve_path(root, runtime['gpu_lock'], follow_symlinks=False)
            resolved['gpu_lock'] = rpath
            if unresolved:
                errors.append(f'runtime.gpu_lock: unresolved environment variable(s): {", ".join(unresolved)}')

    # Optional pi3x
    pi3x = runtime.get('pi3x')
    if pi3x is not None:
        if not isinstance(pi3x, dict):
            errors.append('runtime.pi3x: must be an object or null')
        else:
            _check_unknown_keys(pi3x, _PI3X_KEYS, 'runtime.pi3x', errors)
            out_pi3x: dict = {}
            for key, is_exec, required in (('python', True, True), ('repo', False, True), ('checkpoint', False, False)):
                val = pi3x.get(key)
                if val is None:
                    if required:
                        errors.append(f'runtime.pi3x.{key}: required nonempty path')
                    continue
                if not _is_nonempty_str(val):
                    errors.append(f'runtime.pi3x.{key}: must be a nonempty path')
                    continue
                rpath, unresolved = resolve_path(root, val, follow_symlinks=not is_exec, is_executable=is_exec)
                out_pi3x[key] = rpath
                if unresolved:
                    errors.append(f'runtime.pi3x.{key}: unresolved environment variable(s): {", ".join(unresolved)}')
                elif check_exists:
                    if is_exec:
                        _check_executable(f'runtime.pi3x.{key}', rpath, errors)
                    elif key == 'repo' and not Path(rpath).is_dir():
                        errors.append(f'runtime.pi3x.repo: directory not found at {rpath}')
                    elif key == 'checkpoint' and not Path(rpath).is_file():
                        errors.append(f'runtime.pi3x.checkpoint: file not found at {rpath}')
            resolved['pi3x'] = out_pi3x

    # Optional sam3
    sam3 = runtime.get('sam3')
    if sam3 is not None:
        if not isinstance(sam3, dict):
            errors.append('runtime.sam3: must be an object or null')
        else:
            _check_unknown_keys(sam3, _SAM3_KEYS, 'runtime.sam3', errors)
            out_sam3: dict = {}
            for key, is_exec in (('python', True), ('checkpoint', False)):
                val = sam3.get(key)
                if not _is_nonempty_str(val):
                    errors.append(f'runtime.sam3.{key}: required nonempty path')
                    continue
                rpath, unresolved = resolve_path(root, val, follow_symlinks=not is_exec, is_executable=is_exec)
                out_sam3[key] = rpath
                if unresolved:
                    errors.append(f'runtime.sam3.{key}: unresolved environment variable(s): {", ".join(unresolved)}')
                elif check_exists:
                    if is_exec:
                        _check_executable(f'runtime.sam3.{key}', rpath, errors)
                    elif not Path(rpath).is_file():
                        errors.append(f'runtime.sam3.checkpoint: file not found at {rpath}')
            resolved['sam3'] = out_sam3

    def optional_paths(profile, label, keys, *, defer=False):
        entry = dict(profile)
        for key in keys:
            value = entry.pop(key, None)
            if value is None:
                continue
            if not _is_nonempty_str(value):
                errors.append(f'{label}.{key}: must be a nonempty path')
                continue
            executable = key == 'python'
            entry[key], missing = resolve_path(root, value, follow_symlinks=not executable, is_executable=executable)
            if defer:
                continue
            if missing:
                errors.append(f'{label}.{key}: unresolved environment variable(s): {", ".join(missing)}')
            elif executable and check_exists:
                _check_executable(f'{label}.{key}', entry[key], errors)
        return entry

    metrics = runtime.get('appearance_metrics')
    if metrics is not None:
        if not isinstance(metrics, dict):
            errors.append('runtime.appearance_metrics: must be an object or null')
        else:
            _check_unknown_keys(metrics, _METRICS_KEYS, 'runtime.appearance_metrics', errors)
            resolved['appearance_metrics'] = optional_paths(metrics, 'runtime.appearance_metrics', _METRICS_KEYS)

    profiles = runtime.get('plugins', {})
    if not isinstance(profiles, dict):
        errors.append('runtime.plugins must be an object')
    elif profiles:
        resolved['plugins'] = {}
        for name, profile in profiles.items():
            label = f'runtime.plugins.{name}'
            if not isinstance(profile, dict):
                errors.append(f'{label} must be an object')
            else:
                resolved['plugins'][name] = optional_paths(profile, label, ('python', 'checkpoint'), defer=True)

    return resolved, errors, warnings


def load_runtime(path_or_name: str | Path | None, root: Path, *, check_exists: bool = False) -> dict:
    """Load, validate, and resolve a runtime JSON profile."""
    root = Path(root).resolve()
    source = resolve_runtime_path(root, path_or_name)
    if not source.is_file():
        raise ValueError(
            f'Runtime config not found: {source}\n'
            f'Run `aha3d init` to generate {DEFAULT_RUNTIME_REL} or pass --runtime <path>.'
        )
    data = read(source)
    resolved, errors, _ = validate_runtime(data, root, check_exists=check_exists)
    if errors:
        raise ValueError(f'Invalid runtime config ({source}):\n  - ' + '\n  - '.join(errors))
    return resolved


def _harness(value, label, errors):
    if not _is_nonempty_str(value):
        errors.append(f'{label}.harness: must be a nonempty harness name')
        return DEFAULT_HARNESS
    return value.strip()


def _effort(raw, key, default, label, errors, harness):
    value = raw.get(key)
    if value is None:
        value = default
    if not _is_nonempty_str(value):
        errors.append(f'{label}.{key}: must be a nonempty effort identifier')
        return default
    value = value.strip()
    if harness == 'native' and value not in REASONING_EFFORTS:
        errors.append(f'{label}.{key}: must be one of {", ".join(REASONING_EFFORTS)}')
    return value


def _agent_settings(raw, label, errors, parent, *, codex_model, effort='high'):
    """Never inherit a model ID across different agent harnesses."""
    harness = _harness(raw.get('harness', parent['harness']), label, errors)
    model = raw.get('model')
    if model is None:
        if harness in CODEX_HARNESSES:
            model = codex_model
        elif harness == parent['harness']:
            model = parent.get('model')
    elif _is_nonempty_str(model):
        model = model.strip()
    else:
        errors.append(f'{label}.model: must be null or a nonempty string')
    selected_effort = _effort(raw, 'reasoning_effort', effort, label, errors, harness)
    return dict(harness=harness, model=model, reasoning_effort=selected_effort)


def validate_run_config(run_cfg: dict, root: Path, *, check_exists: bool = False, stage: str | None = None,
                        harness_override: str | None = None) -> tuple[dict, list[str], list[str]]:
    """Validate and resolve a run configuration. Returns ``(resolved, errors, warnings)``."""
    root = Path(root).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(run_cfg, dict):
        return {}, ['run config must be a JSON object'], warnings

    _check_unknown_keys(run_cfg, _RUN_KEYS, 'run', errors)
    if type(run_cfg.get('schema_version')) is not int or run_cfg['schema_version'] != SCHEMA_VERSION:
        errors.append(f'run.schema_version must be {SCHEMA_VERSION}')

    name = run_cfg.get('name')
    if not _is_nonempty_str(name):
        errors.append('run.name: required nonempty string')

    out_val = run_cfg.get('out')
    resolved_out = None
    if not _is_nonempty_str(out_val):
        errors.append('run.out: required nonempty output directory path')
    else:
        resolved_out, unresolved = resolve_path(root, out_val, follow_symlinks=False)
        if unresolved:
            errors.append(f'run.out: unresolved environment variable(s): {", ".join(unresolved)}')

    runtime_spec = run_cfg.get('runtime')
    if runtime_spec is not None and not _is_nonempty_str(runtime_spec):
        errors.append('run.runtime: must be a nonempty path or profile name')

    # input block
    raw_input = run_cfg.get('input')
    resolved_input: dict = {}
    if not isinstance(raw_input, dict):
        errors.append('run.input: required JSON object')
    else:
        _check_unknown_keys(raw_input, _INPUT_KEYS, 'run.input', errors)
        for key in _INPUT_KEYS:
            val = raw_input.get(key)
            if val is None:
                resolved_input[key] = None
                continue
            if not _is_nonempty_str(val):
                errors.append(f'run.input.{key}: must be null or a nonempty path')
                continue
            rpath, unresolved = resolve_path(root, val, follow_symlinks=True)
            resolved_input[key] = rpath
            if unresolved:
                errors.append(f'run.input.{key}: unresolved environment variable(s): {", ".join(unresolved)}')
            elif check_exists:
                path = Path(rpath)
                if key == 'frames' and path.is_dir():
                    path = path / 'manifest.json'
                if not (path.is_dir() if key == 'pi3x' else path.is_file()):
                    errors.append(f'run.input.{key}: path not found at {path}')

        if (
            resolved_input.get('pi3x')
            and not resolved_input.get('frames')
            and not resolved_input.get('video')
            and not unresolved_env_vars(resolved_input['pi3x'])
        ):
            obs = Path(resolved_input['pi3x']) / 'observations.json'
            if obs.is_file():
                resolved_input['frames'] = str(obs.resolve())

        has_frames_cams = bool(resolved_input.get('frames') and resolved_input.get('cameras'))
        has_pi3x = bool(resolved_input.get('pi3x'))
        if not (has_frames_cams or has_pi3x):
            errors.append('run.input: provide either (frames + cameras) or a prepared pi3x bundle directory')

    default = harness_override if harness_override is not None else run_cfg.get('harness', DEFAULT_HARNESS)
    harness = _harness(default, 'run', errors)

    def stage_settings(key, keys, default_model, default_enabled):
        label = f'run.{key}'
        raw = run_cfg.get(key, {})
        if raw is None and key != 'minimum':
            raw = {}
        elif not isinstance(raw, dict):
            errors.append(f'{label}: must be an object')
            raw = {}
        _check_unknown_keys(raw, keys, label, errors)
        settings = _agent_settings(raw, label, errors, {'harness': harness}, codex_model=default_model)
        if key != 'minimum' and run_cfg.get(key) is not None:
            default_enabled = True
        settings['enabled'] = raw.get('enabled', default_enabled)
        if type(settings['enabled']) is not bool:
            errors.append(f'{label}.enabled: must be a boolean')
        budget = raw.get('token_budget')
        if budget is not None:
            if not _is_int(budget) or budget < 1:
                errors.append(f'{label}.token_budget: must be a positive integer or null')
            else:
                settings['token_budget'] = budget
            if key != 'geometry' and settings['harness'] == 'native':
                errors.append(f'{label}.token_budget requires ACP')
        instructions = raw.get('task_instructions')
        if instructions is not None:
            if isinstance(instructions, str):
                settings['task_instructions'] = instructions
            else:
                errors.append(f'{label}.task_instructions: must be a string or null')
        return raw, settings

    raw_min, minimum = stage_settings('minimum', _MINIMUM_KEYS, DEFAULT_MINIMUM_MODEL, False)
    minimum['rounds'] = raw_min.get('rounds', 1)
    timeout = raw_min.get('timeout_seconds')
    minimum['timeout_seconds'] = timeout
    minimum.setdefault('task_instructions', None)
    min_on = minimum['enabled'] is True
    if not _is_int(minimum['rounds']) or minimum['rounds'] not in (1, 2):
        errors.append('run.minimum.rounds: must be integer 1 or 2')
    if timeout is not None and (not _is_int(timeout) or timeout < 1):
        errors.append('run.minimum.timeout_seconds: must be a positive integer or null')

    raw_geom, resolved_geom = stage_settings('geometry', _GEOMETRY_KEYS, DEFAULT_GEOMETRY_MODEL, not min_on)
    if 'workbench_device' in raw_geom:
        if raw_geom['workbench_device'] not in ('cpu', 'gpu'):
            errors.append('run.geometry.workbench_device: must be cpu or gpu')
        else:
            resolved_geom['workbench_device'] = raw_geom['workbench_device']

    effort = resolved_geom['reasoning_effort']
    sub_default = 'low' if effort == 'low' else 'medium'
    for key, role in (
        ('source_inventory_reasoning_effort', 'shell_stage'),
        ('small_object_reasoning_effort', 'workers'),
        ('merge_reasoning_effort', 'merge'),
    ):
        selected = raw_geom.get(role)
        name = selected.get('harness') if isinstance(selected, dict) else None
        resolved_geom[key] = _effort(raw_geom, key, sub_default, 'run.geometry', errors, name or resolved_geom['harness'])

    for role in ('workers', 'merge'):
        if role not in raw_geom:
            continue
        raw_role = raw_geom[role]
        label = f'run.geometry.{role}'
        if not isinstance(raw_role, dict):
            errors.append(f'{label}: must be an object')
            continue
        _check_unknown_keys(raw_role, _AGENT_KEYS, label, errors)
        resolved_geom[role] = _agent_settings(
            raw_role, label, errors, resolved_geom,
            codex_model=resolved_geom['model'] if resolved_geom['harness'] in CODEX_HARNESSES else DEFAULT_GEOMETRY_MODEL,
            effort=resolved_geom['merge_reasoning_effort'] if role == 'merge' else effort,
        )
        if role == 'workers' and raw_role.get('reasoning_effort') and not raw_geom.get('small_object_reasoning_effort'):
            resolved_geom['small_object_reasoning_effort'] = resolved_geom[role]['reasoning_effort']

    for key, choices, default in (
        ('coverage_mode', COVERAGE_MODES, DEFAULT_COVERAGE_MODE),
        ('object_coverage', OBJECT_COVERAGE_LEVELS, DEFAULT_OBJECT_COVERAGE),
    ):
        resolved_geom[key] = raw_geom.get(key, default)
        if resolved_geom[key] not in choices:
            errors.append(f'run.geometry.{key}: must be one of {", ".join(choices)}')
    rounds = raw_geom.get('max_refinement_rounds', DEFAULT_REFINEMENT_ROUNDS)
    if rounds is not None and (not _is_int(rounds) or rounds < 0):
        errors.append('run.geometry.max_refinement_rounds: must be a nonnegative integer')
    resolved_geom['max_refinement_rounds'] = rounds

    for key, default in dict(GEOMETRY_FEEDBACK_DEFAULTS, parallel_workers=DEFAULT_PARALLEL_WORKERS).items():
        value = raw_geom.get(key, default)
        if not _is_int(value) or value < 1:
            errors.append(f'run.geometry.{key}: must be a positive integer')
        resolved_geom[key] = value
    for key, default in GEOMETRY_ROTATE_DEFAULTS.items():
        value = raw_geom.get(key)
        if value is not None and (not _is_int(value) or value < 1):
            errors.append(f'run.geometry.{key}: must be null or a positive integer')
        resolved_geom[key] = default if value is None else value

    shared = raw_geom.get('geometry_agent_mode') == 'shared'
    shell = raw_geom.get('shell_stage', {'enabled': True})
    resolved_geom['shell_stage'] = None
    if shell is not None and not isinstance(shell, dict):
        errors.append('run.geometry.shell_stage: must be an object or null')
    elif shell is not None:
        label = 'run.geometry.shell_stage'
        _check_unknown_keys(shell, _SHELL_KEYS, label, errors)
        if type(shell.get('enabled')) is not bool:
            errors.append(f'{label}.enabled: required boolean')
        shell_out = _agent_settings(
            shell, label, errors, resolved_geom,
            codex_model=resolved_geom['model'] if shared else DEFAULT_SHELL_MODEL,
            effort=effort,
        )
        if shared:
            for key in ('harness', 'model'):
                if shell_out[key] != resolved_geom[key]:
                    errors.append(f'{label}.{key} must match geometry.{key} in shared mode')
        shell_out['enabled'] = shell.get('enabled', False)
        shell_out['review_reasoning_effort'] = _effort(
            shell, 'review_reasoning_effort', 'low' if shell_out['reasoning_effort'] == 'low' else 'medium',
            label, errors, shell_out['harness'],
        )
        if type(shell.get('save_raw_candidates', False)) is not bool:
            errors.append(f'{label}.save_raw_candidates: must be boolean')
        shell_out['record'] = None
        if shell.get('record') is not None:
            if not _is_nonempty_str(shell['record']):
                errors.append(f'{label}.record: must be null or a nonempty path')
            else:
                rpath, unresolved = resolve_path(root, shell['record'])
                shell_out['record'] = rpath
                if unresolved:
                    errors.append(f'{label}.record: unresolved env var(s): {", ".join(unresolved)}')
                elif check_exists and not Path(rpath).is_file():
                    errors.append(f'{label}.record: file not found at {rpath}')
            if not shell_out['enabled']:
                errors.append(f'{label}: disabled shell_stage cannot specify a record')
        for extra in ('repair_seed', 'recovery_attempts', 'save_raw_candidates'):
            if shell.get(extra) is not None:
                shell_out[extra] = shell[extra]
        resolved_geom['shell_stage'] = shell_out

    roles = [resolved_geom, *(resolved_geom[role] for role in ('shell_stage', 'workers', 'merge') if resolved_geom.get(role))]
    if raw_geom.get('model_budget') is not None:
        if any(role['harness'] != 'native' for role in roles):
            errors.append('run.geometry.model_budget requires native Codex for all geometry roles. Use token_budget for ACP.')
        else:
            resolved_geom['model_budget'] = raw_geom['model_budget']
    if 'token_budget' in resolved_geom and any(role['harness'] == 'native' for role in roles):
        errors.append('run.geometry.token_budget requires ACP for all geometry roles')

    for extra in ('geometry_agent_mode', 'geometry_deadline_unix', 'initial_candidate'):
        if raw_geom.get(extra) is not None:
            resolved_geom[extra] = raw_geom[extra]

    raw_app, resolved_app = stage_settings('appearance', _APPEARANCE_KEYS, DEFAULT_APPEARANCE_MODEL, not min_on)
    resolved_app['joint_fit'] = raw_app.get('joint_fit', 'off')
    if resolved_app['joint_fit'] not in ('off', 'selective'):
        errors.append('run.appearance.joint_fit: must be off or selective')
    count = raw_app.get('review_views', 6)
    if not _is_int(count) or count < 1:
        errors.append('run.appearance.review_views: must be a positive integer')
    resolved_app['review_views'] = count

    if stage is None:
        try:
            stage = default_stage(dict(minimum=minimum, geometry=resolved_geom, appearance=resolved_app))
        except ValueError:
            pass  # An explicit stage can still resolve an ambiguous selection.
    geometry_active = stage in (None, 'geometry', 'all') and resolved_geom['enabled']
    if geometry_active and resolved_geom['coverage_mode'] == 'parallel':
        warnings.append(parallel_mode_warning(resolved_geom['model'], resolved_geom['harness']))

    if check_exists and resolved_input.get('pi3x'):
        bundle = Path(resolved_input['pi3x'])
        shell_enabled = geometry_active and (resolved_geom.get('shell_stage') or {}).get('enabled')
        for key, filename in [('frames', 'inputs.json'), ('cameras', 'cameras.json'),
                              ('reference', 'reference_samples.npz')]:
            if resolved_input.get(key) or (key == 'reference' and not shell_enabled):
                continue
            if not (bundle / filename).is_file():
                errors.append(f'run.input.pi3x: missing {bundle / filename}')
        if not resolved_input.get('frames') and (bundle / 'inputs.json').is_file():
            try:
                meta = read(bundle / 'inputs.json')
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f'run.input.pi3x: failed to read {bundle / "inputs.json"}: {exc}')
            else:
                src_media = meta.get('source') if isinstance(meta, dict) else None
                if not _is_nonempty_str(src_media):
                    errors.append(f'run.input.pi3x: {bundle / "inputs.json"} is missing source path')
                elif not Path(src_media).is_file():
                    errors.append(f'run.input.pi3x: source media not found at {src_media}')

    # export_browser block
    raw_export = run_cfg.get('export_browser')
    resolved_export: dict = {
        'enabled': False,
        'bake_lighting': False,
        'bake_indirect': False,
        'no_albedo_bake': False,
        'static': False,
        'out': None,
    }
    if raw_export is not None:
        if not isinstance(raw_export, dict):
            errors.append('run.export_browser: must be an object')
        else:
            _check_unknown_keys(raw_export, _EXPORT_KEYS, 'run.export_browser', errors)
            for flag in ('enabled', 'bake_lighting', 'bake_indirect', 'no_albedo_bake', 'static'):
                val = raw_export.get(flag, False)
                if type(val) is not bool:
                    errors.append(f'run.export_browser.{flag}: must be a boolean')
                else:
                    resolved_export[flag] = val
            if raw_export.get('out') is not None:
                if not _is_nonempty_str(raw_export['out']):
                    errors.append('run.export_browser.out: must be null or a nonempty path')
                else:
                    rpath, unresolved = resolve_path(root, raw_export['out'], follow_symlinks=False)
                    resolved_export['out'] = rpath
                    if unresolved:
                        errors.append(f'run.export_browser.out: unresolved env var(s): {", ".join(unresolved)}')

    plan, plugin_errors, plugin_warnings = plugins.resolve_plugins(
        run_cfg.get('plugins', []), root, check_exists=check_exists)
    errors.extend(plugin_errors)
    warnings.extend(plugin_warnings)
    resolved = {
        'schema_version': SCHEMA_VERSION,
        'name': name.strip() if _is_nonempty_str(name) else name,
        'out': resolved_out,
        'runtime': runtime_spec,
        'harness': harness,
        'input': resolved_input,
        'geometry': resolved_geom,
        'appearance': resolved_app,
        'minimum': minimum,
        'export_browser': resolved_export,
    }
    if plan:
        resolved['plugins'] = plan
    return resolved, errors, warnings


def load_run_config(path: str | Path, root: Path, *, check_exists: bool = False, stage: str | None = None,
                    harness_override: str | None = None) -> dict:
    """Load, validate, and resolve a run configuration JSON file."""
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f'Run config not found: {source}')
    data = read(source)
    resolved, errors, _ = validate_run_config(
        data, root, check_exists=check_exists, stage=stage, harness_override=harness_override,
    )
    if errors:
        raise ValueError(f'Invalid run config ({source}):\n  - ' + '\n  - '.join(errors))
    return resolved


def default_stage(run_cfg: dict) -> str:
    """Select enabled stages unless the caller explicitly overrides them."""
    minimum = (run_cfg.get('minimum') or {}).get('enabled')
    g = (run_cfg.get('geometry') or {}).get('enabled', not minimum)
    a = (run_cfg.get('appearance') or {}).get('enabled', not minimum)
    if minimum:
        if g or a:
            raise ValueError('Enable either minimum or geometry/appearance, or pass --stage explicitly')
        return 'minimum'
    if g and a:
        return 'all'
    if g:
        return 'geometry'
    if a:
        return 'appearance'
    raise ValueError('All stages are disabled; pass --stage explicitly or enable a stage')


def resolve_devices(runtime_cfg: dict, gpus: str | None = None, detected: list[int] | None = None) -> tuple[dict, str | None]:
    """(runtime, note): the devices of one run. GPUS (``aha3d run --gpus``): ``cpu``, one index (``2``) or a comma
    list (``1,3``); default the profile's ``gpus`` list, else its single ``gpu``, so a room uses one GPU unless
    told otherwise. Without a usable NVIDIA GPU (none detected by nvidia-smi, or CUDA_VISIBLE_DEVICES hides them)
    or with ``cpu`` the runtime is CPU-only (``device: cpu``, runtime.cpu_only) and NOTE says why when it was not
    asked for. A chosen GPU that this machine does not offer is an error."""
    if gpus is not None and gpus != 'cpu':
        try:
            chosen = [int(v) for v in str(gpus).split(',')]
        except ValueError:
            raise ValueError("--gpus must be 'cpu', a GPU index or a comma list of indices") from None
    else:
        chosen = list(runtime_cfg.get('gpus') or [runtime_cfg.get('gpu', 0)])
    if detected is None:
        detected = probe_tools()['gpus']
    available = runtime_helpers.visible_gpus(detected)
    out = {k: v for k, v in runtime_cfg.items() if k not in ('gpus', 'device')}
    if gpus == 'cpu' or (gpus is None and not available):
        out['device'] = 'cpu'
        return out, None if gpus == 'cpu' else 'no usable NVIDIA GPU found: GPU work runs on the CPU'
    missing = [g for g in chosen if g not in available]
    if missing or len(set(chosen)) != len(chosen) or any(g < 0 for g in chosen):
        raise ValueError('GPU %s not available on this machine (available: %s); choose with --gpus'
                         % (','.join(map(str, missing or chosen)), ','.join(map(str, available))))
    out.update(gpu=chosen[0], gpus=chosen)
    return out, None


def agent_roles(config: dict, stage: str):
    """Map the selected pipeline stages to the conversations they can start."""
    if stage == 'minimum':
        yield 'Minimum', config['minimum']
        return
    if stage in ('geometry', 'all'):
        geometry = config['geometry']
        shell = geometry.get('shell_stage')
        yield 'Inventory / shell' if shell and shell['enabled'] else 'Inventory', shell or geometry
        yield 'Geometry', geometry
        if geometry['coverage_mode'] == 'parallel':
            yield 'Workers', geometry.get('workers', geometry)
            yield 'Merge', geometry.get('merge', geometry)
    if stage in ('appearance', 'all'):
        yield 'Appearance', config['appearance']


def compile_pipeline_config(
    run_cfg: dict,
    runtime_cfg: dict,
    root: Path,
    *,
    stage: str | None = None,
    model_override: str | None = None,
    rounds_override: int | None = None,
    coverage_mode_override: str | None = None,
    parallel_workers_override: int | None = None,
    object_coverage_override: str | None = None,
) -> dict:
    """Compile a validated ``run.json`` + ``runtime.json`` into the exact dict for ``fixed_pipeline.run``
    (RUNTIME_CFG with the run's devices: resolve_devices)."""
    root = Path(root).resolve()
    stage = stage or default_stage(run_cfg)
    minimum = dict(run_cfg.get('minimum', {}))
    inp = run_cfg.get('input', {})
    geom = dict(run_cfg.get('geometry', {}))
    app = dict(run_cfg.get('appearance', {}))

    if model_override is not None:
        if not _is_nonempty_str(model_override):
            raise ValueError('--model must be a nonempty model ID')
        model = model_override.strip()
        if stage == 'minimum':
            minimum['model'] = model
        else:
            # A model ID belongs to its harness. Preserve independent role choices.
            target = app['harness'] if stage == 'appearance' else geom['harness']
            if geom['harness'] == target:
                for role in ('shell_stage', 'workers', 'merge'):
                    selected = geom.get(role)
                    if (selected and selected['harness'] == target
                            and (role == 'shell_stage' or selected['model'] == geom['model'])):
                        geom[role] = dict(selected, model=model)
                geom['model'] = model
            if app['harness'] == target:
                app['model'] = model
    if rounds_override is not None:
        if stage == 'minimum':
            if not _is_int(rounds_override) or rounds_override not in (1, 2):
                raise ValueError('--rounds for minimum must be 1 or 2')
            minimum['rounds'] = rounds_override
        else:
            if not _is_int(rounds_override) or rounds_override < 0:
                raise ValueError('--rounds must be a nonnegative integer')
            geom['max_refinement_rounds'] = rounds_override
    if coverage_mode_override is not None:
        if coverage_mode_override not in COVERAGE_MODES:
            raise ValueError(f'--coverage-mode must be one of {", ".join(COVERAGE_MODES)}')
        geom['coverage_mode'] = coverage_mode_override
    if parallel_workers_override is not None:
        if not _is_int(parallel_workers_override) or parallel_workers_override < 1:
            raise ValueError('--parallel-workers must be a positive integer')
        geom['parallel_workers'] = parallel_workers_override
    if object_coverage_override is not None:
        if object_coverage_override not in OBJECT_COVERAGE_LEVELS:
            raise ValueError(f'--object-coverage must be one of {", ".join(OBJECT_COVERAGE_LEVELS)}')
        geom['object_coverage'] = object_coverage_override

    # Re-read manifests using only the validated scene fields.
    invocations = [{k: v for k, v in p.items() if k in plugins.INVOCATION_KEYS} for p in run_cfg.get('plugins', [])]
    plan, errors, _ = plugins.resolve_plugins(invocations, root, runtime_cfg)
    if errors:
        raise ValueError('\n'.join(errors))
    compiled: dict = {
        'runtime': {k: v for k, v in runtime_cfg.items() if v is not None and k != 'plugins'},
        # One lock file per device, shared by every run on the machine, so the jobs of a run spread over every GPU
        # in runtime.gpus and runs of different rooms serialize CUDA work on each device.
        'gpu_lock': runtime_cfg.get('gpu_lock') or runtime_helpers.default_gpu_lock(),
    }
    if plan:
        compiled['plugins'] = plan
        keys = [p['runtime_key'] for p in plan if 'runtime_key' in p]
        if keys:
            compiled['runtime']['plugins'] = {k: runtime_cfg['plugins'][k] for k in keys}
    if compiled['runtime'].get('workbench_blender') == compiled['runtime'].get('blender'):
        compiled['runtime'].pop('workbench_blender', None)

    # Inputs
    for key in ('video', 'frames', 'cameras', 'pi3x', 'reference', 'source_scene'):
        if inp.get(key):
            compiled[key] = inp[key]
    if 'frames' not in compiled and not compiled.get('video') and compiled.get('pi3x'):
        obs = Path(compiled['pi3x']) / 'observations.json'
        if obs.is_file():
            compiled['frames'] = str(obs.resolve())
    if 'cameras' not in compiled and compiled.get('pi3x'):
        compiled['cameras'] = str(Path(compiled['pi3x']) / 'cameras.json')
    shell = geom.get('shell_stage')
    if stage == 'minimum' or minimum.get('enabled'):
        compiled['minimum'] = minimum
    if 'reference' not in compiled and compiled.get('pi3x') and (stage == 'minimum' or (shell or {}).get('enabled')):
        reference = Path(compiled['pi3x']) / 'reference_samples.npz'
        if reference.is_file():
            compiled['reference'] = str(reference)

    # Geometry section (merged over top-level by fixed_pipeline.run)
    workbench_default = 'gpu' if runtime_cfg.get('device') != 'cpu' and runtime_cfg.get('gpus') else 'cpu'
    if stage != 'minimum' and geom.get('workbench_device') == 'gpu' and workbench_default == 'cpu':
        raise ValueError("geometry.workbench_device='gpu' requires a GPU in the resolved runtime")
    geom.setdefault('workbench_device', workbench_default)
    geom.pop('enabled', None)
    if shell is None:
        geom.pop('shell_stage', None)
    else:
        geom['shell_stage'] = dict(shell)
        if not shell.get('record'):
            geom['shell_stage'].pop('record', None)
    app.pop('enabled', None)
    compiled['geometry'] = geom
    compiled['appearance'] = app
    for role, settings in agent_roles(compiled, stage):
        if settings['harness'] != 'native' and settings['harness'] not in runtime_cfg['harnesses']:
            raise ValueError(f"{role}: unknown harness {settings['harness']!r}. Register it in runtime.harnesses")
    return compiled


def scaffold_run_config(runtime_ref: str | Path, *, name: str = 'my_room') -> dict:
    """Create a starter run configuration pointing at ``runtime_ref``."""
    return {
        'schema_version': SCHEMA_VERSION,
        'name': name,
        'out': f'runs/{name}',
        'runtime': str(runtime_ref),
        'input': {
            'pi3x': f'data/{name}/pi3x',
        },
    }


def save_json(path: Path, payload: dict) -> Path:
    """Write formatted JSON atomically."""
    target = Path(path)
    write(target, payload)
    return target
