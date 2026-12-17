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
DEFAULT_MINIMUM_MODEL = 'gpt-6.3-astra'
DEFAULT_GEOMETRY_MODEL = 'gpt-6.2-astra'
DEFAULT_SHELL_MODEL = 'gpt-6.2-sol'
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
COVERAGE_MODES = ('agent', 'parallel')
OBJECT_COVERAGE_LEVELS = ('all', 'main')


def geometry_feedback(config: dict) -> dict:
    return {key: config.get(key, default) for key, default in GEOMETRY_FEEDBACK_DEFAULTS.items()}


def parallel_mode_warning(model: str | None = None) -> str:
    """Return the standard cost/experimental warning for parallel coverage mode."""
    base = (
        "geometry.coverage_mode='parallel' is EXPERIMENTAL and significantly more expensive "
        "in tokens/API cost than single-agent ('agent') or Minimum Mode. "
        f"Prefer '{PARALLEL_RECOMMENDED_MODEL}' for parallel quality and token efficiency"
    )
    if model and model != PARALLEL_RECOMMENDED_MODEL:
        return f"{base} (currently configured: '{model}')."
    return f'{base}.'

_ENV_PATTERN = re.compile(r'\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)')

_RUNTIME_KEYS = frozenset({
    'schema_version', 'python', 'blender', 'workbench_blender', 'gpu', 'gpus', 'threads',
    'pi3x', 'sam3', 'appearance_metrics', 'gpu_lock', 'plugins',
})
_PI3X_KEYS = frozenset({'python', 'repo', 'checkpoint'})
_SAM3_KEYS = frozenset({'python', 'checkpoint'})
_METRICS_KEYS = frozenset({'python', 'HF_HOME', 'TORCH_HOME'})

_RUN_KEYS = frozenset({
    'schema_version', 'name', 'out', 'runtime', 'input',
    'geometry', 'appearance', 'minimum', 'export_browser', 'plugins',
})
_MINIMUM_KEYS = frozenset({'enabled', 'rounds', 'model', 'reasoning_effort', 'task_instructions', 'timeout_seconds'})
_INPUT_KEYS = frozenset({'video', 'frames', 'cameras', 'pi3x', 'reference', 'source_scene'})
_GEOMETRY_KEYS = frozenset({
    *GEOMETRY_FEEDBACK_DEFAULTS,
    *GEOMETRY_ROTATE_DEFAULTS,
    'enabled', 'model', 'reasoning_effort', 'source_inventory_reasoning_effort',
    'small_object_reasoning_effort', 'merge_reasoning_effort', 'coverage_mode', 'parallel_workers', 'object_coverage',
    'max_refinement_rounds', 'shell_stage', 'geometry_agent_mode', 'task_instructions',
    'model_budget', 'geometry_deadline_unix', 'initial_candidate', 'workbench_device',
})
_SHELL_KEYS = frozenset({
    'enabled', 'record', 'model', 'reasoning_effort', 'review_reasoning_effort',
    'save_raw_candidates', 'repair_seed', 'recovery_attempts',
})
_APPEARANCE_KEYS = frozenset({'enabled', 'model', 'reasoning_effort', 'joint_fit', 'review_views', 'task_instructions'})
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

    resolved: dict = {'schema_version': SCHEMA_VERSION}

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


def validate_run_config(run_cfg: dict, root: Path, *, check_exists: bool = False,
                        stage: str | None = None) -> tuple[dict, list[str], list[str]]:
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

        has_frames_cams = bool(resolved_input.get('frames') and resolved_input.get('cameras'))
        has_pi3x = bool(resolved_input.get('pi3x'))
        if not (has_frames_cams or has_pi3x):
            errors.append('run.input: provide either (frames + cameras) or a prepared pi3x bundle directory')

    raw_min = run_cfg.get('minimum', {})
    if not isinstance(raw_min, dict):
        errors.append('run.minimum: must be an object')
        raw_min = {}
    _check_unknown_keys(raw_min, _MINIMUM_KEYS, 'run.minimum', errors)
    minimum = dict(enabled=False, rounds=1, model=None, reasoning_effort='high', task_instructions=None, timeout_seconds=None)
    minimum.update(raw_min)
    min_on = minimum['enabled'] is True
    if type(minimum['enabled']) is not bool:
        errors.append('run.minimum.enabled: must be a boolean')
    if not _is_int(minimum['rounds']) or minimum['rounds'] not in (1, 2):
        errors.append('run.minimum.rounds: must be integer 1 or 2')
    if minimum['model'] is None:
        minimum['model'] = DEFAULT_MINIMUM_MODEL
    elif not _is_nonempty_str(minimum['model']):
        errors.append('run.minimum.model: must be null or a nonempty string')
    else:
        minimum['model'] = minimum['model'].strip()
    if minimum['reasoning_effort'] not in REASONING_EFFORTS:
        errors.append(f'run.minimum.reasoning_effort: must be one of {", ".join(REASONING_EFFORTS)}')
    if minimum['task_instructions'] is not None and not isinstance(minimum['task_instructions'], str):
        errors.append('run.minimum.task_instructions: must be a string or null')
    timeout = minimum['timeout_seconds']
    if timeout is not None and (not _is_int(timeout) or timeout < 1):
        errors.append('run.minimum.timeout_seconds: must be a positive integer or null')

    # geometry block
    raw_geom = run_cfg.get('geometry')
    resolved_geom: dict = {
        'enabled': not min_on,
        'model': DEFAULT_GEOMETRY_MODEL,
        'reasoning_effort': 'high',
        'source_inventory_reasoning_effort': 'medium',
        'small_object_reasoning_effort': 'medium',
        'merge_reasoning_effort': 'medium',
        'coverage_mode': DEFAULT_COVERAGE_MODE,
        'parallel_workers': DEFAULT_PARALLEL_WORKERS,
        'object_coverage': DEFAULT_OBJECT_COVERAGE,
        'max_refinement_rounds': DEFAULT_REFINEMENT_ROUNDS,
        **GEOMETRY_FEEDBACK_DEFAULTS,
        **GEOMETRY_ROTATE_DEFAULTS,
        'shell_stage': {
            'enabled': True,
            'record': None,
            'model': DEFAULT_SHELL_MODEL,
            'reasoning_effort': 'high',
            'review_reasoning_effort': 'medium',
        },
    }
    if raw_geom is not None:
        if not isinstance(raw_geom, dict):
            errors.append('run.geometry: must be an object')
        else:
            _check_unknown_keys(raw_geom, _GEOMETRY_KEYS, 'run.geometry', errors)
            enabled = raw_geom.get('enabled', True)
            if type(enabled) is not bool:
                errors.append('run.geometry.enabled: must be a boolean')
            else:
                resolved_geom['enabled'] = enabled

            if 'workbench_device' in raw_geom:
                device = raw_geom['workbench_device']
                if device not in ('cpu', 'gpu'):
                    errors.append('run.geometry.workbench_device: must be cpu or gpu')
                else:
                    resolved_geom['workbench_device'] = device

            if 'model' in raw_geom:
                if raw_geom['model'] is None:
                    resolved_geom['model'] = DEFAULT_GEOMETRY_MODEL
                elif not _is_nonempty_str(raw_geom['model']):
                    errors.append('run.geometry.model: must be null or a nonempty string')
                else:
                    resolved_geom['model'] = raw_geom['model'].strip()

            effort = raw_geom.get('reasoning_effort', 'high')
            if effort not in REASONING_EFFORTS:
                errors.append(f'run.geometry.reasoning_effort: must be one of {", ".join(REASONING_EFFORTS)}')
            else:
                resolved_geom['reasoning_effort'] = effort

            sub_default = 'low' if resolved_geom['reasoning_effort'] == 'low' else 'medium'
            for effort_key in ('source_inventory_reasoning_effort', 'small_object_reasoning_effort', 'merge_reasoning_effort'):
                raw_sub = raw_geom.get(effort_key)
                if raw_sub is None:
                    resolved_geom[effort_key] = sub_default
                elif raw_sub not in REASONING_EFFORTS:
                    errors.append(f'run.geometry.{effort_key}: must be null or one of {", ".join(REASONING_EFFORTS)}')
                else:
                    resolved_geom[effort_key] = raw_sub

            cmode = raw_geom.get('coverage_mode', DEFAULT_COVERAGE_MODE)
            if cmode not in COVERAGE_MODES:
                errors.append(f'run.geometry.coverage_mode: must be one of {", ".join(COVERAGE_MODES)}')
            else:
                resolved_geom['coverage_mode'] = cmode

            ocov = raw_geom.get('object_coverage', DEFAULT_OBJECT_COVERAGE)
            if ocov not in OBJECT_COVERAGE_LEVELS:
                errors.append(f'run.geometry.object_coverage: must be one of {", ".join(OBJECT_COVERAGE_LEVELS)}')
            else:
                resolved_geom['object_coverage'] = ocov

            rounds = raw_geom.get('max_refinement_rounds', DEFAULT_REFINEMENT_ROUNDS)
            if rounds is not None and (not _is_int(rounds) or rounds < 0):
                errors.append('run.geometry.max_refinement_rounds: must be a nonnegative integer')
            else:
                resolved_geom['max_refinement_rounds'] = rounds

            for key, default in dict(GEOMETRY_FEEDBACK_DEFAULTS, parallel_workers=DEFAULT_PARALLEL_WORKERS).items():
                value = raw_geom.get(key, default)
                if not _is_int(value) or value < 1:
                    errors.append(f'run.geometry.{key}: must be a positive integer')
                else:
                    resolved_geom[key] = value

            for key, default in GEOMETRY_ROTATE_DEFAULTS.items():
                raw_rot = raw_geom.get(key)
                if raw_rot is None:
                    resolved_geom[key] = default
                elif not _is_int(raw_rot) or raw_rot < 1:
                    errors.append(f'run.geometry.{key}: must be null or a positive integer')
                else:
                    resolved_geom[key] = raw_rot

            if 'shell_stage' in raw_geom:
                shell = raw_geom['shell_stage']
                if shell is None:
                    resolved_geom['shell_stage'] = None
                elif not isinstance(shell, dict):
                    errors.append('run.geometry.shell_stage: must be an object or null')
                else:
                    _check_unknown_keys(shell, _SHELL_KEYS, 'run.geometry.shell_stage', errors)
                    s_enabled = shell.get('enabled')
                    if type(s_enabled) is not bool:
                        errors.append('run.geometry.shell_stage.enabled: required boolean')
                        s_enabled = False
                    default_s_model = (
                        resolved_geom['model']
                        if raw_geom.get('geometry_agent_mode') == 'shared'
                        else DEFAULT_SHELL_MODEL
                    )
                    s_out: dict = {'enabled': s_enabled, 'record': None, 'model': default_s_model}
                    s_effort = shell.get('reasoning_effort')
                    if s_effort is None:
                        s_out['reasoning_effort'] = resolved_geom['reasoning_effort']
                    elif s_effort not in REASONING_EFFORTS:
                        errors.append(f'run.geometry.shell_stage.reasoning_effort: must be null or one of {", ".join(REASONING_EFFORTS)}')
                        s_out['reasoning_effort'] = resolved_geom['reasoning_effort']
                    else:
                        s_out['reasoning_effort'] = s_effort
                    s_review_effort = shell.get('review_reasoning_effort')
                    if s_review_effort is None:
                        s_out['review_reasoning_effort'] = 'low' if s_out['reasoning_effort'] == 'low' else 'medium'
                    elif s_review_effort not in REASONING_EFFORTS:
                        errors.append(f'run.geometry.shell_stage.review_reasoning_effort: must be null or one of {", ".join(REASONING_EFFORTS)}')
                    else:
                        s_out['review_reasoning_effort'] = s_review_effort
                    if type(shell.get('save_raw_candidates', False)) is not bool:
                        errors.append('run.geometry.shell_stage.save_raw_candidates: must be boolean')
                    if shell.get('record') is not None:
                        if not _is_nonempty_str(shell['record']):
                            errors.append('run.geometry.shell_stage.record: must be null or a nonempty path')
                        else:
                            rpath, unresolved = resolve_path(root, shell['record'], follow_symlinks=True)
                            s_out['record'] = rpath
                            if unresolved:
                                errors.append(f'run.geometry.shell_stage.record: unresolved env var(s): {", ".join(unresolved)}')
                            elif check_exists and not Path(rpath).is_file():
                                errors.append(f'run.geometry.shell_stage.record: file not found at {rpath}')
                    if not s_enabled and s_out['record']:
                        errors.append('run.geometry.shell_stage: disabled shell_stage cannot specify a record')
                    if shell.get('model') is not None:
                        if not _is_nonempty_str(shell['model']):
                            errors.append('run.geometry.shell_stage.model: must be null or a nonempty string')
                        else:
                            s_out['model'] = shell['model'].strip()
                            if raw_geom.get('geometry_agent_mode') == 'shared' and s_out['model'] != resolved_geom['model']:
                                errors.append('run.geometry.shell_stage.model must match geometry.model in shared mode')
                    for extra in ('repair_seed', 'recovery_attempts', 'save_raw_candidates'):
                        if extra in shell and shell[extra] is not None:
                            s_out[extra] = shell[extra]
                    resolved_geom['shell_stage'] = s_out
            else:
                resolved_geom['shell_stage']['reasoning_effort'] = resolved_geom['reasoning_effort']
                resolved_geom['shell_stage']['review_reasoning_effort'] = sub_default
                if raw_geom.get('geometry_agent_mode') == 'shared':
                    resolved_geom['shell_stage']['model'] = resolved_geom['model']

            for extra in ('geometry_agent_mode', 'task_instructions', 'model_budget',
                          'geometry_deadline_unix', 'initial_candidate'):
                if extra in raw_geom and raw_geom[extra] is not None:
                    resolved_geom[extra] = raw_geom[extra]

    # appearance block
    raw_app = run_cfg.get('appearance')
    resolved_app: dict = {
        'enabled': not min_on,
        'model': DEFAULT_APPEARANCE_MODEL,
        'reasoning_effort': 'high',
        'joint_fit': 'off',
        'review_views': 6,
    }
    if raw_app is not None:
        if not isinstance(raw_app, dict):
            errors.append('run.appearance: must be an object')
        else:
            _check_unknown_keys(raw_app, _APPEARANCE_KEYS, 'run.appearance', errors)
            enabled = raw_app.get('enabled', True)
            if type(enabled) is not bool:
                errors.append('run.appearance.enabled: must be a boolean')
            else:
                resolved_app['enabled'] = enabled

            if 'model' in raw_app:
                if raw_app['model'] is None:
                    resolved_app['model'] = DEFAULT_APPEARANCE_MODEL
                elif not _is_nonempty_str(raw_app['model']):
                    errors.append('run.appearance.model: must be null or a nonempty string')
                else:
                    resolved_app['model'] = raw_app['model'].strip()

            effort = raw_app.get('reasoning_effort', 'high')
            if effort not in REASONING_EFFORTS:
                errors.append(f'run.appearance.reasoning_effort: must be one of {", ".join(REASONING_EFFORTS)}')
            else:
                resolved_app['reasoning_effort'] = effort

            if raw_app.get('task_instructions') is not None:
                if isinstance(raw_app['task_instructions'], str):
                    resolved_app['task_instructions'] = raw_app['task_instructions']
                else:
                    errors.append('run.appearance.task_instructions: must be a string or null')
            if 'joint_fit' in raw_app:
                if raw_app['joint_fit'] not in ('off', 'selective'):
                    errors.append('run.appearance.joint_fit: must be off or selective')
                else:
                    resolved_app['joint_fit'] = raw_app['joint_fit']
            if 'review_views' in raw_app:
                count = raw_app['review_views']
                if not _is_int(count) or count < 1:
                    errors.append('run.appearance.review_views: must be a positive integer')
                else:
                    resolved_app['review_views'] = count

    if stage is None:
        try:
            stage = default_stage(dict(minimum=minimum, geometry=resolved_geom, appearance=resolved_app))
        except ValueError:
            pass  # An explicit stage can still resolve an ambiguous selection.
    geometry_active = stage in (None, 'geometry', 'all') and resolved_geom['enabled']
    if geometry_active and resolved_geom['coverage_mode'] == 'parallel':
        warnings.append(parallel_mode_warning(resolved_geom['model']))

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
        'input': resolved_input,
        'geometry': resolved_geom,
        'appearance': resolved_app,
        'minimum': minimum,
        'export_browser': resolved_export,
    }
    if plan:
        resolved['plugins'] = plan
    return resolved, errors, warnings


def load_run_config(path: str | Path, root: Path, *, check_exists: bool = False, stage: str | None = None) -> dict:
    """Load, validate, and resolve a run configuration JSON file."""
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f'Run config not found: {source}')
    data = read(source)
    resolved, errors, _ = validate_run_config(data, root, check_exists=check_exists, stage=stage)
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
        if stage == 'minimum':
            minimum['model'] = model_override.strip()
        else:
            geom['model'] = model_override.strip()
            app['model'] = model_override.strip()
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
    geom_effort = geom.get('reasoning_effort', 'high')
    geom_sub_default = 'low' if geom_effort == 'low' else 'medium'
    geom_out: dict = {
        **geometry_feedback(geom),
        **{key: geom.get(key) or default for key, default in GEOMETRY_ROTATE_DEFAULTS.items()},
        'workbench_device': geom.get('workbench_device', workbench_default),
        'reasoning_effort': geom_effort,
        'source_inventory_reasoning_effort': geom.get('source_inventory_reasoning_effort') or geom_sub_default,
        'small_object_reasoning_effort': geom.get('small_object_reasoning_effort') or geom_sub_default,
        'merge_reasoning_effort': geom.get('merge_reasoning_effort') or geom_sub_default,
        'coverage_mode': geom.get('coverage_mode', DEFAULT_COVERAGE_MODE),
        'parallel_workers': geom.get('parallel_workers', DEFAULT_PARALLEL_WORKERS),
        'object_coverage': geom.get('object_coverage', DEFAULT_OBJECT_COVERAGE),
        'max_refinement_rounds': geom.get('max_refinement_rounds', DEFAULT_REFINEMENT_ROUNDS),
        'model': geom.get('model') or DEFAULT_GEOMETRY_MODEL,
    }
    if isinstance(shell, dict):
        shell_out: dict = {'enabled': bool(shell['enabled'])}
        if shell.get('record'):
            shell_out['record'] = shell['record']
        if geom.get('geometry_agent_mode') == 'shared':
            shell_out['model'] = geom_out['model']
        else:
            shell_out['model'] = shell.get('model') or DEFAULT_SHELL_MODEL
        shell_effort = shell.get('reasoning_effort') or geom_effort
        shell_out['reasoning_effort'] = shell_effort
        shell_out['review_reasoning_effort'] = shell.get('review_reasoning_effort') or (
            'low' if shell_effort == 'low' else 'medium'
        )
        for extra in ('repair_seed', 'recovery_attempts', 'save_raw_candidates'):
            if shell.get(extra) is not None:
                shell_out[extra] = shell[extra]
        geom_out['shell_stage'] = shell_out
    for extra in ('geometry_agent_mode', 'task_instructions', 'model_budget',
                  'geometry_deadline_unix', 'initial_candidate'):
        if geom.get(extra) is not None:
            geom_out[extra] = geom[extra]
    compiled['geometry'] = geom_out

    # Appearance section (merged over top-level by fixed_pipeline.run)
    compiled['appearance'] = {
        'reasoning_effort': app.get('reasoning_effort', 'high'),
        'model': app.get('model') or DEFAULT_APPEARANCE_MODEL,
        'joint_fit': app.get('joint_fit', 'off'),
        'review_views': app.get('review_views', 6),
    }

    if app.get('task_instructions') is not None:
        compiled['appearance']['task_instructions'] = app['task_instructions']
    return compiled


def scaffold_run_config(runtime_ref: str | Path, *, name: str = 'my_room') -> dict:
    """Create a starter run configuration pointing at ``runtime_ref``."""
    return {
        'schema_version': SCHEMA_VERSION,
        'name': name,
        'out': f'runs/{name}',
        'runtime': str(runtime_ref),
        'input': {
            'video': None,
            'frames': None,
            'cameras': f'data/{name}/pi3x/cameras.json',
            'pi3x': f'data/{name}/pi3x',
            'reference': f'data/{name}/pi3x/reference_samples.npz',
            'source_scene': None,
        },
        'geometry': {
            'enabled': True,
            'model': DEFAULT_GEOMETRY_MODEL,
            'reasoning_effort': 'high',
            'source_inventory_reasoning_effort': 'medium',
            'small_object_reasoning_effort': 'medium',
            'merge_reasoning_effort': 'medium',
            'coverage_mode': DEFAULT_COVERAGE_MODE,
            'parallel_workers': DEFAULT_PARALLEL_WORKERS,
            'object_coverage': DEFAULT_OBJECT_COVERAGE,
            'max_refinement_rounds': DEFAULT_REFINEMENT_ROUNDS,
            **GEOMETRY_FEEDBACK_DEFAULTS,
            **GEOMETRY_ROTATE_DEFAULTS,
            'shell_stage': {
                'enabled': True,
                'record': None,
                'model': DEFAULT_SHELL_MODEL,
                'reasoning_effort': 'high',
                'review_reasoning_effort': 'medium',
            },
        },
        'appearance': {
            'enabled': True,
            'model': DEFAULT_APPEARANCE_MODEL,
            'reasoning_effort': 'high',
            'joint_fit': 'off',
            'review_views': 6,
        },
        'export_browser': {
            'enabled': False,
            'bake_lighting': False,
            'out': None,
        },
    }


def save_json(path: Path, payload: dict) -> Path:
    """Write formatted JSON atomically."""
    target = Path(path)
    write(target, payload)
    return target
