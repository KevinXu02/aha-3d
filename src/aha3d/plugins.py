"""Local directory plugins for fixed-input reconstruction."""
from pathlib import Path
import re
import shutil
from string import Template
import subprocess
import sys
from tempfile import TemporaryDirectory

from .io import file_record, read, write, write_frozen

IDENTIFIER = re.compile('[a-z][a-z0-9_-]*')
INVOCATION_KEYS = {'id', 'path', 'enabled', 'files', 'params'}
CATALOGS = {'asset_catalog', 'material_catalog'}
PLACEHOLDERS = {'PYTHON', 'PLUGIN_PYTHON', 'CONTEXT', 'OUT', 'PLUGIN_DIR'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _inside(base, name):
    path = (base / name).resolve()
    _require(path.is_relative_to(base), f'Path escapes {base}: {name}')
    return path


def _manifest(base, files, names, check_exists):
    from .oss_config import _is_nonempty_str as string

    tracked = set(map(Path, files.values()))

    def local(value):
        _require(string(value) and not Path(value).is_absolute(), f'Expected relative path: {value}')
        path = _inside(base, value)
        tracked.add(path)
        return str(path)

    spec = read(local('plugin.json'))
    _require(isinstance(spec, dict) and type(spec.get('schema_version')) is int
             and spec['schema_version'] == 1, 'Expected plugin.json schema_version 1')
    _require(string(spec.get('name')) and IDENTIFIER.fullmatch(spec['name']), 'Invalid plugin name')
    _require(string(spec.get('version')), 'Invalid version')
    for key in ('description', 'runtime_key'):
        _require(isinstance(spec.get(key, ''), str), f'Invalid {key}')
    _require(spec.get('hook') in (None, 'after_prep'), 'Only after_prep is supported')
    for key in ('command', 'provides'):
        values = spec.get(key, [])
        _require(isinstance(values, list) and all(isinstance(v, str) for v in values), f'Invalid {key}')
    command = spec.get('command', [])
    _require(not spec.get('hook') or (command and string(command[0])), 'after_prep requires command')
    for i, arg in enumerate(command):
        template = Template(arg)
        _require(template.is_valid() and PLACEHOLDERS.issuperset(template.get_identifiers()),
                 f'Invalid command placeholder in {arg}')
        _require('..' not in Path(arg).parts, f'Path traversal in command: {arg}')
        if arg.startswith(('${PLUGIN_DIR}/', './', 'scripts/')) or (
                '$' not in arg and (arg.endswith(('.py', '.sh')) or (base / arg).is_file())):
            command[i] = local(arg.removeprefix('${PLUGIN_DIR}/'))
    guides = spec.get('guides', {})
    _require(isinstance(guides, dict) and guides.keys() <= {'geometry', 'appearance', 'minimum', 'shell'},
             'Invalid guides or role')
    for role, guide in guides.items():
        guides[role] = local(guide)
        _require(guide.endswith('.md'), 'Expected .md guide')
    if not guides and (spec.get('hook') or CATALOGS.intersection(spec.get('provides', []))) and (base / 'USAGE.md').is_file():
        local('USAGE.md')
    _require(isinstance(spec.get('tools', []), list), 'Invalid tools')
    for tool in spec.get('tools', []):
        _require(isinstance(tool, dict) and string(tool.get('name')) and isinstance(tool.get('description'), str)
                 and type(tool.get('gpu', False)) is bool, 'Invalid tool')
        _require(tool['name'] not in names, f"Duplicate tool name: {tool['name']}")
        names.add(tool['name'])
        tool['script'] = local(tool.get('script'))
    if check_exists:
        for path in tracked:
            _require(path.is_file(), f'File not found: {path}')
        spec['records'] = {str(p): file_record(p) for p in sorted(tracked)}
    return spec


def install(folder: Path, source: str):
    local = Path(source)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder, prefix='.install-') as tmp:
        stage = Path(tmp).resolve()
        if local.is_dir():
            _require(not stage.is_relative_to(local.resolve()), 'Cannot copy a directory into itself')
            shutil.copytree(local, stage, dirs_exist_ok=True, symlinks=True, ignore=shutil.ignore_patterns('.git'))
        elif re.match(r'(?:(?:https|ssh)://[^/]+/|git@[^/:]+:).+', source):
            subprocess.run(['git', 'clone', '--depth', '1', '--', source, str(stage)], check=True)
            shutil.rmtree(stage / '.git')
        else:
            raise ValueError('Expected a local directory or an HTTPS or SSH Git URL')

        for path in stage.rglob('*'):
            if path.is_symlink():
                _require(not path.readlink().is_absolute() and path.resolve().is_relative_to(stage),
                         f'Unsafe symlink: {path.relative_to(stage)}')
        spec = _manifest(stage, {}, set(), check_exists=True)
        name = spec['name']
        dest = folder / name
        _require(not (dest.exists() or dest.is_symlink()), f'Already exists: {dest}')
        stage.rename(dest)

    print(f"Installed {name} {spec['version']} -> plugins/{name}/")
    if spec.get('hook') or spec.get('tools') or spec.get('guides'):
        print('Enable in run.json. Plugin-specific files and params may also be required.')
        print(f'"plugins": [{{"id": "{name}", "path": "plugins/{name}"}}]')
    else:
        print('Run this standalone converter before aha3d run and use its output as input.')
    if (dest / 'SKILL.md').is_file():
        print(f'Setup instructions: plugins/{name}/SKILL.md')
    if 'runtime_key' in spec:
        print(f"Required runtime profile: plugins.{spec['runtime_key']} in configs/runtime.local.json")


def list_installed(folder: Path):
    rows = [('NAME', 'VERSION', 'HOOK', 'DESCRIPTION')]
    for path in sorted(folder.glob('*')):
        if path.name.startswith('.') or not (path.is_symlink() or path.is_dir()):
            continue
        try:
            spec = _manifest(path.resolve(), {}, set(), check_exists=True)
            rows.append((spec['name'], spec['version'], spec.get('hook') or '-', spec.get('description', '')))
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'Invalid plugin {path.name}: {exc}', file=sys.stderr)
    if len(rows) == 1:
        print('No plugins installed in plugins/')
        return
    widths = [max(map(len, column)) for column in zip(*rows)]
    for row in rows:
        print('  '.join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def remove(folder: Path, name: str):
    _require(IDENTIFIER.fullmatch(name), f'Invalid plugin name: {name}')
    dest = folder / name
    manifest = dest / 'plugin.json'
    _require(not dest.is_symlink() and dest.is_dir() and not manifest.is_symlink() and manifest.is_file(),
             f'Expected a real plugin directory with plugin.json: {dest}')
    shutil.rmtree(dest)
    print(f'Removed plugins/{name}/. Manually remove stale run.json entries and unused runtime.local.json profiles.')


def runtime_errors(plan, runtime):
    from .oss_config import _check_executable, unresolved_env_vars

    errors = []
    for p in plan:
        if not p['enabled'] or 'runtime_key' not in p:
            continue
        key = p['runtime_key']
        profile = runtime.get('plugins', {}).get(key)
        if profile is None:
            errors.append(f"{p['id']}: missing runtime.plugins.{key}")
            continue
        if profile.get('python'):
            _check_executable(f'runtime.plugins.{key}.python', profile['python'], errors)
        if missing := unresolved_env_vars(profile.get('checkpoint', '')):
            errors.append(f'runtime.plugins.{key}.checkpoint: unresolved environment variable(s): {", ".join(missing)}')
    return errors


def resolve_plugins(raw_plugins, root, runtime_cfg=None, *, check_exists=True):
    from .oss_config import _is_nonempty_str as string, resolve_path

    def resolve(value):
        _require(string(value), 'Expected a nonempty path')
        path, missing = resolve_path(root, value)
        _require(not enabled or not missing, f'Unresolved path: {value}')
        return path

    if not isinstance(raw_plugins, list):
        return [], ['run.plugins must be an array'], []
    plan, errors, ids, names = [], [], set(), set()
    for i, entry in enumerate(raw_plugins):
        try:
            _require(isinstance(entry, dict), 'Expected a plugin object')
            unknown = entry.keys() - INVOCATION_KEYS
            _require(not unknown, f'Unknown field(s): {", ".join(sorted(unknown))}')
            pid, enabled = entry.get('id'), entry.get('enabled', True)
            _require(string(pid) and IDENTIFIER.fullmatch(pid), 'Invalid plugin id')
            _require(pid not in ids, f'Duplicate plugin id: {pid}')
            ids.add(pid)
            _require(type(enabled) is bool, 'enabled must be boolean')
            files, params = entry.get('files', {}), entry.get('params', {})
            _require(isinstance(files, dict) and isinstance(params, dict), 'files and params must be objects')
            path = resolve(entry.get('path'))
            files = {k: resolve(v) for k, v in files.items()}
            spec = _manifest(Path(path), files, names, check_exists) if enabled else {}
            plan.append(dict(spec, id=pid, path=path, enabled=enabled, params=params, files=files))
        except (OSError, ValueError) as exc:
            errors.append(f'run.plugins[{i}]: {exc}')
    if check_exists and runtime_cfg is not None:
        errors.extend(runtime_errors(plan, runtime_cfg))
    return plan, errors, []


def run_after_prep(config, out, data):
    hooks = [p for p in config.get('plugins', []) if p['enabled'] and p.get('hook') == 'after_prep']
    if not hooks:
        return {}
    published, runtime, out = {}, config['runtime'], Path(out).resolve()
    inputs = {k: config.get(k) for k in ('frames', 'cameras', 'reference', 'pi3x', 'video', 'source_scene')}
    inputs['binding'] = data.binding
    if inputs['pi3x']:
        predictions = Path(inputs['pi3x']) / 'predictions.npz'
        if predictions.is_file():
            inputs['predictions_file'] = file_record(predictions)
    for plugin in hooks:
        pid = plugin['id']
        folder = out / 'plugins' / pid
        profile = runtime.get('plugins', {}).get(plugin.get('runtime_key'))
        payload = dict(id=pid, root=config['project_root'], run=str(out), out=str(folder), files=plugin['files'],
                       params=plugin['params'], inputs=inputs, artifacts=published, runtime_plugin=profile)
        manifest, context = folder / 'manifest.json', folder / 'input.json'
        if manifest.is_file():
            saved = read(manifest)
            artifacts = saved['artifacts']
            _require(saved['input'] == payload and saved['plugin'] == plugin and
                     all(_inside(folder, a['path']).is_file() and file_record(a['path']) == a['file']
                         for a in artifacts), f'Plugin {pid} changed. Use a new output.')
        else:
            _require(not folder.exists(), f'Incomplete plugin output: {folder}. Use a new output.')
            folder.mkdir(parents=True)
            write(context, payload)
            python = runtime['python']
            args = dict(PYTHON=python, PLUGIN_PYTHON=(profile or {}).get('python') or python,
                        CONTEXT=context, OUT=folder, PLUGIN_DIR=plugin['path'])
            subprocess.run([Template(arg).substitute(args) for arg in plugin['command']],
                           cwd=plugin['path'], shell=False, check=True)
            output = read(folder / 'output.json')
            _require(isinstance(output, dict) and isinstance(output.get('artifacts'), list), 'Expected artifacts array')
            artifacts = output['artifacts']
            for row in artifacts:
                _require(isinstance(row, dict) and isinstance(row.get('kind'), str)
                         and isinstance(row.get('path'), str), 'Invalid artifact')
                path = _inside(folder, row['path'])
                _require(path.is_file(), f'Missing artifact: {path}')
                row.update(path=str(path), file=file_record(path))
            write_frozen(manifest, dict(input=payload, plugin=plugin, artifacts=artifacts))
        if artifacts:
            published[pid] = [dict(kind=a['kind'], path=a['path']) for a in artifacts]
    return published


def context_fields(config):
    return {k: config[k] for k in ('plugins', 'plugin_artifacts') if config.get(k)}


def artifact_paths(config, kind):
    return [Path(a['path']).resolve() for rows in config.get('plugin_artifacts', {}).values()
            for a in rows if a['kind'] == kind]


def plugin_guides(config, role):
    lines = []
    for p in config.get('plugins', []):
        guides = p.get('guides', {})
        guide = guides.get(role)
        rows = config.get('plugin_artifacts', {}).get(p['id'], [])
        kinds = p.get('provides', []) + [a['kind'] for a in rows]
        if not guides and role == 'appearance' and CATALOGS.intersection(kinds):
            base = Path(p['path'])
            usage = (base / 'USAGE.md').resolve()
            if (usage.is_relative_to(base) and usage.is_file()
                    and file_record(usage) == p.get('records', {}).get(str(usage))):
                guide = usage
        if p['enabled'] and guide:
            tools = [f"{t['name']}={t['script']}" for t in p.get('tools', [])]
            paths = [f"{a['kind']}={a['path']}" for a in rows]
            lines.extend([f"- {p['id']} — {' '.join(p.get('description', '').splitlines())}", f"  Guide: {guide}",
                          '  Tools and artifacts: ' + (', '.join(tools + paths) or 'none')])
    if lines:
        lines.append('Source photos, calibrated cameras, scene ownership rules, and user instructions always take precedence over plugin guidance.')
    return '\n'.join(lines)
