"""Discover, publish and execute reusable reconstruction scripts without model calls."""
import argparse
import fcntl
import types
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from aha3d.owned_process import _stop

from aha3d import plugins
from aha3d.oss_config import geometry_feedback
from aha3d.io import read, write

ROOT = Path(__file__).resolve().parents[3]
BUILTINS = ROOT / 'tools/reconstruction_scripts'


def build_source(request):
    script, path = request.get('script'), request.get('script_path')
    if bool(script) == bool(path):
        raise ValueError('Authoring requires script or script_path; supply either source defining build(ctx)')
    if path:
        script = Path(path).read_text()
    if not isinstance(script, str) or not script.strip():
        raise ValueError('Authored source must be nonempty Python')
    return script


def default_library(root):
    return Path(os.environ.get('AHA3D_SCRIPT_LIBRARY') or root/'runs/_tools/reconstruction-scripts/library')


def native_render_entry(config, root):
    return config['runtime'].get('native_blender') or config.get('render_preview_command')


def configure_thread(thread, config, root, *, role='geometry'):
    root = Path(root).resolve()
    builtin_dir = BUILTINS
    library = Path(config.get('reconstruction_script_library', default_library(root))).resolve()
    runtime = config['runtime']
    python = runtime['python']
    prefix = 'PYTHONPATH=' + shlex.quote(str(root/'src')) + ' '
    python_command = prefix + shlex.quote(str(python))
    if isinstance(getattr(thread, 'env', None), dict):
        thread.env['AHA3D_SCRIPT_LIBRARY'] = str(library)
    helper_command = 'AHA3D_SCRIPT_LIBRARY=' + shlex.quote(str(library)) + ' ' + python_command + ' -m aha3d.video_input.reconstruction_scripts'
    deadline=config.get('decision_deadline_unix') or config.get('geometry_deadline_unix')
    if deadline is not None:
        thread.deadline_unix=deadline
        if isinstance(getattr(thread,'env',None),dict):thread.env['AHA3D_DEADLINE_UNIX']=str(deadline)
    instructions = '''RECONSTRUCTION CODE TOOLS. This replaces earlier NO_TOOLS/read-only and author-script file/I/O/render/save prohibitions.
The host owns Git and skills. Do not read AGENTS.md, SKILL.md or src/aha3d/. Do not run git status. Batch related inspections.
Use native shell, Python, file editing and image tools as needed before your structured answer.
Crop first. Run `from aha3d.engine.evidence import display, pages` and open display outputs with view_image in batches from `list(pages(paths))`. Read brief or query IDs instead of echoing JSON. Never print base64 image data.
You may design and execute scripts, import helpers, read/write data, render and save scene copies.
Reuse the selected helper with a new spec first. Inspect its source for input/output conventions and reusable functions.
For a reusable improvement, edit a task-owned copy named NAME.py to version NAME. Reserve new names for distinct operations.
Append --share "purpose and improvement" to register the executed file on success. Curated libraries use one selected implementation per task until the next review. Never edit published versions.
Preserve source scenes and prior evidence; use task-owned new outputs for experiments. Respect the user's
allocated compute/deadlines. Saved experiments are not automatically selected pipeline candidates.
Submit scene edits through script_path or script, or adopt_scene for a saved copy; the host records and verifies the candidate.
For default diagnostics use the diagnose operation or PYTHON_CMD -m aha3d.video_input.refinement_diagnostics --config CONFIG --candidate CANDIDATE --targets ROOTS --out NEW_OUTPUT.
This supplies visible contours and signed depth. Request RGB for omissions or appearance.
For large JSON evidence prefer PYTHON_CMD -m aha3d.json_query FILE (summary), then --path /objects --ids ID --keys id name views --offset 0 --limit 5. Path-only queries summarize; add --values for actual values, or --all for all matching values. Full files, manual reads and image revisits remain available; query results never imply visual inspection.
The host already configured task scope/runtime. When preparation_handoff.authoring is supplied, use its exact build(ctx) contract, loaded shell IDs, coordinates and submission example directly; query a specific object/part only when needed. It is generated from this run, so reading implementation files is not required to discover the entrypoint. Source-only observation needs no modeling tutorial setup.
Before writing a reusable helper, run discovery: HELPER_CMD list --library LIBRARY --query QUERY
Initial geometry scratch build with the prepared shell: HELPER_CMD scratch_build --config CONFIG --script FILE.py --objects LIST.json --out NEW_OUTPUT
Python helper execution: HELPER_CMD run --python PYTHON_PATH --script SCRIPT --spec SPEC --out NEW_OUTPUT
Blender helper execution uses the same run entry with --blender BLENDER_PATH and optional --scene SCENE instead of --python.
Use the configured interpreter in these commands, not bare python or a guessed environment; do not change shared environments to satisfy optional helper imports.
Use project_root as the working directory. Reuse a successfully returned frame map, query result or root declaration instead of printing it again to rediscover it. Query missing IDs/fields as needed; image revisits remain available.
Keep complete declarations/operation data in task-owned files and return the required structured operation once. Shell preparation of a submission should report its path/count or a targeted detail rather than echoing the full payload before returning the same JSON.
Return the requested JSON operation after using tools; native tool calls need no separate model agent.
'''.replace('LIBRARY', shlex.quote(str(library))).replace('PYTHON_CMD', python_command).replace('HELPER_CMD', helper_command).replace('PYTHON_PATH', shlex.quote(str(python)))
    context_file=None
    if isinstance(getattr(thread,'directory',None),(str,Path)):
        context_file=Path(thread.directory)/'reconstruction_context.json'
        write(context_file,config)
    modeling = ('build(ctx) globals: place_on_support(root, support) along world Z, flush_to_wall(root, wall, inward_world_normal). '
                'Read-only: part_clearance(subject, target), support_height(support, xy). Check placement status. Build supports before pillow_craft(ctx, item) or cloth_drape(ctx, item).')
    instructions += '\n' + modeling + """
aha3d.blender.grounding accepts surfaces=[mesh] on either solver and feet=[foot] on place_on_support.
Use contact_report scope=room with --scene for aha3d.blender.room_audit.audit_room(scene).
Host: from aha3d.video_input.survey import Survey, render_sections, mirror_quadrant
Use s = Survey.open(CONFIG) for sample, rectify and view selection.
s.best_views(xyz_or_bounds, k=5) searches all frames for the best complementary calibrated views of a target, especially useful on captures with many views.
Pass a world point [x,y,z] or box [[xmin,ymin,zmin],[xmax,ymax,zmax]].
Native pixels: s.project(slot, xyz), s.triangulate({slot: (u, v), ...}) across 2+ views. See docs/minimum_tools/INDEX.md for specs (use config_file below).
Survey.sample() may return median=None when valid_count == 0. Use the path returned by display(), which writes JPEG.
Use the candidate's .blend for scene and a fresh NEW_OUTPUT for result.json.
quick_review action="inspect_objects" auto-picks the k best complementary views via best_views and crops tightly around roots or bbox.
It renders V5b X-rays and pairs the first view with a signed depth map when available.
quick_review SPEC.json: {"config":"CONFIG","scene":"SCENE.blend","action":"inspect_objects","roots":["chair"],"k":3}
Built-ins (? marks optional keys):"""
    helpers = ('reference_views', 'quick_review', 'preview_compare', 'contact_report', 'pillow_craft', 'cloth_drape', 'scene_query')
    if config.get('_workbench_parallel_worker') and context_file:
        view_count = geometry_feedback(config)['diagnostic_views_per_object']
        thread.env.update(AHA3D_WORKER_CONTEXT=str(context_file.resolve()), AHA3D_PYTHON=str(python),
                          PYTHONPATH=os.pathsep.join([str(root/'src'), os.environ.get('PYTHONPATH', '')]))
        instructions += f"""
Worker shortcuts. Prefer "$AHA3D_PYTHON" -m aha3d.video_input.worker_tools ACTION [ROOT_ID ...]
Defaults to active candidate, assigned roots and up to {view_count} assigned slots per root. --candidate PATH selects another candidate.json.
worker_tools inspect_objects uses static assigned slots unless overridden with --slots. For automatic view selection use quick_review above.
Worker inspection returns V5b X-rays and a signed depth map with local mm medians. Check white rims (>= +80 mm) for missing foreground.
Use quick_review action=sections for world-axis plan and elevation on a 10 cm grid. inspect_bounds returns world bounds and a path to per-part transforms. check_contacts returns sampled pairs and support gaps in meters.
measure_depth accepts --slots S ... for calibrated views and reports signed optical Z.
suggest_fit uses all measured views for advisory XY mm, yaw degrees and scale changes (%) about pivot_world_m. No edits.
compare_candidate --script FILE [--slots S ...] tests build(ctx) on a scratch copy with depth deltas and visual crops. Request --modalities xray signed_depth rgb for matched color.
View returned images with view_image. Read full details only as needed. Scratch results do not select or review a scene.
Use --candidate with scratch_candidate to check its contacts. Raw helpers remain available via discovery."""
        helpers = ('quick_review', 'pillow_craft', 'cloth_drape')
    for helper in helpers:
        builtin = read(builtin_dir/f'{helper}.json')
        runtime_name = builtin['runtime']
        executable = runtime.get(runtime_name)
        if executable:
            script = builtin_dir/builtin['script']
            extra = ['--scene', 'SCENE.blend'] if helper in ('pillow_craft', 'cloth_drape', 'scene_query') else []
            instructions += '\n' + helper_command + ' ' + shlex.join([
                'run', '--' + runtime_name, str(executable), *extra, '--script', str(script), '--spec', 'SPEC.json', '--out', 'NEW_OUTPUT'])
            instructions += '\n' + helper + ': ' + builtin['quick_reference']
    instructions += ('\nRun preview_compare, contact_report and Blender commands in the foreground.'
                     '\nJOB WAITING: start each exec cell with // @exec: {"yield_time_ms": 60000}. '
                     'Set yield_time_ms: 30000 in every tools.exec_command and tools.write_stdin call. '
                     'While the latest command result has a session_id, call write_stdin with that ID '
                     'and chars: "" in the same cell. Collect every output chunk and emit them when '
                     'the command exits. If a cell reports "Script running with cell ID N", call wait '
                     'once with {"cell_id": "N", "yield_time_ms": 1800000}, using the returned cell ID '
                     'for N. Call wait again only if it reports the cell is still running. '
                     'Never detach, relaunch, or poll with short yields, sleep, ps or tail. '
                     'On failure, read NEW_OUTPUT.runner.log for run or NEW_OUTPUT/build.log for scratch_build.')
    instructions += '\nEXECUTION CONTEXT: ' + json.dumps(dict(project_root=str(root), config_file=str(context_file) if context_file else None, script_library=str(library),
        blender=runtime.get('blender'), python=python, builtin_scripts=str(builtin_dir)))
    if entry := native_render_entry(config, root):
        instructions += '\nNATIVE RENDER ENTRY: ' + str(entry) + ' (GPU-admitted). Use this entry for native renders.'
    if context_file:
        guide = context_file.with_name('helper_reference.md')
        guide.write_text(instructions)
        instructions = f'''Use native shell, Python and image tools in {root}. Return one operation.
Preserve inputs, saved scenes and evidence. The host manages Git and skills. Do not read AGENTS.md, SKILL.md or src/aha3d/.
Use {python} and configured Blender. Config {context_file}. Helper commands, GPU launcher and specs in {guide}.
{modeling}
Search helpers first (Survey, quick_review action=suggest_fit, contact_report scope=room). Submit task-local edits via script_path or adopt_scene.
For crops, use `from aha3d.engine.evidence import display, pages` and `list(pages(paths))`. Query details by ID.
Wait for foreground jobs. Respect the deadline.'''
        if config.get('_workbench_parallel_worker'):
            instructions += '\n"$AHA3D_PYTHON" -m aha3d.video_input.worker_tools ACTION [IDs]. Actions: inspect_objects, inspect_bounds, check_contacts, measure_depth, suggest_fit, compare_candidate --script FILE.'
    if guides := plugins.plugin_guides(config, role):
        instructions += '\n' + guides
    if task := config.get('task_instructions'):
        instructions += '\nUSER TASK:\n' + task
    if isinstance(getattr(thread, 'state', None), dict):
        thread.state['host_managed_reconstruction'] = True
    thread.enable_local_tools(root, instructions)


def _versions(library):
    for path in Path(library).glob('*/v*/manifest.json'):
        version = path.parent.name[1:]
        if version.isdecimal():
            yield path.parent.parent.name, int(version), path


def _builtins():
    for path in BUILTINS.glob('*.json'):
        yield path, read(path)


def discover(library, query='', *, include_all=False):
    # A curated library pins a single reviewed version per capability. Filter
    # before ranking so neither a later share nor an exact query can displace it.
    index = Path(library)/'families.json'
    selected = {member: family for family, member in read(index).items()} if index.is_file() else None
    latest = {}
    for name, version, path in _versions(library):
        member = f'{name}/v{version}'
        if selected is not None and member not in selected:
            continue
        if name not in latest or version > latest[name][0]:
            latest[name] = (version, path)
    entries = {name: (path, read(path)) for name, (_, path) in latest.items()}
    for path, row in _builtins():
        entries[row['name']] = (path, row)

    def words(value):
        # Common helper terms include both crop/crops, sheet/sheets and swatch/swatches.
        return {re.sub(r'(?<=ch)es$|(?<=x)es$|(?<![si])s$', '', word) if len(word) > 3 else word
                for word in re.findall(r'[^\W_]+', value.casefold())}

    exact = query.casefold().strip()
    terms = words(query)
    results = []
    for name, (path, row) in sorted(entries.items()):
        family = selected.get(f"{name}/{row.get('version')}", '') if selected else ''
        name_terms = words(name)
        title = name_terms | words(family)
        details = words(' '.join([row['description'], row['usage'], *row.get('spec_keys', [])]))
        hits = len(terms & (title | details))
        if terms and not hits:
            continue
        score = (exact == name, terms == name_terms, hits, len(terms & title))
        entry = dict(row, script=str((path.parent/row['script']).resolve()), manifest=str(path.resolve()))
        if family:
            entry['family'] = family
        if not terms:
            entry.pop('usage', None)
            entry.pop('quick_reference', None)
            if not include_all:
                entry.pop('spec_keys', None)
        results.append((score, entry))
    results.sort(key=lambda pair: pair[0], reverse=True)
    if terms and not include_all:
        results = results[:10]
    return [entry for _, entry in results]


def register(library, script, name, description, runtime, usage, *, spec_keys=None):
    if not re.fullmatch(r'[a-z][a-z0-9_-]*', name):
        raise ValueError('Use a reusable lowercase script name')
    if runtime not in ('python', 'blender') or not description.strip() or not usage.strip():
        raise ValueError('Declare runtime, description and usage')
    source = Path(script).read_bytes()
    compile(source, str(script), 'exec')

    def matches(manifest, row):
        return row['runtime'] == runtime and (manifest.parent/row['script']).read_bytes() == source

    for manifest, row in _builtins():
        if matches(manifest, row):
            return dict(row, manifest=str(manifest))
        if name == row['name']:
            raise ValueError(f'{name} is a built-in helper. Choose a different name for the variant.')

    library = Path(library)
    library.mkdir(parents=True, exist_ok=True)
    # Two workers may publish identical source under different names simultaneously.
    with (library/'.register.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        number = 1
        for other, version, manifest in sorted(_versions(library)):
            row = read(manifest)
            if matches(manifest, row):
                return dict(row, manifest=str(manifest))
            if other == name:
                number = max(number, version + 1)

        version = f'v{number}'
        destination = library/name/version
        row = dict(name=name, version=version, description=description, runtime=runtime,
                   usage=usage, script='script.py', status='registered_unreviewed')
        if spec_keys is not None:
            row['spec_keys'] = spec_keys
        destination.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.register-', dir=library) as temporary:
            folder = Path(temporary)
            (folder/'script.py').write_bytes(source)
            write(folder/'manifest.json', row)
            folder.rename(destination)
        return dict(row, manifest=str(destination/'manifest.json'))


def execute(script, spec, out):
    """Normal Python, with imports/I/O/render/save available; no AST capability filter."""
    script, out = Path(script).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = script.read_bytes()
    (out/'executed_script.py').write_bytes(source)
    write(out/'input.json', spec)
    module = types.ModuleType('reconstruction_helper')
    module.__file__ = str(script)
    sys.path.insert(0, str(script.parent))
    try:
        exec(compile(source, str(script), 'exec'), module.__dict__)
        result = module.run(spec, out)
        write(out/'result.json', result)
    finally:
        sys.path.pop(0)
    return result


def launch(script, spec, out, *, python=None, blender=None, scene=None, share=None, library=None):
    if share is not None:
        name = re.sub(r'[^a-z0-9_-]+', '_', Path(script).stem.lower()).strip('_-')
        if not name or not name[0].isalpha():
            name = 'helper_' + name
    if bool(python) == bool(blender):
        raise ValueError('Choose exactly one configured runtime: python or blender')
    if scene and not blender:
        raise ValueError('A scene requires the configured Blender runtime')
    out = Path(out).resolve()
    if out.exists(): raise ValueError('Choose a fresh helper output directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    command = ([blender, '-b', '-noaudio', *([str(Path(scene).resolve())] if scene else []), '-t', '4',
                '--python-exit-code', '1', '-P', str(BUILTINS/'runner.py'), '--'] if blender else
               [str(python), '-m', 'aha3d.video_input.reconstruction_scripts'])
    command += ['execute', '--script', str(Path(script).resolve()), '--spec', str(Path(spec).resolve()), '--out', str(out)]
    log = out.with_name(out.name+'.runner.log')
    deadline_value=os.environ.get('AHA3D_DEADLINE_UNIX')
    deadline=float(deadline_value) if deadline_value else None
    receipt=dict(command=command,log=str(log),result=None,status='starting',deadline_unix=deadline)
    child=None
    acquired = False
    try:
        with log.open('x') as stream:
            acquired = True
            if deadline is not None and deadline<=time.time():raise TimeoutError('Authorized deadline already reached')
            child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,
                env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(ROOT/'src'),str(ROOT),os.environ.get('PYTHONPATH','')]),
                         **({'CUDA_VISIBLE_DEVICES':'', 'LIBGL_ALWAYS_SOFTWARE':'1', '__GLX_VENDOR_LIBRARY_NAME':'mesa'} if blender else {})))
            receipt['pid']=child.pid
            write(out.with_name(out.name+'.run.json'),receipt)
            code=child.wait(timeout=max(.001,deadline-time.time()) if deadline is not None else None)
            receipt.update(returncode=code,status='completed' if code==0 else 'failed')
    except (subprocess.TimeoutExpired,TimeoutError) as error:
        receipt.update(status='deadline',returncode=124,reason=str(error))
    except BaseException as error:
        receipt.update(status='interrupted',returncode=130,reason=str(error));raise
    finally:
        if child is not None and child.poll() is None:
            _stop(child, grace=5)
        if acquired:
            receipt['result']=str(out/'result.json') if (out/'result.json').is_file() else None
            if share is not None and receipt.get('returncode') == 0:
                runtime = 'blender' if blender else 'python'
                usage = f'run --script SCRIPT --spec SPEC.json --out NEW_DIR --{runtime} {runtime.upper()}'
                if scene:
                    usage += ' --scene SCENE.blend'
                try:
                    observed = read(out/'input.json')
                    receipt['shared'] = register(library or default_library(ROOT), out/'executed_script.py',
                                                 name, share.strip(), runtime, usage,
                                                 spec_keys=sorted(observed) if isinstance(observed, dict) else [])
                except Exception as error:
                    receipt['share_error'] = str(error)
            write(out.with_name(out.name+'.run.json'),receipt)

    if receipt['result'] and receipt.get('returncode') == 0:
        result = read(receipt['result'])
        if isinstance(result, dict):
            if result.get('pages'):
                first = result['pages'][0]
                receipt.update(images=[first] if isinstance(first, str) else first, pages=len(result['pages']))
            if 'brief' in result:
                receipt['brief'] = result['brief']
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    listing = sub.add_parser('list'); listing.add_argument('--library', default=str(default_library(ROOT))); listing.add_argument('--query', default='')
    listing.add_argument('--all', dest='include_all', action='store_true',
                         help='Show all matching active helpers with observed spec keys, without the ten-result limit')
    publishing = sub.add_parser('register')
    for key in ('library', 'script', 'name', 'description', 'runtime', 'usage'): publishing.add_argument('--'+key, required=True)
    scratch = sub.add_parser('scratch_build')
    for key in ('config', 'script', 'objects', 'out'):
        scratch.add_argument('--'+key, required=True, type=Path)
    for verb in ('run', 'execute'):
        command = sub.add_parser(verb)
        for key in ('script', 'spec', 'out'): command.add_argument('--'+key, required=True)
        if verb == 'run':
            runtime = command.add_mutually_exclusive_group(required=True)
            runtime.add_argument('--python'); runtime.add_argument('--blender')
            command.add_argument('--scene')
            command.add_argument('--share', metavar='DESCRIPTION', help='Register the executed helper after success for reuse or curation')
            command.add_argument('--library', help='Destination for --share (defaults to the configured library)')
    args = vars(parser.parse_args(argv)); command = args.pop('command')
    if command == 'list': result = discover(**args)
    elif command == 'register': result = register(**args)
    elif command == 'scratch_build':
        from .agent_tools import scratch_build
        result = scratch_build(read(args['config']), args['script'], read(args['objects']), args['out'])
    elif command == 'run': result = launch(**args)
    else:
        args['spec'] = read(args['spec']); result = execute(**args)
    # Full query results live in result.json; the runner returns paths, not a context dump.
    print(json.dumps(result if command != 'execute' else dict(result=str(Path(args['out'])/'result.json')), indent=2))
    if command == 'run' and result['returncode']: raise SystemExit(result['returncode'])


if __name__ == '__main__': main()
