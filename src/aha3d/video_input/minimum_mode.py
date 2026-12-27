"""Calibrated starter scene and one or two independently verified reconstruction sessions."""
import json
import os
from pathlib import Path
from shlex import quote
import subprocess
import time

from aha3d import owned_process, plugins, runtime
from aha3d.core.token_usage import run_usage
from aha3d.engine.decision import events, turn_usage
from aha3d.io import file_record, read, write, write_frozen
from aha3d.video_input import reconstruction_scripts as scripts
from aha3d.video_input.fixed_inputs import load_inputs


def _blender(rt, action, *args):
    script = Path(__file__).with_name('minimum_blender.py')
    command = [rt['blender'], '-b', '-noaudio', '-t', str(runtime.threads(rt)),
               '--python-exit-code', '1', '-P', str(script), '--', action, *map(str, args)]
    proc = subprocess.run(command, env=dict(os.environ, **runtime.gpu_env(None)),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        raise RuntimeError(f'Blender {action} failed\n{proc.stdout[-2000:]}')


def prepare_starter_scene(config, out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene, camera = out / 'starter_cameras.blend', out / 'starter_camera.json'
    if not (scene.is_file() and camera.is_file()):
        _blender(config['runtime'], 'prepare', config['frames'], config['cameras'], out)
    return scene, camera


def verify_scene(config, scene, starter_camera, out):
    output = Path(out) / 'verification.json'
    _blender(config['runtime'], 'verify', scene, starter_camera, output)
    return read(output)


def startup_prompt(context, work, index, previous=None, instructions=None):
    root = Path(context['project_root'])
    rt = context['runtime']
    library = context['reconstruction_script_library']
    work = Path(work)
    out = work.parent
    if index == 0:
        task = f"""Build a complete room starting from {context['starter_scene']} (read-only).
Survey the photos and measurements, build the shell, then large furniture and named supports.
In each zone add loose props as independent roots. Orient and size before grounding. Check individual
feet, mounts and lead ends. Audit the whole room, repair collisions and compare matched wide and detail
views before packing. Keep editable construction scripts in {work / 'construction'}."""
    else:
        task = f"""Refine the complete room. Read-only inputs include {previous['scene']},
{Path(previous['scene']).parent / 'construction'}, {previous['report']} and the original references.
Save a separate working copy. Inventory missing small objects by zone from close-ups. Split independent
items into top-level roots preserving world transforms. Recompute the baseline after regrouping.
Repair every penetration and support flag over 3 mm and inspect unresolved crossings and manifold
defects. Aim for gaps and penetrations below 3 mm. Polish silhouettes, local textures and shared lighting.
Reopen and compare identical views, all for short sequences (including 27 views), otherwise representatives
plus affected close-ups. Check common-ray depth and matched RGB regressions wherever available."""
    guides = plugins.plugin_guides(context, 'minimum')
    return f"""Round {index}. Work in {work}. Save the final editable scene at {work / 'scene.blend'}.
Host Python:
from aha3d.video_input.survey import Survey
s = Survey.open("../context.json")
views = s.representatives()  # best_views, sample, rectify and sections in the catalog
# Native pixels: s.project(slot, xyz), s.triangulate({{slot: (u, v), ...}}) across 2+ views.
Blender (add {root / 'src'} to sys.path):
from aha3d.blender.grounding import place_on_support, flush_to_wall, part_clearance, support_height
from aha3d.blender.room_audit import audit_room
place_on_support(remote, table, surfaces=[tabletop])  # world Z
flush_to_wall(outlet, wall, inward_world_normal)
# Build supports before pillow_craft or cloth_drape. Recheck with audit_room(scene).
Catalog: {root / 'docs/minimum_tools/INDEX.md'}
{task}

Preserve calibrated camera keys, resolution, timing and metric units. Keep the Empty returned by
aha3d.blender.semantics.tag_root with instance_id and semantic_class. Use physical lighting.
Pack all textures with bpy.ops.file.pack_all(). No linked libraries, whole-photo projections,
composited source images or view-dependent cheats. Preserve inputs and report unresolved defects.
For geometry, aha3d.video_input.quick_review.Review("../context.json", "scene.blend", "inspect", before=None)
offers depth_table(), xray_view(slot), inspect_objects(roots_or_bbox), suggest_fit(roots). + farther / − nearer.
Reopen after saves. Appearance helpers: delight, window_screens, floor_measure, score_views (matched RGB), selective_fit.
Tool config = {out / 'context.json'}
Flat runtime = {out / 'runtime.json'}
Frames = {context['frames']}
Cameras = {context['cameras']}
Pi3X = {context.get('pi3x')}
Reference = {context.get('reference')}
<ROOT>={root}
<PYTHON>={rt['python']}
<BLENDER>={rt['blender']}
AHA3D_SCRIPT_LIBRARY={library}
Search built-ins and shared helpers before writing scripts. Read published code only.
{quote(rt['python'])} -m aha3d.video_input.reconstruction_scripts list --library {quote(library)}
Use the catalog GPU launcher for custom GPU workers. Publish reusable improvements with --share.
{instructions or ''}""" + ('\n' + guides if guides else '')


def _usage(logs):
    try:
        usage = run_usage(logs)
    except (OSError, ValueError):
        usage = {}
    if usage.get('calls'):
        return usage
    return turn_usage(event for log in logs for event in events(log))


def run_round(config, context, work, index, previous, deadline):
    started = time.monotonic()
    folder = work.parent / f'round{index}'
    if folder.exists():
        # Owned process logs are exclusive. Preserve the interrupted attempt for diagnosis.
        archive = folder.with_name(f'round{index}.failed-{time.time_ns()}')
        folder.rename(archive)
        if work.exists():
            work.rename(archive / 'work')
    folder.mkdir()
    work.mkdir(exist_ok=True)
    prompt = startup_prompt(context, work, index, previous, config.get('task_instructions'))
    (folder / 'prompt.txt').write_text(prompt)
    log, report = folder / 'trace.jsonl', folder / 'report.md'
    root = Path(context['project_root'])
    library, rt = context['reconstruction_script_library'], context['runtime']
    service_tier = config.get('service_tier') or (config.get('runtime') or {}).get('service_tier') or rt.get('service_tier')
    cmd = ['codex', 'exec', '--skip-git-repo-check', '--model', config['model'],
           '-c', 'model_reasoning_effort=' + json.dumps(config['reasoning_effort']),
           '-c', 'project_doc_max_bytes=0',
           *(['-c', 'service_tier="fast"'] if service_tier == 'fast' else []),
           '--sandbox', 'danger-full-access', '--json',
           '--output-last-message', str(report), '-']
    env = dict(os.environ, AHA3D_SCRIPT_LIBRARY=str(library), PYTHONPATH=str(root / 'src'),
               AHA3D_PYTHON=rt['python'], AHA3D_BLENDER=rt['blender'])
    timeout = None
    if deadline is not None:
        timeout = deadline - time.time()
        if timeout <= 0:
            raise TimeoutError(f'Minimum Mode deadline reached before round {index}')
        env['AHA3D_DEADLINE_UNIX'] = str(deadline)
    receipt = owned_process.run(cmd, log, cwd=work, env=env, timeout=timeout, prompt=prompt)
    if receipt['returncode']:
        raise RuntimeError(f"Minimum Mode round {index} agent exited with {receipt['returncode']}, see {log}")

    scene = work / 'scene.blend'
    verification = verify_scene(config, scene, context['starter_camera'], folder)
    if index == 0 and config.get('rounds') == 2:
        scene.chmod(scene.stat().st_mode & ~0o222)
    result = dict(index=index, scene=str(scene), scene_file=file_record(scene), work=str(work),
                  prompt=str(folder / 'prompt.txt'), trace=str(log), report=str(report),
                  verification=verification, verification_path=str(folder / 'verification.json'),
                  seconds=time.monotonic()-started, usage=_usage([log]))
    write(folder / 'result.json', result)
    return result


def run(config, out, root):
    out, root = Path(out).resolve(), Path(root).resolve()
    data = load_inputs(config['frames'], config['cameras'])
    write_frozen(out / 'minimum_binding.json', dict(config=config, inputs=data.binding,
                 reference=file_record(config['reference']) if config.get('reference') else None))
    result_path = out / 'minimum_result.json'
    if result_path.is_file():
        saved = read(result_path)
        if file_record(saved['scene']) != saved['scene_file']:
            raise ValueError('Minimum Mode output changed')
        return saved

    started = time.monotonic()
    starter, camera = prepare_starter_scene(config, out)
    rt = config['runtime']
    library = Path(config.get('reconstruction_script_library') or scripts.default_library(root)).resolve()
    workbench = 'gpu' if rt.get('gpus') and not runtime.cpu_only(rt) else 'cpu'
    context = dict(frames=str(data.frames_path), cameras=str(data.cameras_path), runtime=rt,
                   **plugins.context_fields(config),
                   project_root=str(root), reconstruction_script_library=str(library),
                   gpu_lock=config.get('gpu_lock'), workbench_device=workbench,
                   starter_scene=str(starter), starter_camera=str(camera))
    for key in ('pi3x', 'reference'):
        if config.get(key):
            context[key] = str(Path(config[key]).resolve())
    write(out / 'context.json', context)
    write(out / 'runtime.json', rt)
    count = config.get('rounds', 1)
    timeout = owned_process.capped(config.get('timeout_seconds'))
    deadline = None if timeout is None else time.time() + timeout
    rounds = []
    for index in range(count):
        work = out / ('work' if index == count-1 else 'work_round0')
        saved_round = out / f'round{index}/result.json'
        try:
            if saved_round.exists():
                row = read(saved_round)
                if file_record(row['scene']) != row['scene_file']:
                    raise ValueError(f'Verified Minimum Mode round {index} scene changed')
            else:
                row = run_round(config, context, work, index, rounds[-1] if rounds else None, deadline)
        except BaseException as error:
            write(out / f'round{index}/failure.json', dict(round=index, error=str(error)))
            raise
        rounds.append(row)

    final = rounds[-1]
    result = dict(mode='minimum', model=config['model'], reasoning_effort=config['reasoning_effort'],
                  scene=final['scene'], scene_file=final['scene_file'], starter_scene=str(starter),
                  verification=final['verification'],
                  usage=final['usage'] if count == 1 else _usage([Path(r['trace']) for r in rounds]),
                  rounds=rounds, seconds=time.monotonic()-started,
                  trace=final['trace'], report=final['report'], accepted=False, formal_acceptance=False,
                  source_fidelity='unaccepted')
    write(result_path, result)
    return result
