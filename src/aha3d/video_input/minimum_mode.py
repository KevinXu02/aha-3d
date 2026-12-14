"""Calibrated starter scene and one autonomous reconstruction session."""
import json
import os
from pathlib import Path
from shlex import quote
import subprocess
import time

from aha3d import owned_process, runtime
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


def startup_prompt(context, out, instructions=None):
    root = Path(context['project_root'])
    docs = root / 'docs/minimum_tools'
    index = docs / 'INDEX.md'
    catalog = index.read_text().replace('](./', f']({docs}/')
    rt = context['runtime']
    library = context['reconstruction_script_library']
    python = quote(rt['python'])
    helper = f"PYTHONPATH={quote(str(root / 'src'))} {python} -m aha3d.video_input.reconstruction_scripts"
    return f"""Reconstruct the photographed room as an editable, physically lit Blender scene. Work in {out / 'work'}.
Open {context['starter_scene']} read-only. Save the final scene to {out / 'work/scene.blend'}.
Preserve the calibrated camera, resolution, timing and metric units. Use aha3d.blender.semantics.tag_root
for instance_id and semantic_class. Pack all external textures with bpy.ops.file.pack_all().
No linked libraries, whole-photo projections, composited source images or view-dependent cheats.
Compare multiple source and render pairs, refine visible defects and report limitations. Preserve all inputs.
Tool config = {out / 'context.json'}
Flat runtime = {out / 'runtime.json'}
Frames = {context['frames']}
Cameras = {context['cameras']}
Pi3X = {context.get('pi3x')}
Reference = {context.get('reference')}
<ROOT>={root}
<PYTHON>={rt['python']}
<BLENDER>={rt['blender']}
Built-ins = {root / 'tools/reconstruction_scripts'}/
AHA3D_SCRIPT_LIBRARY={library}
Search the 14 built-ins and shared helpers from other runs before writing scripts. Add --query 'keywords' to filter.
{helper} list --library {quote(library)}
{helper} run --python {python} --script {quote(str(root / 'tools/reconstruction_scripts/reference_views.py'))} --spec views.json --out views
Treat published code as read-only. Publish reusable improvements with --share "purpose and improvement".
Read a linked category only when needed. Catalog from {index}

{catalog}
{instructions or ''}"""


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
                   project_root=str(root), reconstruction_script_library=str(library),
                   gpu_lock=config.get('gpu_lock'), workbench_device=workbench,
                   starter_scene=str(starter), starter_camera=str(camera))
    for key in ('pi3x', 'reference'):
        if config.get(key):
            context[key] = str(Path(config[key]).resolve())
    write(out / 'context.json', context)
    write(out / 'runtime.json', rt)
    work = out / 'work'
    work.mkdir(exist_ok=True)
    prompt = startup_prompt(context, out, config.get('task_instructions'))
    (out / 'prompt.txt').write_text(prompt)
    log, report = out / 'trace.jsonl', out / 'report.md'
    cmd = ['codex', 'exec', '--skip-git-repo-check', '--model', config['model'],
           '-c', 'model_reasoning_effort=' + json.dumps(config['reasoning_effort']),
           '-c', 'project_doc_max_bytes=0', '--sandbox', 'danger-full-access', '--json',
           '--output-last-message', str(report), '-']
    env = dict(os.environ, AHA3D_SCRIPT_LIBRARY=str(library), PYTHONPATH=str(root / 'src'),
               AHA3D_PYTHON=rt['python'], AHA3D_BLENDER=rt['blender'])
    timeout = owned_process.capped(config.get('timeout_seconds'))
    if timeout is not None:
        env['AHA3D_DEADLINE_UNIX'] = str(time.time() + timeout)
    receipt = owned_process.run(cmd, log, cwd=work, env=env, timeout=timeout, prompt=prompt)
    if receipt['returncode']:
        raise RuntimeError(f"Minimum Mode agent exited with {receipt['returncode']}, see {log}")

    scene = work / 'scene.blend'
    verification = verify_scene(config, scene, camera, out)
    try:
        usage = run_usage([log])
    except (OSError, ValueError):
        usage = {}
    if not usage.get('calls'):
        usage = turn_usage(events(log))
    result = dict(mode='minimum', model=config['model'], reasoning_effort=config['reasoning_effort'],
                  scene=str(scene), scene_file=file_record(scene), starter_scene=str(starter),
                  verification=verification, usage=usage, seconds=time.monotonic() - started,
                  trace=str(log), report=str(report), accepted=False, formal_acceptance=False,
                  source_fidelity='unaccepted')
    write(result_path, result)
    return result
