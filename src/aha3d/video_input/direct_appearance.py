"""One native Blender authoring session followed by optional selective photometric fitting."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from PIL import Image

from aha3d import runtime
from aha3d.video_input import reconstruction_scripts as scripts
from aha3d.core.token_usage import run_usage
from aha3d.engine.decision import events, turn_usage
from aha3d.io import file_record, read, write, write_frozen


def author(config, out):
    work = out / 'author'
    work.mkdir(parents=True, exist_ok=True)
    receipt = out / 'author.json'
    if receipt.exists():
        saved = read(receipt)
        if file_record(saved['scene']) != saved['scene_file']:
            raise ValueError('Direct appearance scene changed')
        return saved
    rt = config['runtime']
    scene = work / 'authored.blend'
    library = Path(config.get('reconstruction_script_library', scripts.default_library(scripts.ROOT))).resolve()
    python = shlex.quote(str(rt['python']))
    helper = f"PYTHONPATH={shlex.quote(str(scripts.ROOT/'src'))} {python} -m aha3d.video_input.reconstruction_scripts"
    prompt = f"""Finish the appearance of the supplied editable Blender room using the original photographs.
Open {config['source_scene']} in background Blender as a read-only source. Save a distinct, fully packed authored.blend in your current directory.
Frames with native photo paths and timeline_frame values: {config['frames']}
Calibrated cameras: {config['cameras']}
Use {rt['blender']} -b -noaudio -t {runtime.threads(rt)} and {rt['python']}. Keep all work in this directory.
Preserve all geometry, stable object names, transforms, visibility, camera calibration, resolution and timing.
Only edit materials, UVs, lighting, World and color management. Use one physical lighting setup for all views.
Build source-matched textures from high-resolution photo crops, rectification and procedural shaders. Pay attention to distinctive patterns, grain direction, reflections and daylight.
Do not project whole photographs onto the room, composite source pixels into renders, or use camera-dependent cheats.
Inspect paired source and rendered views at different angles including close-ups and wide shots. Iterate on visible defects.
Use roughly {config['review_views']} representative views for review. Small preview renders are fine. Reopen the packed file, check the result and report limitations.
Use the project script library and supplied inputs. Search for reusable crop, rectification and appearance helpers before writing new ones.
List: {helper} list --library {shlex.quote(str(library))} --query 'texture crop rectify delight'
Run: {helper} run --python {python} --script SCRIPT_PATH --spec SPEC.json --out NEW_DIR
For Blender helpers replace --python and its value with --blender {shlex.quote(str(rt['blender']))} --scene SCENE.
Treat library code as read-only. Inspect a matching helper's source before running it. Write results only in your directory.
For wood or fabric crops with broad lighting gradients, use the built-in delight helper where appropriate.
Spec: {{"source":"crop.png","mask":"surface.png","render":"aligned.png"}}. Only source is required.
Optional white mask isolates the surface. Optional matching render enables the Full shading check.
Use texture.png from the output directory. Avoid double correction, preserve intentional patterns and report which crops were treated.
Treat camera white balance separately from lighting. Compare unclipped neutral surfaces in several matched views, preserving the photo's actual warmth.
If whites and grays share a cast across different lighting zones, first test one global scene.view_settings white balance
(use_white_balance, white_balance_temperature, white_balance_tint) and exposure. Check the same views again.
Prefer ordinary lamp colors (roughly 2700-3000 K warm, 3500-4500 K neutral, 5000-6500 K daylight).
Only introduce unusual green/magenta or saturated light when localized evidence supports it. Avoid baking global casts into albedo.
Report the chosen camera color settings. Never vary them by view.
Use independent lights for distinct daylight and fill regions when supported by photographs. Keep physical lights editable.
Use your own scripts for remaining work. No external assets, prior reconstructions, other agents, evaluation data, internet or content hashes.
"""
    (out / 'prompt.txt').write_text(prompt)
    log = out / 'author.jsonl'
    cmd = ['codex', 'exec', '--skip-git-repo-check', '--model', config['model'],
           '-c', 'model_reasoning_effort=' + json.dumps(config['reasoning_effort']),
           '-c', 'project_doc_max_bytes=0', '--sandbox', 'workspace-write', '--json',
           '--output-last-message', str(out / 'report.md'), '-']
    started = time.monotonic()
    with runtime.gpu_slot(config.get('gpu_lock'), runtime.gpu_choices(rt)) as gpu, log.open('w') as stream:
        env = dict(os.environ, **runtime.gpu_env(gpu))
        env.update(AHA3D_SCRIPT_LIBRARY=str(library), PYTHONPATH=str(scripts.ROOT / 'src'))
        subprocess.run(cmd, cwd=work, input=prompt, text=True, stdout=stream, env=env, check=True)
    result = dict(scene=str(scene), scene_file=file_record(scene), usage=turn_usage(events(log)),
                  seconds=time.monotonic() - started, trace=str(log))
    write(receipt, result)
    return result


def run(config, out, data):
    out = Path(out).resolve()
    write_frozen(out / 'direct_binding.json', dict(config=config, source=file_record(config['source_scene']),
                                                  inputs=data.binding))
    result_path = out / 'materials_result.json'
    if result_path.exists():
        saved = read(result_path)
        if file_record(saved['scene']) != saved['scene_file']:
            raise ValueError('Direct appearance output changed')
        return saved
    authored = author(config, out)
    rt = config['runtime']
    started = time.monotonic()
    spec = out / 'review.json'
    n = len(data.frames)
    count = min(config['review_views'], n)
    slots = [round((i + 0.5) * n / count - 0.5) for i in range(count)]
    percentage = max(1, min(100, 80000 // max(data.size)))
    if config['joint_fit'] == 'selective' and count >= 3:
        size = tuple(max(1, v * percentage // 100) for v in data.size)
        for i in slots:
            with Image.open(data.frames[i]['path']) as photo:
                photo.convert('RGB').resize(size, Image.Resampling.BOX).save(out / f'source_{i}.png')
    write(spec, dict(percentage=percentage, source=config['source_scene'], authored=authored['scene'], frames=config['frames'],
                     slots=slots, joint_fit=config['joint_fit']))
    script = Path(__file__).with_name('direct_joint_blender.py')
    with runtime.gpu_slot(config.get('gpu_lock'), runtime.gpu_choices(rt)) as gpu, (out / 'review.log').open('w') as log:
        subprocess.run([rt['blender'], '-b', '-noaudio', '-t', str(runtime.threads(rt)),
                        '--python-exit-code', '1', '-P', str(script), '--', str(spec)],
                       stdout=log, stderr=subprocess.STDOUT, check=True, env=dict(os.environ, **runtime.gpu_env(gpu)))
    review = read(out / 'review_result.json')
    usage = authored['usage']
    try:
        recorded = run_usage([authored['trace']])
        if recorded.get('calls'):
            usage = recorded
    except (OSError, ValueError):
        pass  # CLI totals remain available when a machine does not retain session logs.
    result = dict(mode='agent_direct', model=config['model'], reasoning_effort=config['reasoning_effort'],
                  appearance_method='agent_direct', scene=review['scene'], scene_file=file_record(review['scene']),
                  author=authored, usage=usage, joint_policy=config['joint_fit'], review=review,
                  review_seconds=time.monotonic() - started, accepted=False, formal_acceptance=False,
                  source_fidelity='unaccepted')
    write(result_path, result)
    return result
