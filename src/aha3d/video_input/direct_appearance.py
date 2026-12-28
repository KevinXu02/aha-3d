"""One native Blender authoring session followed by optional selective photometric fitting."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from PIL import Image

from aha3d import plugins, runtime
from aha3d.video_input import reconstruction_scripts as scripts
from aha3d.core.token_usage import run_usage
from aha3d.engine.decision import events, turn_usage
from aha3d.io import file_record, read, write, write_frozen


def _headless_env(gpu):
    return dict(os.environ, **runtime.gpu_env(gpu), SDL_AUDIODRIVER='dummy')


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
    guides = plugins.plugin_guides(config, 'appearance')
    assets = ('Use only explicitly enabled local plugin tools and catalogs for external assets. No other external assets'
              if guides else 'No external assets')
    prompt = f"""Finish the appearance of the supplied editable Blender room using the original photographs.
Open {config['source_scene']} in background Blender as a read-only source. Save a distinct, fully packed authored.blend in your current directory.
Frames with native photo paths and timeline_frame values: {config['frames']}
Calibrated cameras: {config['cameras']}
Use {shlex.quote(str(rt['blender']))} -b -noaudio -t {runtime.threads(rt)} and {python}. Add {scripts.ROOT / 'src'} to Blender sys.path. Keep all work here.
Preserve all geometry, stable object names, transforms, visibility, camera calibration, resolution and timing.
Only edit materials, UVs, lighting, World and color management. Use one physical lighting setup for all views.
For mesh traversal use if obj.type != "MESH": continue
Build source-matched textures from high-resolution photo crops, rectification and procedural shaders. Pay attention to distinctive patterns, grain direction, reflections and daylight.
Do not project whole photographs onto the room, composite source pixels into renders, or use camera-dependent cheats.
Inspect paired source and rendered views at different angles including close-ups and wide shots. Iterate on visible defects.
Wait for preview scripts to exit successfully and confirm the image files exist before viewing them.
Use roughly {config['review_views']} representative views for review. Small preview renders are fine. Reopen the packed file, check the result and report limitations.
Helper config: context.json. Specs: {scripts.ROOT / 'docs/minimum_tools/appearance_and_scoring.md'} (use context.json here).
Host or Blender: from aha3d.video_input.survey import Survey, mirror_quadrant
Host or Blender (repeating photo textures): from aha3d.appearance.tile_frame import even_light, erode, max_rectangle, seamless_tile
For repeating fabric, wood, plaster or stone tiles, normalize the uint8 RGB crop from Survey.rectify() to floats in [0, 1] before masking and tiling. Use a matching boolean surface mask (region).
import numpy as np
rgb = crop.astype(np.float32) / 255
mask = erode(even_light(rgb, region), 3)
rect = max_rectangle(mask)
# Choose another crop if rect is None or too small.
r0, c0, r1, c1 = rect
tile, info = seamless_tile(rgb[r0:r1, c0:c1])
Preserve grain direction and physical repeat scale, and inspect a 2x2 tiled proof plus a close-up render at target UV scale. Reserve mirror_quadrant for deliberately symmetric motifs such as rugs.
s = Survey.open("context.json")  # best_views, rectify
Blender: `from aha3d.video_input import direct_joint_blender`. Reuse direct_joint_blender.preview_pairs(scene, [s.frames[i] for i in slots], out) and direct_joint_blender.verify(scene, s.frames, original) with original = direct_joint_blender.geometry(scene, s.frames) before edits.
Use aha3d.procedural.floor_measure for grain, window_screens for panes and aha3d.video_input.score_views.score with device="auto" for RGB on the host so it uses the reserved GPU when available. Host handles final review and optional selective_fit.
List: {helper} list --library {shlex.quote(str(library))} --query 'texture crop rectify delight'
Run: {helper} run --python {python} --script SCRIPT_PATH --spec SPEC.json --out NEW_DIR
For Blender helpers replace --python and its value with --blender {shlex.quote(str(rt['blender']))} --scene SCENE.
Treat library code as read-only. Inspect a matching helper's source before running it. Write results only in your directory.
delight: {{"source":"crop.png","mask":"surface.png","render":"aligned.png"}} → texture.png. Mask and aligned render optional. Avoid double correction.
Treat camera white balance separately from lighting. Compare unclipped neutral surfaces in several matched views, preserving the photo's actual warmth.
If whites and grays share a cast across different lighting zones, first test one global scene.view_settings white balance
(use_white_balance, white_balance_temperature, white_balance_tint) and exposure. Check the same views again.
Prefer ordinary lamp colors (roughly 2700-3000 K warm, 3500-4500 K neutral, 5000-6500 K daylight).
Only introduce unusual green/magenta or saturated light when localized evidence supports it. Avoid baking global casts into albedo.
Report the chosen camera color settings. Never vary them by view.
Use independent lights for distinct daylight and fill regions when supported by photographs. Keep physical lights editable.
Use your own scripts for remaining work. {assets}, prior reconstructions, other agents, evaluation data, internet or content hashes.
"""
    if guides:
        prompt += guides + '\n'
    if task := config.get('task_instructions'):
        prompt += 'USER TASK:\n' + task + '\n'
    (out / 'prompt.txt').write_text(prompt)
    log = out / 'author.jsonl'
    service_tier = config.get('service_tier') or rt.get('service_tier')
    cmd = ['codex', 'exec', '--skip-git-repo-check', '--model', config['model'],
           '-c', 'model_reasoning_effort=' + json.dumps(config['reasoning_effort']),
           '-c', 'project_doc_max_bytes=0',
           *(['-c', 'service_tier="fast"'] if service_tier == 'fast' else []),
           # Match Geometry/Minimum/Prep: Codex workspace-write breaks headless Blender shutdown and /dev/nvidia* access.
           '--sandbox', 'danger-full-access', '--json',
           '--output-last-message', str(out / 'report.md'), '-']
    started = time.monotonic()
    with runtime.gpu_slot(config.get('gpu_lock'), runtime.gpu_choices(rt)) as gpu, log.open('w') as stream:
        # The author already holds this GPU for the session. Helpers must not reacquire its lock.
        helper_runtime = dict(rt) if gpu is None else dict(rt, gpus=[gpu], gpu=gpu)
        helper_runtime.pop('gpu_lock', None)
        write(work / 'context.json', dict(runtime=helper_runtime, frames=config['frames'], cameras=config['cameras'],
                                         **plugins.context_fields(config),
                                         gpu_lock=None, pi3x=config.get('pi3x'), reference=config.get('reference')))
        env = _headless_env(gpu)
        env.update(AHA3D_SCRIPT_LIBRARY=str(library), AHA3D_PYTHON=str(rt['python']), PYTHONPATH=str(scripts.ROOT / 'src'))
        subprocess.run(cmd, cwd=work, input=prompt, text=True, stdout=stream, env=env, check=True)
    result = dict(scene=str(scene), scene_file=file_record(scene), usage=turn_usage(events(log)),
                  seconds=time.monotonic() - started, trace=str(log))
    write(receipt, result)
    return result


def review_and_fit(config, data, out, authored_scene, *, source_scene=None, review_views=None, joint_fit=None):
    """Check the authored scene and optionally fit on separate training and validation views."""
    rt = config['runtime']
    review_views = review_views if review_views is not None else config.get('review_views', 6)
    joint_fit = joint_fit if joint_fit is not None else config.get('joint_fit', 'selective')
    if review_views < 1 or joint_fit not in ('off', 'selective'):
        raise ValueError('Use positive review_views and joint_fit selective or off')
    spec = out / 'review.json'
    n = len(data.frames)
    count = min(review_views, n)
    slots = [round((i + 0.5) * n / count - 0.5) for i in range(count)]
    percentage = max(1, min(100, 80000 // max(data.size)))
    if joint_fit == 'selective' and count >= 3:
        size = tuple(max(1, v * percentage // 100) for v in data.size)
        for i in slots:
            with Image.open(data.frames[i]['path']) as photo:
                photo.convert('RGB').resize(size, Image.Resampling.BOX).save(out / f'source_{i}.png')
    write(spec, dict(percentage=percentage, source=source_scene or authored_scene, authored=authored_scene,
                     frames=config['frames'], slots=slots, joint_fit=joint_fit))
    script = Path(__file__).with_name('direct_joint_blender.py')
    with runtime.gpu_slot(config.get('gpu_lock'), runtime.gpu_choices(rt)) as gpu, (out / 'review.log').open('w') as log:
        subprocess.run([rt['blender'], '-b', '-noaudio', '-t', str(runtime.threads(rt)),
                        '--python-exit-code', '1', '-P', str(script), '--', str(spec)],
                       stdout=log, stderr=subprocess.STDOUT, check=True, env=_headless_env(gpu))
    return read(out / 'review_result.json')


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
    started = time.monotonic()
    review = review_and_fit(config, data, out, authored['scene'], source_scene=config['source_scene'])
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
