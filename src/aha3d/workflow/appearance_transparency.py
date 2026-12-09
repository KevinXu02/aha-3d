"""Transparency sub-stage of the fixed appearance loop (config `transparency`).

Glass, mirrors, sheer fabric and window views, on the joint winner after the program joint fit:
1. survey (Blender, `appearance/appearance_transparency_blender.py`): every visible (root, material)
   surface with its pixels, photo bounds, share in the photo's glass/mirror segmentation, shader;
2. candidates (program): surfaces in that segmentation, with see-through shaders, or with glass /
   mirror / curtain / window words in their names;
3. one model decision (fixed loop): the class of each candidate;
4. presets per class (changes on view paths only: camera rays and what they pass through, so the
   room's light transport stays as fitted and the region score sees the whole effect), each tried
   alone on the joint winner, only in the surface's region, scored on
   the surface's own pixels (round 1: glass, mirrors, window views; round 2: fabric, on top of the
   round-1 choices). A preset replaces the surface as it is only when its own-pixel LPIPS is lower
   by LPIPS_GAIN and its CLIP cosine drops by at most CLIP_LOSS;
5. the chosen presets are applied as one recipe: candidate `transparency_1`.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from aha3d.io import digest, read, signature, write

CLASSES = ('clear_glass', 'frosted_glass', 'tinted_glass', 'sheer_fabric', 'mirror', 'window_view', 'opaque')
ROUND = dict(clear_glass=1, frosted_glass=1, tinted_glass=1, mirror=1, window_view=1, sheer_fabric=2)
WORDS = re.compile(r'glass|glaz|mirror|window|curtain|sheer|voile|tulle|drape|blind|exterior|scenery|outdoor|translucent|frost', re.I)
OBJECT_WORDS = re.compile(r'glass|glaz|mirror|curtain|sheer|voile|tulle|drape|blind|\bpanes?\b|exterior|scenery|outdoor', re.I)
PARTS = re.compile(r'frame|mullion|sill|rail|rod|trim|joinery|molding|moulding|handle|knob|rim|border|paint|plaster', re.I)
MAX_CANDIDATES = 12
MIN_PIXELS = 150      # visible pixels in the 512-wide surface map
MIN_SEGMENT = .3      # share of the surface's pixels inside the photo's glass/mirror segmentation
MARGIN = 8
LPIPS_GAIN = .005
CLIP_LOSS = .01
POLICY = 'surface_alone_own_pixels_square_padded'
GRAY = 128


# ---------- candidates and presets ----------
def candidates(survey):
    """Surfaces worth classifying, most evident first: [{id, root, material, objects, pixels, bbox_px, why, shader}]."""
    found = []
    for surface in survey['surfaces']:
        if not surface['material'] or surface['pixels'] < MIN_PIXELS:
            continue
        shader, why = surface['shader'], []
        see_through = (shader.get('transmission') or 0) > 0 or (shader.get('alpha') if shader.get('alpha') is not None else 1) < 1
        if PARTS.search(surface['material']) and not see_through:
            continue  # frames, trim and walls around glass are never see-through
        if surface['glass'] >= MIN_SEGMENT:
            why.append('photo glass segmentation %d%%' % round(100 * surface['glass']))
        if surface['mirror'] >= MIN_SEGMENT:
            why.append('photo mirror segmentation %d%%' % round(100 * surface['mirror']))
        if see_through:
            why.append('see-through shader')
        if WORDS.search(surface['material']) or OBJECT_WORDS.search(' '.join(surface['objects'])):
            why.append('name')
        if why:
            found.append(dict(surface, why=why, rank=(len(why) > 1 or 'name' not in why, surface['pixels'])))
    found.sort(key=lambda s: s.pop('rank'), reverse=True)
    return [dict(s, id='s%d' % (i + 1)) for i, s in enumerate(found[:MAX_CANDIDATES])]


def glass(roughness, color):
    return dict(transmission=1., thin_wall=True, ior=1.45, roughness=roughness, color=color, view_only=True)


def presets(surface, answer, image):
    """[(name, ops)] tried for one classified surface; [] keeps it."""
    cls = answer['class']
    target = dict(objects=[surface['root']], source_material=surface['material'])
    emissive = (surface['shader'].get('emission_strength') or 0) > 0
    current = surface['shader'].get('color') or [.9, .9, .9]
    tint = answer.get('tint') or current
    settings = dict(
        clear_glass=[('clear', glass(.02, [.95] * 3)), ('clear_soft', glass(.08, [.9] * 3))],
        frosted_glass=[('frosted_25', glass(.25, [.95] * 3)), ('frosted_45', glass(.45, [.95] * 3))],
        tinted_glass=[('tinted', glass(.05, tint)), ('tinted_dark', glass(.05, [round(.7 * c, 4) for c in tint]))],
        sheer_fabric=[('cover_%d' % round(100 * c), dict(coverage=c, translucency=.5, view_only=True)) for c in (.3, .5, .7)],
        mirror=[('mirror', dict(metallic=1., roughness=.02, transmission=0., color=[.9] * 3, view_only=True)),
                ('mirror_soft', dict(metallic=1., roughness=.08, transmission=0., color=[.85] * 3, view_only=True))]).get(cls)
    if cls == 'window_view':
        return [('photo_view', [dict(target, exterior_view=dict(mode='surface', image=image),
                                     reason='transparency: surface is the outdoor view; show the photo')])]
    if not settings:
        return []
    result = []
    for name, parameters in settings:
        if emissive and cls != 'sheer_fabric':
            parameters = dict(parameters, hide_emission_from_camera=True)
        ops = []
        if cls in ('clear_glass', 'frosted_glass', 'tinted_glass') and answer.get('outdoor'):
            # The exterior plane matches the original slots, so it comes before the parameter copy.
            ops.append(dict(target, exterior_view=dict(mode='behind', image=image),
                            reason='transparency: outdoor view behind the glass from the photo'))
        ops.append(dict(target, parameters=parameters, reason='transparency preset %s for %s' % (name, cls)))
        result.append((name, ops))
    return result


def validate_classes(value, ids):
    if not isinstance(value, dict) or set(value) != set(ids):
        raise ValueError('classes_json must name every surface: %s' % sorted(ids))
    for key, item in value.items():
        if not isinstance(item, dict) or item.get('class') not in CLASSES or set(item) - {'class', 'outdoor', 'tint', 'reason'}:
            raise ValueError('%s: class must be one of %s' % (key, CLASSES))
        if 'outdoor' in item and type(item['outdoor']) is not bool:
            raise ValueError('%s: outdoor must be true or false' % key)
        tint = item.get('tint')
        if tint is not None and (not isinstance(tint, list) or len(tint) != 3 or
                                 any(type(v) not in (int, float) or not 0 <= v <= 1 for v in tint)):
            raise ValueError('%s: tint must be three linear RGB values in [0,1]' % key)
    return value


# ---------- scoring ----------
def expand(box, margin, size):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    return [max(0, x0 - margin), max(0, y0 - margin), min(size[0], x1 + margin), min(size[1], y1 + margin)]


def own_mask(surface_map, surface, box, size):
    """Top-left boolean mask of the surface's first-hit pixels inside box, at full resolution."""
    from aha3d.appearance.texture_guards import resample
    keys = [json.loads(k) for k in surface_map['keys']]
    wanted = [i for i, (root, _, material) in enumerate(keys) if root == surface['root'] and material == surface['material']]
    full = resample(np.isin(surface_map['ids'], wanted), size)
    x0, y0, x1, y1 = box
    return full[y0:y1, x0:x1]


def masked(image, mask):
    from PIL import Image
    array = np.asarray(image.convert('RGB')).copy()
    array[~mask] = GRAY
    return Image.fromarray(array)


def square(image):
    from PIL import Image
    side = max(image.size)
    canvas = Image.new('RGB', (side, side), (GRAY,) * 3)
    canvas.paste(image, ((side - image.size[0]) // 2, (side - image.size[1]) // 2))
    return canvas


def inner(image, box, render_box):
    return image.crop((box[0] - render_box[0], box[1] - render_box[1], box[2] - render_box[0], box[3] - render_box[1]))


def evaluate(packet, out, runtime):
    """Own-pixel CLIP cosine and LPIPS of every variant of every tried surface (installed scorer)."""
    import os
    from PIL import Image
    from aha3d.appearance import scoring
    from aha3d.workflow.appearance_metrics import cache_environment
    if packet.get('policy') != POLICY:
        raise ValueError('Unsupported transparency scoring policy')
    os.environ.update(cache_environment(runtime))
    data = np.load(packet['surface_map'], allow_pickle=True)
    surface_map = dict(ids=data['ids'], keys=list(data['keys']))
    source = Image.open(packet['source']).convert('RGB')
    rows = {}
    for cid, item in packet['surfaces'].items():
        box, render_box = item['region'], item['render_region']
        mask = own_mask(surface_map, item, box, source.size)
        if mask.sum() < 64:
            rows[cid] = dict(available=False, reason='fewer than 64 visible pixels')
            continue
        photo = masked(source.crop(box), mask)
        result = dict(available=True, own_pixels=int(mask.sum()), variants={})
        for name, path in item['variants'].items():
            with Image.open(path) as rendered:
                crop = inner(rendered.convert('RGB'), box, render_box)
            if crop.size != photo.size:
                raise ValueError('Trial render size mismatch for %s/%s' % (cid, name))
            crop = masked(crop, mask)
            result['variants'][name] = dict(clip_cosine=float(scoring.clip_similarity(square(photo), square(crop))),
                                            lpips=float(scoring.lpips_distance(photo, crop)) if min(photo.size) >= 32 else None)
        rows[cid] = result
    write(out, dict(schema_version=1, packet=packet, packet_sha256=signature(packet), scorer=scoring.SCORER,
                    policy=POLICY, values=rows, directions=dict(clip_cosine='higher better', lpips='lower better')))


def choose(scores):
    """'keep' or the preset with the lowest own-pixel LPIPS whose CLIP cosine drops at most CLIP_LOSS,
    when that LPIPS is lower than keep's by LPIPS_GAIN (CLIP cosine alone when LPIPS is unavailable)."""
    keep = scores['keep']
    use_lpips = keep['lpips'] is not None
    best, best_value = 'keep', keep['lpips'] if use_lpips else -keep['clip_cosine']
    for name, value in scores.items():
        if name == 'keep' or value['clip_cosine'] < keep['clip_cosine'] - CLIP_LOSS:
            continue
        candidate = value['lpips'] if use_lpips else -value['clip_cosine']
        if candidate is not None and candidate < best_value:
            best, best_value = name, candidate
    gain = (keep['lpips'] if use_lpips else -keep['clip_cosine']) - best_value
    return best if best != 'keep' and gain >= LPIPS_GAIN else 'keep'


# ---------- program steps ----------
def _blender(root, config, state, name, spec_path, flag, scene):
    from aha3d.workflow import appearance_refinement as base
    return base._backend(root, config, state, name, 'appearance_transparency_blender', scene, [flag, spec_path])


def survey(root, config, state, start):
    from PIL import Image
    from aha3d.workflow.appearance_refinement import texture_guard_settings
    folder = Path(config['work_dir']) / 'transparency'
    folder.mkdir(parents=True, exist_ok=True)
    scene = state['candidates'][start]['item']['scene']
    with Image.open(config['source_image']) as image:
        size = list(image.size)
    masks = Path(config['source_image']).parent / 'reference_01' / 'masks' / 'masks.npz'
    spec = dict(schema_version=1, source_scene=scene, size=size, class_masks=str(masks) if masks.is_file() else None)
    path = folder / 'survey_spec.json'
    if path.exists() and read(path) != spec:
        raise ValueError('Transparency survey spec changed')
    write(path, spec)
    out = _blender(root, config, state, 'transparency_survey', path, '--survey', scene)
    result = read(out / 'survey.json')
    return dict(result, candidates=candidates(result), segmentation_file=spec['class_masks'])


def fit(image, width, height):
    """Resize within width x height, keeping the aspect ratio."""
    scale = min(width / image.size[0], height / image.size[1])
    return image.resize((max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale))))


def sheet(source, render, surfaces, path):
    """Per candidate: label | photo crop | current render crop (same bounds)."""
    from PIL import Image, ImageDraw
    photo, current = Image.open(source).convert('RGB'), Image.open(render).convert('RGB')
    rows, height = [], 150
    for surface in surfaces:
        box = expand(surface['bbox_px'], MARGIN, photo.size)
        tiles = [fit(image.crop(box), 420, height) for image in (photo, current)]
        row = Image.new('RGB', (130 + sum(t.size[0] + 8 for t in tiles), height + 8), 'white')
        draw = ImageDraw.Draw(row)
        draw.text((6, 6), surface['id'], fill='black')
        draw.text((6, 26), 'photo | render', fill='black')
        x = 130
        for tile in tiles:
            row.paste(tile, (x, 4))
            x += tile.size[0] + 8
        rows.append(row)
    canvas = Image.new('RGB', (max(r.size[0] for r in rows), sum(r.size[1] for r in rows)), 'white')
    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.size[1]
    canvas.save(path)
    return str(path)


def trial_round(root, config, state, start, number, surfaces, classes, applied, surface_map):
    """Try every preset of `surfaces` alone (on `start` with the `applied` ops), score, choose."""
    from PIL import Image
    folder = Path(config['work_dir']) / 'transparency' / ('round_%d' % number)
    folder.mkdir(parents=True, exist_ok=True)
    scene = state['candidates'][start]['item']['scene']
    with Image.open(config['source_image']) as image:
        size = image.size
    tried, options = [], {}
    for surface in surfaces:
        variants = presets(surface, classes[surface['id']], config['source_image'])
        if not variants:
            continue
        options[surface['id']] = dict(variants)
        tried.append(dict(id=surface['id'], objects=[surface['root']], material=surface['material'],
                          render_region=expand(surface['bbox_px'], MARGIN, size),
                          presets=[dict(name=name, ops=ops) for name, ops in variants]))
    if not tried:
        return {}, {}
    spec = dict(schema_version=1, source_scene=scene, apply=applied, candidates=tried)
    path = folder / 'trials_spec.json'
    if path.exists() and read(path) != spec:
        raise ValueError('Transparency trial spec changed: round %d' % number)
    write(path, spec)
    out = _blender(root, config, state, 'transparency_trials_%d' % number, path, '--trials', scene)
    report = read(out / 'trials.json')
    by_id = {s['id']: s for s in surfaces}
    packet = dict(policy=POLICY, source=config['source_image'], surface_map=surface_map, surfaces={
        t['id']: dict(root=by_id[t['id']]['root'], material=by_id[t['id']]['material'],
                      region=[int(round(v)) for v in expand(by_id[t['id']]['bbox_px'], 0, size)], render_region=t['render_region'],
                      variants=dict(keep=report['candidates'][t['id']]['keep'],
                                    **{n: v['image'] for n, v in report['candidates'][t['id']]['presets'].items()}))
        for t in tried})
    scores = score(root, config, folder, packet)
    chosen, ops = {}, []
    for cid, value in scores['values'].items():
        pick = choose(value['variants']) if value.get('available') else 'keep'
        chosen[cid] = dict(choice=pick, failed=report['candidates'][cid]['failed'],
                           scores={n: [round(v['clip_cosine'], 4), None if v['lpips'] is None else round(v['lpips'], 4)]
                                   for n, v in value.get('variants', {}).items()})
        if pick != 'keep':
            ops += options[cid][pick]
    return chosen, dict(ops=ops, packet=packet, trials=str(out / 'trials.json'))


def score(root, config, folder, packet):
    from aha3d.core import process as shared
    packet_path, scores_path, runtime = folder / 'packet.json', folder / 'scores.json', config['appearance_metrics']
    write(packet_path, packet)
    write(folder / 'runtime.json', runtime)
    if not scores_path.exists():
        env = {'PYTHONPATH': str(Path(root) / 'src')}
        for key in ('HF_HOME', 'TORCH_HOME'):
            if runtime.get(key):
                env[key] = runtime[key]
        command = [runtime['python'], '-m', 'aha3d.workflow.appearance_transparency', '--packet', str(packet_path),
                   '--runtime', str(folder / 'runtime.json'), '--out', str(scores_path)]
        from aha3d.runtime import gpu_choices, gpu_env, gpu_slot
        with gpu_slot(config.get('gpu_lock'), gpu_choices(config['runtime'])) as gpu:
            shared.execute_process(command, folder / 'scores.log', cwd=root, timeout=3600, env=env | gpu_env(gpu))
    scores = read(scores_path)
    if scores['packet'] != packet:
        raise ValueError('Cached transparency scores do not match their packet')
    return scores


def apply(root, config, state, start, ops, name='transparency_1'):
    """Apply the chosen presets to `start` as one recipe and register the candidate."""
    from aha3d.appearance.appearance import validate_recipe
    from aha3d.workflow import appearance_refinement as base
    from aha3d.workflow import appearance_selection as selection
    directory = Path(config['work_dir']) / 'recipes'
    directory.mkdir(parents=True, exist_ok=True)
    scene = state['candidates'][start]['item']['scene']
    observations = directory / (name + '_observations.json')
    write(observations, dict(source=start, operations=ops, note='program presets chosen by own-pixel scores'))
    recipe = validate_recipe(dict(
        schema_version=1, enabled=True, source_scene=scene, source_image=config['source_image'], observations=str(observations),
        preserve_lighting=True, materials=ops, light_groups=[], diagnostics=[],
        budget=dict(authorization='Optional transparency sub-stage (config transparency) authorized for this run',
                    history='Program step after the joint fit: classified surfaces, presets chosen by own-pixel scores',
                    prior_attempts=0, pass_index=1, additional_passes=1)))
    path = directory / (name + '.json')
    if path.exists() and read(path) != recipe:
        raise ValueError('Immutable recipe changed: ' + name)
    write(path, recipe)
    out = base._backend(root, config, state, name, 'appearance_blender', scene, ['--spec', path])
    report = read(out / 'appearance.json')
    proof = report.get('material_only_invariance') or {}
    if not proof.get('verified') or len({proof.get(k) for k in ('before_sha256', 'after_sha256', 'reopened_sha256')}) != 1:
        raise ValueError('Transparency apply did not prove material_only_invariance')
    item = dict(scene=str(out / 'scene.blend'), render=str(out / 'render.png'), report=str(out / 'appearance.json'), recipe=str(path))
    source = state['candidates'][start]
    selection.remember(state, name, item, source['texture_id'], source['lighting_id'])
    return item, report.get('exterior_layers', [])


def trial_sheets(packet, chosen, folder):
    """Per tried surface one row: photo | keep | each preset (chosen one marked)."""
    from PIL import Image, ImageDraw
    source = Image.open(packet['source']).convert('RGB')
    paths = []
    for cid, item in packet['surfaces'].items():
        box, render_box = item['region'], item['render_region']
        tiles = [('photo', source.crop(box))]
        for name, path in item['variants'].items():
            with Image.open(path) as rendered:
                tiles.append((name, inner(rendered.convert('RGB'), box, render_box)))
        height = 200
        tiles = [(n, fit(t, 360, height)) for n, t in tiles]
        row = Image.new('RGB', (sum(t.size[0] + 8 for _, t in tiles) + 8, height + 44), 'white')
        draw, x = ImageDraw.Draw(row), 8
        for name, tile in tiles:
            row.paste(tile, (x, 40))
            value = chosen[cid]['scores'].get(name)
            mark = ' *' if name == chosen[cid]['choice'] else ''
            draw.text((x, 4), name + mark, fill='black')
            if value:
                draw.text((x, 20), 'clip %.3f lpips %s' % (value[0], '-' if value[1] is None else '%.3f' % value[1]), fill='black')
            x += tile.size[0] + 8
        path = Path(folder) / ('trial_%s.png' % cid)
        row.save(path)
        paths.append(str(path))
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--packet', required=True)
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    evaluate(read(args.packet), Path(args.out), read(args.runtime))
