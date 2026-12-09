"""Per-object texture ablation scores (fixed appearance loop, config `texture_ablation`).

Each object (top-level root) that a texture candidate changed is rendered alone on the stage
input, only in its region (`appearance/appearance_ablation_blender.py`), and scored on its own
visible pixels: the photo crop and both render crops are set to gray outside the object's
pixels (root map of the stage input) and padded to a square before CLIP, so CLIP sees the
whole object and no neighbour; LPIPS uses the masked crop. A root's score therefore depends
only on its own texture change.
"""
import argparse
from pathlib import Path

import numpy as np

from aha3d.io import digest, read, signature, write

POLICY = 'object_alone_own_pixels_square_padded'
GRAY = 128
MARGIN = 8           # px rendered around each region (denoiser context), cropped before scoring
MIN_OWN_PIXELS = 64  # fewer visible pixels of the object: no score
ROWS_PER_SHEET = 8


def expand(box, margin, size):
    x0, y0, x1, y1 = box
    return [max(0, x0 - margin), max(0, y0 - margin), min(size[0], x1 + margin), min(size[1], y1 + margin)]


def own_mask(root_map, root, box, size):
    """Top-left boolean mask of the root's visible pixels inside box, at full resolution."""
    from aha3d.appearance.texture_guards import resample
    names = [str(n) for n in root_map['names']]
    if root not in names:
        return None
    full = resample(root_map['ids'] == names.index(root), size)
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
    """The scored region of a render that was made with a margin."""
    return image.crop((box[0] - render_box[0], box[1] - render_box[1], box[2] - render_box[0], box[3] - render_box[1]))


def evaluate(packet, out, runtime):
    """Score every rendered root of one ablation packet with the installed scorer models."""
    import os
    from PIL import Image
    from aha3d.appearance import scoring
    from aha3d.workflow.appearance_metrics import cache_environment
    if packet.get('policy') != POLICY:
        raise ValueError('Unsupported ablation scoring policy')
    os.environ.update(cache_environment(runtime))
    data = np.load(packet['root_map'], allow_pickle=True)
    root_map = dict(ids=data['ids'], names=list(data['names']))
    source = Image.open(packet['source']).convert('RGB')
    size = source.size
    rows = {}
    for root, item in packet['roots'].items():
        if item.get('status') != 'rendered':
            rows[root] = dict(available=False, reason=item.get('status'))
            continue
        box, render_box = item['region'], item['render_region']
        mask = own_mask(root_map, root, box, size)
        if mask is None or mask.sum() < MIN_OWN_PIXELS:
            rows[root] = dict(available=False, reason='fewer than %d visible pixels of the object' % MIN_OWN_PIXELS, region=box)
            continue
        photo = masked(source.crop(box), mask)
        result = dict(available=True, region=box, own_pixels=int(mask.sum()), own_fraction=float(mask.mean()))
        for key in ('before', 'after'):
            with Image.open(item[key]) as rendered:
                crop = inner(rendered.convert('RGB'), box, render_box)
            if crop.size != photo.size:
                raise ValueError('Ablation render size mismatch for %s: %s vs %s' % (root, crop.size, photo.size))
            crop = masked(crop, mask)
            result[key] = dict(clip_cosine=float(scoring.clip_similarity(square(photo), square(crop))),
                               lpips=float(scoring.lpips_distance(photo, crop)) if min(photo.size) >= 32 else None)
        rows[root] = result
    write(out, dict(schema_version=1, packet=packet, packet_sha256=signature(packet), scorer=scoring.SCORER,
                    policy=POLICY, values=rows, directions=dict(clip_cosine='higher better', lpips='lower better')))


def summary(scores):
    """{root: {before: [clip, lpips], after: [clip, lpips]}} for the decision request."""
    def pair(value):
        return [round(value['clip_cosine'], 4), None if value['lpips'] is None else round(value['lpips'], 4)]
    return {root: dict(before=pair(value['before']), after=pair(value['after']))
            for root, value in sorted(scores['values'].items()) if value.get('available')}


def sheets(packet, scores, folder):
    """Contact sheets: per scored root one row photo | before | after (unmasked crops)."""
    from PIL import Image, ImageDraw
    source = Image.open(packet['source']).convert('RGB')
    roots = [root for root, value in sorted(scores['values'].items()) if value.get('available')]
    paths, height = [], 140
    for start in range(0, len(roots), ROWS_PER_SHEET):
        rows = []
        for root in roots[start:start + ROWS_PER_SHEET]:
            item = packet['roots'][root]
            box, render_box = item['region'], item['render_region']
            tiles = [source.crop(box)]
            for key in ('before', 'after'):
                with Image.open(item[key]) as rendered:
                    tiles.append(inner(rendered.convert('RGB'), box, render_box))
            scale = min(height / tiles[0].height, 720 / tiles[0].width)
            tiles = [t.resize((max(1, round(t.width * scale)), max(1, round(t.height * scale)))) for t in tiles]
            row = Image.new('RGB', (sum(t.size[0] for t in tiles) + 220 + 16, height + 8), 'white')
            draw = ImageDraw.Draw(row)
            draw.text((6, 6), root, fill='black')
            for label, key in (('before', 'before'), ('after', 'after')):
                value = scores['values'][root][key]
                draw.text((6, 26 + 20 * (key == 'after')), '%s clip %.3f lpips %s' % (
                    label, value['clip_cosine'], '-' if value['lpips'] is None else '%.3f' % value['lpips']), fill='black')
            x = 220
            for tile in tiles:
                row.paste(tile, (x, 4))
                x += tile.size[0] + 8
            rows.append(row)
        sheet = Image.new('RGB', (max(r.size[0] for r in rows), sum(r.size[1] for r in rows)), 'white')
        y = 0
        for row in rows:
            sheet.paste(row, (0, y))
            y += row.size[1]
        path = Path(folder) / ('ablation_sheet_%02d.png' % (start // ROWS_PER_SHEET))
        sheet.save(path)
        paths.append(str(path))
    return paths


def ablate(root, config, state, candidate, start):
    """Render each root alone with `candidate`'s surfaces on the stage input `start`, score it,
    and draw the contact sheets; returns the summary, sheets and file paths."""
    from PIL import Image
    from aha3d.core import process as shared
    from aha3d.workflow import appearance_refinement as base
    from aha3d.workflow.appearance_metrics import crop_regions
    with Image.open(config['source_image']) as image:
        size = image.size
    regions = crop_regions(base.read_inventory(state['baseline']['inventory'], ('objects',)), size)
    roots = sorted(r for r in regions if r != '__full__')
    folder = Path(config['work_dir']) / 'ablation' / candidate
    folder.mkdir(parents=True, exist_ok=True)
    scene, start_scene = (state['candidates'][n]['item']['scene'] for n in (candidate, start))
    render_regions = {r: expand(regions[r], MARGIN, size) for r in roots if regions[r]}
    spec = dict(schema_version=1, source_scene=start_scene, candidate=dict(name=candidate, scene=scene, sha256=digest(scene)),
                roots=roots, regions=render_regions)
    path = folder / 'spec.json'
    if path.exists() and read(path) != spec:
        raise ValueError('Ablation spec changed: ' + candidate)
    write(path, spec)
    out = base._backend(root, config, state, 'ablation_' + candidate, 'appearance_ablation_blender', start_scene, ['--spec', path])
    report = read(out / 'ablation.json')
    packet = dict(policy=POLICY, source=config['source_image'], root_map=report['root_map'],
                  roots={r: dict(region=regions.get(r), render_region=render_regions.get(r), status=e['status'],
                                 before=e.get('before'), after=e.get('after')) for r, e in report['roots'].items()})
    packet_path, scores_path, runtime = folder / 'packet.json', folder / 'scores.json', config['appearance_metrics']
    write(packet_path, packet)
    write(folder / 'runtime.json', runtime)
    if not scores_path.exists():
        env = {'PYTHONPATH': str(Path(root) / 'src')}
        for key in ('HF_HOME', 'TORCH_HOME'):
            if runtime.get(key):
                env[key] = runtime[key]
        command = [runtime['python'], '-m', 'aha3d.workflow.appearance_ablation', '--packet', str(packet_path),
                   '--runtime', str(folder / 'runtime.json'), '--out', str(scores_path)]
        from aha3d.runtime import gpu_choices, gpu_env, gpu_slot
        with gpu_slot(config.get('gpu_lock'), gpu_choices(config['runtime'])) as gpu:
            shared.execute_process(command, folder / 'scores.log', cwd=root, timeout=3600, env=env | gpu_env(gpu))
    scores = read(scores_path)
    if scores['packet'] != packet:
        raise ValueError('Cached ablation scores do not match their packet')
    unchanged = sorted(r for r, e in report['roots'].items() if e['status'] == 'unchanged by the candidate')
    return dict(candidate=candidate, incumbent=start, scores=summary(scores), unchanged=unchanged,
                sheets=sheets(packet, scores, folder), scores_path=str(scores_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--packet', required=True)
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    evaluate(read(args.packet), Path(args.out), read(args.runtime))
