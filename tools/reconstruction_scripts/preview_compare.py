"""Foreground comparison at frozen source cameras. The Blender entry measures the crop."""
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))

from aha3d.io import file_record, read, write


def _inspect(spec, folder):
    import bpy
    import numpy as np
    from aha3d.video_input import adaptive_blender, review_runner, scene_queries

    scene = bpy.context.scene
    frames = {}
    for view in spec['views']:
        k, pose = adaptive_blender.frame_camera(scene, spec['size'], view)
        boxes = {}
        if spec['roots']:
            parts = scene_queries.query(root_ids=spec['roots'], fields=['bounds'], limit=sys.maxsize)['objects']
            for root in spec['roots']:
                bounds = [p['bounds_world'] for p in parts if p['root_id'] == root and not p['hide_render']]
                if bounds:
                    lo, hi = np.asarray(bounds).transpose(1, 0, 2)
                    box, _ = review_runner.projected(dict(bbox_min=lo.min(0), bbox_max=hi.max(0)), k, pose, spec['size'])
                    boxes[root] = box
        slot = view['slot']
        frame = dict(boxes=boxes)
        if spec['xray']:
            edges, geometry = adaptive_blender.feature_edges(scene, set(spec['roots']))
            path = folder/f'edges_{slot}.npz'
            np.savez_compressed(path, edges=edges)
            frame.update(edges=str(path), geometry=geometry)
        frames[str(slot)] = frame
    dependencies = {}
    for raw in bpy.utils.blend_paths(absolute=True, packed=False):
        if raw:
            path = Path(raw).resolve()
            dependencies[str(path)] = file_record(path) if path.is_file() else None
    write(folder/'geometry.json', dict(frames=frames, dependencies=dependencies))


def _slots(spec, data):
    from aha3d.video_input.adaptive_tools import selected_slots
    if 'slots' in spec:
        return selected_slots(data, spec['slots'])
    # The host writes this compact source/ranked index alongside each controller.
    coverage = spec.get('coverage')
    if not coverage:
        for parent in Path(spec['config']).resolve().parents:
            index = parent/'source_inventory/coverage.json'
            if index.is_file():
                coverage = index
                break
    by_root = {i: [] for i in spec['roots']}
    if coverage:
        for row in read(coverage)['objects']:
            for root in by_root.keys() & set(row['model_root_ids']):
                by_root[root].extend(s for s in row['source_slots'] if type(s) is int and 0 <= s < len(data.frames))
    slots = [v[0] for v in by_root.values() if v] + [s for v in by_root.values() for s in v]
    return selected_slots(data, list(dict.fromkeys(slots or range(len(data.frames))))[:4])


def _scene(config, data, scene, roots, slots, folder, xray, baseline=None):
    from aha3d.video_input import adaptive_tools as atomic
    from aha3d.video_input.geometry_review import process

    folder.mkdir()
    runtime = config['runtime']
    views = atomic.views(data, slots)
    request = folder/'views.json'
    write(request, dict(roots=roots, views=views, size=data.size, xray=xray))
    process([runtime['blender'], '-b', scene, '-t', str(runtime.get('threads', 4)), '--disable-autoexec',
             '--python-exit-code', '1', '-P', __file__, '--', request], folder/'geometry.log',
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), timeout=config.get('blender_timeout', 2400))
    geometry = read(folder/'geometry.json')
    settings = atomic.render_settings(config)
    render_size, render_views = atomic.preview_views(data, slots, settings['percent'])
    binding = dict(scene=str(scene), scene_file=file_record(scene), dependencies=geometry['dependencies'],
                   raster=list(data.size), render_size=list(render_size), settings=settings, device=config.get('workbench_device', 'cpu'),
                   blender=((runtime.get('workbench_blender') or runtime['blender']) if config.get('workbench_device') == 'gpu' else runtime['blender']))
    cached = read(baseline) if baseline and Path(baseline).is_file() else {}
    images = {}
    if cached.get('binding') == binding and None not in binding['dependencies'].values():
        for view in render_views:
            old = cached['images'].get(str(view['slot']))
            if old and old['view'] == view and Path(old['path']).is_file() and file_record(old['path']) == old['file']:
                images[str(view['slot'])] = old
    missing = [s for s in slots if str(s) not in images]
    if missing:
        renders = atomic.render_views(config, data, {'scene': {'path': str(scene)}}, missing, folder/'render')
        for row in renders['images']:
            path = row['path']
            images[str(row['slot'])] = dict(view={k: v for k, v in row.items() if k != 'path'},
                                             path=path, file=file_record(path))
    manifest = folder/'renders.json'
    write(manifest, dict(binding=binding, images=images))
    return dict(images=images, frames=geometry['frames'], manifest=str(manifest))


def _crop_rows(entries, data):
    from aha3d.video_input.adaptive_tools import selected_slots

    if not isinstance(entries, list):
        raise ValueError('crops must be a list')
    crops = {}
    w, h = data.size
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError('Each crop requires a slot and bbox_xyxy')
        slot, = selected_slots(data, [entry.get('slot')])
        box = entry.get('bbox_xyxy')
        if (not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box)
                or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
            raise ValueError(f'Crop {idx} needs a non-empty integer bbox_xyxy within the {w} x {h} diagnostic raster')
        label = entry.get('id', f'crop_{idx}')
        if not isinstance(label, str):
            raise ValueError('Crop id must be a string')
        crops.setdefault(slot, []).append(dict(kind='crop', id=label, crop_xyxy=box))
    return crops


def _root_row(root, scenes, key):
    boxes = {label: scene['frames'][key]['boxes'] for label, scene in scenes.items()}
    status = {label: ('missing' if root not in b else 'off_screen' if b[root] is None else 'in_frustum')
              for label, b in boxes.items()}
    visible = [b[root] for b in boxes.values() if b.get(root)]
    crop = ([min(b[0] for b in visible), min(b[1] for b in visible),
             max(b[2] for b in visible), max(b[3] for b in visible)] if visible else None)
    return dict(root=root, crop_xyxy=crop, projected_bounds={k: b.get(root) for k, b in boxes.items()}, status=status)


def _sheet(data, spec, slots, scenes, crops, out):
    import numpy as np
    from PIL import Image, ImageDraw
    from aha3d.video_input import mesh_xray

    roots = [] if 'preview' in spec else spec.get('roots', [])
    xray = bool(roots) and spec.get('xray')
    labels = ['source', *scenes] + (['source X-ray'] if xray else [])
    width = spec.get('tile_width', 288)
    if type(width) is not int or width < 64:
        raise ValueError('tile_width must be an integer of at least 64 pixels')
    height = round(width * 180 / 288)
    count = len(roots) * len(slots) + sum(map(len, crops.values()))
    sheet = Image.new('RGB', (width * len(labels), 22 + (height + 24) * count), '#202020')
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(labels):
        draw.text((col * width + 6, 4), label)
    rows = []
    for slot in slots:
        key = str(slot)
        with Image.open(data.frames[slot]['path']) as image:
            photo = image.convert('RGB')
        panels = [photo]
        for scene in scenes.values():
            with Image.open(scene['images'][key]['path']) as image:
                panels.append(image.convert('RGB'))
        if xray:
            final = scenes[next(reversed(scenes))]['frames'][key]
            with np.load(final['edges']) as archive:
                edges = archive['edges']
        slot_rows = [_root_row(root, scenes, key) for root in roots]
        for row in slot_rows + crops.get(slot, []):
            crop = row['crop_xyxy']
            label = row['root'] if 'root' in row else row['id']
            status = '  '.join(f'{k} {v}' for k, v in row.get('status', {}).items())
            y = 22 + len(rows) * (height + 24)
            draw.text((6, y + 3), f'{label}   slot {slot}   {status}')
            row_panels = panels.copy()
            if crop and xray and 'root' in row:
                overlay = photo
                if any(r['root_id'] == label for r in final['geometry']['edge_ranges']):
                    selected = mesh_xray.root_edges(edges, final['geometry'], label)
                    overlay, _ = mesh_xray.source_composite(photo, selected, data.K(slot), data.pose(slot))
                row_panels.append(overlay)
            if crop:
                crop_w, crop_h = crop[2] - crop[0], crop[3] - crop[1]
                scale = min(width / crop_w, height / crop_h)
                tile_size = max(1, round(crop_w * scale)), max(1, round(crop_h * scale))
                for col, panel in enumerate(row_panels):
                    area = tuple(v * panel.size[i % 2] / data.size[i % 2] for i, v in enumerate(crop))
                    tile = panel.resize(tile_size, Image.Resampling.LANCZOS, box=area)
                    sheet.paste(tile, (width * col + (width - tile.width)//2, y + 22))
            rows.append(dict(row, slot=slot, source_frame=data.frames[slot]['source_frame'],
                             timeline_frame=data.frames[slot]['timeline_frame'], raster=list(data.size)))
    path = out/'comparison.png'
    sheet.save(path)
    result = dict(sheet=str(path), rows=rows, columns=labels)
    if roots:
        result['bounds_evidence'] = 'projected world bounds in the camera frustum'
    return result


def _saved_scenes(renders, data, slots):
    from aha3d.video_input import adaptive_tools as atomic

    views = atomic.views(data, slots)
    scenes = {}
    for side, path in renders.items():
        manifest = read(path)
        if manifest['binding']['raster'] != list(data.size):
            raise ValueError(f'Saved {side} raster differs from the diagnostic raster')
        for view in views:
            slot = view['slot']
            img = manifest['images'].get(str(slot))
            if img is None:
                raise ValueError(f'Saved {side} preview is missing slot {slot}')
            if img['view'] != view:
                raise ValueError(f'Saved {side} view differs for slot {slot}')
            if not Path(img['path']).is_file() or file_record(img['path']) != img['file']:
                raise ValueError(f'Saved {side} image missing or modified for slot {slot}')
        scenes[side] = manifest
    return scenes


def run(spec, out):
    from aha3d.video_input import agent_tools
    from aha3d.video_input.fixed_inputs import diagnostic_inputs, load_inputs

    roots = spec.get('roots', [])
    if 'preview' in spec:
        if any(k in spec for k in ('candidate', 'scene', 'blend', 'script')) or spec.get('xray'):
            raise ValueError('preview is exclusive with candidate, scene, blend, script and xray=true')
        if not spec.get('crops') or not spec.get('config'):
            raise ValueError('Saved preview requires config and non-empty crops')
    elif bool(spec.get('candidate')) == bool(spec.get('scene')) or not (roots or spec.get('crops')):
        raise ValueError('Supply one candidate or scene and at least one root or crop')
    if ('blend' in spec or 'script' in spec) and ('candidate' not in spec or 'blend' in spec and 'script' in spec):
        raise ValueError('A single blend or script variant requires a parent candidate')
    config = read(spec['config'])
    native = load_inputs(config['frames'], config['cameras'])
    data = diagnostic_inputs(native, out/'source')
    crops = _crop_rows(spec.get('crops', []), data)
    if 'preview' in spec:
        path = Path(spec['preview']).resolve()
        if path.is_dir():
            path = path/'result.json'
        renders = read(path)['renders']
        slots = list(crops)
        scenes = _saved_scenes(renders, data, slots)
        result = _sheet(data, spec, slots, scenes, crops, out)
        return dict(result, native_raster=list(native.size), preview=str(path), renders=renders)
    record = agent_tools.candidate(spec['candidate'], native) if 'candidate' in spec else {}
    before = Path(record['scene'] if record else spec['scene']).resolve()
    after = spec.get('blend')
    if 'script' in spec:
        context_path = Path(spec['authoring_context']).resolve()
        context = read(context_path)
        if (context_path != Path(spec['candidate']).resolve().with_name('context.json')
                and Path(context.get('source_scene', '')).resolve() != before):
            raise ValueError('Authoring context must belong to the parent candidate or an edit of its scene')
        if (Path(context['frames']).resolve(), Path(context['cameras']).resolve()) != (native.frames_path, native.cameras_path):
            raise ValueError('Parent authoring context uses different frozen inputs')
        edit = dict(spec.get('edit', {}), script_path=spec['script'], candidate=spec['candidate'], slots=context['slots'])
        scratch = out/'build'
        scratch.mkdir()
        built = agent_tools.build(config, native, edit, scratch, Path(context['project_root']), previous=record)
        after = read(built['candidate'])['scene']
    selected = _slots(spec, native) if roots or 'slots' in spec else []
    slots = list(dict.fromkeys([*selected, *crops]))
    scenes = {}
    xray = bool(roots) and spec.get('xray', False)
    label = 'before' if after else 'render'
    scenes[label] = _scene(config, data, before, roots, slots, out/label, xray and not after, spec.get('baseline'))
    if after:
        scenes['after'] = _scene(config, data, Path(after).resolve(), roots, slots, out/'after', xray)
    result = _sheet(data, spec, slots, scenes, crops, out)
    return dict(result, native_raster=list(native.size), renders={label: s['manifest'] for label, s in scenes.items()})


if __name__ == '__main__':
    request = Path(sys.argv[sys.argv.index('--') + 1])
    _inspect(read(request), request.parent)
