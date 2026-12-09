"""Texture and lighting keyframe selection for one video scene (program, no model call).

Inputs: the ray-cast visibility grids of the authored scene (cast_visibility), the
lossless keyframes and the Pi3X predictions. Per (root, keyframe) it records visible area,
facing, truncation, sharpness, clipped pixels and agreement of the authored depth with
the Pi3X depth (geometry/camera alignment in that frame).

Texture: blurred and exposure-outlier frames are excluded first (the lighting rule; a root
seen only in such frames keeps them and is marked quality_fallback). Each root gets a primary
keyframe (highest area x sharpness x alignment, penalized for truncation and clipping; facing
is recorded but not scored, since area already shrinks for oblique views and a mean facing
term would prefer views that show fewer faces), up to two more only when they add coverage (view direction > 45 deg away, or a
part of a large root > 1 m from those already chosen), and one held-out keyframe that is
never sampled. Lighting: adaptive greedy coverage of root area with a minimum slot gap,
excluding blurred and exposure-outlier frames, plus held-out frames for selection only.

  python -m aha3d.video_input.keyframes --scene MASTER.blend --frames F --cameras C --pi3x P --blender B --out DIR
"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from aha3d.io import file_record, now, read, write

STRUCTURE = ('wall', 'floor', 'ceiling', 'room', 'envelope')
EMITTERS = ('window', 'lamp', 'light', 'ceiling_light', 'chandelier')


def photo_stats(path, boxes):
    """Laplacian variance and clipped fraction for each pixel box [x0,y0,x1,y1] of one keyframe."""
    import cv2
    image = cv2.imread(str(path))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    full = dict(sharp=float(lap.var()), luminance=float(np.median(gray)))
    stats = {}
    for key, (x0, y0, x1, y1) in boxes.items():
        if x1 - x0 < 4 or y1 - y0 < 4:
            stats[key] = dict(sharp=0., clipped=1.)
            continue
        region = image[y0:y1, x0:x1]
        stats[key] = dict(sharp=float(lap[y0:y1, x0:x1].var()),
                          clipped=float(((region.max(axis=2) >= 250) | (region.max(axis=2) <= 5)).mean()))
    return full, stats


def rays(K, size, grid):
    gw, gh = grid
    w, h = size
    xs, ys = (np.arange(gw) + .5) * w / gw, (np.arange(gh) + .5) * h / gh
    x, y = np.meshgrid(xs, ys)
    return np.stack([(x - K[0][2]) / K[0][0], (y - K[1][2]) / K[1][1], np.ones_like(x)], -1)


def cast_visibility(geometry, manifest, out, grid=96):
    """Per keyframe, rays through a GRID-wide cell grid of the source raster hit the scene triangles
    (keyframes_blender.py export); each hit records its owning root, distance along the optical axis
    and |cos| between ray and face normal, up to 200 m. All frames are cast at once with Embree. Root
    indices follow first hit over frames, rows and columns. Writes OUT (npz) and OUT.json."""
    from trimesh import Trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    with np.load(geometry) as arrays:
        data = dict(arrays)
    meta = read(str(geometry) + '.json')
    K, c2w = data['K'], data['c2w']
    w, h = manifest['size_wh']
    gw, gh = grid, round(grid * h / w)
    local = np.stack([rays(k, (w, h), (gw, gh)) for k in K])
    directions = np.einsum('fab,fyxb->fyxa', c2w[:, :3, :3], local).reshape(-1, 3)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    origins = np.repeat(c2w[:, :3, 3], gh * gw, axis=0)
    forward = np.repeat(c2w[:, :3, 2], gh * gw, axis=0)
    mesh = Trimesh(data['vertices'], data['faces'], process=False, validate=False)
    tri, ray, location = RayMeshIntersector(mesh).intersects_id(origins, directions, multiple_hits=False,
                                                                return_locations=True)
    near = np.linalg.norm(location - origins[ray], axis=1) <= 200.
    tri, ray, location = tri[near], ray[near], location[near]
    root = np.full(len(origins), -1, np.int64)
    root[ray] = data['face_root'][tri]
    hits, first = np.unique(root[root >= 0], return_index=True)
    order = hits[np.argsort(first)]
    index = np.full(len(meta['roots']), -1, np.int64)
    index[order] = np.arange(len(order))
    depth, facing = np.full(len(origins), np.nan, np.float32), np.full(len(origins), np.nan, np.float32)
    depth[ray] = np.einsum('ij,ij->i', location - origins[ray], forward[ray])
    facing[ray] = np.abs(np.einsum('ij,ij->i', mesh.face_normals[tri], directions[ray]))
    shape = len(K), gh, gw
    np.savez_compressed(out, root_index=np.where(root >= 0, index[root], -1).astype(np.int32).reshape(shape),
                        depth=depth.reshape(shape), facing=facing.reshape(shape),
                        slots=np.asarray([f['slot'] for f in manifest['frames']]),
                        source_frames=np.asarray([f['source_frame'] for f in manifest['frames']]),
                        grid_xy=np.asarray([gw, gh]))
    names = [meta['roots'][i] for i in order]
    write(str(out) + '.json', dict(roots=names, classes={n: meta['classes'].get(n) for n in names},
                                   grid=[gw, gh], scene=meta['scene']))


def table(visibility, meta, manifest, cameras, pi3x, reference_bundle=None):
    """Per-(root, slot) records."""
    from aha3d.video_input.frames import source_intrinsics
    size = manifest['size_wh']
    gw, gh = meta['grid']
    supplied = None
    if reference_bundle:
        if pi3x: raise ValueError('Choose one depth reference source, not both provided RGB-D and Pi3X')
        from aha3d.reference_inputs import load_reference_bundle, depth_for_camera
        supplied = load_reference_bundle(reference_bundle)
    prediction = np.load(Path(pi3x) / 'predictions.npz') if pi3x else None
    prediction_slots, alignment = {}, None
    if prediction is not None:
        source_meta = Path(pi3x) / 'inputs.json'
        ids = read(source_meta)['frame_indices'] if source_meta.exists() else [f['source_frame'] for f in manifest['frames']]
        if (len(ids) != len(prediction['local_points']) or ids != sorted(set(ids)) or
                not set(ids).issubset({f['source_frame'] for f in manifest['frames']})):
            raise ValueError('Pi3X prediction frame identity differs')
        prediction_slots = {identity: slot for slot, identity in enumerate(ids)}
        alignment_file = Path(pi3x) / 'capture_alignment.json'
        if alignment_file.exists():
            alignment = np.asarray(read(alignment_file)['transform'], float)
            if alignment.shape != (4,4) or not np.isfinite(alignment).all():
                raise ValueError('Invalid capture reference alignment')
        ph, pw = prediction['local_points'].shape[1:3]
    else:
        pw, ph = size
    px = np.clip(((np.arange(gw) + .5) * pw / gw).astype(int), 0, pw - 1)
    py = np.clip(((np.arange(gh) + .5) * ph / gh).astype(int), 0, ph - 1)
    rows, frames_full = [], []
    for s, frame in enumerate(manifest['frames']):
        k = np.asarray(source_intrinsics(cameras, size, s))
        local = rays(k, size, (gw, gh))
        ids, depth, facing = visibility['root_index'][s], visibility['depth'][s], visibility['facing'][s]
        c2w = np.asarray(cameras['frames'][s]['c2w'])
        pslot = prediction_slots.get(frame['source_frame'])
        pi_depth, conf = np.full((gh, gw), np.nan), np.zeros((gh, gw))
        if supplied is not None:
            pi_depth, accepted = depth_for_camera(supplied, frame['source_frame'],
                k, c2w, size, (gw, gh))
            conf = accepted.astype(float)
        elif pslot is not None and alignment is None:
            pi_depth = prediction['local_points'][pslot][np.ix_(py, px)][..., 2]
            conf = prediction['conf'][pslot][np.ix_(py, px)][..., 0]
        elif pslot is not None:
            # Reproject raw source points into the recorded camera rather than
            # comparing incompatible inferred/recorded focal lengths or scales.
            points = prediction['points'][pslot].reshape(-1,3)
            world = points @ alignment[:3,:3].T + alignment[:3,3]
            camera_points = (world - c2w[:3,3]) @ c2w[:3,:3]
            z = camera_points[:,2]
            good = np.isfinite(camera_points).all(1) & (z > 1e-6) & (prediction['conf'][pslot].reshape(-1) > 0)
            projected = camera_points[good] @ k.T
            uv = projected[:,:2] / projected[:,2:]
            x = np.floor(uv[:,0] * gw / size[0]).astype(int)
            y = np.floor(uv[:,1] * gh / size[1]).astype(int)
            inside = (x>=0)&(x<gw)&(y>=0)&(y<gh)
            buffer = np.full(gh*gw, np.inf)
            np.minimum.at(buffer,y[inside]*gw+x[inside],z[good][inside])
            pi_depth = buffer.reshape(gh,gw)
            conf = np.isfinite(pi_depth).astype(float)
        world_dir = local @ c2w[:3, :3].T
        boxes, masks = {}, {}
        for r in np.unique(ids[ids >= 0]):
            mask = ids == r
            yy, xx = np.nonzero(mask)
            boxes[int(r)] = [int(xx.min() * size[0] / gw), int(yy.min() * size[1] / gh),
                             int((xx.max() + 1) * size[0] / gw), int((yy.max() + 1) * size[1] / gh)]
            masks[int(r)] = mask
        full, stats = photo_stats(frame['path'], boxes)
        frames_full.append(full)
        du, dv = size[0] / gw, size[1] / gh
        fx, fy = float(k[0, 0]), float(k[1, 1])
        cell_scale = (du * dv) / max(fx * fy, 1e-6)
        for r, mask in masks.items():
            d, p, c = depth[mask], pi_depth[mask], conf[mask]
            valid = np.isfinite(p) & (p > 0) & (c > .5)
            agree = float((np.abs(d[valid] - p[valid]) < np.maximum(.15, .08 * p[valid])).mean()) if valid.sum() >= 3 else None
            yy, xx = np.nonzero(mask)
            points = c2w[:3, 3] + world_dir[mask] * depth[mask][:, None]
            direction = world_dir[mask].mean(0)
            valid_d = np.isfinite(d) & (d > 0)
            f_vals = np.where(np.isfinite(facing[mask]), facing[mask], .5)
            area_m2 = float(np.sum((d[valid_d] ** 2) * cell_scale / np.maximum(f_vals[valid_d], .2))) if valid_d.any() else 0.
            rows.append(dict(root=meta['roots'][r], slot=s, area=int(mask.sum()), area_m2=area_m2,
                             area_fraction=float(mask.mean()),
                             facing=float(np.nanmean(facing[mask])), truncated=bool(xx.min() == 0 or yy.min() == 0 or
                             xx.max() == gw - 1 or yy.max() == gh - 1), sharp=stats[r]['sharp'], clipped=stats[r]['clipped'],
                             alignment=agree, bbox_px=boxes[r], centroid=points.mean(0).tolist(),
                             direction=(direction / np.linalg.norm(direction)).tolist()))
    median_sharp = float(np.median([f['sharp'] for f in frames_full])) or 1.
    median_lum = float(np.median([f['luminance'] for f in frames_full])) or 1.
    for row in rows:
        row['sharp_norm'] = float(np.clip(row['sharp'] / median_sharp, .3, 1.5))
        align = .5 if row['alignment'] is None else max(row['alignment'], .1)
        px_weight = row['area'] / (row['area'] + 80.)
        surface_score = row['area_m2'] * px_weight if row['area_m2'] > 0 else float(row['area'])
        row['score'] = float(surface_score * row['sharp_norm'] * align * (.6 if row['truncated'] else 1.) *
                             (1 - row['clipped']))
    for full in frames_full:
        full.update(sharp_norm=full['sharp'] / median_sharp, exposure_ratio=full['luminance'] / median_lum)
    return rows, frames_full


def angle(a, b):
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1, 1))))


MIN_SHARP_NORM = .6
MAX_EXPOSURE_RATIO = 1.5


def usable_slots(frames_full):
    """Slots that are neither blurred nor exposure outliers relative to the scene median."""
    return {s for s, f in enumerate(frames_full) if f['sharp_norm'] >= MIN_SHARP_NORM and
            1 / MAX_EXPOSURE_RATIO <= f['exposure_ratio'] <= MAX_EXPOSURE_RATIO}


def texture_plan(rows, classes, slots, min_area=6, gap=4, frames_full=None):
    plan = {}
    usable = usable_slots(frames_full) if frames_full is not None else None
    for root in sorted({r['root'] for r in rows}):
        visible = [r for r in rows if r['root'] == root and r['area'] >= min_area]
        candidates = visible if usable is None else [r for r in visible if r['slot'] in usable]
        fallback = bool(visible) and not candidates
        candidates = sorted(visible if fallback else candidates, key=lambda r: -r['score'])
        if not candidates:
            plan[root] = dict(frames=[], held_out=None, reason='never visible over %d grid cells' % min_area)
            continue
        large = any(k in str(classes.get(root, '')).lower() or k in root.lower() for k in STRUCTURE) or \
            max(r['area_fraction'] for r in candidates) > .15
        chosen = [candidates[0]]
        for row in candidates[1:]:
            if len(chosen) == 3 or row['score'] < .3 * chosen[0]['score']:
                break
            new_view = all(angle(row['direction'], c['direction']) > 45 for c in chosen)
            new_part = large and all(np.linalg.norm(np.subtract(row['centroid'], c['centroid'])) > 1. for c in chosen)
            if new_view or new_part:
                row['added_for'] = 'view direction > 45 deg' if new_view else 'separate part of a large root'
                chosen.append(row)
        taken = {c['slot'] for c in chosen}
        held = next((r for r in candidates if r['slot'] not in taken and min(abs(r['slot'] - t) for t in taken) >= gap
                     and r['score'] >= .2 * chosen[0]['score']), None)
        plan[root] = dict(frames=[c['slot'] for c in chosen], held_out=held['slot'] if held else None, large=large,
                          rows=[{k: v for k, v in r.items() if k not in ('centroid', 'direction')} for r in candidates[:5]],
                          added_for={c['slot']: c.get('added_for', 'primary') for c in chosen})
        if fallback:
            plan[root]['quality_fallback'] = 'visible only in blurred or exposure-outlier frames'
    return plan


def lighting_plan(rows, frames_full, classes, count=None, held_out=3, gap=4, *, min_frames=3, max_frames=8):
    """Pick spaced fit views, adding views beyond the minimum only for new room coverage."""
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError('Lighting fit view count must be a positive integer')
    if not 1 <= min_frames <= max_frames:
        raise ValueError('Lighting fit view bounds must satisfy 1 <= min_frames <= max_frames')
    slots = len(frames_full)
    usable = usable_slots(frames_full)
    coverage, major_roots, best = {}, {}, {}
    for r in rows:
        s, root, area = r['slot'], r['root'], r['area']
        if s not in usable or area <= 0:
            continue
        coverage.setdefault(s, {})[root] = area
        best[root] = max(best.get(root, 0), area)
        if r.get('area_fraction', 0.) >= .01 and any(
                k in (str(classes.get(root, '')) + ' ' + root).lower()
                for k in (*STRUCTURE, 'door', 'hallway', 'alcove')):
            major_roots.setdefault(s, set()).add(root)
    eligible = sorted(coverage)
    excluded = sorted(set(range(slots)) - set(eligible))
    chosen, covered, covered_major = [], {}, set()
    total_weight = sum(best.values())

    def marginal(s):
        return {root: max(0, a - covered.get(root, 0)) for root, a in coverage[s].items()}

    def initial_gain(s):
        value = sum(a / best[root] for root, a in marginal(s).items())
        emitters = sum(1 for root in coverage[s] if any(k in (str(classes.get(root, '')) + root).lower() for k in EMITTERS))
        return value + .5 * emitters

    def additional_gain(s):
        fraction = sum(marginal(s).values()) / total_weight
        newly_visible = bool(major_roots.get(s, set()) - covered_major)
        return fraction >= .05 or newly_visible, fraction

    limit = count if count is not None else max_frames
    while len(chosen) < limit:
        options = [s for s in eligible if s not in chosen and all(abs(s - c) >= gap for c in chosen)]
        if not options:
            break
        if count is not None or len(chosen) < min_frames:
            pick = max(options, key=initial_gain)
        else:
            if len(eligible) - len(chosen) <= held_out:
                break
            pick = max(options, key=additional_gain)
            if not additional_gain(pick)[0]:
                break
        chosen.append(pick)
        covered_major.update(major_roots.get(pick, ()))
        for root, a in coverage[pick].items():
            covered[root] = max(covered.get(root, 0), a)
    rest = [s for s in eligible if s not in chosen]
    held = []
    while rest and len(held) < held_out:
        pick = max(rest, key=lambda s: min(abs(s - c) for c in chosen + held))
        held.append(pick)
        rest.remove(pick)
    return dict(frames=sorted(chosen), held_out=sorted(held), excluded_blur_or_exposure=excluded,
                root_coverage={root: covered.get(root, 0) / best[root] for root in best})


def select(scene, frames, cameras, pi3x, blender, out, count=None, *, reference_bundle=None):
    out = Path(out)
    if out.exists():
        raise ValueError('Keyframe plan directory exists: ' + str(out))
    out.mkdir(parents=True)
    grids, geometry = out / 'visibility.npz', out / 'geometry.npz'
    with (out / 'visibility.log').open('w') as log:
        subprocess.run([str(blender), '-b', str(scene), '-t', '8', '--python-exit-code', '1', '--python',
                        str(Path(__file__).with_name('keyframes_blender.py')), '--', '--frames', str(frames), '--out', str(geometry)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    manifest = read(frames)
    cast_visibility(geometry, manifest, grids)
    geometry.unlink(); Path(str(geometry) + '.json').unlink()
    camera_data, meta = read(cameras), read(str(grids) + '.json')
    rows, frames_full = table(np.load(grids), meta, manifest, camera_data, pi3x, reference_bundle=reference_bundle)
    texture = texture_plan(rows, meta['classes'], len(manifest['frames']), frames_full=frames_full)
    lighting = lighting_plan(rows, frames_full, meta['classes'], count=count)
    views = sorted({s for p in texture.values() for s in p['frames'] + ([p['held_out']] if p['held_out'] is not None else [])}
                   | set(lighting['frames']) | set(lighting['held_out']))
    plan = dict(schema_version=1, scene=str(scene), scene_file=file_record(scene), frames=str(frames), cameras=str(cameras),
                texture=texture, lighting=lighting, views=views, frame_stats=frames_full, created_at=now(),
                policy=__doc__.split('\n\n')[1].replace('\n', ' '))
    if reference_bundle:
        plan.update(reference_source='provided_rgbd', reference_bundle=str(reference_bundle),
                    reference_binding_file=file_record(Path(reference_bundle)/'provided_reference.json'),
                    policy='Source RGB and recorded cameras; supplied-depth agreement with validity-aware projection, visible area, facing, sharpness and exposure. Missing depth stays unknown; no Pi3X reference is used.')
    write(out / 'keyframes.json', plan)
    write(out / 'table.json', rows)
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('scene', 'frames', 'cameras', 'pi3x', 'blender', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--lighting-count', type=int, help='override the adaptive lighting fit view count')
    a = p.parse_args(argv)
    plan = select(a.scene, a.frames, a.cameras, a.pi3x, a.blender, a.out, a.lighting_count)
    print(json.dumps(dict(views=plan['views'], lighting=plan['lighting']['frames'], held_out=plan['lighting']['held_out'],
                          roots={k: v['frames'] for k, v in plan['texture'].items()}), indent=1))


if __name__ == '__main__':
    main()
