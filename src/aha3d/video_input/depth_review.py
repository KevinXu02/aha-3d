"""Bounded signed-depth evidence for the fixed video geometry review."""
from pathlib import Path
import re
import threading

import numpy as np

from aha3d.io import file_record, read, write
from aha3d.video_input.frames import spread


MAX_VIEWS = 16
MAX_CANDIDATES = 80
MAX_RANKED = 10
SHELL_PER_SIGN = 3
UNCERTAIN_SURFACE = re.compile(r'(^|[_ -])(glass|glazing|mirror|exterior|outdoor)([_ -]|$)', re.I)
LEGEND = (
    'Cyan marks source-nearer surfaces; orange marks reconstruction-nearer surfaces. '
    'Tint shows 8-32% relative optical depth difference. Gray lines are rendered root boundaries. '
    'Paired rows show opposite signs within 8 sampling pixels. Area uses jointly valid pixels; '
    'P50 is relative to source depth. S rows list rendered hits behind the source, not source identity. '
    'R rows name rendered first hits.'
)


def source_spec(config):
    provided = config.get('reference_source') == 'provided_rgbd'
    path = config.get('reference_bundle' if provided else 'pi3x')
    if not path:
        return dict(status='unavailable', reason='No paired source depth configured')
    path = Path(path).resolve()
    names = ('provided_reference.json', 'geometry.npz') if provided else ('inputs.json', 'predictions.npz')
    if not all((path / name).is_file() for name in names):
        return dict(status='unavailable', reason='Paired source depth files are missing', path=str(path))
    if not provided and (path / 'capture_alignment.json').is_file():
        names += ('capture_alignment.json',)
    return dict(status='ready', mode='provided_rgbd' if provided else 'pi3x', path=str(path),
                files={name: file_record(path / name) for name in names})


def review_slots(slots):
    slots = sorted(set(slots))
    return [slots[i] for i in spread(dict(frames=slots), min(len(slots), MAX_VIEWS))]


def candidate_slots(frames, coverage):
    """Choose the automatic ranking seed; other views remain available on request."""
    if len(frames) <= MAX_CANDIDATES:
        return list(range(len(frames)))
    return sorted(set(coverage) | set(spread(dict(frames=frames), MAX_CANDIDATES - len(coverage))))


def grid_size(size):
    width, height = size
    scale = min(1, 192 / width, 256 / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def projected_depth(points, K, size, grid):
    """Nearest optical-axis Z of registered source points at the review raster."""
    width, height = grid
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    pixels = points @ K.T
    xy = pixels[:, :2] / pixels[:, 2:] * (np.asarray(grid) / size)
    inside = (xy >= 0).all(axis=1) & (xy < grid).all(axis=1)
    x, y = np.floor(xy[inside]).astype(int).T
    depth = np.full(height * width, np.inf)
    np.minimum.at(depth, y * width + x, points[inside, 2])
    depth = depth.reshape(height, width)
    return depth, np.isfinite(depth)


_ARCHIVE_LOCK = threading.Lock()


def pi3x_depths(data, path, samples, *, cache=None):
    from aha3d.reference_inputs import rigid

    meta = read(path / 'inputs.json')
    ids = meta['frame_indices']
    if ids != sorted(set(ids)):
        raise ValueError('Pi3X frame IDs are duplicated or unordered')
    alignment = path / 'capture_alignment.json'
    registered = alignment.is_file()
    transform = rigid(read(alignment)['transform'] if registered else
                      data.cameras.get('world_transform', np.eye(4)))
    files = [path / 'inputs.json', path / 'predictions.npz'] + ([alignment] if registered else [])
    archive_key = tuple((str(p.resolve()), tuple(sorted(file_record(p).items()))) for p in files)
    if cache is not None:
        with _ARCHIVE_LOCK:
            archives = cache.setdefault('pi3x_archives', {})
            loaded = archives.get(archive_key)
            if loaded is None:
                with np.load(path / 'predictions.npz', allow_pickle=False) as raw:
                    local, confidence, edges = raw['local_points'], raw['conf'], raw['non_edge']
                    poses, intrinsics = raw['camera_poses'], raw['intrinsics']
                count, ph, pw = local.shape[:3]
                if (local.shape != (count, ph, pw, 3) or confidence.shape != (count, ph, pw, 1)
                        or edges.shape != (count, ph, pw) or poses.shape != (count, 4, 4)
                        or intrinsics.shape != (count, 3, 3) or len(ids) != count
                        or meta.get('processed_size_wh', [pw, ph]) != [pw, ph]):
                    raise ValueError('Pi3X depth, camera and frame arrays differ')
                loaded = (local, confidence, edges, poses, intrinsics)
                for value in loaded: value.setflags(write=False)
                archives[archive_key] = loaded
            else:
                local, confidence, edges, poses, intrinsics = loaded
                count, ph, pw = local.shape[:3]
    else:
        with np.load(path / 'predictions.npz', allow_pickle=False) as raw:
            local, confidence, edges = raw['local_points'], raw['conf'], raw['non_edge']
            poses, intrinsics = raw['camera_poses'], raw['intrinsics']
        count, ph, pw = local.shape[:3]
        if (local.shape != (count, ph, pw, 3) or confidence.shape != (count, ph, pw, 1)
                or edges.shape != (count, ph, pw) or poses.shape != (count, 4, 4)
                or intrinsics.shape != (count, 3, 3) or len(ids) != count
                or meta.get('processed_size_wh', [pw, ph]) != [pw, ph]):
            raise ValueError('Pi3X depth, camera and frame arrays differ')
    index = {identity: i for i, identity in enumerate(ids)}
    rgb_scale = np.diag([data.size[0] / pw, data.size[1] / ph, 1])
    depths = {}
    for slot, sample in samples.items():
        i = index.get(data.frames[slot]['source_frame'])
        if i is None:
            continue
        pose = sample['c2w']
        ref_pose = transform @ rigid(poses[i])
        same_pose = np.allclose(ref_pose, pose, atol=2e-4)
        if not same_pose and not registered:
            continue
        grid_key = (archive_key, tuple(data.size), transform.dtype.str, transform.tobytes(),
            data.frames[slot]['source_frame'], sample['K'].dtype.str, sample['K'].tobytes(),
            pose.dtype.str, pose.tobytes(), sample['depth'].shape)
        if cache is not None and grid_key in cache.get('pi3x_depth_grids', {}):
            depths[slot] = cache['pi3x_depth_grids'][grid_key]
            continue
        gh, gw = sample['depth'].shape
        aligned = same_pose and np.allclose(rgb_scale @ intrinsics[i], sample['K'], atol=.03)
        points, logits, non_edge = local[i], confidence[i, ..., 0], edges[i]
        if aligned:
            x = ((np.arange(gw) + .5) * pw / gw).astype(int)
            y = ((np.arange(gh) + .5) * ph / gh).astype(int)
            pixels = np.ix_(y, x)
            points, logits, non_edge = points[pixels], logits[pixels], non_edge[pixels]
        # predictions.npz stores logits. A probability cutoff of .5 is logit > 0.
        valid = (np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
                 & np.isfinite(logits) & (logits > 0) & non_edge.astype(bool, copy=False))
        if aligned:
            depths[slot] = points[..., 2].copy(), valid
        else:
            relative = np.linalg.solve(pose, ref_pose)
            points = points[valid] @ relative[:3, :3].T + relative[:3, 3]
            depths[slot] = projected_depth(points, sample['K'], data.size, (gw, gh))
        if cache is not None:
            for value in depths[slot]: value.setflags(write=False)
            cache.setdefault('pi3x_depth_grids', {})[grid_key] = depths[slot]
    return depths


def source_depths(data, source, samples, *, cache=None):
    path = Path(source['path'])
    if source['mode'] == 'pi3x':
        return pi3x_depths(data, path, samples, cache=cache)
    from aha3d.reference_inputs import depth_for_camera, load_reference_bundle

    reference = load_reference_bundle(path)
    return {slot: depth_for_camera(reference, data.frames[slot]['source_frame'],
                                   sample['K'], sample['c2w'], data.size, sample['depth'].shape[::-1])
            for slot, sample in samples.items()}


def regions(mask, magnitude, ids, roots, valid_count, direction, component_masks=None):
    from scipy.ndimage import find_objects, label

    components, count = label(mask, structure=np.ones((3, 3), dtype=bool))
    areas = np.bincount(components.ravel(), minlength=count + 1)
    boxes = find_objects(components)
    result = []
    for i in sorted(range(1, count + 1), key=lambda i: -areas[i])[:6]:
        if areas[i] < 12:
            break
        y, x = boxes[i - 1]
        member = components[y, x] == i
        hits, pixels = np.unique(ids[y, x][member], return_counts=True)
        order = np.argsort(-pixels, kind='stable')[:4]
        p50, p90 = np.percentile(magnitude[y, x][member], [50, 90])
        row = dict(direction=direction, area=float(areas[i] / valid_count),
                   bbox_xyxy=[x.start, y.start, x.stop, y.stop],
                   relative_p50=float(p50), relative_p90=float(p90),
                   render_hits=[roots[hits[j]]['id'] for j in order if hits[j] >= 0])
        if component_masks is not None:
            row['component'] = direction + str(i)
            component_masks[row['component']] = member
        result.append(row)
    return result


def compare(sample, reference, roots, components=None):
    from scipy.ndimage import distance_transform_edt

    source, good_source = reference
    rendered, ids = sample['depth'], sample['owner']
    excluded = [i for i, root in enumerate(roots)
                if (root['semantic_class'] or '').lower() == 'window'
                or any(UNCERTAIN_SURFACE.search(root.get(key) or '') for key in ('id', 'semantic_class'))]
    valid = (good_source & np.isfinite(source) & (source > 0) & np.isfinite(rendered)
             & (rendered > 0) & (ids >= 0) & ~sample['glass'] & ~np.isin(ids, excluded))
    delta = rendered - source
    tolerance = np.maximum(.08, .08 * source)
    farther, nearer = valid & (delta > tolerance), valid & (delta < -tolerance)
    magnitude = np.divide(np.abs(delta), source, out=np.zeros(source.shape), where=valid)
    alpha = .38 + .52 * np.clip((magnitude - .08) / .24, 0, 1)
    outline = np.zeros(ids.shape, dtype=bool)
    outline[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    outline[1:] |= ids[1:] != ids[:-1]
    paper = np.full((*ids.shape, 3), 250, dtype=np.uint8)
    paper[outline] = (173, 180, 188)

    def tint(blue, orange):
        image = paper.copy()
        for mask, rgb in [(blue, (24, 176, 233)), (orange, (244, 92, 44))]:
            weight = alpha[mask, None]
            image[mask] = paper[mask] * (1 - weight) + np.asarray(rgb) * weight
        return image

    pair_far, pair_near = np.zeros_like(valid), np.zeros_like(valid)
    if farther.any() and nearer.any():
        pair_far = farther & (distance_transform_edt(~nearer) <= 8)
        pair_near = nearer & (distance_transform_edt(~farther) <= 8)
    count = int(valid.sum())
    info = dict(valid_coverage=float(valid.mean()),
                paired_area=float((pair_far.sum() + pair_near.sum()) / max(1, count)),
                regions=(regions(farther, magnitude, ids, roots, count, 'S', components) +
                         regions(nearer, magnitude, ids, roots, count, 'R', components)))
    return info, tint(farther, nearer), tint(pair_far, pair_near)


def region_score(info, region):
    return info['valid_coverage'] * region['area'] * min(region['relative_p50'], .5)


def rank_regions(rows, samples, roots=()):
    """Rank residual footprint and magnitude, suppressing nearby views of the same issue."""
    from aha3d.engine.geometry import iou

    shell = {r['id'] for r in roots if r.get('semantic_class', '').lower() in ('wall', 'ceiling')}
    candidates = []
    for info, _, _ in rows:
        for region in info['regions']:
            # Weight by image footprint so a large fraction of a sparse depth map
            # does not overwhelm a well-observed discrepancy in a different view.
            score = region_score(info, region)
            candidates.append(dict(region, slot=info['slot'], source_frame=info['source_frame'], score=score))
    candidates.sort(key=lambda row: (-row['score'], row['slot']))

    def duplicate(a, b):
        if a['direction'] != b['direction'] or not set(a['render_hits'][:2]).intersection(b['render_hits'][:2]):
            return False
        if iou(a['bbox_xyxy'], b['bbox_xyxy']) < .30:
            return False
        pa, pb = (samples[row['slot']]['c2w'] for row in (a, b))
        return (np.linalg.norm(pa[:3, 3] - pb[:3, 3]) <= .25
                and pa[:3, 2] @ pb[:3, 2] >= np.cos(np.deg2rad(12)))

    selected = []
    # Split the budget across signs, so missing foreground is represented even
    # when an oversized modeled wall is the largest residual in many cameras.
    for direction in ('S', 'R'):
        same_sign = []
        shell_hits = set()
        signed = [r for r in candidates if r['direction'] == direction]
        # Preserve distinct wall/ceiling surfaces even when nearby foreground
        # produces stronger relative errors than a misplaced room envelope.
        structural = [r for r in signed if r['render_hits'] and r['render_hits'][0] in shell]
        for row in structural:
            identity = row['render_hits'][0]
            if identity not in shell_hits and all(row['slot'] != p['slot'] and not duplicate(row, p) for p in same_sign):
                shell_hits.add(identity)
                same_sign.append(dict(row, review_kind='wall/ceiling hit'))
                if len(same_sign) == SHELL_PER_SIGN:
                    break
        for row in signed:
            if all(row['slot'] != p['slot'] and not duplicate(row, p) for p in same_sign):
                same_sign.append(dict(row, review_kind='largest remaining residual'))
                if len(same_sign) == MAX_RANKED // 2:
                    break
        selected.extend(same_sign)
    return sorted(selected, key=lambda row: (-row['score'], row['slot']))


def ranked_packet(out, ranked, rows, data):
    from PIL import Image, ImageDraw, ImageOps

    lookup = {info['slot']: full for info, full, _ in rows}
    width, height, header = 540, 174, 23
    sheet = Image.new('RGB', (2 * width, header + height * ((len(ranked) + 1) // 2)), '#f4f6f8')
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 5), 'Ranked depth regions | source RGB / signed residual | yellow box marks the region', fill='#19262e')
    for i, row in enumerate(ranked):
        x, y = (i % 2) * width, header + (i // 2) * height
        slot = row['slot']
        residual = Image.fromarray(lookup[slot])
        with Image.open(data.frames[slot]['path']) as photo:
            source = photo.resize(residual.size).convert('RGB')
        hits = ', '.join(row['render_hits'][:2])
        label = 'Frame {} / slot {} | {} {:.1%} P50 {:.0%} | {}'.format(
            row['source_frame'], slot, row['direction'], row['area'], row['relative_p50'], hits)
        draw.text((x + 6, y + 4), label[:94], fill='#19262e')
        for j, panel in enumerate((source, residual)):
            scaled = ImageOps.contain(panel, (width // 2 - 8, height - 22), Image.Resampling.LANCZOS)
            ratio = np.array(scaled.size * 2) / np.array(panel.size * 2)
            ImageDraw.Draw(scaled).rectangle(tuple(np.round(np.asarray(row['bbox_xyxy']) * ratio)),
                                            outline='#ffc400', width=2)
            sheet.paste(scaled, (x + j * width // 2 + (width // 2 - scaled.width) // 2, y + 20))
    path = out / 'ranked.png'
    sheet.save(path)
    return str(path)


def packet(out, rows):
    from PIL import Image, ImageDraw

    columns = min(len(rows), 6)
    width, height = 146, 268
    panel_height = min(114, max(1, (height - 34) // 2))
    sheet = Image.new('RGB', (max(columns * width, 530), 22 + height * ((len(rows) + columns - 1) // columns)),
                      '#f4f6f8')
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 5), 'Full above / paired below   Cyan: source nearer   Orange: reconstruction nearer', fill='#19262e')
    brief = []
    for i, (info, full, paired) in enumerate(rows):
        x, y = (i % columns) * width, 22 + (i // columns) * height
        draw.text((x + 4, y + 2), 'Slot {} / frame {}'.format(info['slot'], info['source_frame']), fill='#19262e')
        draw.text((x + 4, y + 15), '{:.0%} valid / {:.1%} paired'.format(
            info['valid_coverage'], info['paired_area']), fill='#19262e')
        for j, panel in enumerate((full, paired)):
            image = Image.fromarray(panel)
            image.thumbnail((width - 8, panel_height), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (width - image.width) // 2, y + 30 + j * (panel_height + 4)))
        parts = ['slot {} frame {} {:.0%} valid'.format(info['slot'], info['source_frame'], info['valid_coverage'])]
        for direction in ('S', 'R'):
            region = next((r for r in info['regions'] if r['direction'] == direction), None)
            if region:
                hits = ','.join(region['render_hits'][:2])
                parts.append('{} {:.1%} P50 {:.0%} {}'.format(
                    direction, region['area'], region['relative_p50'], hits))
        brief.append(' | '.join(parts))
    image_path = out / 'overview.png'
    sheet.save(image_path)
    record = out / 'regions.json'
    write(record, dict(schema_version=1, legend=LEGEND, frames=[row[0] for row in rows]))
    return dict(status='available', image=str(image_path), regions=str(record),
                brief='Depth overview, largest region per direction\n' + '\n'.join(brief))


def build(data, source, renders, out, slots, roots, *, coverage_slots=None):
    if source['status'] != 'ready' or not slots:
        return dict(status='unavailable', reason=source.get('reason', 'No review views'))
    samples = {}
    for slot in slots:
        path = (renders / ('slot_%06d' % slot) / 'first_surfaces.npz' if coverage_slots is None
                else renders / 'depth_samples' / ('slot_%06d.npz' % slot))
        with np.load(path, allow_pickle=False) as raw:
            sample = {name: raw[name] for name in raw.files}
        if (np.allclose(sample['K'], data.K(slot), atol=.03)
                and np.allclose(sample['c2w'], data.pose(slot), atol=2e-4)):
            samples[slot] = sample
    try:
        reference = source_depths(data, source, samples) if samples else {}
    except (OSError, KeyError, ValueError) as error:
        return dict(status='unavailable', reason=str(error))
    rows, components = [], {}
    for slot, depth in reference.items():
        member_masks = {} if coverage_slots is not None else None
        info, full, paired = compare(samples[slot], depth, roots, member_masks)
        if info['valid_coverage']:
            info.update(slot=slot, source_frame=data.frames[slot]['source_frame'],
                        grid_wh=list(samples[slot]['depth'].shape[::-1]))
            rows.append((info, full, paired))
            components[slot] = member_masks
    if not rows:
        return dict(status='unavailable', reason='No comparable aligned source and rendered depth')
    out.mkdir(parents=True, exist_ok=True)
    if coverage_slots is None:
        return dict(packet(out, rows), unavailable_slots=sorted(set(slots) - {info['slot'] for info, _, _ in rows}))
    coverage = [row for row in rows if row[0]['slot'] in coverage_slots]
    result = packet(out, coverage or [rows[0]])
    ranked = rank_regions(rows, samples, roots)
    if ranked:
        for row in ranked:
            if row['direction'] == 'S':
                mask = components[row['slot']][row['component']]
                row['mask_bits'] = np.packbits(mask).tobytes().hex()
        result['ranked_image'] = ranked_packet(out, ranked, rows, data)
        brief = ['frame {} slot {} {} {:.1%} P50 {:.0%} {} ({})'.format(
            r['source_frame'], r['slot'], r['direction'], r['area'], r['relative_p50'], ','.join(r['render_hits'][:2]),
            r['review_kind'])
            for r in ranked]
        result['brief'] = 'Ranked depth regions (inspect marked areas first)\n' + '\n'.join(brief)
    write(result['regions'], dict(schema_version=1, legend=LEGEND, frames=[info for info, _, _ in rows],
                                  coverage_slots=[info['slot'] for info, _, _ in coverage], ranked=ranked))
    result.update(ranked_frames=[dict(slot=r['slot'], source_frame=r['source_frame'], direction=r['direction'],
                                     render_hits=r['render_hits'][:2], review_kind=r['review_kind']) for r in ranked],
                  candidate_slots=list(slots), coverage_slots=[info['slot'] for info, _, _ in coverage])
    result['unavailable_slots'] = sorted(set(slots) - {info['slot'] for info, _, _ in rows})
    return result


def requested_panels(data, source, paths, roots, out):
    """Prepare signed residuals for explicitly requested, calibrated slots."""
    samples = {}
    for slot, path in paths.items():
        with np.load(path, allow_pickle=False) as raw:
            sample = {name: raw[name] for name in raw.files}
        if (np.allclose(sample['K'], data.K(slot), atol=.03)
                and np.allclose(sample['c2w'], data.pose(slot), atol=2e-4)):
            samples[slot] = sample
    try:
        refs = source_depths(data, source, samples) if samples else {}
    except (OSError, KeyError, ValueError) as error:
        write(Path(out) / 'requested_depth.json', dict(status='unavailable', reason=str(error)))
        return {}
    result = {}
    for slot, reference in refs.items():
        info, full, paired = compare(samples[slot], reference, roots)
        if info['valid_coverage']:
            folder = Path(out) / ('depth_%06d' % slot)
            folder.mkdir(parents=True, exist_ok=True)
            result[slot] = packet(folder, [(dict(info, slot=slot, source_frame=data.frames[slot]['source_frame']),
                                            full, paired)])['image']
    return result
