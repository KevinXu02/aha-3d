"""Check source-visible structural coverage before the layout becomes immutable."""
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aha3d.video_input.fixed_selection import select_views


def segment_coordinates(points, endpoints):
    a, b = np.asarray(endpoints)
    delta = b - a
    length = np.linalg.norm(delta)
    return (points - a) @ (delta / length), length


def wall_support(layout, evidence, clouds):
    """Measure finite wall faces against source masks in their own camera views."""
    walls = {p['id']: p for p in layout['parts'] if p['kind'] == 'wall'}
    result = []
    for item in evidence:
        if item['kind'] != 'wall':
            continue
        identity, plane = item['id'], item['plane']
        part = walls.get(identity)
        if part is None:
            result.append(dict(id=identity, status='missing', views=[]))
            continue
        normal = np.asarray(part['normal'])
        offset = np.asarray(part['xy'][0]) @ normal
        rows, strong = [], []
        for slot, camera, points in clouds[identity]:
            # Local foreground contamination is kept out of a span check. Record
            # conflicting masks separately even when they disagree with the fitted plane.
            if plane:
                inliers = np.abs(points @ np.asarray(plane['normal']) - plane['offset']) <= .075
                if inliers.mean() < .55:
                    rows.append(dict(slot=slot, status='source_plane_conflict',
                                     source_inlier_fraction=round(float(inliers.mean()), 3)))
                    continue
                points = points[inliers]
            if len(points) < 32:
                continue
            distance = np.abs(points[:, :2] @ normal - offset)
            along, length = segment_coordinates(points[:, :2], part['xy'])
            bottom, top = part['z']
            span_error = np.maximum.reduce([-along, along - length, bottom - points[:, 2],
                                           points[:, 2] - top])
            outside = float(np.mean(span_error > .12))
            depth = float(np.median(distance))
            if outside >= .45 or depth > .12:
                status = 'disagrees'
                strong.append(camera)
            else:
                status = 'consistent'
            rows.append(dict(slot=slot, status=status, normal_p50=round(depth, 4),
                             outside_span_fraction=round(outside, 3)))
        if any(np.linalg.norm(a - b) > .11 for a, b in combinations(strong, 2)) and plane and plane['confirmed']:
            status = 'contradicted'
        elif any(r['status'] != 'consistent' for r in rows):
            status = 'review'
        else:
            status = 'consistent' if rows else 'insufficient_depth'
        result.append(dict(id=identity, status=status, views=rows))
    return result


def boundary_gaps(layout):
    """Find unbacked floor boundary segments for photo review, including open-plan edges."""
    walls = [p['xy'] for p in layout['parts'] if p['kind'] == 'wall']
    gaps = []
    for part in layout['parts']:
        if part['kind'] != 'floor':
            continue
        for a, b in zip(part['xy'], part['xy'][1:] + part['xy'][:1]):
            a, b = np.asarray(a), np.asarray(b)
            length = float(np.linalg.norm(b - a))
            if length < .45:
                continue
            count = int(np.clip(np.ceil(length / .08), 8, 160))
            points = a + (b - a) * ((np.arange(count) + .5) / count)[:, None]
            backed = np.zeros(count, dtype=bool)
            for xy in walls:
                along, wall_length = segment_coordinates(points, xy)
                start, end = np.asarray(xy)
                nearest = start + (end - start) * (np.clip(along / wall_length, 0, 1)[:, None])
                backed |= np.linalg.norm(points - nearest, axis=1) <= .15
            runs = np.flatnonzero(np.diff(np.r_[False, ~backed, False]))
            for lo, hi in zip(runs[::2], runs[1::2]):
                if (hi - lo) * length / count >= .45:
                    start, end = (a + (b - a) * (i / count) for i in (lo, hi))
                    gaps.append(dict(floor=part['id'], start=start.round(3).tolist(),
                                     end=end.round(3).tolist(), length=round((hi - lo) * length / count, 3)))
    return sorted(gaps, key=lambda row: -row['length'])


def diagnostics(layout, evidence, clouds):
    return dict(walls=wall_support(layout, evidence, clouds),
                possible_open_boundaries=boundary_gaps(layout))


def review_slots(data, report):
    """Small initial coverage set; later review can request any source slot."""
    coverage = select_views(data, 8)
    flagged = [r['slot'] for wall in report['walls'] for r in wall['views']
               if r['status'] == 'disagrees' and r['slot'] not in coverage[:6]]
    return list(dict.fromkeys([*coverage[:6], *flagged, *coverage[6:]]))[:8]


def in_polygon(x, y, profile):
    inside = np.zeros(x.shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(profile, profile[1:] + profile[:1]):
        if y0 != y1:
            inside ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return inside


def preview(layout, K, pose, size, raster):
    """Rasterize interior faces with the source camera, before door/window cuts."""
    w, h = raster
    u, v = np.meshgrid((np.arange(w) + .5) * size[0] / w, (np.arange(h) + .5) * size[1] / h)
    rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(K).T @ pose[:3, :3].T
    origin = pose[:3, 3]
    depth = np.full((h, w), np.inf)
    owners = np.full((h, w), -1, dtype=int)
    surfaces = []
    for p in layout['parts']:
        if p['kind'] != 'column':
            surfaces.append(p)
            continue
        for a, b in zip(p['xy'], p['xy'][1:] + p['xy'][:1]):
            delta = np.subtract(b, a)
            n = np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
            surfaces.append(dict(p, kind='wall', xy=[a, b], normal=n))
    image = np.full((h, w, 3), [34, 42, 50], dtype=np.uint8)
    palette = [(198, 207, 212), (177, 199, 205), (205, 193, 170), (188, 201, 185)]
    for i, part in enumerate(surfaces):
        wall = part['kind'] == 'wall'
        if wall:
            n = np.asarray(part['normal'])
            denom = rays[..., :2] @ n
            offset = (np.asarray(part['xy'][0]) - origin[:2]) @ n
        else:
            denom = rays[..., 2]
            offset = part['z'][0] - origin[2]
        t = np.divide(offset, denom, out=np.zeros_like(denom), where=np.abs(denom) > 1e-8)
        hit = origin + t[..., None] * rays
        if wall:
            s, length = segment_coordinates(hit[..., :2], part['xy'])
            inside = (s >= 0) & (s <= length) & (hit[..., 2] >= part['z'][0]) & (hit[..., 2] <= part['z'][1])
            color = palette[i % len(palette)]
        else:
            inside = in_polygon(hit[..., 0], hit[..., 1], part['xy'])
            color = (155, 157, 161) if part['kind'] == 'floor' else (223, 221, 215)
        visible = inside & (t > 1e-5) & (t < depth)
        depth[visible], image[visible], owners[visible] = t[visible], color, i
    vertical = (owners[1:] != owners[:-1]) & (owners[1:] >= 0)
    horizontal = (owners[:, 1:] != owners[:, :-1]) & (owners[:, 1:] >= 0)
    image[1:][vertical] = [78, 88, 93]
    image[:, 1:][horizontal] = [78, 88, 93]
    return Image.fromarray(image)


def review_images(data, layout, slots, out):
    """Keep source and shell aligned side by side, with up to four views per sheet."""
    out = Path(out)
    scale = min(1., 560 / data.size[0], 420 / data.size[1])
    w, h = (max(1, round(d * scale)) for d in data.size)
    images = []
    for start in range(0, len(slots), 4):
        page = slots[start:start+4]
        sheet = Image.new('RGB', (2 * w, len(page) * (h + 26)), '#20262e')
        draw = ImageDraw.Draw(sheet)
        for i, slot in enumerate(page):
            y = i * (h + 26)
            frame = data.frames[slot]
            with Image.open(frame['path']) as source:
                source.draft('RGB', (w, h))
                sheet.paste(source.resize((w, h), Image.Resampling.LANCZOS, reducing_gap=2), (0, y + 26))
            shell = preview(layout, data.K(slot), data.pose(slot), data.size, (w, h))
            sheet.paste(shell, (w, y + 26))
            draw.text((4, y + 5), f"Source frame {frame['source_frame']} | slot {slot}", fill='white')
            draw.text((w + 4, y + 5), 'Shell | before local door/window cuts', fill='white')
        path = out / f'views_{start//4 + 1:02d}.jpg'
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path, quality=90)
        images.append(str(path))
    return images
