"""Deterministic pose/quality coverage, followed by bounded VLM view requests."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aha3d.video_input.view_quality import quality_records
from aha3d.video_input.frames import spread


def quality(data):
    """Uncapped relative preferences; low texture is not a rejection criterion."""
    result = np.asarray([record['quality_score'] for record in quality_records(data)])
    return result / max(float(np.median(result)), 1e-6) if result.size else result


def selection_report(data, count=6):
    """Choose pose coverage anchors, then sharpen each with a comparable source.

    Replacements must remain within 8% of the camera-trajectory extent, 12
    degrees of heading and 15 degrees of camera horizontal-axis orientation.
    They must preserve at least 85% of the anchor's new pose coverage. Camera
    intrinsics, when present, must also be comparable. These are substitution
    bounds, never image-quality gates: unique blurry/textureless views survive.
    """
    if type(count) is not int or count < 1:
        raise ValueError('View count must be positive')
    n = len(data.frames)
    if not n:
        raise ValueError('No source views available')
    records = quality_records(data)
    q = np.asarray([record['quality_score'] for record in records])
    poses = np.asarray([data.pose(i) for i in range(n)])
    positions, directions = poses[:, :3, 3], poses[:, :3, 2]
    extent = max(float(np.linalg.norm(np.ptp(positions, axis=0))), 1e-6)
    distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1) / extent
    distance += (1 - np.clip(directions @ directions.T, -1, 1)) / 2
    horizontal_cosine = np.clip(poses[:, :3, 0] @ poses[:, :3, 0].T, -1, 1)
    distance += .15 * (1 - horizontal_cosine) / 2
    comparable = (np.linalg.norm(positions[:, None] - positions[None, :], axis=-1) / extent <= .08)
    comparable &= directions @ directions.T >= np.cos(np.deg2rad(12))
    comparable &= horizontal_cosine >= np.cos(np.deg2rad(15))
    if callable(getattr(data, 'K', None)):
        intrinsics = np.asarray([data.K(i) for i in range(n)])
        focal = intrinsics[:, [0, 1], [0, 1]]
        ratio = focal[:, None] / focal[None, :]
        comparable &= ((ratio >= 1 / 1.1) & (ratio <= 1.1)).all(axis=-1)
        size = np.asarray(data.size, float)
        principal = intrinsics[:, :2, 2] / size
        comparable &= (np.abs(principal[:, None] - principal[None, :]) <= .1).all(axis=-1)
    chosen = [int(np.argmax(q))]
    decisions = [dict(slot=chosen[0], anchor_slot=chosen[0], reason='sharpest_initial_view',
                      pose_coverage_gain=None, comparable_candidates=n, unique_coverage_fallback=False)]
    while len(chosen) < min(count, n):
        novelty = distance[:, chosen].min(axis=1)
        novelty[chosen] = -1
        anchor = int(np.argmax(novelty))
        eligible = comparable[anchor] & (novelty >= max(0., .85 * novelty[anchor]) - 1e-12)
        eligible[chosen] = False
        candidates = np.flatnonzero(eligible)
        # Stable tie order: prefer quality, then retained coverage, then lower slot.
        slot = max((int(i) for i in candidates), key=lambda i: (q[i], novelty[i], -i))
        low_quality = bool(q[slot] < .5 * float(np.median(q)))
        reason = ('sharper_comparable_view' if slot != anchor and q[slot] > q[anchor]
                  else 'coverage_anchor_retained')
        if low_quality:
            reason = 'unique_coverage_fallback_no_sharper_comparable_view'
        chosen.append(slot)
        decisions.append(dict(slot=slot, anchor_slot=anchor, reason=reason,
                              pose_coverage_gain=float(novelty[slot]),
                              comparable_candidates=len(candidates), unique_coverage_fallback=low_quality))
    for decision in decisions:
        decision['source_frame'] = data.frames[decision['slot']]['source_frame']
        decision['anchor_source_frame'] = data.frames[decision['anchor_slot']]['source_frame']
    return dict(schema='source_view_quality_selection_v1', selected=sorted(chosen), count=count,
                quality=records, decisions=decisions,
                policy=dict(max_edge=960, translation_extent_fraction=.08, heading_degrees=12,
                            horizontal_axis_degrees=15, min_retained_coverage=.85,
                            focal_ratio_limit=1.1, principal_point_raster_fraction=.1,
                            quality_gate=False, quality_is_texture_dependent=True))


def select_views(data, count=6, *, report_path=None):
    """Return source slots; optionally save quality and coverage decisions as JSON."""
    report = selection_report(data, count)
    if report_path is not None:
        import json
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report['selected']


def overview_views(data, count=32):
    """Time-spread thumbnails with sharper replacements at nearby equivalent poses."""
    if type(count) is not int or count < 1:
        raise ValueError('Overview view count must be positive')
    anchors = spread(dict(frames=data.frames), count)
    if len(anchors) < 3 or len(anchors) == len(data.frames):
        return anchors
    poses = np.asarray([data.pose(slot) for slot in range(len(data.frames))])
    positions = poses[:, :3, 3]
    extent = max(float(np.linalg.norm(np.ptp(positions, axis=0))), 1e-6)
    sharpness = [row['quality_score'] for row in quality_records(data)]
    result = [anchors[0]]
    for before, anchor, after in zip(anchors, anchors[1:], anchors[2:]):
        nearby = range((before + anchor)//2 + 1, (anchor + after)//2 + 1)
        comparable = [slot for slot in nearby
                      if np.linalg.norm(positions[slot] - positions[anchor]) <= .08 * extent
                      and poses[slot, :3, 2] @ poses[anchor, :3, 2] >= np.cos(np.deg2rad(12))
                      and poses[slot, :3, 0] @ poses[anchor, :3, 0] >= np.cos(np.deg2rad(15))]
        result.append(max(comparable, key=lambda slot: (sharpness[slot], -abs(slot - anchor))))
    return [*result, anchors[-1]]


def request_views(requested, count):
    if not isinstance(requested, list):
        raise ValueError('Requested views must be a list')
    if any(type(s) is not int or not 0 <= s < count for s in requested):
        raise ValueError('Requested view must be an available integer slot')
    return list(dict.fromkeys(requested))


def overview(data, slots, path):
    """Source-only, labelled contact sheet; slots remain available at full resolution."""
    path = Path(path)
    columns = min(4, len(slots))
    rows = (len(slots) + columns - 1) // columns
    cell_w, cell_h, label_h = 320, 260, 25
    sheet = Image.new('RGB', (cell_w * columns, cell_h * rows), '#20242a')
    draw = ImageDraw.Draw(sheet)
    for i, slot in enumerate(slots):
        x, y = i % columns * cell_w, i // columns * cell_h
        frame = data.frames[slot]
        with Image.open(frame['path']) as image:
            image.thumbnail((cell_w, cell_h - label_h), Image.Resampling.LANCZOS)
            sheet.paste(image, (x, y + label_h))
        draw.text((x + 4, y + 5), 'slot %d | source %d' % (slot, frame['source_frame']), fill='white')
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return str(path)
