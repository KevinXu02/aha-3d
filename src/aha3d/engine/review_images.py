"""Geometry-review images composed from review_render.py output.

  top_view          the reference seen from above without the ceiling (reference_bev.py) with a 1 m grid and the
                    photo camera's position and field of view; d1 image 3 and the background of the object rows
  comparison        photo | unlit mesh at the source camera
  object_sheets     one object per row: photo with outlines | matching crops of photo, full-scene clay and isolated
                    clay | top view. Magenta = the authored object (hatched where hidden), green = the SAM3
                    photo mask (object_masks.py), when accepted
  placement_table   compact text of the placement check's errors and warnings
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from aha3d.core.image_grid import scaled_box
from aha3d.preview_size import blender_preview_size
MAGENTA = np.array([255, 43, 214], float)
GREEN = np.array([30, 215, 80], float)
WIDTHS, HEIGHT, HEAD, GAP, LABEL, PER_SHEET = (600, 1440, 440), 440, 40, 8, 32, 4


@lru_cache(maxsize=12)
def font(size, bold=False):
    from PIL import ImageFont
    for name in ('DejaVuSans-Bold.ttf', 'NimbusSans-Bold.otf') if bold else ('DejaVuSans.ttf', 'NimbusSans-Regular.otf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def camera_from_reference(cameras_json):
    """Photo camera (world location, forward, horizontal field of view) from a reference cameras.json."""
    data = json.loads(Path(cameras_json).read_text())
    frame = data['frames'][0]
    c2w = np.asarray(frame['c2w'], float)
    K = np.asarray(frame['intrinsics'], float)
    width = data['processed_size_wh'][0]
    return dict(location=c2w[:3, 3].tolist(), forward=c2w[:3, 2].tolist(), angle_x=2 * math.atan(width / (2 * K[0, 0])))


def top_view(bev_png, camera, out, title=True):
    """Reference top view with a 1 m grid (X labels at the bottom, Y at the left) and the camera wedge."""
    from PIL import Image, ImageDraw
    meta = json.loads(Path(str(bev_png) + '.json').read_text())
    image = Image.open(bev_png).convert('RGB')
    size, (cx, cy), ext = meta['size'], meta['centre'], meta['extent']
    to_px = lambda x, y: ((x - cx) / ext * size + size / 2, size / 2 - (y - cy) / ext * size)
    layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    small = font(15)
    for v in range(math.ceil(cx - ext / 2), math.floor(cx + ext / 2) + 1):
        x = to_px(v, 0)[0]
        draw.line((x, 0, x, size), fill=(255, 255, 255, 55), width=1)
        draw.text((x + 3, size - 20), 'x=%d' % v, font=small, fill=(230, 230, 230, 220))
    for v in range(math.ceil(cy - ext / 2), math.floor(cy + ext / 2) + 1):
        y = to_px(0, v)[1]
        draw.line((0, y, size, y), fill=(255, 255, 255, 55), width=1)
        draw.text((4, y - 18), 'y=%d' % v, font=small, fill=(230, 230, 230, 220))
    if camera:
        ox, oy = to_px(*camera['location'][:2])
        heading = math.atan2(camera['forward'][1], camera['forward'][0])
        ends = [to_px(camera['location'][0] + math.cos(heading + s * camera['angle_x'] / 2) * ext * 0.45,
                      camera['location'][1] + math.sin(heading + s * camera['angle_x'] / 2) * ext * 0.45) for s in (-1, 1)]
        draw.polygon([(ox, oy), *ends], fill=(255, 210, 60, 45))
        for end in ends:
            draw.line((ox, oy, *end), fill=(255, 210, 60, 230), width=3)
        draw.ellipse((ox - 8, oy - 8, ox + 8, oy + 8), fill=(255, 210, 60, 255), outline=(20, 20, 20, 255), width=2)
        draw.text((ox + 11, oy - 6) if ox < size - 90 else (ox - 70, oy - 26), 'camera', font=small, fill=(255, 225, 120, 255))
    image = Image.alpha_composite(image.convert('RGBA'), layer).convert('RGB')
    if title:
        text = 'Reference from above, ceiling (z > %.2f m) removed%s; 1 m grid; yellow = photo camera' % (
            meta['cut_z'], '; grey squares = low-confidence points' if meta.get('low_confidence_points') else '')
        top = ImageDraw.Draw(image)
        top.rectangle((0, 0, top.textlength(text, font=small) + 16, 24), fill=(15, 16, 20))
        top.text((8, 4), text, font=small, fill=(240, 240, 240))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    return str(out)


def comparison(photo, mesh, out, label, width=1600):
    """Photo | unlit mesh at the source camera, the size of the baseline comparison sheet."""
    from PIL import Image, ImageDraw
    with Image.open(photo) as a, Image.open(mesh) as b:
        a, b = a.convert('RGB'), b.convert('RGB')
        if a.size != b.size:
            if b.size != blender_preview_size(*a.size):
                raise ValueError('Unlit render raster differs from the expected preview raster')
            a = a.resize(b.size, Image.Resampling.LANCZOS, reducing_gap=2)
        sheet = Image.new('RGB', (a.width * 2, a.height))
        sheet.paste(a, (0, 0))
        sheet.paste(b, (a.width, 0))
    sheet.thumbnail((width, width))
    draw = ImageDraw.Draw(sheet)
    for x, text in ((0, 'photo'), (sheet.width // 2, label)):
        w = draw.textlength(text, font=font(18, True))
        draw.rectangle((x, 0, x + w + 16, 30), fill=(20, 22, 26))
        draw.text((x + 8, 5), text, font=font(18, True), fill=(240, 240, 240))
    sheet.save(out, quality=90)
    return str(out)


@lru_cache(maxsize=2)
def _id_lookup(colors):
    """Map RGB to the last palette index within +/-2 per channel."""
    dtype = np.int16 if len(colors) <= np.iinfo(np.int16).max else np.int32
    table = np.full(1 << 24, -1, dtype=dtype)
    for index, (r, g, b) in enumerate(colors):
        for red in range(max(0, r - 2), min(255, r + 2) + 1):
            for green in range(max(0, g - 2), min(255, g + 2) + 1):
                for blue in range(max(0, b - 2), min(255, b + 2) + 1):
                    table[(red << 16) | (green << 8) | blue] = index
    return table


def labels(path, roots, palette):
    """Per-pixel root index (-1 = none) of an ID render."""
    from PIL import Image
    colors = tuple(tuple(map(int, palette[root])) for root in roots)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'), dtype=np.uint32)
    packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    return _id_lookup(colors)[packed].astype(int)


def ring_of(mask, width, inside):
    """Square outline with replicated edge pixels, matching Pillow's filters."""
    box = bbox(mask)
    ring = np.zeros_like(mask)
    if box is None:
        return ring
    x0, y0, x1, y1 = box
    area = np.s_[max(0, y0-width):y1+width, max(0, x0-width):x1+width]
    region = mask[area]
    try:
        import cv2
    except (ImportError, OSError):
        # Square min/max filters are separable. At the borders repeating the
        # nearest Boolean has the same result as reducing the available values.
        combine = np.logical_and if inside else np.logical_or
        horizontal = region.copy()
        for shift in range(1, width + 1):
            combine(horizontal[:, shift:], region[:, :-shift], out=horizontal[:, shift:])
            combine(horizontal[:, :-shift], region[:, shift:], out=horizontal[:, :-shift])
        result = horizontal.copy()
        for shift in range(1, width + 1):
            combine(result[shift:], horizontal[:-shift], out=result[shift:])
            combine(result[:-shift], horizontal[shift:], out=result[:-shift])
    else:
        kernel = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
        op = cv2.erode if inside else cv2.dilate
        result = op(region.astype(np.uint8), kernel, borderType=cv2.BORDER_REPLICATE).astype(bool)
    ring[area] = region & ~result if inside else result & ~region
    return ring


def overlay(image, model=None, real=None, hidden=None, alpha=0.08):
    """Original colours; MODEL (the authored object) a faint magenta tint and an outer magenta outline with a white
    halo, REAL (the photo object) an inner green outline, HIDDEN (occluded model part) magenta hatching."""
    from PIL import Image
    pixels = np.asarray(image)
    arr = pixels.copy()
    width = max(3, round(min(image.size) / 300))
    if model is not None:
        arr[model] = arr[model] * (1 - alpha) + MAGENTA * alpha
    if hidden is not None and hidden.any():
        ys, xs = np.nonzero(hidden)
        step = max(4, min(image.size) // 120)
        stripes = (xs + ys) % (3 * step) < step // 2 + 1
        positions = (ys[stripes], xs[stripes])
        colors = pixels[positions].astype(float)
        if model is not None:
            overlap = model[positions]
            colors[overlap] = colors[overlap] * (1 - alpha) + MAGENTA * alpha
        arr[positions] = colors * 0.4 + MAGENTA * 0.6
        thin = ring_of(hidden, 1, False)
        if model is not None:
            thin &= ~model
        arr[thin] = [255, 160, 235]
    if real is not None and real.any():
        arr[ring_of(real, width, True)] = GREEN.astype(np.uint8)
    if model is not None and model.any():
        edge = ring_of(model, width, False)
        arr[ring_of(model | edge, 2, False)] = 255
        arr[edge] = MAGENTA.astype(np.uint8)
    return Image.fromarray(arr)


def bbox(mask):
    xs = np.flatnonzero(mask.any(axis=0))
    if not xs.size:
        return None
    ys = np.flatnonzero(mask.any(axis=1))
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def fit(image, size):
    """IMAGE scaled to fit SIZE (small crops are enlarged too) on a dark cell; returns cell, scale, offset."""
    from PIL import Image
    scale = min(size[0] / image.width, size[1] / image.height)
    copy = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    cell = Image.new('RGB', size, (32, 35, 40))
    offset = ((size[0] - copy.width) // 2, (size[1] - copy.height) // 2)
    cell.paste(copy, offset)
    return cell, copy.width / image.width, offset


def panel(image, title, size, box=None, min_radius=0):
    """A titled cell; a magenta circle marks a target smaller than 2 x MIN_RADIUS cell pixels."""
    from PIL import ImageDraw
    cell, scale, (ox, oy) = fit(image, size)
    draw = ImageDraw.Draw(cell)
    if box is not None and min_radius:
        x0, y0, x1, y1 = [v * scale for v in box]
        if max(x1 - x0, y1 - y0) < 2 * min_radius:
            cx, cy = (x0 + x1) / 2 + ox, (y0 + y1) / 2 + oy
            draw.ellipse((cx - min_radius, cy - min_radius, cx + min_radius, cy + min_radius),
                         outline=tuple(MAGENTA.astype(int)), width=4)
    bold = font(17, True)
    draw.rectangle((0, 0, draw.textlength(title, font=bold) + 16, 28), fill=(20, 22, 26))
    draw.text((8, 4), title, font=bold, fill=(240, 240, 240))
    return cell


def structure_role(identity, semantic_class):
    leaf = re.sub(r'[^a-z]+', '_', semantic_class.strip('/').split('/')[-1].lower()).strip('_')
    roles = {'floor': 'floor', 'floors': 'floor', 'wall': 'wall', 'walls': 'wall',
             'ceiling': 'ceiling', 'ceilings': 'ceiling', 'room': 'shell', 'shell': 'shell',
             'envelope': 'shell', 'room_shell': 'shell', 'room_envelope': 'shell', 'room_structure': 'shell'}
    return roles.get(leaf) or roles.get(re.sub(r'_\d+$', '', identity.lower()))


def structural_root(identity, semantic_class):
    return structure_role(identity, semantic_class) is not None


def authored_ceiling_cut(roots, reference_cut):
    """Clip a known ceiling/envelope, never infer the ceiling from furniture or a floor."""
    cuts = [float(reference_cut)]
    for row in roots:
        role = structure_role(row['id'], row.get('semantic_class', ''))
        ceiling, envelope = role == 'ceiling', role == 'shell'
        if ceiling or (envelope and row['bbox_max'][2] - row['bbox_min'][2] > 1.0):
            cuts.append(float(row['bbox_max'][2]) - 0.3)
    return min(cuts)


def crop_box(box, size, pad=0.35, min_side=16):
    x0, y0, x1, y1 = box
    side_w, side_h = max((x1 - x0) * (1 + 2 * pad), min_side), max((y1 - y0) * (1 + 2 * pad), min_side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = max(0, cx - side_w / 2), max(0, cy - side_h / 2)
    return int(left), int(top), int(min(size[0], left + side_w)), int(min(size[1], top + side_h))


def object_sheets(render_dir, photo, summary, out_prefix, masks=None, declared=None, notes=None, background=None,
                  include_declared_only=False, feature_xrays=None):
    """One object per row, PER_SHEET rows per sheet; returns the sheet paths.

    RENDER_DIR is review_render.py's output; SUMMARY the version's scene_summary.json content; MASKS root -> photo
    mask (accepted SAM3 masks); DECLARED root -> the photo box the model declared; NOTES root -> mask decision text;
    BACKGROUND the top_view() image without title (same camera as id_top.png), or None for two panels.
    FEATURE_XRAYS maps every reviewed root to its full-raster source/feature-edge image. When provided,
    both photo panels use these complete edges instead of the legacy visible/hidden silhouette."""
    from PIL import Image, ImageDraw
    render_dir = Path(render_dir)
    views = json.loads((render_dir / 'views.json').read_text())
    roots, palette = views['roots'], views['palette']
    info = {r['id']: r for r in summary['roots']}
    picture = Image.open(photo).convert('RGB')
    mesh = Image.open(render_dir / 'mesh_source.png').convert('RGB')
    source_size = picture.size
    if source_size != mesh.size:
        if mesh.size != blender_preview_size(*source_size):
            raise ValueError('Unlit render raster differs from the expected preview raster')
        picture = picture.resize(mesh.size, Image.Resampling.LANCZOS, reducing_gap=2)
        declared = {root: scaled_box(box, source_size, mesh.size) for root, box in (declared or {}).items() if box}
        masks = {root: np.asarray(Image.fromarray(mask).resize(mesh.size, Image.Resampling.NEAREST), dtype=bool)
                 for root, mask in (masks or {}).items() if mask is not None}
    visible = labels(render_dir / 'id_source.png', roots, palette)
    top = views.get('top') if background is not None else None
    if top:
        above = labels(render_dir / 'id_top.png', roots, palette)
        with Image.open(background) as image:
            ground = np.asarray(image.convert('RGB').resize((above.shape[1], above.shape[0]), Image.Resampling.LANCZOS))
    masks, declared, notes = masks or {}, declared or {}, notes or {}
    widths = WIDTHS if top else (660, 1440)

    def solo(prefix, root):
        path = render_dir / ('%s_%s.png' % (prefix, root))
        return labels(path, roots, palette) == roots.index(root) if path.exists() else None

    def source_xray(root, mask, real, hidden=None):
        if feature_xrays is None:
            return overlay(picture, mask, real, hidden=hidden)
        with Image.open(feature_xrays[root]) as edge_image:
            image = edge_image.convert('RGB')
        if image.size != picture.size:
            if image.size != source_size:
                raise ValueError('Feature-edge raster differs from the photo raster')
            image = image.resize(picture.size, Image.Resampling.LANCZOS, reducing_gap=2)
        return overlay(image, real=real)

    def zoom(root, source_overlay, box, real):
        size = (widths[1], HEIGHT)
        if declared.get(root):
            box = union(box, declared[root])
        real_box = bbox(real) if real is not None else None
        if real_box:
            box = union(box, real_box)
        c = crop_box(box, picture.size)
        isolated_path = render_dir / ('solo_clay_%s.png' % root)
        isolated = Image.open(isolated_path).convert('RGB') if isolated_path.exists() else None
        if isolated is not None and isolated.size != picture.size:
            raise ValueError('Isolated clay raster differs from the photo raster')
        third = (size[0] - 2 * GAP) // 3
        slot = (third, size[1])
        result = Image.new('RGB', size, (32, 35, 40))
        for i, (img, title) in enumerate([
                (source_overlay, 'photo crop'),
                (mesh, 'clay: full scene'),
                (isolated, 'clay: isolated object' if isolated is not None else 'isolated clay unavailable')]):
            crop = img.crop(c) if img is not None else Image.new('RGB', (c[2] - c[0], c[3] - c[1]), (32, 35, 40))
            result.paste(panel(crop, title, slot), (i * (third + GAP), 0))
        return result

    def plan(root):
        target = solo('solo_top', root)
        arr = ground.copy()
        edge = np.zeros(above.shape, bool)
        edge[:-1] |= above[:-1] != above[1:]
        edge[:, :-1] |= above[:, :-1] != above[:, 1:]
        arr[edge & (above >= 0) & (above != roots.index(root))] = [215, 215, 215]
        found = target is not None and target.any()
        image = overlay(Image.fromarray(arr), target, alpha=0.12) if found else Image.fromarray(arr)
        return image, (bbox(target) if found else None)

    def row(root):
        mask = visible == roots.index(root)
        item = info.get(root, {})
        image = Image.new('RGB', (sum(widths) + GAP * (len(widths) - 1), HEAD + HEIGHT), (24, 27, 32))
        draw = ImageDraw.Draw(image)
        draw.text((4, 4), root, font=font(28, True), fill=(255, 255, 255))
        note = '%s   visible pixels %s   in view %.0f%%' % (item.get('semantic_class', ''), format(int(mask.sum()), ','),
                                                          100 * (item.get('in_view_fraction') or 0))
        whole = solo('solo_source', root)
        hidden = whole & ~mask if whole is not None else None
        box = bbox(whole) if whole is not None and whole.any() else bbox(mask)
        if box is None:
            px = item.get('projected_bbox_xyxy')
            if px and source_size != mesh.size:
                px = scaled_box(px, source_size, mesh.size)
            source_box = declared.get(root) if include_declared_only else None
            box = tuple(source_box or px) if source_box or px else (0, 0, picture.width, picture.height)
            note += ('   model not visible (zoom uses the declared photo box)' if source_box else
                     '   hidden in the source view (zoom uses its projected box)')
        real = masks.get(root)
        if real is None:
            note += '   green: %s' % notes.get(root, 'no photo mask')
        draw.text((draw.textlength(root, font=font(28, True)) + 20, 12), note, font=font(17), fill=(190, 196, 205))
        small = max(box[2] - box[0], box[3] - box[1]) < 0.08 * picture.width
        xray_title = ('photo: orange = all model edges, green = photo object' if feature_xrays is not None
                      else 'photo: magenta = model, green = photo object')
        full_overlay = source_xray(root, mask, real, hidden)
        crop_overlay = (source_xray(root, mask, real) if feature_xrays is None and hidden is not None and hidden.any()
                        else full_overlay)
        cells = [panel(full_overlay, xray_title,
                       (widths[0], HEIGHT), box, 30 if small else 0), zoom(root, crop_overlay, box, real)]
        if top:
            view, tbox = plan(root)
            tiny = tbox is not None and max(tbox[2] - tbox[0], tbox[3] - tbox[1]) < 30
            cells.append(panel(view, 'top: reference (no ceiling)' if tbox else
                               'top: not visible from above', (widths[2], HEIGHT), tbox, 22 if tiny else 0))
        x = 0
        for width, cell in zip(widths, cells):
            image.paste(cell, (x, HEAD))
            x += width + GAP
        return image

    ordered = [r for r in roots if info.get(r, {}).get('projected_bbox_xyxy') or
               (include_declared_only and declared.get(r))]
    sheets = []
    for start in range(0, len(ordered), PER_SHEET):
        chunk = [row(root) for root in ordered[start:start + PER_SHEET]]
        sheet = Image.new('RGB', (chunk[0].width, sum(r.height for r in chunk) + 16 * (len(chunk) - 1)), (12, 14, 17))
        y = 0
        for r in chunk:
            sheet.paste(r, (0, y))
            y += r.height + 16
        path = '%s_%02d.jpg' % (out_prefix, start // PER_SHEET + 1)
        sheet.save(path, quality=86)
        sheets.append(path)
    return sheets


def placement_table(report, limit=40):
    """Errors and warnings of the placement check (aha3d.blender.placement_check) as compact lines."""
    rows = []
    for issue in report.get('issues', []):
        if issue.get('severity') not in ('error', 'warning'):
            continue
        evidence = issue.get('evidence') or {}
        text = '%s %s %s' % (issue['severity'], issue['code'], ' | '.join(issue.get('objects') or []))
        if isinstance(evidence.get('sampled_interior_depth_m'), (int, float)):
            text += ' depth %.3f m' % evidence['sampled_interior_depth_m']
        elif isinstance(evidence.get('final_displacement_m'), (int, float)):
            text += ' moved %.2f m, turned %.0f deg' % (evidence['final_displacement_m'], evidence.get('rotation_degrees') or 0)
        elif issue.get('message'):
            text += ': ' + issue['message'][:120]
        rows.append(text)
    more = len(rows) - limit
    return rows[:limit] + (['... %d more' % more] if more > 0 else [])
