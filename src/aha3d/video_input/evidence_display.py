"""Display-only context crops; never changes metric ROIs or source images."""
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

from aha3d.preview_size import blender_preview_size, preview_size

DEFAULT_CONTEXT_SCALE = 1.5


def context_scale(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 1:
        raise ValueError('context_scale must be finite and at least 1; larger shows more surroundings')
    return float(value)


def context_box(box, size, scale=DEFAULT_CONTEXT_SCALE):
    scale = context_scale(scale)
    low, high = [], []
    for axis, limit in enumerate(size):
        start, end = box[axis], box[axis+2]
        if not 0 <= start < end <= limit:
            raise ValueError('Context crop needs an in-raster object evidence box')
        span = min(limit, math.ceil((end-start)*min(scale,limit/(end-start))))
        # Shift inward at image edges so available context is not thrown away.
        begin = max(0, min(limit-span, math.floor((start+end-span)/2)))
        low.append(begin); high.append(begin+span)
    return low+high


def outline(image, box, source_size=None):
    """Draw AFTER resizing: a dark halo and bright stroke survive thumbnails."""
    source_size = source_size or image.size
    ratios = [image.width/source_size[0], image.height/source_size[1]]*2
    coords = [max(0, min((image.width if i%2 == 0 else image.height)-1, round(v*r)))
              for i, (v,r) in enumerate(zip(box, ratios))]
    draw = ImageDraw.Draw(image)
    draw.rectangle(coords, outline='#151515', width=7)
    inset = [coords[0]+2, coords[1]+2, coords[2]-2, coords[3]-2]
    if inset[2] > inset[0] and inset[3] > inset[1]:
        draw.rectangle(inset, outline='#ffdf00', width=3)


def _font(size):
    try: return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError: return ImageFont.load_default(size=size)


def _edit_strip(tiles, slot, path):
    """Keep the local source and fresh X-ray. Collapse identical before/current renders."""
    panels = list(tiles)
    before, current = panels[1][1], panels[2][1]
    if before.size == current.size and ImageChops.difference(before, current).getbbox() is None:
        panels[1:3] = [('Before = current', current)]
    width = max(160, max(image.width for _, image in panels))
    height = max(image.height for _, image in panels)
    strip = Image.new('RGB', ((width+4)*len(panels), height+32), '#edf1f5')
    draw = ImageDraw.Draw(strip)
    for index, (name, image) in enumerate(panels):
        x = (width+4)*index
        draw.text((x+4, 5), f'{name} | {slot}', fill='#182936', font=_font(15))
        strip.paste(image, (x+(width-image.width)//2, 30))
    strip.save(path, quality=94)


def zoom(recipe, scale, out, *, compact=False):
    """One shared source/current/X-ray window, with a legible full-source locator."""
    scale = context_scale(scale); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    columns = [('Source RGB', 'source', recipe['source'])]
    if recipe.get('before'): columns.append(('Before', 'before', recipe['before']))
    columns += [('Current', 'current', recipe['after']), ('Model X-ray', 'xray', recipe['xray'])]
    tiles, catalog = [], []
    for label, kind, path in columns:
        with Image.open(path) as raw:
            if kind == 'source':
                native = raw.size
                box = context_box(recipe['bbox_xyxy'], native, scale)
            edge = max(raw.size)
            if raw.size != native and raw.size not in (preview_size(*native, edge), blender_preview_size(*native, edge)):
                raise ValueError('Zoom inputs must show the same source camera frame')
            sx, sy = raw.width / native[0], raw.height / native[1]
            crop_box = tuple(v * raw.size[i % 2] / native[i % 2] for i, v in enumerate(box))
            size = preview_size(max(1, round((box[2]-box[0])*sx)), max(1, round((box[3]-box[1])*sy)))
            if raw.size == native and size == (box[2] - box[0], box[3] - box[1]):
                tile = raw.crop(box).convert('RGB')
            else:
                tile = raw.resize(size, Image.Resampling.LANCZOS, box=crop_box).convert('RGB')
            if kind == 'source':
                raw.thumbnail((240, 240), Image.Resampling.LANCZOS)
                locator = raw.convert('RGB')
                outline(locator, box, native)
        crop = out/(kind+'.png')
        tile.save(crop, compress_level=1)
        if kind in ('source', 'xray'):
            catalog.append(dict(kind=kind, path=str(crop)))
        tiles.append((label, ImageOps.contain(tile, (420, 560))))
    height = max(locator.height, *(tile.height for _,tile in tiles))
    page = Image.new('RGB', (444*len(tiles)+260, height+110), '#edf1f5')
    draw = ImageDraw.Draw(page)
    draw.text((12, 8), 'Slot %s | context %.2gx | yellow box = displayed crop | metrics keep their fixed ROI' % (recipe['slot'], scale),
              fill='#182936', font=_font(18))
    draw.text((12, 34), 'X-ray: solid = model-visible; dashed = model-hidden; bold = contour. Surroundings are source RGB.',
              fill='#182936', font=_font(16))
    for i,(label,tile) in enumerate(tiles):
        draw.text((12+i*444, 72), label, fill='#182936', font=_font(20))
        page.paste(tile, (12+i*444, 104))
    x = 12+444*len(tiles)
    draw.text((x, 72), 'Full source / crop', fill='#182936', font=_font(18))
    page.paste(locator, (x, 104))
    path = out/'comparison.jpg'; page.save(path, quality=94)
    if compact and recipe.get('before'):
        # The full comparison and individual tiles stay beside the automatic strip.
        path = out/'edit_strip.jpg'
        _edit_strip(tiles, recipe['slot'], path)
    catalog.append(dict(kind='comparison', path=str(path)))
    return [dict(row, id='%s:zoom:%s' % (row['kind'],recipe['slot']), view_mode='zoom',
                 slot=recipe['slot'], context_scale=scale, bbox_xyxy=box,
                 crop_reference_bbox_xyxy=recipe['bbox_xyxy']) for row in catalog]
