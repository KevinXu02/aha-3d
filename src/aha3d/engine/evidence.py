"""Bounded display copies and ordered, role-preserving evidence pages."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, JpegImagePlugin


MAX_IMAGES = 12
MAX_PIXELS = 9_000_000
MAX_BYTES = 3_500_000


def describe(path):
    size = Path(path).stat().st_size
    try:
        with Image.open(path) as im:
            return dict(width=im.width, height=im.height, mime=Image.MIME[im.format], bytes=size)
    except Image.UnidentifiedImageError:
        return dict(width=0, height=0, mime=None, bytes=size)


def display(image, path, *, overlay=False):
    if not isinstance(image, Image.Image):
        with Image.open(image) as src:
            if (src.format == 'JPEG' and src.mode == 'RGB' and max(src.size) <= 1280
                    and Path(image).stat().st_size <= MAX_BYTES
                    and (not overlay or JpegImagePlugin.get_sampling(src) == 0)):
                return str(Path(image).resolve())
            return display(src, path, overlay=overlay)
    dest = Path(path).resolve().with_suffix('.jpg')
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert('RGB')
    rgb.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    # Other workers can open the shared cache entry as soon as it exists.
    tmp = NamedTemporaryFile(dir=dest.parent, suffix='.tmp', delete=False)
    try:
        with tmp:
            while True:
                rgb.save(tmp, format='JPEG', quality=95 if overlay else 86, subsampling=0 if overlay else 2)
                if tmp.tell() <= MAX_BYTES:
                    break
                tmp.seek(0)
                tmp.truncate()
                rgb.thumbnail((rgb.width * 9 // 10, rgb.height * 9 // 10), Image.Resampling.LANCZOS)
        os.replace(tmp.name, dest)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise
    return str(dest)


def pages(items, *, limit=MAX_IMAGES, max_pixels=MAX_PIXELS):
    """Page display copies in order, counting encoded bytes before base64."""
    limit = min(limit, MAX_IMAGES)
    page, pixels, size = [], 0, 0
    for item in items:
        path = item['path'] if isinstance(item, dict) else item
        with Image.open(path) as im:
            area = im.width*im.height
        encoded = Path(path).stat().st_size
        if page and (len(page) >= limit or pixels + area > max_pixels or size + encoded > MAX_BYTES):
            yield page
            page, pixels, size = [], 0, 0
        page.append(item)
        pixels += area
        size += encoded
    if page:
        yield page


def pair(source, render, slot, path, label):
    """Keep one calibrated source and its render together through pagination."""
    from PIL import ImageDraw, ImageFont
    tiles = []
    for p in (source, render):
        with Image.open(p) as im:
            tile = im.convert('RGB')
            tile.thumbnail((638, 590), Image.Resampling.LANCZOS)
            tiles.append(tile)
    h = max(t.height for t in tiles)
    sheet = Image.new('RGB', (1280, h+32), '#171c24')
    for i, (title, tile) in enumerate(zip(('Source', label), tiles)):
        sheet.paste(tile, (640*i+(640-tile.width)//2, 32+(h-tile.height)//2))
        ImageDraw.Draw(sheet).text((640*i+10, 5), f'{title}   /   slot {slot}',
                                   font=ImageFont.load_default(size=17), fill='white')
    return display(sheet, path)
