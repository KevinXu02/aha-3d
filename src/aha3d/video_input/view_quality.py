"""Source-raster quality measurements; scores are preferences, not rejection gates.

Metadata-keyed caching detects ordinary file replacement, not byte identity.
Sharpness depends on scene texture; compare nearby views or the same object.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


MAX_EDGE = 960


def _variance(grey):
    if min(grey.shape) < 3:
        return 0.0
    lap = (-4 * grey[1:-1, 1:-1] + grey[:-2, 1:-1] + grey[2:, 1:-1]
           + grey[1:-1, :-2] + grey[1:-1, 2:])
    return float(lap.var())


@lru_cache(maxsize=2048)
def _measure(path, size, mtime_ns, bbox):
    # size/mtime_ns are deliberately part of the cache key, not a content hash.
    with Image.open(path) as image:
        width, height = image.size
        requested = (0., 0., float(width), float(height)) if bbox is None else bbox
        x0, y0, x1, y1 = requested
        if not all(np.isfinite(requested)) or x1 <= x0 or y1 <= y0:
            raise ValueError('Quality box must be finite original-raster xyxy pixels')
        box = (max(0, min(width, int(np.floor(x0)))), max(0, min(height, int(np.floor(y0)))),
               max(0, min(width, int(np.ceil(x1)))), max(0, min(height, int(np.ceil(y1)))))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Quality box does not intersect source raster')
        crop = image.crop(box).convert('L')
        crop.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
        grey = np.asarray(crop, dtype=np.float32)
    sharpness = _variance(grey)
    # Local tiles retain blur evidence from textured furniture in a mostly bare room.
    tiles = [_variance(tile) for row in np.array_split(grey, 4, axis=0)
             for tile in np.array_split(row, 4, axis=1) if min(tile.shape) >= 3]
    local = float(np.percentile(tiles, 75)) if tiles else sharpness
    clipped = float(((grey <= 5) | (grey >= 250)).mean())
    exposure = 1.0 - .9 * clipped
    score = float(np.sqrt(1.0 + .5 * sharpness + .5 * local) * exposure)
    pixels = int((box[2] - box[0]) * (box[3] - box[1]))
    usable = float(pixels * (1.0 - clipped))
    return dict(quality_score=score, global_sharpness=sharpness, local_sharpness=local,
                exposure_score=exposure, clipped_fraction=clipped,
                usable_pixels=usable, area_fraction=pixels / (width * height),
                ranking_score=score * usable, bbox=list(box), source_size_wh=[width, height],
                measured_size_wh=[int(grey.shape[1]), int(grey.shape[0])],
                file=dict(size=size, mtime_ns=mtime_ns))


def image_quality(path, bbox=None):
    """Measure full image or original-raster xyxy crop, with a 960px maximum edge.

    ``ranking_score`` is quality times un-clipped crop pixels. It cannot infer
    object occlusion: callers must supply a usable/visible object box themselves.
    Images and source calibration are never modified or upsampled.
    """
    path = Path(path).resolve()
    stat = path.stat()
    box = None if bbox is None else tuple(float(x) for x in bbox)
    if box is not None and len(box) != 4:
        raise ValueError('Quality box requires four xyxy pixel coordinates')
    # Copy nested records too: callers may annotate without poisoning the cache.
    value = _measure(str(path), stat.st_size, stat.st_mtime_ns, box)
    return {key: item.copy() if isinstance(item, (list, dict)) else item for key, item in value.items()}


def score_crop(path, bbox):
    """Return local quality and usable-area ranking for an xyxy pixel box."""
    return image_quality(path, bbox)


def quality_records(data):
    """Return slot/source_frame/path and cached measurements for every source."""
    return [dict(slot=slot, source_frame=frame['source_frame'], path=str(Path(frame['path']).resolve()),
                 **image_quality(frame['path'])) for slot, frame in enumerate(data.frames)]
