"""Program checks for source-photo textures (recipe `texture_guards`; numpy only, also in Blender).

Guards against the texture artifacts the model reported in the fixed-pipeline runs (repeated
blocks in 28 of 32 runs, foreground silhouettes painted onto surfaces in 10, wrong tile scale
in 9):

- photo pixels that do not belong to the target surface are masked out before camera
  projection and planar completion: the rendered root map of the stage scene (eroded by a
  margin, against small photo/scene misalignment) and, for floor and wall planes, the source
  photo's floor/wall segmentation when the reference provides it;
- an entry that fails a check is skipped and the other entries are applied;
- box_repeat crops must lie on the target (or another object of its material); their tile
  sizes are measured on the 3D surface by the swatch builder (source_texture_blender).

Masks here are boolean arrays with row 0 at the TOP of the photo.
"""
import numpy as np

DEFAULTS = dict(margin_px=3, skip_failed=True, min_crop_on_target=0.6,
                min_patch_on_target=0.9, class_masks=None)
CLASS_MIN_FRACTION = 0.01


def validate(value):
    """Complete settings from a recipe value; unknown keys are rejected."""
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError('texture_guards must be an object with keys ' + ', '.join(sorted(DEFAULTS)))
    settings = dict(DEFAULTS, **value)
    if type(settings['margin_px']) is not int or not 0 <= settings['margin_px'] <= 32:
        raise ValueError('texture_guards margin_px must be an integer in [0, 32]')
    if type(settings['skip_failed']) is not bool:
        raise ValueError('texture_guards skip_failed must be boolean')
    for key in ('min_crop_on_target', 'min_patch_on_target'):
        if type(settings[key]) not in (int, float) or not 0 <= settings[key] <= 1:
            raise ValueError('texture_guards %s must be in [0, 1]' % key)
    if settings['class_masks'] is not None and not isinstance(settings['class_masks'], str):
        raise ValueError('texture_guards class_masks must be a path or null')
    return settings


def dilate(mask, radius):
    """4-neighbour dilation, `radius` steps; the image border is not a neighbour."""
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(int(radius)):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def erode(mask, radius):
    return ~dilate(~np.asarray(mask, dtype=bool), radius)


def resample(mask, size):
    """Nearest-neighbour resize of a (h, w) array to size = (width, height)."""
    mask = np.asarray(mask)
    h, w = mask.shape[:2]
    width, height = size
    ys = np.minimum(((np.arange(height) + .5) * h / height).astype(int), h - 1)
    xs = np.minimum(((np.arange(width) + .5) * w / width).astype(int), w - 1)
    return mask[ys][:, xs]


def sample(mask, points, size):
    """Values of `mask` at source-pixel points (x right, y down) of an image of size (w, h)."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    p = np.asarray(points, dtype=float)
    finite = np.isfinite(p).all(axis=-1)
    q = np.where(finite[..., None], p, 0)
    x = np.clip((q[..., 0] * w / size[0]).astype(int), 0, w - 1)
    y = np.clip((q[..., 1] * h / size[1]).astype(int), 0, h - 1)
    return mask[y, x] & finite


def push_pull_fill(image, known):
    """Fill unknown pixels from known ones by pyramid averaging; known pixels are unchanged."""
    image = np.asarray(image, dtype=np.float32)
    known = np.asarray(known, dtype=bool)
    if not known.any():
        raise ValueError('push-pull fill needs at least one known pixel')
    if known.all():
        return image.copy()
    h, w = known.shape
    if h == 1 and w == 1:
        return image.copy()
    weight = known.astype(np.float32)
    H, W = h + h % 2, w + w % 2
    padded = np.zeros((H, W) + image.shape[2:], np.float32)
    padded_weight = np.zeros((H, W), np.float32)
    padded[:h, :w] = image * weight.reshape(weight.shape + (1,) * (image.ndim - 2))
    padded_weight[:h, :w] = weight
    total = padded.reshape(H // 2, 2, W // 2, 2, *image.shape[2:]).sum(axis=(1, 3))
    count = padded_weight.reshape(H // 2, 2, W // 2, 2).sum(axis=(1, 3))
    coarse_known = count > 0
    coarse = total / np.maximum(count, 1e-9).reshape(count.shape + (1,) * (image.ndim - 2))
    filled = push_pull_fill(coarse, coarse_known)
    up = np.repeat(np.repeat(filled, 2, axis=0), 2, axis=1)[:h, :w]
    return np.where(known.reshape(known.shape + (1,) * (image.ndim - 2)), image, up)


def surface_class(normals, areas, centers, camera, up=(0., 0., 1.)):
    """'floor' or 'wall' when at least 80% of the face area is one of them, else None."""
    normals, areas, centers = (np.asarray(v, dtype=float) for v in (normals, areas, centers))
    total = areas.sum()
    if total <= 0:
        return None
    upness = normals @ np.asarray(up, dtype=float)
    below = centers[:, 2] < np.asarray(camera, dtype=float)[2]
    if areas[(upness > .9) & below].sum() >= .8 * total:
        return 'floor'
    if areas[np.abs(upness) < .3].sum() >= .8 * total:
        return 'wall'
    return None


def load_class_masks(path):
    """{class: (h, w) bool, top-left} from a SAM3 reference bundle (first frame), or {}."""
    if not path:
        return {}
    data = np.load(path)
    return {name: np.asarray(data[name][0], dtype=bool) for name in data.files
            if name != 'frame_indices' and data[name].ndim == 3}


def class_allowed(masks, name, size, margin):
    """Eroded class mask at size = (width, height), or None when absent or too small to trust."""
    mask = masks.get(name) if name else None
    if mask is None or mask.mean() < CLASS_MIN_FRACTION:
        return None
    return erode(resample(mask, size), margin)


def crop_window(mask, bounds):
    """The part of a top-left mask under bottom-left normalized crop bounds [u0, v0, u1, v1]."""
    h, w = mask.shape
    u0, v0, u1, v1 = bounds
    r0, c0 = int((1 - v1) * h), int(u0 * w)
    return mask[r0:max(r0 + 1, int(np.ceil((1 - v0) * h))), c0:max(c0 + 1, int(np.ceil(u1 * w)))]


def crop_check(bounds, own, ids, masks, surface, minimum):
    """The box_repeat crop rule; returns its statistics or raises ValueError.

    A crop on its own target always passes. A floor/wall target otherwise needs the crop on
    that surface's photo segmentation. A furniture target may take a swatch of the same
    material from another object, so only a crop mostly on the room's segmented floor/walls,
    or on nothing in the 3D scene, fails."""
    size = (own.shape[1], own.shape[0])
    on_target = float(crop_window(own, bounds).mean())
    empty = float(crop_window(np.asarray(ids) < 0, bounds).mean())
    stats = dict(crop_on_target=on_target, crop_on_nothing=empty)
    if on_target >= minimum:
        return stats
    if surface in ('floor', 'wall'):
        segmented = masks.get(surface)
        if segmented is None or segmented.mean() < CLASS_MIN_FRACTION:
            raise ValueError('box_repeat crop lies %.0f%% off its %s target' % (100 * (1 - on_target), surface))
        inside = float(crop_window(resample(segmented, size), bounds).mean())
        stats['crop_on_' + surface] = inside
        if inside < minimum:
            raise ValueError("box_repeat crop lies %.0f%% outside the photo's %s" % (100 * (1 - inside), surface))
        return stats
    room = [m for name, m in masks.items() if name in ('floor', 'wall') and m.mean() >= CLASS_MIN_FRACTION]
    if room:
        background = float(crop_window(resample(np.logical_or.reduce(room), size), bounds).mean())
        stats['crop_on_room'] = background
        if background > 1 - minimum:
            raise ValueError("box_repeat crop lies %.0f%% on the room's floor/walls, not on furniture" % (100 * background))
    if empty > 1 - minimum:
        raise ValueError('box_repeat crop lies %.0f%% on nothing in the 3D scene' % (100 * empty))
    return stats


def tile_size(points, normal, low=.02, high=5.):
    """World tile sizes [x, y, z] from crop-corner hits on one surface: the in-plane extents of
    the hits; the normal axis gets their mean (it only matters on faces turned that way)."""
    points = np.asarray(points, dtype=float)
    extent = np.ptp(points, axis=0)
    axis = int(np.argmax(np.abs(np.asarray(normal, dtype=float))))
    plane = [i for i in range(3) if i != axis]
    sizes = extent.copy()
    sizes[axis] = extent[plane].mean()
    if not np.all(np.isfinite(sizes)) or extent[plane].min() <= 0:
        raise ValueError('crop corners do not span the target surface')
    return [float(v) for v in np.clip(sizes, low, high)]
