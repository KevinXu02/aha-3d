"""One read-only measured raster per observation, built in bounded chunks."""
from contextlib import ExitStack
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from aha3d.io import file_record, read, write
from .reference_points import prediction_transform


class Grid:
    def __init__(self, path):
        self.data = np.load(path, mmap_mode='r')
        self.xyz = self.data['xyz']
        self.valid = self.data['valid']
        self.confidence = self.data['confidence'] if 'confidence' in self.data.dtype.names else None

    def patch(self, slot, xy, radius=1):
        """Clipped structured array around an integer processed pixel."""
        x, y = xy
        n, h, w = self.valid.shape
        if not (0 <= slot < n and 0 <= x < w and 0 <= y < h and radius >= 0):
            raise ValueError('Invalid grid pixel or radius')
        return self.data[slot, max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]

    def release(self):
        _release(self.data)

    def frames(self):
        for i, frame in enumerate(self.data):
            yield frame
            if i % 16 == 15:
                _release(self.data)


def _release(array):
    # Let a long sequential scan release resident file pages on Linux.
    if hasattr(mmap, 'MADV_DONTNEED'):
        array._mmap.madvise(mmap.MADV_DONTNEED)


def _chunks(path, keys, count):
    """Read matching leading rows directly from compressed C-order NPY members."""
    with ZipFile(path) as archive, ExitStack() as stack:
        arrays = {}
        for key in keys:
            stream = stack.enter_context(archive.open(key + '.npy'))
            fmt = np.lib.format
            version = fmt.read_magic(stream)
            header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
            shape, fortran, dtype = header(stream)
            if fortran or dtype.hasobject:
                raise ValueError('Expected C-order numeric reference arrays')
            arrays[key] = stream, shape, dtype
        if any(s[0] != shape[0] for _, s, _ in arrays.values()):
            raise ValueError('Mismatched reference array lengths')
        for start in range(0, shape[0], count):
            n = min(count, shape[0] - start)
            yield start, {k: np.frombuffer(f.read(int(dtype.itemsize*n*np.prod(s[1:]))), dtype)
                          .reshape(n, *s[1:]) for k, (f, s, dtype) in arrays.items()}


def _build(dest, path, cameras, sources, raw, keys):
    w, h = cameras['processed_size_wh']
    poses = np.asarray([f['c2w'] for f in cameras['frames']])
    slots = {source: i for i, source in enumerate(sources)}
    if raw:
        meta = read(path.parent / 'inputs.json')
        if meta['processed_size_wh'] != [w, h]:
            raise ValueError('Pi3X prediction and processed rasters differ')
        ids = meta['frame_indices']
        transform = prediction_transform(path.parent, cameras)
    else:
        with np.load(path) as archive:
            ids = archive['frame_indices'] if 'frame_indices' in archive else sources
    mapping = np.array([slots.get(i, -1) for i in ids])
    fields = [('xyz', 'f4', 3), ('valid', '?')]
    if keys & {'conf', 'confidence'}:
        fields.append(('confidence', 'f4'))
    if 'colors' in keys:
        fields.append(('colors', 'u1', 3))
    grid = np.lib.format.open_memmap(dest, 'w+', fields, (len(sources), h, w))
    with grid._mmap:
        for step, (start, a) in enumerate(_chunks(path, keys, 1 if raw else 262144)):
            if raw:
                i = mapping[start]
                if i < 0:
                    continue
                if a['points'].shape[1:] != (h, w, 3):
                    raise ValueError('Pi3X prediction and processed rasters differ')
                xyz = a['points'][0] @ transform[:3, :3].T + transform[:3, 3]
                grid['xyz'][i] = xyz
                grid['valid'][i] = np.isfinite(xyz).all(-1) & ((xyz-poses[i,:3,3]) @ poses[i,:3,2] > 0)
                if 'conf' in a:
                    grid['confidence'][i] = 1 / (1 + np.exp(-np.clip(a['conf'].reshape(h, w), -80, 80)))
            else:
                _scatter(grid, a, mapping, poses)
            if step % 16 == 15:
                grid.flush()
                _release(grid)
        grid.flush()


def _scatter(grid, a, mapping, poses):
    _, h, w = grid.shape
    f = a['frame_slot']
    y, x = a['pixel_yx'].T
    good = (f >= 0) & (f < len(mapping)) & (y >= 0) & (y < h) & (x >= 0) & (x < w)
    good &= np.isfinite(a['vertices']).all(1)
    if 'measurement_valid' in a:
        good &= a['measurement_valid'].astype(bool)
    if 'layer' in a:
        good &= a['layer'] == 0
    j = np.flatnonzero(good)
    i = mapping[f[j]]
    j = j[i >= 0]
    i = i[i >= 0]
    pixel = (i*h + y[j])*w + x[j]
    flat = grid.reshape(-1)

    def depth(points, slots):
        return np.einsum('ij,ij->i', points-poses[slots,:3,3], poses[slots,:3,2])
    z = depth(a['vertices'][j], i)
    if np.any(np.diff(pixel) <= 0):
        order = np.lexsort((np.where(z > 0, z, np.inf), pixel))
        first = order[np.r_[True, np.diff(pixel[order]) != 0]]
        pixel, i, j, z = pixel[first], i[first], j[first], z[first]
    # Reordered clouds can touch the entire output in one chunk. Write sorted
    # frame ranges separately so dirty pages stay bounded even in that case.
    if len(i) and i[-1] - i[0] > 16:
        cuts = np.flatnonzero(np.diff(i // 16)) + 1
        for rows in np.split(np.arange(len(i)), cuts):
            _store(flat, pixel[rows], j[rows], i[rows], z[rows], depth, a)
            grid.flush()
            _release(grid)
    else:
        _store(flat, pixel, j, i, z, depth, a)


def _store(flat, pixel, j, i, z, depth, a):
    keep = z > 0
    seen = flat['valid'][pixel]
    if seen.any():
        keep[seen] &= z[seen] < depth(flat['xyz'][pixel[seen]], i[seen])
    pixel, j = pixel[keep], j[keep]
    flat['xyz'][pixel] = a['vertices'][j]
    flat['valid'][pixel] = True
    for key in ('confidence', 'colors'):
        if key in a:
            value = a[key][j]
            if key == 'colors':
                value = value[:, :3] * (255 if value.dtype.kind == 'f' and value.max(initial=0) <= 1 else 1)
            flat[key][pixel] = value


def grid_sources(context):
    """Select the measured layers or raw prediction files for both grid and cache identity."""
    if reference := context.get('reference'):
        with np.load(reference) as archive:
            keys = set(archive.files)
        if {'vertices', 'frame_slot', 'pixel_yx'} <= keys:
            return [Path(reference)], keys
    if context.get('pi3x'):
        bundle = Path(context['pi3x'])
        if (bundle / 'predictions.npz').is_file():
            files = [bundle / 'predictions.npz', bundle / 'inputs.json', bundle / 'capture_alignment.json']
            return [p for p in files if p.is_file()], None
    return [], None


def open_grid(context, scratch=None):
    """Return None for camera-only inputs. Scratch belongs to one bound run."""
    if not isinstance(context, dict):
        scratch = scratch or Path(context).resolve().parent / 'survey'
        context = read(context)
    files, keys = grid_sources(context)
    if not files:
        return None
    path = files[0]
    raw = keys is None
    if raw:
        with np.load(path) as archive:
            keys = {'points', 'conf'} & set(archive.files)
    else:
        keys &= {'vertices', 'frame_slot', 'pixel_yx', 'measurement_valid', 'layer', 'confidence', 'colors'}
    cameras = read(context['cameras'])
    sources = [f['source_frame'] for f in read(context['frames'])['frames']]
    scratch = Path(scratch or Path(context.get('starter_scene', 'scene.blend')).parent / 'survey')
    dest = scratch / ('predictions' if raw else 'layers')
    files.append(Path(context['cameras']))
    binding = dict(sources=sources, files={str(p.resolve()): file_record(p) for p in files})
    if not dest.exists():
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=scratch) as tmp:
            stage = Path(tmp) / 'grid'
            stage.mkdir()
            _build(stage / 'data.npy', path, cameras, sources, raw, keys)
            write(stage / 'binding.json', binding)
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if read(dest / 'binding.json') != binding:
        raise ValueError('Survey scratch belongs to different inputs. Choose fresh scratch.')
    return Grid(dest / 'data.npy')
