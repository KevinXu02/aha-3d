"""Map calibrated observation slots to Pi3X world points for on-demand measurements."""
from pathlib import Path

import numpy as np

from aha3d.io import read


def prediction_transform(path, cameras):
    alignment = path / 'capture_alignment.json'
    return np.asarray(read(alignment)['transform'] if alignment.is_file()
                      else cameras.get('world_transform', np.eye(4)))


def predictions(config, data, slots):
    """Return processed XYZ and confidence rasters indexed by observation slot."""
    path = Path(config['pi3x'])
    meta = read(path / 'inputs.json')
    transform = prediction_transform(path, data.cameras)
    with np.load(path / 'predictions.npz') as archive:
        points, logits = archive['points'], archive['conf'][..., 0]
    result = {}
    for slot in set(slots):
        if not 0 <= slot < len(data.frames):
            raise ValueError('Invalid observation slot')
        i = meta['frame_indices'].index(data.frames[slot]['source_frame'])
        if list(points[i].shape[1::-1]) != meta['processed_size_wh']:
            raise ValueError('Pi3X prediction and processed rasters differ')
        world = points[i] @ transform[:3, :3].T + transform[:3, 3]
        result[slot] = world, 1 / (1 + np.exp(-np.clip(logits[i], -80, 80)))
    return result


def mask_lifter(config, data, slots):
    """Sample only points observed in the masked frame, never a reprojected cloud."""
    from PIL import Image
    if config.get('pi3x') and (Path(config['pi3x']) / 'predictions.npz').is_file():
        rasters = predictions(config, data, slots)

        def lift(slot, mask):
            xyz, confidence = rasters[slot]
            selected = np.asarray(Image.fromarray(mask).resize(xyz.shape[1::-1], Image.Resampling.NEAREST))
            return xyz[selected & (confidence > .5) & np.isfinite(xyz).all(axis=-1)]
        return lift

    if not config.get('reference'):
        raise ValueError('sam3_measure requires Pi3X predictions or a reference with frame_slot and pixel_yx')
    with np.load(config['reference']) as archive:
        xyz, source, pixels = archive['vertices'], archive['frame_slot'], archive['pixel_yx']
        valid = np.isfinite(xyz).all(axis=1)
        if 'measurement_valid' in archive:
            valid &= archive['measurement_valid'].astype(bool)
        if 'layer' in archive:
            valid &= archive['layer'] == 0
        ids = archive['frame_indices'].tolist() if 'frame_indices' in archive else None
    w, h = data.cameras['processed_size_wh']
    y, x = pixels.T
    valid &= (x >= 0) & (x < w) & (y >= 0) & (y < h)

    def lift(slot, mask):
        index = ids.index(data.frames[slot]['source_frame']) if ids is not None else slot
        keep = valid & (source == index)
        u = ((x[keep] + .5) * mask.shape[1] / w).astype(int)
        v = ((y[keep] + .5) * mask.shape[0] / h).astype(int)
        return xyz[keep][mask[v, u]]
    return lift
