"""Validated supplied RGB-D observations and source-aware dense reference arrays."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
from aha3d.io import digest, read


def rigid(value):
    pose = np.asarray(value, float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)):
        raise ValueError('Invalid rigid camera pose')
    pose = pose.copy(); pose[3] = [0, 0, 0, 1]
    return pose


def intrinsic(value):
    k = np.asarray(value, float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or not np.allclose(k[[0, 1], [1, 0]], 0)):
        raise ValueError('Invalid camera intrinsics')
    return k


def read_rgbd_manifest(path):
    path = Path(path).resolve(); source = read(path)
    if source.get('schema_version') != 1 or source.get('reference_source') != 'provided_rgbd':
        raise ValueError('Expected provided_rgbd manifest schema_version=1')
    if source.get('registration') != 'same_camera':
        raise ValueError('Explicit same_camera depth registration is required')
    if source.get('camera_convention') not in ('opencv_z_up', 'arkit'):
        raise ValueError('Declare camera convention: opencv_z_up or arkit')
    encoding = source.get('depth_encoding', {})
    if encoding.get('unit') not in ('mm', 'm') or encoding.get('type') not in ('z', 'range'):
        raise ValueError('Depth unit must be mm/m and type must be z/range')
    quality = source.get('confidence_policy', {'type': 'none'})
    if quality.get('type') not in ('none', 'arkit'):
        raise ValueError('Unknown confidence policy')
    minimum = quality.get('minimum', 1)
    if quality['type'] == 'arkit' and (type(minimum) is not int or minimum not in (0, 1, 2)):
        raise ValueError('ARKit confidence minimum must be 0, 1 or 2')
    frames = source.get('frames', [])
    if not frames: raise ValueError('No RGB-D frames')
    result = []; ids = []; times = []; sizes = set()
    for row in frames:
        row = dict(row); identity = row.get('source_frame'); time = row.get('timestamp_seconds')
        if type(identity) is not int or identity < 0 or not isinstance(time, (int, float)) or not np.isfinite(time):
            raise ValueError('Invalid source frame identity/timestamp')
        ids.append(identity); times.append(time)
        for key in ('rgb_size_wh', 'depth_size_wh'):
            size = row.get(key)
            if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
                raise ValueError('Invalid raster size at frame %d' % identity)
        sizes.add(tuple(row['rgb_size_wh'] + row['depth_size_wh']))
        for key in ('rgb', 'depth', 'confidence'):
            if not row.get(key):
                if key == 'confidence' and quality['type'] == 'none': continue
                raise ValueError('Missing %s at frame %d' % (key, identity))
            value = Path(row[key]); value = value if value.is_absolute() else path.parent / value
            if not value.is_file(): raise FileNotFoundError('Missing %s frame %d: %s' % (key, identity, value))
            row[key] = str(value.resolve())
            expected = row.get(key + '_sha256')
            if expected and digest(value) != expected: raise ValueError('Source %s changed at frame %d' % (key, identity))
        with Image.open(row['rgb']) as im:
            if list(im.size) != row['rgb_size_wh']: raise ValueError('RGB raster differs at frame %d' % identity)
        row['c2w'] = rigid(row['c2w']).tolist()
        for key in ('K_rgb', 'K_depth'): row[key] = intrinsic(row[key]).tolist()
        result.append(row)
    if ids != sorted(set(ids)) or np.any(np.diff(times) <= 0):
        raise ValueError('Source frame identities/timestamps must be unique and increasing')
    if len(sizes) != 1: raise ValueError('A dense reference bundle requires consistent native raster sizes')
    return dict(source, frames=result, confidence_policy=dict(quality, minimum=minimum), manifest=str(path))


@dataclass
class ReferenceData:
    rgb: np.ndarray
    points: np.ndarray
    local_points: np.ndarray
    camera_poses: np.ndarray
    intrinsics: np.ndarray
    frame_indices: np.ndarray
    timestamps_seconds: np.ndarray
    valid: np.ndarray
    non_edge: np.ndarray
    sensor_confidence: np.ndarray | None
    world_transform: np.ndarray
    metadata: dict


def load_reference_bundle(path):
    path = Path(path)
    supplied = (path/'provided_reference.json').exists()
    meta = read(path/'provided_reference.json') if supplied else read(path/'inputs.json')
    if supplied:
        for filename in ('inputs.npz','geometry.npz','cameras.json','rgb_cameras.json','observations.json'):
            if digest(path/filename) != meta['artifacts'][filename]:
                raise ValueError('Provided reference artifact changed: '+filename)
    with np.load(path/'inputs.npz', allow_pickle=False) as z:
        rgb, ids, times = z['rgb'], z['frame_indices'], z['timestamps_seconds']
    filename = 'geometry.npz' if supplied else 'predictions.npz'
    with np.load(path/filename, allow_pickle=False) as z:
        points, local, poses, k, edge = (z[n] for n in ('points', 'local_points', 'camera_poses', 'intrinsics', 'non_edge'))
        valid = z['valid'].astype(bool) if supplied else np.isfinite(z['conf'][..., 0]) & (z['conf'][..., 0] > 0)
        sensor = z['sensor_confidence'] if supplied else None
    shape = rgb.shape[:-1]
    if (rgb.ndim != 4 or rgb.shape[-1] != 3 or points.shape != rgb.shape or local.shape != rgb.shape
            or valid.shape != shape or edge.shape != shape or len(ids) != len(rgb)
            or len(times) != len(ids) or ids.tolist() != sorted(set(ids.tolist()))
            or poses.shape != (len(ids), 4, 4) or k.shape != (len(ids), 3, 3)):
        raise ValueError('Dense reference array/frame shape mismatch')
    for pose in poses: rigid(pose)
    for matrix in k: intrinsic(matrix)
    camera = read(path/'cameras.json')
    transform = rigid(camera['world_transform'])
    if ([r['source_frame'] for r in camera['frames']] != ids.tolist()
            or not np.allclose([r['c2w'] for r in camera['frames']], transform @ poses, atol=1e-4)
            or not np.allclose([r['intrinsics'] for r in camera['frames']], k, atol=1e-5)
            or camera['processed_size_wh'] != [rgb.shape[2], rgb.shape[1]]):
        raise ValueError('Reference camera identity/calibration mismatch')
    valid &= np.isfinite(local).all(-1) & np.isfinite(points).all(-1) & (local[..., 2] > 0)
    return ReferenceData(rgb, points, local, poses, k, ids, times, valid, edge.astype(bool), sensor, transform, meta)


def depth_for_camera(reference, source_frame, K, c2w, size_wh, grid_wh):
    """Validity-aware nearest Z buffer in the actual RGB camera, with no depth filling."""
    gw, gh = grid_wh; buffer = np.full(gw*gh, np.inf)
    indices = np.flatnonzero(reference.frame_indices == source_frame)
    if not len(indices): return buffer.reshape(gh, gw), np.zeros((gh, gw), bool)
    i = int(indices[0]); mask = reference.valid[i] & reference.non_edge[i]
    points = reference.points[i][mask]
    t = reference.world_transform
    world = points @ t[:3, :3].T + t[:3, 3]
    pose = rigid(c2w); camera = (world-pose[:3, 3]) @ pose[:3, :3]
    good = np.isfinite(camera).all(1) & (camera[:, 2] > 1e-6)
    camera = camera[good]
    uv = camera @ intrinsic(K).T; uv = uv[:, :2] / uv[:, 2:]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < size_wh[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size_wh[1])
    xy = np.floor(uv[inside] * np.array([gw/size_wh[0], gh/size_wh[1]])).astype(int)
    np.minimum.at(buffer, xy[:, 1]*gw+xy[:, 0], camera[inside, 2])
    depth = buffer.reshape(gh, gw)
    return depth, np.isfinite(depth)
