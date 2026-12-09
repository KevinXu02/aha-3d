"""Dense source trajectory for one room: every original capture photo of the room's span, with COLMAP poses
aligned into the room world by a Sim(3) fit on the frames the room was built from.

    python source_cameras.py ROOM_REF_DIR CAPTURE_DIR OUT.json

ROOM_REF_DIR: ordered room photos in rgb/ and aligned poses in predicted_cameras_native.json
CAPTURE_DIR : undistorted originals with EXIF capture times in images/, same-name thumbnails in images_8/,
              and a single PINHOLE or SIMPLE_PINHOLE COLMAP reconstruction in sparse/0/

Room frames are matched to original photos by thumbnail. Consecutive room frames up to MAX_GAP photos
apart are filled with every photo between them; larger gaps are cuts. All output cameras (including the
room frames) use COLMAP poses and the single COLMAP pinhole intrinsics, camera-to-world OpenCV, room world.
"""
import datetime
import json
import os
import struct
import sys

import numpy as np
from PIL import Image

MAX_GAP = 11


def read_cameras(path):
    with open(path, 'rb') as f:
        (n,) = struct.unpack('<Q', f.read(8))
        cams = {}
        for _ in range(n):
            cid, model, w, h = struct.unpack('<iiQQ', f.read(24))
            count = {0: 3, 1: 4}[model]
            cams[cid] = (model, w, h, struct.unpack('<%dd' % count, f.read(8 * count)))
    return cams


def read_images(path):
    out = {}
    with open(path, 'rb') as f:
        (n,) = struct.unpack('<Q', f.read(8))
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack('<idddddddi', f.read(64))
            name = b''
            while (c := f.read(1)) != b'\0':
                if not c:
                    raise ValueError('Unexpected end of COLMAP image name')
                name += c
            (npts,) = struct.unpack('<Q', f.read(8))
            f.seek(24 * npts, 1)
            out[name.decode()] = (np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid)
    return out


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    scale = np.trace(np.diag(s) @ d) / (a ** 2).sum(1).mean()
    return scale, r, md - scale * r @ ms


def capture_time(path):
    with Image.open(path) as photo:
        ex = photo.getexif().get_ifd(0x8769)
    if 36867 not in ex:
        return None
    t = datetime.datetime.strptime(ex[36867], '%Y:%m:%d %H:%M:%S')
    return t + datetime.timedelta(milliseconds=int(str(ex.get(37521, '0'))[:3].ljust(3, '0')))


def main(room_dir, capture, out_path):
    names = sorted(os.listdir(os.path.join(capture, 'images_8')))

    def thumb(p):
        return np.asarray(Image.open(p).convert('L').resize((64, 36)), dtype=np.float32)
    thumbs = np.stack([thumb(os.path.join(capture, 'images_8', n)) for n in names])
    rgb = os.path.join(room_dir, 'rgb')
    room_files = sorted(os.listdir(rgb))
    matched, errors = [], []
    for f in room_files:
        e = ((thumbs - thumb(os.path.join(rgb, f))) ** 2).mean((1, 2))
        matched.append(int(e.argmin()))
        errors.append(float(e.min()))
    order = []
    for i, k in enumerate(matched):
        if i and 0 < k - matched[i - 1] <= MAX_GAP:
            order.extend(range(matched[i - 1] + 1, k))
        elif i:
            order.append(None)  # cut
        order.append(k)
    pred = json.load(open(os.path.join(room_dir, 'predicted_cameras_native.json')))['frames']
    images = read_images(os.path.join(capture, 'sparse/0/images.bin'))
    (model, w, h, params), = read_cameras(os.path.join(capture, 'sparse/0/cameras.bin')).values()
    fx, fy, cx, cy = params if model == 1 else (params[0], params[0], params[1], params[2])

    def c2w(name):
        q, t, _ = images[name]
        r = qmat(q)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = r.T, -r.T @ t
        return m
    col = np.stack([c2w(names[k])[:3, 3] for k in matched])
    tgt = np.stack([np.array(p['c2w'])[:3, 3] for p in pred])
    s, r, t = umeyama(col, tgt)
    residual = np.linalg.norm((s * (r @ col.T)).T + t - tgt, axis=1)
    rot_err = []
    for k, p in zip(matched, pred):
        a = r @ c2w(names[k])[:3, :3]
        b = np.array(p['c2w'])[:3, :3]
        rot_err.append(float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))))
    frames, times = [], []
    for k in order:
        if k is None:
            frames.append({'cut': True})
            continue
        m = c2w(names[k])
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = r @ m[:3, :3], s * r @ m[:3, 3] + t
        times.append(capture_time(os.path.join(capture, 'images', names[k])))
        frames.append({'photo_index': k, 'image': os.path.join(capture, 'images', names[k]), 'colmap_name': names[k],
                       'room_frame': matched.index(k) if k in matched else None, 'capture_time_s': (times[-1] - times[0]).total_seconds() if times[-1] and times[0] else None,
                       'c2w': world.tolist()})
    out = {'convention': 'camera-to-world OpenCV (right,down,forward); room world (same as the final scene)',
           'intrinsics': {'width': w, 'height': h, 'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy, 'source': 'COLMAP sparse/0'},
           'sim3_colmap_to_room': {'scale': s, 'rotation': r.tolist(), 'translation': t.tolist()},
           'fit': {'room_frames': len(matched), 'centre_residual_m': {'median': float(np.median(residual)), 'max': float(residual.max())},
                   'rotation_error_deg': {'median': float(np.median(rot_err)), 'max': float(max(rot_err))},
                   'thumbnail_match_max_mse': max(errors)},
           'photos': sum(1 for f in frames if 'cut' not in f), 'cuts': sum(1 for f in frames if 'cut' in f),
           'capture_span_s': (times[-1] - times[0]).total_seconds() if times[-1] and times[0] else None, 'frames': frames}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(out, open(out_path, 'w'), indent=1)
    print(os.path.basename(room_dir), 'photos', out['photos'], 'cuts', out['cuts'], 'span_s', out['capture_span_s'],
          'fit', json.dumps(out['fit']))


if __name__ == '__main__':
    main(*sys.argv[1:4])
