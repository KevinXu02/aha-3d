"""Smooth side-by-side: a continuous camera through a chosen stretch of source photos.

    python sbs_smooth.py plan SOURCE_CAMERAS.json FIRST LAST OUT_DIR [--fps 24]
        -> OUT_DIR/cameras.json (same schema as source_cameras.json; one entry per video frame, so
           render_frames.py --source-cameras renders it frame by frame) and OUT_DIR/timeline.json
    python sbs_smooth.py compose OUT_DIR ASTRA_RGB_DIR AHA_RGB_DIR FINAL_DIR   (-> source.mp4, astra.mp4, aha.mp4)

Photos FIRST..LAST are 1-based indices among the non-cut photos. The camera passes exactly through every
photo position and view direction: positions and look-at points (centre + 1.5 m along the view axis) follow Catmull-Rom splines through
the photos, with world +Z up (roll dropped). Each photo-to-photo segment lasts long enough to keep the turn under
TURN_DEG_S and the move under MOVE_M_S. The source panel crossfades between the two photos of the segment.
"""
import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

TURN_DEG_S, MOVE_M_S, MIN_SEG_S, LOOK = 35., .45, .45, 1.5


def catmull(p0, p1, p2, p3, t):
    return .5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def look_c2w(pos, target):
    f = target - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.])
    if np.linalg.norm(r) < 1e-6:
        r = np.array([1., 0, 0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)  # OpenCV: x right, y down, z forward
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, d, f, pos
    return m


def plan(src, first, last, out, fps):
    cams = json.loads(Path(src).read_text())
    frames = cams['frames']
    photo_indices = [i for i, frame in enumerate(frames) if 'cut' not in frame]
    if not 1 <= first <= last <= len(photo_indices) or fps <= 0:
        raise ValueError('Choose a valid 1-based photo range and positive FPS')
    photos = frames[photo_indices[first - 1]:photo_indices[last - 1] + 1]
    if any('cut' in photo for photo in photos):
        raise ValueError('The selected photos span a camera cut; select a continuous range')
    P = np.array([np.array(f['c2w'])[:3, 3] for f in photos])
    F = np.array([np.array(f['c2w'])[:3, 2] for f in photos])
    T = P + LOOK * F
    frames, timeline = [], []
    for i in range(len(photos) - 1):
        cos = np.clip(np.dot(F[i], F[i + 1]), -1, 1)
        dur = max(MIN_SEG_S, np.degrees(np.arccos(cos)) / TURN_DEG_S, np.linalg.norm(P[i + 1] - P[i]) / MOVE_M_S)
        n = max(2, int(round(dur * fps)))
        idx = [max(0, i - 1), i, i + 1, min(len(photos) - 1, i + 2)]
        for s in range(n):
            t = s / n
            pos = catmull(*P[idx], t)
            tgt = catmull(*T[idx], t)
            frames.append({'c2w': look_c2w(pos, tgt).tolist()})
            timeline.append({'a': photos[i]['image'], 'b': photos[i + 1]['image'], 'alpha': (lambda u: u * u * (3 - 2 * u))(min(1., max(0., (t - .35) / .3)))})
    frames.append({'c2w': look_c2w(P[-1], T[-1]).tolist()})
    timeline.append({'a': photos[-1]['image'], 'b': photos[-1]['image'], 'alpha': 0.})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'cameras.json').write_text(json.dumps({'intrinsics': cams['intrinsics'], 'frames': frames,
                                                  'source': {'cameras': str(src), 'photos': [first, last]}}))
    (out / 'timeline.json').write_text(json.dumps({'fps': fps, 'frames': timeline}))
    print(json.dumps({'photos': len(photos), 'frames': len(frames), 'seconds': round(len(frames) / fps, 1)}))


def compose(plan_dir, astra, aha, out):
    """Write OUT/source.mp4, OUT/astra.mp4, OUT/aha.mp4: three separate, frame-aligned videos (no text)."""
    plan_dir, out = Path(plan_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tl = json.loads((plan_dir / 'timeline.json').read_text())
    frame_count = len(tl['frames'])
    for directory in (astra, aha):
        for frame in range(1, frame_count + 1):
            path = Path(directory) / f'{frame:04d}.png'
            if not path.is_file():
                raise FileNotFoundError(path)
    w, h = Image.open(Path(aha) / '0001.png').size
    w2, h2 = w - w % 2, h - h % 2
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    enc = ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-vf', 'crop=%d:%d:0:0' % (w2, h2)]
    proc = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (w, h),
                             '-r', str(tl['fps']), '-i', '-'] + enc + [str(out / 'source.mp4')], stdin=subprocess.PIPE)
    cache = {}

    def photo(p):
        if p not in cache:
            cache.clear() if len(cache) > 4 else None
            cache[p] = Image.open(p).convert('RGB').resize((w, h), Image.LANCZOS)
        return cache[p]
    for fr in tl['frames']:
        proc.stdin.write(np.asarray(Image.blend(photo(fr['a']), photo(fr['b']), fr['alpha'])).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
    for name, d in (('astra.mp4', astra), ('aha.mp4', aha)):
        subprocess.run([ff, '-y', '-loglevel', 'error', '-framerate', str(tl['fps']), '-start_number', '1', '-i', str(Path(d) / '%04d.png'),
                                     '-frames:v', str(frame_count), '-vf', 'scale=%d:%d,crop=%d:%d:0:0' % (w, h, w2, h2),
                                     '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(out / name)], check=True)
    print(json.dumps({'out': str(out), 'frames': len(tl['frames'])}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('plan')
    a.add_argument('cameras')
    a.add_argument('first', type=int)
    a.add_argument('last', type=int)
    a.add_argument('out')
    a.add_argument('--fps', type=int, default=24)
    b = sub.add_parser('compose')
    b.add_argument('plan_dir')
    b.add_argument('astra')
    b.add_argument('aha')
    b.add_argument('out')
    A = p.parse_args()
    if A.cmd == 'plan':
        plan(A.cameras, A.first, A.last, A.out, A.fps)
    else:
        compose(A.plan_dir, A.astra, A.aha, A.out)
