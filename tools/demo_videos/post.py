"""Post-process rendered frames into demo videos (numpy + Pillow; ffmpeg from imageio_ffmpeg).

    python post.py interaction ANIMATION.json RENDER_DIR OUT_DIR
        -> OUT_DIR/interaction_{rgb,trace,depth,instance}.mp4 and numbered frame folders
    Add --no-trace for camera and lighting clips.

Depth is the Cycles Depth pass (camera-axis Z) read from uncompressed multilayer EXR; jet colormap
(near blue, far red) with one range per clip: 2nd-98th percentile of valid pixels over the clip.
Trace: Kubric-style point tracks. Surface points of every moving group, at all earlier frames, are
reprojected through the current camera; points behind the rendered surface are drawn faded.
"""
import argparse
import colorsys
import json
import struct
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def read_exr(path):
    """Channels of an uncompressed scanline OpenEXR file (single- or multi-part) as {name: HxW float32}."""
    data = Path(path).read_bytes()
    multipart = bool(struct.unpack_from('<I', data, 4)[0] & 0x1000)
    pos, headers = 8, []
    while True:  # headers: attribute lists ended by a null byte; multipart lists end with an empty header
        header = {}
        while data[pos] != 0:
            end = data.index(b'\0', pos)
            end2 = data.index(b'\0', end + 1)
            size = struct.unpack_from('<i', data, end2 + 1)[0]
            header[data[pos:end].decode()] = data[end2 + 5:end2 + 5 + size]
            pos = end2 + 5 + size
        pos += 1
        headers.append(header)
        if not multipart or data[pos] == 0:
            pos += multipart
            break
    out = {}
    for part, header in enumerate(headers):
        channels, raw, i = [], header['channels'], 0
        while raw[i] != 0:
            end = raw.index(b'\0', i)
            channels.append((raw[i:end].decode(), struct.unpack_from('<i', raw, end + 1)[0]))
            i = end + 17
        if header['compression'][0] != 0:
            raise ValueError('EXR must be uncompressed')
        x0, y0, x1, y1 = struct.unpack('<4i', header['dataWindow'])
        w, h = x1 - x0 + 1, y1 - y0 + 1
        count = struct.unpack('<i', header['chunkCount'])[0] if 'chunkCount' in header else h
        offsets = struct.unpack_from('<%dQ' % count, data, pos)
        pos += 8 * count
        planes = {name: np.empty((h, w), np.float32) for name, _ in channels}
        for off in offsets:
            off += 4 * multipart  # part number
            y, size = struct.unpack_from('<ii', data, off)
            p = off + 8
            for name, kind in channels:
                dtype, nbytes = (np.float16, 2) if kind == 1 else (np.float32, 4) if kind == 2 else (np.uint32, 4)
                planes[name][y - y0] = np.frombuffer(data, dtype, w, p)
                p += w * nbytes
        out.update(planes)
    return out


def depth_of(path):
    ch = read_exr(path)
    key = next(k for k in ch if k.endswith('Depth.Z') or k.endswith('.Z') or k == 'Z')
    return ch[key]


def instance_of(path):
    ch = read_exr(path)
    return np.rint(ch[next(k for k in ch if k.endswith('Object Index.X'))]).astype(np.int64)


def instance_colours(idx):
    """Fixed colour per instance index (golden-ratio hues); 0 (no instance) is black."""
    hue = (idx * .618034) % 1
    sat = .55 + .35 * ((idx * 7) % 3) / 2
    val = .65 + .35 * ((idx * 5) % 2)
    i = (hue * 6).astype(int) % 6
    f = hue * 6 - np.floor(hue * 6)
    p, q, t = val * (1 - sat), val * (1 - f * sat), val * (1 - (1 - f) * sat)
    rgb = np.select([i[..., None] == k for k in range(6)],
                    [np.stack(c, -1) for c in ((val, t, p), (q, val, p), (p, val, t), (p, q, val), (t, p, val), (val, p, q))])
    rgb[idx == 0] = 0
    return (rgb * 255).astype(np.uint8)


def jet(x):
    x = np.clip(x, 0, 1)[..., None]
    rgb = np.concatenate([1.5 - np.abs(4 * x - 3), 1.5 - np.abs(4 * x - 2), 1.5 - np.abs(4 * x - 1)], -1)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def encode(pattern, out, fps, extra=()):
    cmd = [FFMPEG, '-y', '-loglevel', 'error', '-framerate', str(fps), '-start_number', '1', '-i', str(pattern), *extra,
           '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(out)]
    subprocess.run(cmd, check=True)


def decode_check(path):
    """Full decode; returns (frames, seconds)."""
    r = subprocess.run([FFMPEG, '-v', 'error', '-stats', '-i', str(path), '-f', 'null', '-'], capture_output=True, text=True)
    lines = [x for x in r.stderr.replace('\r', '\n').splitlines() if x.strip()]
    errors = [x for x in lines if not x.lstrip().startswith('frame=')]
    if r.returncode or errors:
        raise RuntimeError('decode failed: %s %s' % (path, errors[-3:]))
    last = lines[-1].replace('= ', '=')
    frames = int(last.split('frame=')[1].split()[0])
    hh, mm, ss = last.split('time=')[1].split()[0].split(':')
    return frames, round(int(hh) * 3600 + int(mm) * 60 + float(ss), 3)


def projector(anim, w, h):
    lens, sensor = anim['lens_mm'], anim['sensor_mm']
    fx = lens / sensor * w if anim['sensor_fit'] != 'VERTICAL' else lens / sensor * h
    cx, cy = w / 2 - anim['shift'][0] * max(w, h), h / 2 + anim['shift'][1] * max(w, h)

    def project(cam_world, pts):
        inv = np.linalg.inv(np.asarray(cam_world))
        p = pts @ inv[:3, :3].T + inv[:3, 3]
        z = -p[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = fx * p[:, 0] / z + cx
            v = cy - fx * p[:, 1] / z
        return np.stack([u, v], 1), z
    return project


def interaction(anim_path, render_dir, out, trace=True, clean=False):
    anim = json.loads(Path(anim_path).read_text())
    render_dir, out = Path(render_dir), Path(out)
    if (out / 'rgb').resolve() == (render_dir / 'rgb').resolve():
        raise ValueError('Post-processing output must differ from the rendered frames')
    rendered = sorted(int(x.stem) for x in (render_dir / 'rgb').glob('*.png'))  # previews may skip frames
    step = rendered[1] - rendered[0] if len(rendered) > 1 else 1
    first = Image.open(render_dir / 'rgb' / ('%04d.png' % rendered[0]))
    w, h = first.size
    project = projector(anim, w, h)
    # depth range over the clip
    exrs = {f: render_dir / 'exr' / ('%04d.exr' % f) for f in rendered}
    sample = np.concatenate([d[(d > 0) & (d < 1e4)][::97] for d in (depth_of(exrs[f]) for f in rendered[::6])])
    near, far = (float(v) for v in np.percentile(sample, [2, 98]))
    (out / 'depth').mkdir(parents=True, exist_ok=True)
    (out / 'trace').mkdir(parents=True, exist_ok=True)
    (out / 'instance').mkdir(parents=True, exist_ok=True)
    (out / 'rgb').mkdir(parents=True, exist_ok=True)
    groups = []
    for gi, g in enumerate(anim['groups']):
        local = np.c_[np.asarray(g['points_local']), np.ones(len(g['points_local']))]
        world = np.stack([(local @ np.asarray(m).T)[:, :3] for m in g['matrices']])  # F x P x 3
        moving = np.linalg.norm(world - world[0], axis=2).max(1) > 1e-3  # per frame: group displaced
        hue = (gi * .618) % 1
        colours = [tuple(int(c * 255) for c in colorsys.hsv_to_rgb((hue + .12 * (k / len(local) - .5)) % 1, .85, 1.))
                   for k in range(len(local))]
        groups.append({'world': world, 'moving': moving, 'colours': colours, 'centroid': world.mean(1)})
    scale = max(1, round(w / 700))
    for n, f in enumerate(rendered, 1):
        depth = depth_of(exrs[f])
        valid = (depth > 0) & (depth < 1e4)
        img = jet((depth - near) / (far - near))
        img[~valid] = 0
        Image.fromarray(img).save(out / 'depth' / ('%04d.png' % n))
        Image.fromarray(instance_colours(instance_of(exrs[f]))).save(out / 'instance' / ('%04d.png' % n))
        link = out / 'rgb' / ('%04d.png' % n)
        link.unlink(missing_ok=True)
        link.symlink_to((render_dir / 'rgb' / ('%04d.png' % f)).resolve())

        if not trace:
            continue
        rgb = np.asarray(Image.open(render_dir / 'rgb' / ('%04d.png' % f)).convert('RGB')).astype(np.float32)
        grey = rgb.mean(2, keepdims=True)
        base = Image.fromarray((.35 * rgb + .65 * grey * .8).astype(np.uint8)).convert('RGBA')
        layer = Image.new('RGBA', base.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        cam = anim['camera_world'][f - 1]
        for g in groups:
            started = np.flatnonzero(g['moving'][:f])
            if not len(started):
                continue
            s = max(0, started[0] - 1, f - 1 - 36)
            hist = g['world'][s:f]  # T x P x 3, all reprojected through the current camera
            T, P, _ = hist.shape
            uv, z = project(cam, hist.reshape(-1, 3))
            uv, z = uv.reshape(T, P, 2), z.reshape(T, P)
            cuv, cz = project(cam, g['centroid'][max(0, started[0] - 1):f])
            pts = [tuple(p) for p, zz in zip(cuv, cz) if zz > .05]
            if len(pts) > 1:
                d.line(pts, fill=(255, 255, 255, 230), width=2 * scale)
            for k in range(P):
                ok = z[:, k] > .05
                line = [tuple(uv[t, k]) for t in range(T) if ok[t]]
                u, v = uv[-1, k]
                vis = True
                if ok[-1] and 0 <= u < w and 0 <= v < h:
                    vis = z[-1, k] <= depth[int(v), int(u)] * 1.02 + .01
                alpha = 255 if vis else 70
                if len(line) > 1:
                    d.line(line, fill=g['colours'][k] + (int(alpha * .8),), width=scale)
                if ok[-1]:
                    r = 2 * scale
                    d.ellipse([u - r, v - r, u + r, v + r], fill=g['colours'][k] + (alpha,))
        Image.alpha_composite(base, layer).convert('RGB').save(out / 'trace' / ('%04d.png' % n))
    fps = anim['fps'] / step
    encode(out / 'rgb' / '%04d.png', out / 'interaction_rgb.mp4', fps)
    if trace:
        encode(out / 'trace' / '%04d.png', out / 'interaction_trace.mp4', fps)
    encode(out / 'depth' / '%04d.png', out / 'interaction_depth.mp4', fps)
    encode(out / 'instance' / '%04d.png', out / 'interaction_instance.mp4', fps)
    report = {'depth_range_m': [near, far], 'frames': len(rendered), 'frame_step': step, 'fps': fps,
              'videos': {n: decode_check(out / n) for n in ('interaction_rgb.mp4', 'interaction_depth.mp4', 'interaction_instance.mp4')
                         + (('interaction_trace.mp4',) if trace else ())}}
    (out / 'post.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    if clean:  # depth is now in the video; the large EXR intermediates are not needed
        import shutil
        shutil.rmtree(render_dir / 'exr')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('interaction')
    a.add_argument('animation')
    a.add_argument('render_dir')
    a.add_argument('out')
    a.add_argument('--no-trace', action='store_true')
    a.add_argument('--clean', action='store_true', help='delete RENDER_DIR/exr after success')
    A = p.parse_args()
    interaction(A.animation, A.render_dir, A.out, trace=not A.no_trace, clean=A.clean)
