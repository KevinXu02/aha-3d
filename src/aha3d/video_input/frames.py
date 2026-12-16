"""Decode native-resolution source frames at the Pi3X camera slots.

Slot k uses the k-th inferred camera. Its Blender timeline frame is the native
source frame index plus one.

  python -m aha3d.video_input.frames --inputs PI3X/inputs.json --out DIR
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from aha3d.io import file_matches, file_record, now, read, write


def timeline_end(manifest):
    """Use the source-video duration, or the final indexed still-view key."""
    if 'source_frame_count' in manifest:
        return int(manifest['source_frame_count'])
    if manifest.get('source_kind') in ('posed_rgb_sequence', 'unposed_rgb_sequence'):
        return max(int(frame['timeline_frame']) for frame in manifest['frames'])
    raise ValueError('Video manifest must declare source_frame_count')


def extract(inputs_json, out):
    """Write frame_NNNNNN.png for every Pi3X frame and manifest.json; returns the manifest."""
    meta = read(inputs_json)
    out = Path(out).resolve()
    if out.exists():
        raise ValueError('Frame directory already exists: ' + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='.source-frames-') as staging:
        staged = Path(staging) / 'frames'
        staged.mkdir()
        manifest = _decode(meta, staged)
        overview(manifest, staged / 'overview.jpg')
        for frame in manifest['frames']:
            frame['path'] = str(out / Path(frame['path']).name)
        manifest['overview'] = str(out / 'overview.jpg')
        write(staged / 'manifest.json', manifest)
        staged.rename(out)
    return manifest


def _decode(meta, out):
    from PIL import Image
    source = Path(meta['source'])
    if not file_matches(source, meta.get('source_file')):
        raise ValueError('Source file differs from the Pi3X bundle')
    wanted = list(meta['frame_indices'])
    if not wanted or any(type(i) is not int or i < 0 for i in wanted) or wanted != sorted(set(wanted)):
        raise ValueError('Pi3X frame indices must be nonnegative, ascending, and unique')
    if len(meta['timestamps_seconds']) != len(wanted):
        raise ValueError('Pi3X frame indices and timestamps must have the same length')
    source_kind = meta.get('source_kind', 'video')
    frames = []

    if source_kind == 'image':
        if wanted != [0]:
            raise ValueError('A single photograph must use source frame 0')
        with Image.open(source) as photo:
            photo.convert('RGB').save(out / 'frame_000000.png')
    else:
        import cv2
        capture = cv2.VideoCapture(str(source))
        try:
            index = 0
            for target in wanted:
                while index <= target:
                    ok, image = capture.read()
                    if not ok:
                        raise ValueError(f'Video ended before frame {target}')
                    index += 1
                if not cv2.imwrite(str(out / ('frame_%06d.png' % target)), image):
                    raise OSError(f'Could not write frame {target}')
        finally:
            capture.release()

    for slot, index in enumerate(wanted):
        path = out / ('frame_%06d.png' % index)
        frames.append(dict(slot=slot, source_frame=index, timeline_frame=index + 1,
                           timestamp_seconds=meta['timestamps_seconds'][slot], path=str(path.resolve()),
                           file=file_record(path)))
    with Image.open(frames[0]['path']) as image:
        width, height = image.size
    if [width, height] != list(meta['original_size_wh']):
        raise ValueError('Decoded raster differs from the Pi3X original size')
    manifest = dict(schema_version=1, source=str(source), source_file=file_record(source),
                    source_kind=source_kind, source_fps=meta['source_fps'], source_frame_count=meta['source_frame_count'],
                    size_wh=[width, height], frames=frames, created_at=now(),
                    policy='Lossless PNG of the Pi3X inference frames; slot order equals the Pi3X camera order')
    return manifest


def overview(manifest, out, count=16, columns=4, width=1600, *, slots=None):
    """Selected or evenly spaced keyframes labelled with slot, native frame and time."""
    from PIL import Image, ImageDraw
    frames = manifest['frames']
    if slots is None:
        slots = spread(manifest, min(count, len(frames)))
    picks = [frames[i] for i in slots]
    columns = min(columns, len(picks))
    rows = (len(picks) + columns - 1) // columns
    w, h = manifest['size_wh']
    scale = min(1, width / (columns * w))
    cell_w, cell_h = max(1, int(w * scale)), max(1, int(h * scale))
    sheet = Image.new('RGB', (cell_w * columns, rows * (cell_h + 20)), (30, 32, 36))
    draw = ImageDraw.Draw(sheet)
    for i, frame in enumerate(picks):
        x, y = i % columns * cell_w, i // columns * (cell_h + 20)
        with Image.open(frame['path']) as image:
            image.draft('RGB', (cell_w, cell_h))
            sheet.paste(image.resize((cell_w, cell_h), Image.Resampling.LANCZOS, reducing_gap=2), (x, y + 20))
        label = f"slot {frame['slot']}  frame {frame['source_frame']}"
        if frame.get('timestamp_seconds') is not None:
            label += f"  {frame['timestamp_seconds']:.1f}s"
        draw.text((x + 4, y + 4), label, fill='white')
    sheet.save(out, quality=88)
    return str(Path(out).resolve())


def intrinsics(cameras, size):
    """Source-raster focal length and the spread of the per-frame estimates."""
    w, h = size
    import numpy as np
    pw, ph = cameras['processed_size_wh']
    sx, sy = w / pw, h / ph
    focal = np.asarray([(f['intrinsics'][0][0] * sx + f['intrinsics'][1][1] * sy) / 2 for f in cameras['frames']])
    centre = np.asarray([[(f['intrinsics'][0][2] + .5) * sx, (f['intrinsics'][1][2] + .5) * sy] for f in cameras['frames']])
    return dict(focal_px=float(np.median(focal)), focal_spread=float(focal.max() / focal.min() - 1),
                principal_offset_px=float(np.abs(centre - [w / 2, h / 2]).max()))


def spread(manifest, count):
    """count slots spread over the whole video, both endpoints included."""
    n = len(manifest['frames'])
    if n == 0 or count <= 0:
        return []
    if count == 1:
        return [0]
    return sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})


def source_intrinsics(cameras, size, slot):
    """Source-raster K; explicit calibrated mode preserves each recorded camera."""
    frame = cameras['frames'][slot]
    if cameras.get('calibration_mode') == 'per_frame':
        if 'intrinsics_source' in frame:
            return frame['intrinsics_source']
        import numpy as np
        k = np.asarray(frame['intrinsics'], float).copy()
        k[0] *= size[0] / cameras['processed_size_wh'][0]
        k[1] *= size[1] / cameras['processed_size_wh'][1]
        return k.tolist()
    f = intrinsics(cameras, size)['focal_px']
    return [[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]]


def calibrated_preview(size, views, percent=100):
    """Fit a source-camera render and its intrinsics to the same integer raster."""
    import numpy as np
    from aha3d.preview_size import blender_preview_size

    target = blender_preview_size(*(max(1, axis * percent // 100) for axis in size))
    if target == tuple(size):
        return target, views
    scale = np.diag([target[0] / size[0], target[1] / size[1], 1.])
    return target, [dict(view, K=(scale @ view['K']).tolist()) for view in views]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    manifest = extract(a.inputs, a.out)
    print(json.dumps(dict(frames=len(manifest['frames']), overview=manifest['overview'])))


if __name__ == '__main__':
    main()
