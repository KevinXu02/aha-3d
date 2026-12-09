"""Matched source/signed optical-depth crops for an explicitly requested ROI."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def cards(data, frames, roi, out, units, source_mode, limit=.20):
    """Use saved residual arrays, never recompute depth or infer source identity.

    Every column uses the same native ROI. Nearest-neighbor depth sampling keeps
    invalid pixels invalid and does not invent gradients between sparse samples.
    """
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('Signed-depth display limit must be finite and positive')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = roi
    rows = []
    for row in frames:
        slot = row['slot']
        source_frame = data.frames[slot]['source_frame']
        with np.load(row['residuals'], allow_pickle=False) as archive:
            keys = [key for key in ('before_delta_z', 'after_delta_z') if key in archive]
            arrays = {key: archive[key] for key in keys}
        if not arrays:
            continue
        # Sample source and residual columns at identical native coordinates.
        scale = min(576 / (x1-x0), 640 / (y1-y0))
        width, height = max(1, round((x1-x0)*scale)), max(1, round((y1-y0)*scale))
        with Image.open(data.frames[slot]['path']) as source:
            if source.size != tuple(data.size):
                raise ValueError('ROI source image differs from the calibrated native raster')
            photo = source.resize((width, height), Image.Resampling.LANCZOS, box=tuple(roi)).convert('RGB')
        panels = [('Source photo', photo)]
        coverage = {}
        for key, delta in arrays.items():
            h, w = delta.shape
            xx = np.clip(((x0 + (np.arange(width)+.5)*(x1-x0)/width)*w/data.size[0]).astype(int), 0, w-1)
            yy = np.clip(((y0 + (np.arange(height)+.5)*(y1-y0)/height)*h/data.size[1]).astype(int), 0, h-1)
            sampled = delta[np.ix_(yy, xx)]
            valid = np.isfinite(sampled)
            t = np.nan_to_num(np.clip(sampled / limit, -1, 1), nan=0.0)
            color = np.where((t < 0)[..., None], [30., 125., 235.], [235., 65., 45.])
            rgb = np.round(245. + np.abs(t)[..., None]*(color-245.)).astype(np.uint8)
            rgb[~valid] = (155, 160, 165)
            label = 'Before signed Z' if key == 'before_delta_z' else 'Current signed Z'
            panels.append((label, Image.fromarray(rgb)))
            coverage[key] = float(valid.mean())
        column_width = max(384, width)
        canvas = Image.new('RGB', (column_width * len(panels), height + 134), '#f0f2f5')
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 6), 'Slot %d | source frame %s | model Z - source Z' % (slot, source_frame), font=_font(24), fill='#172533')
        draw.text((10, 39), 'Blue: model nearer | Red: model farther | Gray: invalid', font=_font(19), fill='#172533')
        kind = 'Provided' if source_mode == 'provided_rgbd' else 'Predicted'
        draw.text((10, 67), '%s depth; saturation +/-%.2f %s' % (kind, limit, units), font=_font(17), fill='#172533')
        for i, (label, panel) in enumerate(panels):
            draw.text((i*column_width+10, 103), label, font=_font(21), fill='#172533')
            canvas.paste(panel, (i*column_width+(column_width-width)//2, 134))
        path = out / ('slot_%06d.png' % slot)
        canvas.save(path)
        rows.append(dict(slot=slot, source_frame=source_frame, path=str(path), bbox_xyxy=list(roi),
                         raster='native_source', residual='candidate minus source optical Z',
                         saturation=limit, units=units, source_mode=source_mode,
                         displayed_valid_fraction=coverage,
                         interpretation='First model surface versus source depth; background residuals do not identify an object or prescribe a move.'))
    return rows
