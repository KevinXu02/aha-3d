"""Compare a calibrated scene against available paired depth."""
from pathlib import Path

from aha3d.io import read
from aha3d.video_input import adaptive_tools, depth_review, frames
from aha3d.video_input.fixed_inputs import load_inputs


def run(spec, out):
    config = read(spec['config'])
    data = load_inputs(config['frames'], config['cameras'])
    slots = spec['slots'] if 'slots' in spec else frames.spread(data.manifest, spec.get('max_views', 6))
    adaptive_tools.selected_slots(data, slots)
    records = {'after': {'scene': {'path': str(Path(spec['scene']).resolve())}}}
    return adaptive_tools.compare_depth(config, data, records, slots, out, depth_review.source_spec(config),
                                        roi=spec.get('roi_xyxy'), frame_panels=True)
