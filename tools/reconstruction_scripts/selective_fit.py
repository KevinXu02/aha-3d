"""Review the authored scene and select improvements on held-out views."""
from pathlib import Path

from aha3d.io import read
from aha3d.video_input.direct_appearance import review_and_fit
from aha3d.video_input.fixed_inputs import load_inputs


def run(spec, out):
    config = read(spec['config'])
    data = load_inputs(config['frames'], config['cameras'])
    source = str(Path(spec['source']).resolve()) if spec.get('source') else None
    return review_and_fit(config, data, out, str(Path(spec['scene']).resolve()), source_scene=source,
                          review_views=spec.get('review_views'), joint_fit=spec.get('joint_fit'))
