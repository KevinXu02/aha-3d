"""Render selected calibrated Cycles views in one worker."""
from aha3d.io import read
from aha3d.video_input.frames import spread
from aha3d.video_input.score_views import score


def run(spec, out):
    config = read(spec['config'])
    slots = spec['slots'] if 'slots' in spec else spread(read(config['frames']), spec.get('count', 6))
    options = {k: spec[k] for k in ('samples', 'max_side', 'device', 'metrics', 'page_size') if k in spec}
    return score(config, spec['scene'], slots, out, **options)
