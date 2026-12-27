"""Calibrated first-hit geometry review on the host."""
from pathlib import Path

from aha3d.engine.evidence import pages
from aha3d.io import read
from aha3d.video_input.quick_review import Review


def run(spec, out):
    config = spec['config']
    context = config if isinstance(config, dict) else read(config)
    base = Path(config).resolve().parent if not isinstance(config, dict) else Path(out).resolve().parent
    cache = Path(context.get('_diagnostic_frames') or base) / 'review'
    review = Review(context, spec['scene'], out, before=spec.get('before'), cache=cache)
    action = spec['action']
    if action == 'depth_table':
        result = review.depth_table(spec.get('stride', 2))
    elif action == 'suggest_fit':
        result = review.suggest_fit(spec['roots'], part_name=spec.get('part_name'), ground=spec.get('ground'),
                                    stride=spec.get('stride', 2), max_rays=spec.get('max_rays', 14000))
    elif action == 'xray_view':
        result = review.xray_view(spec['slots'], roots=spec.get('roots'), crop=spec.get('crop', False))
    elif action in ('inspect_objects', 'sections') and ('roots' in spec) != ('bbox' in spec):
        target = spec['roots'] if 'roots' in spec else spec['bbox']
        if action == 'sections':
            result = review.sections(target, slot=spec.get('slot'))
        else:
            result = review.inspect_objects(target, k=spec.get('k', 3))
    else:
        raise ValueError('Expected depth_table, suggest_fit, xray_view, or inspect_objects/sections with roots or bbox')
    return dict(result, pages=list(pages(result['images'])))
