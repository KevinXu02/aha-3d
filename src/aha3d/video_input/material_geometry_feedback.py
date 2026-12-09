"""Bound material observations returned to the existing geometry conversation."""
import os
from pathlib import Path

from aha3d.engine.decision import STRING, INTEGER, array, strict_object
from aha3d.io import file_record, read, write

ISSUE = strict_object(dict(root_ids=array(STRING), source_frames=array(INTEGER),
                          observation=STRING, requested_change=STRING))
SCHEMA = strict_object(dict(geometry_issues=array(ISSUE), limitations=array(STRING)))
GLASS = ('Glass and visible exterior/background regions may use simple source-supported textures '
         'or simplified models in fixed world space. Do not leave a bright source window or glass '
         'region solid black. Preserve window framing and multi-view consistency; approximation is '
         'allowed and must be recorded. Keep the current scene lights, World and exposure fixed.')
PROMPT = ('Identify concrete geometry problems in the final material renders: missing objects, shape, '
          'placement, occlusion, window/exterior representation. Color, roughness, seams or a score '
          'alone do not justify geometry repair. Return no geometry_issues when unsupported. '
          'Use only offered root IDs and source frame IDs; use an empty root_ids list for missing '
          'objects or scene-wide issues. Explain the visible evidence and requested change. '
          'Check the source cameras used for these renders before editing geometry. Authored-mesh structural registration/scoped wall correction may be requested through the existing same-author shell-repair transition. Keep source cameras/reference/evaluation transform and lighting fixed; never request their realignment. ' + GLASS)


def validate(answer, roots, frames):
    for issue in answer['geometry_issues']:
        if not set(issue['root_ids']).issubset(roots):
            raise ValueError('Geometry feedback references an unknown root')
        if not issue['source_frames'] or not set(issue['source_frames']).issubset(frames):
            raise ValueError('Geometry feedback must cite displayed source frames')
        if not all(isinstance(issue[k], str) and issue[k].strip() for k in ('observation', 'requested_change')):
            raise ValueError('Geometry feedback requires visible evidence and edit intent')
    return answer


def save(out, geometry, reviews):
    """Host binds model issues to exact geometry and images actually reviewed."""
    issues, images = [], []
    for answer, attached in reviews:
        issues.extend(answer['geometry_issues'])
        if answer['geometry_issues']: images.extend(attached)
    images = list(dict.fromkeys(images))
    value = dict(schema_version=1, candidate=geometry.get('candidate'),
        source_scene=geometry['scene'], source_scene_file=file_record(geometry['scene']),
        geometry_issues=issues, images=images, artifacts={p: file_record(p) for p in images},
        policy='Resume original geometry thread; cumulative refinement cap; fixed capture lighting; ' + GLASS)
    path = Path(out) / 'geometry_feedback.json'
    write(path, value)
    return str(path)


def load(path, data):
    value = read(path)
    if not value['geometry_issues'] or not value.get('candidate'):
        raise ValueError('Geometry return needs concrete issues and a saved candidate')
    from aha3d.video_input import agent_tools
    candidate = agent_tools.candidate(value['candidate'], data)
    scene = Path(value['source_scene'])
    expected_file = candidate['scene_file']
    if scene.resolve() != Path(candidate['scene']).resolve():
        receipt = scene.with_suffix('.publication.json')
        publication = read(receipt) if receipt.is_file() else {}
        source = dict(source=os.path.relpath(candidate['scene'], scene.parent), source_file=expected_file)
        if publication.get('input') != source or publication.get('output') != file_record(scene):
            raise ValueError('Material feedback does not match its geometry candidate')
        expected_file = publication['output']
    if expected_file != value['source_scene_file']:
        raise ValueError('Material feedback does not match its geometry candidate')
    for name, expected in value['artifacts'].items():
        if file_record(name) != expected: raise ValueError('Material feedback evidence changed: ' + name)
    if not value['images'] or any(p not in value['artifacts'] for p in value['images']):
        raise ValueError('Material feedback lacks bound review images')
    return value
