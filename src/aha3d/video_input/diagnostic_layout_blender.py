"""Read evaluated semantic-root extents once; never render or save the scene."""
import sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from aha3d.io import read, write
from aha3d.video_input import review_runner


def extract(frame_from_world):
    bounds = {}
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        obj = instance.object
        if obj.type not in review_runner.GEOMETRY:
            continue
        source = instance.parent.original if instance.is_instance and instance.parent else obj.original
        owner = review_runner.owner(source)
        if owner is None:
            continue
        points = np.asarray([list(instance.matrix_world @ Vector(corner)) for corner in obj.bound_box])
        points = points @ frame_from_world[:3,:3].T + frame_from_world[:3,3]
        if not np.isfinite(points).all():
            continue
        identity = owner['instance_id']
        low, high = points.min(0), points.max(0)
        if identity in bounds:
            low = np.minimum(low, bounds[identity]['min'])
            high = np.maximum(high, bounds[identity]['max'])
        bounds[identity] = dict(min=low.tolist(), max=high.tolist(),
            bbox_volume=float(np.prod(np.maximum(high-low, 0))))
    return bounds


if __name__ == '__main__':
    request, output = sys.argv[sys.argv.index('--')+1:]
    spec = read(request)
    write(output, dict(policy=spec['policy'], candidate_id=spec['candidate_id'],
        world_from_frame=spec['world_from_frame'],
        objects=extract(np.linalg.inv(np.asarray(spec['world_from_frame'], dtype=float))),
        source_unchanged=True, scene_saved=False, rendered=False, GPU_used=False))
