"""Read evaluated semantic-root extents once; never render or save the scene."""
import numpy as np
import bpy
from mathutils import Vector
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
