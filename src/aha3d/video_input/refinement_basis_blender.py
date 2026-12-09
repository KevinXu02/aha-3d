"""Read actual evaluated structural faces; never save or align a scene."""
import argparse
import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np


def extract(objects):
    if len({r['id'] for r in objects}) != len(objects):
        raise ValueError('Duplicate declared structural/object IDs')
    graph = bpy.context.evaluated_depsgraph_get()
    planes, unavailable = [], []
    transforms = {row['id']: {o.name: [list(r) for r in o.matrix_world] for root in bpy.context.scene.objects
        if root.get('instance_id') == row['id'] for o in [root, *root.children_recursive]} for row in objects}
    for row in objects:
        words = set(re.findall('[a-z]+', row.get('semantic_class', '').lower()))
        kind = 'floor' if words & {'floor', 'flooring'} else 'wall' if words & {'wall', 'walls'} else None
        if kind is None:
            continue
        roots = [o for o in bpy.context.scene.objects if o.get('instance_id') == row['id']]
        if len(roots) != 1:
            raise ValueError('Expected exactly one declared structural root: ' + row['id'])
        faces = []
        for obj in [roots[0], *roots[0].children_recursive]:
            if not np.isfinite(np.asarray(obj.matrix_world)).all():
                raise ValueError('Nonfinite structural object transform: ' + obj.name)
            if obj.type not in ('MESH', 'CURVE', 'SURFACE'):
                continue
            evaluated = obj.evaluated_get(graph); mesh = evaluated.to_mesh()
            try:
                if not mesh: continue
                matrix = np.asarray(evaluated.matrix_world)
                vertices = np.asarray([v.co[:] for v in mesh.vertices])
                if not np.isfinite(vertices).all():
                    raise ValueError('Nonfinite evaluated structural vertices: ' + obj.name)
                if not len(vertices): continue
                vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
                for face in mesh.polygons:
                    p = vertices[list(face.vertices)]
                    cross = sum((np.cross(p[i]-p[0], p[i+1]-p[0]) for i in range(1, len(p)-1)), np.zeros(3))
                    area = np.linalg.norm(cross)/2
                    if not np.isfinite(area): raise ValueError('Invalid evaluated structural face: ' + obj.name)
                    if area > 1e-9: faces.append((area, cross/(2*area), p))
            finally:
                evaluated.to_mesh_clear()
        if not faces:
            unavailable.append(dict(id=row['id'], reason='No usable evaluated plane faces; surface support unavailable')); continue
        # Pick an orientation by area; use signed normals to distinguish the two
        # slab sides. NEVER filter by plane distance before measuring residuals:
        # that would silently discard a stepped/tilted second floor segment.
        normal = max(faces, key=lambda f: sum(g[0] for g in faces if abs(f[1] @ g[1]) > .9999))[1]
        if kind == 'floor' and normal[2] < 0: normal = -normal
        residuals, counts, offsets = [], [], []
        # Only exactly perpendicular slab-edge faces are excluded. Oblique
        # patches, including steep ramps, remain part of the residual check.
        for sign in (1, -1):
            side = [f for f in faces if sign * (f[1] @ normal) > 1e-5]
            if not side: continue
            primary = max(side, key=lambda f: f[0])
            offset = float(primary[2][0] @ normal)
            residuals.append(max(float(np.max(np.abs(f[2] @ normal-offset))) for f in side))
            counts.append(len(side)); offsets.append(offset)
        residual = max(residuals); offset = offsets[0]
        planes.append(dict(id=row['id'], kind=kind, normal=normal.tolist(), offset=offset,
                           planarity_m=residual, measured_face_count=sum(counts), side_offsets=offsets))
    return dict(planes=planes, transforms=transforms, unavailable=unavailable,
                status='diagnostic' if unavailable else 'available', method='Evaluated world-space faces, area-dominant antipodal normal; opposite slab sides kept separate')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--spec', type=Path); parser.add_argument('--out', type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    spec = json.loads(args.spec.read_text())
    args.out.write_text(json.dumps(extract(spec['objects']), indent=2)+'\n')
