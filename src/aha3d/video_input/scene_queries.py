"""Importable evaluated Blender geometry queries. No scene mutation or rendering."""
from collections import Counter
import fnmatch
import hashlib
import math

import numpy as np


def _unit(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
        raise ValueError('normal must be a finite nonzero world-space vector')
    return vector / np.linalg.norm(vector)


def bounds_intersect(a, b):
    return bool(np.all(np.asarray(a)[0] <= np.asarray(b)[1]) and np.all(np.asarray(b)[0] <= np.asarray(a)[1]))


def surface_rows(vertices, triangles, *, normal=None, min_alignment=.7):
    """Merge coplanar triangles of one evaluated component; keep exact geometric fields."""
    groups = {}
    direction = _unit(normal) if normal is not None else None
    for triangle in triangles:
        points = vertices[triangle]
        cross = np.cross(points[1]-points[0], points[2]-points[0])
        area = np.linalg.norm(cross)/2
        if area <= 1e-12: continue
        face_normal = cross/(2*area); point = points.mean(axis=0)
        if direction is not None and face_normal @ direction < min_alignment: continue
        key = tuple(np.round(face_normal, 5)) + (round(float(face_normal @ point), 5),)
        row = groups.setdefault(key, dict(area=0., largest=0.))
        row['area'] += float(area)
        if area > row['largest']: row.update(largest=float(area), point=point, normal=face_normal)
    result = []
    for key, row in groups.items():
        result.append(dict(query_surface_id=hashlib.sha256(repr(key).encode()).hexdigest()[:16],
            point_world=row['point'].tolist(), normal_world=row['normal'].tolist(), area=row['area'],
            outer_component_plane=bool(np.max((vertices-row['point']) @ row['normal']) <= .003)))
    return sorted(result, key=lambda row: (-row['area'], row['query_surface_id']))


def mesh_boundary(vertices, polygons, limit=20):
    """Topological open/nonmanifold edges; closed objects still have bounding boxes."""
    edges = Counter(tuple(sorted((face[i], face[(i+1) % len(face)])))
                    for face in polygons for i in range(len(face)))
    opened = sorted(edge for edge, count in edges.items() if count == 1)
    return dict(open_edge_count=len(opened), nonmanifold_edge_count=sum(count > 2 for count in edges.values()),
        edges_world=[[vertices[a].tolist(), vertices[b].tolist()] for a,b in opened[:limit]],
        remaining_edges=max(0, len(opened)-limit), interpretation='Mesh topology boundary, not an image silhouette')


def query(*, root_ids=None, names=None, contains=None, bounds=None, fields=None,
          normal=None, min_alignment=.7, offset=0, limit=20, surface_offset=0, surface_limit=12):
    """Find evaluated components before inspecting their geometry. All units are scene units."""
    import bpy
    from .review_runner import owner, GEOMETRY
    fields = fields or ['bounds']
    if set(fields) - {'bounds','surfaces','boundary','transform'}:
        raise ValueError('fields: bounds, surfaces, boundary, transform')
    for value in (offset, surface_offset):
        if type(value) is not int or value < 0: raise ValueError('offset must be a nonnegative integer')
    for value in (limit, surface_limit):
        if type(value) is not int or value <= 0: raise ValueError('limit must be a positive integer')
    if not math.isfinite(min_alignment) or not -1 <= min_alignment <= 1:
        raise ValueError('min_alignment must be in [-1,1]')
    if normal is not None: _unit(normal)
    if bounds is not None:
        bounds = np.asarray(bounds, float)
        if bounds.shape != (2,3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
            raise ValueError('bounds must be [[xmin,ymin,zmin],[xmax,ymax,zmax]]')
    matches = []; total = 0
    dg = bpy.context.evaluated_depsgraph_get()
    for instance in dg.object_instances:
        obj = instance.object
        source = instance.parent.original if instance.is_instance and instance.parent else obj.original
        root = owner(source)
        identity = root.get('instance_id') if root is not None else None
        name = obj.original.name
        if root_ids is not None and identity not in root_ids: continue
        if names is not None and not any(fnmatch.fnmatchcase(name, pattern) for pattern in names): continue
        if contains is not None and contains.casefold() not in name.casefold(): continue
        if obj.type not in GEOMETRY: continue
        mesh = obj.to_mesh()
        if mesh is None: continue
        try:
            if not len(mesh.vertices): continue
            vertices = np.asarray([tuple(instance.matrix_world @ vertex.co) for vertex in mesh.vertices])
            box = [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()]
            if bounds is not None and not bounds_intersect(box, bounds): continue
            total += 1
            if total <= offset or len(matches) >= limit: continue
            row = dict(object_name=name, root_id=identity, type=obj.type,
                instance_id=list(instance.persistent_id), hide_render=bool(source.hide_render or obj.original.hide_render))
            if 'bounds' in fields: row['bounds_world'] = box
            if 'transform' in fields: row['matrix_world'] = [list(v) for v in instance.matrix_world]
            if 'surfaces' in fields:
                mesh.calc_loop_triangles()
                surfaces = surface_rows(vertices, np.asarray([list(t.vertices) for t in mesh.loop_triangles], dtype=int),
                                        normal=normal, min_alignment=min_alignment)
                row.update(surface_count=len(surfaces), surfaces=surfaces[surface_offset:surface_offset+surface_limit],
                    next_surface_offset=surface_offset+surface_limit if surface_offset+surface_limit<len(surfaces) else None)
            if 'boundary' in fields: row['boundary'] = mesh_boundary(vertices, [list(p.vertices) for p in mesh.polygons], surface_limit)
            matches.append(row)
        finally:
            obj.to_mesh_clear()
    return dict(objects=matches, total_objects=total, next_offset=offset+limit if offset+limit<total else None,
        coordinate_frame='Blender world; original scene units',
        interpretation='Evaluated geometry query. Component outer planes are not proof of whole-root support. '
                       'query_surface_id is diagnostic; formal ICP constraints use inspect_pose_contacts receipts.')
