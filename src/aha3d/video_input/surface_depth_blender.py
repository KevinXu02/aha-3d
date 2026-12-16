"""Render-visible optical depth sampling for calibrated Blender views."""
import bpy
import numpy as np
from mathutils import Vector

GEOMETRY = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}


def owner(obj):
    while obj is not None:
        if obj.get('instance_id'):
            return obj
        obj = obj.parent
    return None


def world_vertices(mesh, matrix):
    """Match mathutils Matrix @ Vector: float32 products accumulated in double precision."""
    points = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get('co', points.ravel())
    transform = np.asarray(matrix, dtype=np.float32)
    world = (points[:, 0:1] * transform[:3, 0]).astype(np.float64)
    world += points[:, 1:2] * transform[:3, 1]
    world += points[:, 2:3] * transform[:3, 2]
    world += transform[:3, 3]
    return world.astype(np.float32).tolist()


def mesh_faces(mesh, offset):
    """Read polygon loops in bulk while preserving Blender's face order and n-gons."""
    counts = np.empty(len(mesh.polygons), np.int32)
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.polygons.foreach_get('loop_total', counts)
    mesh.loops.foreach_get('vertex_index', indices)
    indices += offset
    if np.all(counts == counts[0]):
        return indices.reshape(-1, counts[0]).tolist()
    starts = np.empty_like(counts)
    mesh.polygons.foreach_get('loop_start', starts)
    faces = [None] * len(counts)
    for count in np.unique(counts):
        rows = np.flatnonzero(counts == count)
        polygons = indices[starts[rows, None] + np.arange(count)].tolist()
        for row, polygon in zip(rows, polygons):
            faces[row] = polygon
    return faces


def first_surface_index(scene, roots, *, only_roots=False):
    """Index the current render-visible evaluated mesh in world coordinates."""
    from mathutils.bvhtree import BVHTree

    from aha3d.appearance.source_texture_blender import instance_key, render_instance_visibility, transparent_hit

    dg = bpy.context.evaluated_depsgraph_get()
    visible = render_instance_visibility(scene, dg)
    vertices, faces, face_ids, face_glass = [], [], [], []
    for instance in dg.object_instances:
        obj, matrix = instance.object, instance.matrix_world.copy()
        if obj.type not in GEOMETRY or not visible.get(instance_key(obj, matrix), False):
            continue
        source = instance.parent.original if instance.is_instance and instance.parent else obj.original
        root = owner(source)
        index = roots.get(root['instance_id'], -1) if root else -1
        if only_roots and index < 0:
            continue
        mesh = obj.data if obj.type == 'MESH' else obj.to_mesh()
        if mesh is None:
            continue
        try:
            count = len(mesh.polygons)
            if not count:
                continue
            faces.extend(mesh_faces(mesh, len(vertices)))
            vertices.extend(world_vertices(mesh, matrix))
            face_ids.extend([index] * count)
            materials = np.empty(count, np.int32)
            mesh.polygons.foreach_get('material_index', materials)
            _, representatives, inverse = np.unique(materials, return_index=True, return_inverse=True)
            glass = np.array([transparent_hit(obj, int(face)) for face in representatives], dtype=bool)
            face_glass.extend(glass[inverse].tolist())
        finally:
            if obj.type != 'MESH':
                obj.to_mesh_clear()
    return (BVHTree.FromPolygons(vertices, faces) if faces else None, face_ids, face_glass)


def rays(K, size, grid):
    gw, gh = grid
    w, h = size
    xs, ys = (np.arange(gw) + .5) * w / gw, (np.arange(gh) + .5) * h / gh
    x, y = np.meshgrid(xs, ys)
    return np.stack([(x - K[0][2]) / K[0][0], (y - K[1][2]) / K[1][1], np.ones_like(x)], -1)


def first_surfaces(scene, size, K, c2w, roots, *, index=None):
    """Sample optical Z and semantic ownership from the render-visible evaluated mesh."""
    from aha3d.video_input.depth_review import grid_size

    tree, face_ids, face_glass = index if index is not None else first_surface_index(scene, roots)
    grid = grid_size(size)
    depth = np.full(grid[::-1], np.nan, np.float32)
    ids = np.full(depth.shape, -1, np.int32)
    glass = np.zeros(depth.shape, bool)
    if tree is not None:
        direction = rays(K, size, grid) @ c2w[:3, :3].T
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        origin, forward = Vector(c2w[:3, 3]), Vector(c2w[:3, 2])
        near, far = scene.camera.data.clip_start, scene.camera.data.clip_end
        depths, owners, surfaces = depth.ravel(), ids.ravel(), glass.ravel()
        for i, ray in enumerate(map(Vector, direction.reshape(-1, 3).tolist())):
            cosine = ray.dot(forward)
            hit, _, face, _ = tree.ray_cast(origin + ray * (near / cosine), ray, (far - near) / cosine)
            if hit is not None:
                depths[i] = (hit - origin).dot(forward)
                owners[i], surfaces[i] = face_ids[face], face_glass[face]
    return dict(depth=depth, owner=ids, glass=glass, K=K, c2w=c2w)
