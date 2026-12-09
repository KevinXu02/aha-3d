"""Install fixed shell meshes and cut editable local openings in wall faces."""
from collections import defaultdict
from math import isfinite, dist

import bpy
from mathutils import Vector, Matrix

from aha3d.core.author import make_material
from aha3d.blender.semantics import tag_root, tag_surface
from aha3d.video_input.shell_fit import kind


def prism(profile, bottom, top):
    size = len(profile)
    vertices = [(x, y, z) for z in (bottom, top) for x, y in profile]
    faces = [tuple(reversed(range(size))), tuple(range(size, 2 * size))]
    for i in range(size):
        j = (i + 1) % size
        faces.append((i, j, j + size, i + size))
    return vertices, faces


def wall_mesh(part, openings):
    a, b = (Vector(point) for point in part['xy'])
    normal = Vector(part['normal'])
    bottom, top = part['z']
    length = dist(*part['xy'])
    tangent = (b - a).normalized()
    u = sorted({0., length, *(x for hole in openings for x in hole[:2])})
    z = sorted({bottom, top, *(x for hole in openings for x in hole[2:])})
    cells = {(i, j) for i in range(len(u) - 1) for j in range(len(z) - 1)
             if not any(l <= u[i] and u[i + 1] <= r and lo <= z[j] and z[j + 1] <= hi
                        for l, r, lo, hi in openings)}
    if not cells:
        raise ValueError('Openings remove the entire locked wall: ' + part['id'])
    vertices, faces, indices = [], [], {}

    def face(keys):
        if tangent.x * normal.y - tangent.y * normal.x < 0:
            keys = keys[::-1]
        loop = []
        for i, j, side in keys:
            key = (i, j, side)
            if key not in indices:
                indices[key] = len(vertices)
                x, y = a + tangent * u[i] - normal * (part['thickness'] * side)
                vertices.append((x, y, z[j]))
            loop.append(indices[key])
        faces.append(loop)

    for i, j in sorted(cells):
        # Front/back and exterior reveals only. Neighboring wall cells share vertices.
        corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        face([(*p, 0) for p in corners])
        face([(*p, 1) for p in reversed(corners)])
        neighbors = [(i - 1, j), (i, j + 1), (i + 1, j), (i, j - 1)]
        for k, neighbor in enumerate(neighbors):
            if neighbor not in cells:
                p, q = corners[k], corners[(k + 1) % 4]
                face([(*q, 0), (*p, 0), (*p, 1), (*q, 1)])
    return vertices, faces


def shell_mesh(part, openings=()):
    surface = part['kind']
    if surface == 'wall':
        return wall_mesh(part, openings)
    z = part['z']
    bottom = z[0] - part['thickness'] if surface == 'floor' else z[0]
    top = z[0] + part['thickness'] if surface == 'ceiling' else z[-1]
    return prism(part['xy'], bottom, top)


def set_mesh(obj, part, openings=()):
    mesh = obj.data
    mesh.clear_geometry()
    vertices, faces = shell_mesh(part, openings)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    # Give initial materials and downstream UV restoration a native map.
    uv = mesh.uv_layers.get('UVMap') or mesh.uv_layers.new(name='UVMap')
    for face in mesh.polygons:
        axis = max(range(3), key=lambda axis: abs(face.normal[axis]))
        axes = [i for i in range(3) if i != axis]
        for loop in face.loop_indices:
            co = mesh.vertices[mesh.loops[loop].vertex_index].co
            uv.data[loop].uv = [co[i] for i in axes]


def _geometry(obj):
    return (tuple(tuple(row) for row in obj.matrix_world), obj.hide_render, obj.hide_viewport, obj.hide_get(),
            tuple(tuple(v.co) for v in obj.data.vertices) if obj.type == 'MESH' else (),
            tuple(tuple(p.vertices) for p in obj.data.polygons) if obj.type == 'MESH' else ())


class Shell:
    def __init__(self, scene, layout):
        self.scene = scene
        self.parts = {part['id']: part for part in layout['parts']}
        self.roots, self.meshes, self.states = {}, {}, {}
        self.openings = defaultdict(list)
        for identity, part in self.parts.items():
            root = bpy.data.objects.new(identity, None)
            scene.collection.objects.link(root)
            self.roots[identity] = tag_root(root, part['kind'], identity)
            if layout.get('structural_frame'):root.matrix_world=Matrix(layout['structural_frame']['world_from_parts'])
            mesh = bpy.data.meshes.new(identity + '_structure')
            obj = bpy.data.objects.new(mesh.name, mesh)
            scene.collection.objects.link(obj)
            obj.parent = root
            self.meshes[identity] = obj
            set_mesh(obj, part)
            tag_surface(obj, part['kind'])
            self.material(identity, make_material(identity + '_base', {'color': part['color']}))
        bpy.context.view_layer.update()
        self.states = {i: (_geometry(r), _geometry(self.meshes[i])) for i, r in self.roots.items()}

    def opening(self, wall_id, start, end, bottom, top):
        part = self.parts.get(wall_id)
        if not part or part['kind'] != 'wall':
            raise ValueError('shell_opening needs a locked wall ID')
        length = dist(*part['xy'])
        lo, hi = part['z']
        bounds = max(start, 0.), min(end, length), max(bottom, lo), min(top, hi)
        if not (all(isfinite(v) for v in (start, end, bottom, top))
                and -.001 <= start < end <= length + .001 and lo - .001 <= bottom < top <= hi + .001
                and bounds[0] < bounds[1] and bounds[2] < bounds[3]):
            raise ValueError('Opening must lie within the locked wall span and height: ' + wall_id)
        self.openings[wall_id].append(bounds)

    def material(self, identity, material):
        mesh = self.meshes[identity].data
        mesh.materials.clear()
        mesh.materials.append(material)

    def finish(self):
        bpy.context.view_layer.update()
        objects = set(self.scene.objects)
        for identity, root in self.roots.items():
            obj, part = self.meshes[identity], self.parts[identity]
            if (root not in objects or obj not in objects or root.parent or obj.parent != root
                    or root.get('instance_id') != identity or root.get('semantic_class') != part['kind']
                    or root.instance_type != 'NONE' or root.constraints or root.animation_data
                    or obj.modifiers or obj.constraints or obj.animation_data or obj.data.shape_keys
                    or (_geometry(root), _geometry(obj)) != self.states[identity]):
                raise ValueError('Build changed locked shell ' + identity + '; use shell_opening for a local cut')
        for obj in objects:
            identity = obj.get('instance_id')
            if identity and kind(obj.get('semantic_class', '')) and identity not in self.roots:
                raise ValueError('New structural root after shell lock: ' + identity)
            if obj.type in ('MESH', 'CURVE', 'SURFACE', 'FONT', 'META'):
                root = obj
                while root and not root.get('instance_id'):
                    root = root.parent
                if root in self.roots.values() and obj != self.meshes[root['instance_id']]:
                    raise ValueError('Use a separate semantic root for fixtures on ' + root['instance_id'])
        for identity, holes in self.openings.items():
            mesh=self.meshes[identity].data
            vertices,faces=shell_mesh(self.parts[identity],holes)
            # Preserve existing source UV/material-face assignments on no-op
            # edits, including tilted room frames and persisted openings.
            same=(tuple(tuple(v.co) for v in mesh.vertices)==tuple(tuple(Vector(v)) for v in vertices) and tuple(tuple(p.vertices) for p in mesh.polygons)==tuple(tuple(f) for f in faces))
            if not same:set_mesh(self.meshes[identity],self.parts[identity],holes)
        return dict(locked_ids=sorted(self.parts), openings=dict(self.openings))
