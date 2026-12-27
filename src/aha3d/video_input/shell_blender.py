"""Install fixed shell meshes and cut editable local openings in wall faces."""
from collections import defaultdict
from math import cos, isfinite, radians
import warnings

import numpy as np

import bpy
from mathutils import Vector, Matrix

from aha3d.core.author import make_material
from aha3d.blender.semantics import tag_root, tag_surface
from aha3d.video_input import wall_geometry
from aha3d.video_input.shell_fit import kind


def prism(profile, bottom, top):
    size = len(profile)
    vertices = [(x, y, z) for z in (bottom, top) for x, y in profile]
    faces = [tuple(reversed(range(size))), tuple(range(size, 2 * size))]
    for i in range(size):
        j = (i + 1) % size
        faces.append((i, j, j + size, i + size))
    return vertices, faces


def _grid(profile, cuts):
    # Prefer exact profile coordinates over nearly coincident aperture edges.
    values = list(profile)
    for cut in sorted(cuts):
        if all(abs(cut - v) > 1e-6 for v in values):
            values.append(cut)
    return sorted(values)


def _corner_caps(part, parts, skins, u):
    """Collect neighboring wall heights over each coplanar terminal cap."""
    caps = defaultdict(list)
    for i, adjacent in ((0, 1), (len(u) - 1, len(u) - 2)):
        edge = np.array([skin[i] for skin in skins])
        inward = (skins[0][adjacent] - edge[0]) / abs(u[adjacent] - u[i])
        for other in parts:
            if other['kind'] != 'wall' or other['id'] == part['id']:
                continue
            xy = np.asarray(other['xy'])
            normals = wall_geometry.inward_normals(xy, other.get('normal'))
            for a, b, normal in zip(xy, xy[1:], normals):
                if abs(inward @ normal) <= .99:
                    continue
                length = np.linalg.norm(b - a)
                tangent = (b - a) / length
                if max(abs(wall_geometry.cross(edge - a, tangent))) >= 1e-3:
                    continue
                start, end = (edge - a) @ tangent
                # Count short returns and T-junctions, but exclude point contact.
                overlap = min(length, max(start, end)) - max(0, min(start, end))
                if -1e-3 <= start <= length + 1e-3 and overlap > 1e-9:
                    caps[i].append(other['z'])
    return caps


def wall_mesh(part, openings, face_data=None, parts=()):
    xy, thickness = part['xy'], part['thickness']
    profile = wall_geometry.arc_lengths(xy)
    u = _grid(profile, (x for hole in openings for x in hole[:2]))
    z = _grid(part['z'], (x for hole in openings for x in hole[2:]))
    skins = wall_geometry.interpolate(xy, thickness, u, normal=part.get('normal'))
    caps = _corner_caps(part, parts, skins, u)
    flip = len(xy) == 2 and 'normal' in part and wall_geometry.inward_normals(xy)[0] @ part['normal'] < 0
    holes = []
    for left, right, lo, hi in openings:
        bounds = [int(np.argmin(np.abs(np.asarray(grid) - v)))
                  for grid, v in ((u,left), (u,right), (z,lo), (z,hi))]
        if bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
            raise ValueError('Degenerate opening on wall ' + part['id'])
        holes.append(bounds)
    cells = {(i, j) for i in range(len(u)-1) for j in range(len(z)-1)
             if not any(l <= i < r and lo <= j < hi for l, r, lo, hi in holes)}
    if not cells:
        raise ValueError('Openings remove the entire locked wall: ' + part['id'])
    contacts = set()
    for i in range(1, len(u)-1):
        for j in range(1, len(z)-1):
            if (((i-1,j-1) in cells) == ((i,j) in cells) != ((i-1,j) in cells) == ((i,j-1) in cells)):
                contacts.add((i, j))
                warnings.warn(f"{part['id']}: corner-only opening contact at s={u[i]}, z={z[j]}. "
                              "Keeping separate vertices for diagonally adjacent cells.")
    vertices, faces, indices = [], [], {}

    def face(role, keys):
        if flip:
            keys = keys[::-1]
        loop, coords = [], []
        for i, j, side in keys:
            key = (i, j, side, cell if (i, j) in contacts else None)
            if key not in indices:
                indices[key] = len(vertices)
                vertices.append((*skins[side][i], z[j]))
            loop.append(indices[key])
            coords.append((u[i], z[j], thickness * side))
        i, j = keys[0][0], cell[1]
        if role == 'end_cap' and any(lo <= z[j] + 1e-4 and hi >= z[j+1] - 1e-4 for lo, hi in caps[i]):
            # Keep the skin edges fixed and recess only the center into this cell.
            adjacent = 1 if i == 0 else i - 1
            span = abs(u[adjacent] - u[i])
            center = np.mean([vertices[v] for v in loop], axis=0)
            center[:2] += (skins[0][adjacent] - skins[0][i]) * min(.015 / span, .25)
            index = len(vertices)
            vertices.append(tuple(center))
            for k in range(4):
                faces.append([loop[k-1], loop[k], index])
                if face_data is not None:
                    face_data.append((role, [coords[k-1], coords[k], (u[i], center[2], thickness / 2)]))
            return
        faces.append(loop)
        if face_data is not None:
            face_data.append((role, coords))

    for cell in sorted(cells):
        i, j = cell
        corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        face('interior', [(*p, 0) for p in corners])
        face('exterior', [(*p, 1) for p in reversed(corners)])
        neighbors = [(i - 1, j), (i, j + 1), (i + 1, j), (i, j - 1)]
        roles = ['end_cap' if i == 0 else 'jamb', 'top' if j+2 == len(z) else 'sill',
                 'end_cap' if i+2 == len(u) else 'jamb', 'bottom' if j == 0 else 'head']
        for k, neighbor in enumerate(neighbors):
            if neighbor not in cells:
                p, q = corners[k], corners[(k + 1) % 4]
                face(roles[k], [(*q, 0), (*p, 0), (*p, 1), (*q, 1)])
    return vertices, faces


def shell_mesh(part, openings=(), face_data=None, parts=()):
    surface = part['kind']
    if surface == 'wall':
        return wall_mesh(part, openings, face_data, parts)
    z = part['z']
    bottom = z[0] - part['thickness'] if surface == 'floor' else z[0]
    top = z[0] + part['thickness'] if surface == 'ceiling' else z[-1]
    profile = part['xy']
    if part.get('plane_mode') == 'agent':
        # Agent polygons retain their submitted order in the layout.
        from aha3d.video_input.shell_fit import checked_polygon
        profile = checked_polygon(np.asarray(profile))
    vertices, faces = prism(profile, bottom, top)
    if len(z) == 3:
        vertices = [(x, y, h + z[1]*x + z[2]*y) for x, y, h in vertices]
    return vertices, faces


def set_mesh(obj, part, openings=(), parts=()):
    mesh = obj.data
    mesh.clear_geometry()
    face_data = []
    vertices, faces = shell_mesh(part, openings, face_data, parts)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    # Give initial materials and downstream UV restoration a native map.
    uv = mesh.uv_layers.get('UVMap') or mesh.uv_layers.new(name='UVMap')
    if face_data:
        # Both skins follow inner arc length, so exterior scale varies slightly
        # with curvature. Downstream box_repeat/planar_complete project separately.
        curved = wall_geometry.is_polyline(part)
        sharp = set()
        directions = wall_geometry.tangents(part['xy'])
        bends = {s for s, a, b in zip(wall_geometry.arc_lengths(part['xy'])[1:], directions, directions[1:])
                 if a @ b <= cos(radians(35)) + 1e-12}
        for face, (role, coords) in zip(mesh.polygons, face_data):
            skin = role in ('interior', 'exterior')
            face.use_smooth = curved and skin
            for loop, (s, z, depth) in zip(face.loop_indices, coords):
                uv.data[loop].uv = ((s, z) if skin else (depth, z) if role in ('jamb', 'end_cap')
                                    else (s, depth))
            for key, a, b in zip(face.edge_keys, coords, coords[1:] + coords[:1]):
                if not skin or a[0] == b[0] and a[0] in bends:
                    sharp.add(key)
        if curved:
            attr = mesh.attributes.get('sharp_edge') or mesh.attributes.new('sharp_edge', 'BOOLEAN', 'EDGE')
            for edge in mesh.edges:
                attr.data[edge.index].value = edge.key in sharp
        return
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
            set_mesh(obj, part, parts=self.parts.values())
            tag_surface(obj, part['kind'])
            self.material(identity, make_material(identity + '_base', {'color': part['color']}))
        bpy.context.view_layer.update()
        self.states = {i: (_geometry(r), _geometry(self.meshes[i])) for i, r in self.roots.items()}

    def opening(self, wall_id, start, end, bottom, top):
        part = self.parts.get(wall_id)
        if not part or part['kind'] != 'wall':
            raise ValueError('shell_opening needs a locked wall ID')
        length = wall_geometry.total_length(part['xy'])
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
            vertices,faces=shell_mesh(self.parts[identity], holes, parts=self.parts.values())
            # Preserve existing source UV/material-face assignments on no-op
            # edits, including tilted room frames and persisted openings.
            same=(tuple(tuple(v.co) for v in mesh.vertices)==tuple(tuple(Vector(v)) for v in vertices) and tuple(tuple(p.vertices) for p in mesh.polygons)==tuple(tuple(f) for f in faces))
            if not same:set_mesh(self.meshes[identity], self.parts[identity], holes, self.parts.values())
        return dict(locked_ids=sorted(self.parts), openings=dict(self.openings))
