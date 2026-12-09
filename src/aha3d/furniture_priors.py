"""Furniture design symmetry, independent of room layout and joint pose."""
import math
import re

import numpy as np

META = 'aha3d_furniture_symmetry'


def applies(category):
    words = set(re.split(r'[^a-z]+', str(category).lower()))
    return bool(words & {'chair', 'chairs', 'armchair', 'armchairs', 'table', 'tables', 'desk', 'desks', 'stool', 'stools'})


RULES = '''FURNITURE DESIGN PRIORS. Conventional chair/stool/table/desk structure uses shared
dimensions and a common symmetry frame. Seat, back and rigid frame share a lateral mid-plane;
generate paired legs/struts from one prototype. Fit common dimensions, curvature and assembly
pose to the source views. Sparse/partial Pi3X asymmetry alone does not establish asymmetric design.
Swivel-chair upper bodies and bases have independent frames/yaw; five-spoke bases use rotational
repetition. Articulated joint/caster poses may differ. Local controls, writing tablets, drawers,
L-shaped designs and other photograph-supported asymmetry need an explicit local exception.
Keep symmetry within each design assembly: never use it to infer furniture count, room placement,
shared instance pose, or mirrored artwork/textures. Preserve independent supported joint motion.
'''

BLENDER_API = '''Use furniture_frame(root, name="body", center=(cx,cy,cz), yaw=radians).
The frame is in root-local coordinates. frame.core(obj) bisects/mirrors a central mesh;
frame.pair(obj) generates the opposite component from one prototype. For a radial base use
frame.radial(obj, count=5). frame.exception(obj, reason) retains a source-supported local difference.
Separate moving assemblies/physical instances use separate frames with a concrete independent_reason.
For existing part/joint hierarchy pass parent=joint_parent; do not detach animated parts.
Fixed bilateral groups must share the same mid-plane. Every visible mesh/curve of conventional furniture
must use one of these operations. A genuinely asymmetric design can use frame.exception for its
affected parts with a concrete source reason. Keep registered modifiers intact during repairs.
'''

SDK_API = '''USDCraft furniture contract: use one shared coordinate frame per design assembly;
construct mirrored/repeated geometry from shared parameters. Before returning object_model call
from aha3d.furniture_priors import register_symmetry
register_symmetry(model, groups=[{"name":"body","mode":"bilateral","center":[cx,cy,cz],
"yaw":yaw_radians,"members":["seat","back","frame"]}], exceptions={"lever":"visible right-side control"})
Members are SDK part names or "part:visual_name" selectors. A radial group uses mode="radial"
and count=5. Each visual belongs to exactly one group or a reasoned local exception. Separate
upper/base/pose frames are allowed; this constrains design at q=0, not independent joint angles.
The SDK validation gate checks reflected/rotated visual surfaces; low source residual does not
waive this contract. Do not relabel uncertain missing geometry as an asymmetric exception.
'''


def frame_matrix(center=(0, 0, 0), yaw=0):
    center = np.asarray(center, float)
    if center.shape != (3,) or not np.isfinite(center).all() or not math.isfinite(yaw):
        raise ValueError('Furniture frame needs finite center XYZ and yaw')
    c, s = math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    matrix[:3, 3] = center
    return matrix


def register_symmetry(model, *, groups, exceptions=None):
    """Declare SDK design assemblies; SDK validation checks actual visual geometry."""
    model.meta[META] = dict(groups=groups, exceptions=exceptions or {})
    return model


def same_plane(a, b):
    """Compare symmetry planes, allowing in-plane origin offsets and flipped normals."""
    def plane(matrix):
        row = np.linalg.inv(matrix)[0]
        return row / np.linalg.norm(row[:3])
    a, b = plane(np.asarray(a)), plane(np.asarray(b))
    if np.dot(a[:3], b[:3]) < 0: b = -b
    return bool(np.allclose(a, b, atol=1e-6, rtol=1e-6))


def memberships(contract, names):
    """Resolve exact part/visual selectors, with no silent uncovered components."""
    groups, exceptions = contract.get('groups', []), contract.get('exceptions', {})
    assigned, resolved = set(), []
    for group in groups:
        if not isinstance(group.get('name'), str) or not group['name'].strip():
            raise ValueError('Furniture symmetry group needs a name')
        mode = group.get('mode')
        if mode not in ('bilateral', 'radial'):
            raise ValueError('Furniture group mode must be bilateral or radial')
        if mode == 'radial' and (type(group.get('count')) is not int or group['count'] < 2):
            raise ValueError('Radial furniture group requires integer count >= 2')
        frame_matrix(group.get('center', (0, 0, 0)), group.get('yaw', 0))
        selectors = group.get('members', [])
        members = {n for n in names if any(n == s or n.split(':')[0] == s for s in selectors)}
        if not members or any(not any(n == s or n.split(':')[0] == s for n in names) for s in selectors):
            raise ValueError('Furniture group names missing visual parts: ' + str(selectors))
        if assigned & members:
            raise ValueError('Furniture visual belongs to multiple symmetry groups')
        assigned |= members
        resolved.append((group, members))
    for selector, reason in exceptions.items():
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Furniture asymmetry exception needs a source reason')
        members = {n for n in names if n == selector or n.split(':')[0] == selector}
        if not members or assigned & members:
            raise ValueError('Missing or overlapping furniture exception: ' + selector)
        assigned |= members
    if assigned != set(names):
        raise ValueError('Declare furniture symmetry or local exception for: ' + ', '.join(sorted(set(names)-assigned)))
    return resolved


def surface_error(vertices, faces, group):
    """Sample mirrored/rotated surface distance, allowing different triangulations.

    This is a bounded geometric diagnostic, not exhaustive equivalence or a hash.
    Exact construction remains preferable. Units are the model's source units.
    """
    import trimesh
    from scipy.spatial import cKDTree

    matrix = frame_matrix(group.get('center', (0, 0, 0)), group.get('yaw', 0))
    local = (np.asarray(vertices) - matrix[:3, 3]) @ matrix[:3, :3]
    mesh = trimesh.Trimesh(vertices=local, faces=faces, process=False)
    probes = np.concatenate([local, np.asarray(mesh.triangles_center)])
    probes = probes[np.linspace(0, len(probes)-1, min(len(probes), 512)).astype(int)]
    if group['mode'] == 'bilateral':
        query = probes * [-1, 1, 1]
    else:
        angle = 2 * math.pi / group['count']
        query = probes @ frame_matrix(yaw=angle)[:3, :3].T
    distances, _ = cKDTree(local).query(query)
    tolerance = max(float(np.ptp(local, axis=0).max()) * 1e-5, 1e-7)
    # Vertex coincidence is a fast success path for mirrored/repeated construction.
    # Fall back to actual triangle distance, not nearest-vertex error, for CAD meshes.
    unresolved = np.flatnonzero(distances > tolerance)
    worst = float(distances.max(initial=0)) if not len(unresolved) else 0.
    for start in range(0, len(unresolved), 8):
        points = query[unresolved[start:start+8]]
        _, distance, _ = trimesh.proximity.closest_point_naive(mesh, points)
        worst = max(worst, float(distance.max(initial=0)))
        if worst > tolerance:
            break
    return dict(max_distance=worst, tolerance=tolerance, samples=len(probes), passed=worst <= tolerance)


def validate_sdk(model):
    """SDK validation hook used only by explicitly configured furniture authors."""
    from sdk import TestContext
    from sdk._core.assets import require_mesh_filename, resolve_mesh_path
    from sdk._core.geometry_qc import _origin_to_mat4
    import trimesh

    contract = model.meta.get(META)
    if not contract:
        raise ValueError('Furniture symmetry is required: call register_symmetry(model, groups=..., exceptions=...)')
    ctx = TestContext(model)
    transforms = ctx._world_tfs()
    visuals, analytic = {}, {}
    for part in model.parts:
        for i, visual in enumerate(part.visuals):
            name = part.name + ':' + (visual.name or str(i))
            geometry = visual.geometry
            kind = type(geometry).__name__
            if kind == 'Box': mesh = trimesh.creation.box(extents=geometry.size)
            elif kind == 'Cylinder': mesh = trimesh.creation.cylinder(radius=geometry.radius, height=geometry.length, sections=64)
            elif kind == 'Sphere': mesh = trimesh.creation.icosphere(subdivisions=2, radius=geometry.radius)
            elif kind == 'Mesh':
                path = resolve_mesh_path(require_mesh_filename(geometry), assets=ctx._asset_root())
                mesh = trimesh.load(path, force='mesh', process=False)
                if geometry.scale is not None: mesh.apply_scale(geometry.scale)
            else: raise ValueError('Unsupported furniture visual: ' + kind)
            transform = np.asarray(transforms[part.name]) @ np.asarray(_origin_to_mat4(visual.origin))
            mesh.apply_transform(transform)
            visuals[name] = mesh
            if kind in ('Cylinder', 'Sphere'):
                analytic[name] = dict(kind=kind, radius=geometry.radius,
                    length=getattr(geometry, 'length', None), center=transform[:3,3], axis=transform[:3,2])
    results = []
    resolved = memberships(contract, visuals)
    # Independent joint poses can use distinct planes. Fixed-connected parts cannot
    # obtain separate lateral centers by splitting their declarations into groups.
    components = {part.name: part.name for part in model.parts}
    def component(name):
        while components[name] != name: name = components[name]
        return name
    for joint in model.articulations:
        if getattr(joint.articulation_type, 'value', joint.articulation_type) == 'fixed':
            components[component(joint.child)] = component(joint.parent)
    planes = {}
    for group, names in resolved:
        if group['mode'] != 'bilateral': continue
        matrix = frame_matrix(group.get('center', (0,0,0)), group.get('yaw', 0))
        for name in names:
            key = component(name.split(':')[0])
            if key in planes and not same_plane(planes[key], matrix):
                raise ValueError('Fixed furniture parts must share one symmetry plane: ' + group['name'])
            planes[key] = matrix
    for group, names in resolved:
        matrix = frame_matrix(group.get('center', (0,0,0)), group.get('yaw', 0))
        operation = np.eye(4)
        if group['mode'] == 'bilateral': operation[0,0] = -1
        else: operation = frame_matrix(yaw=2*math.pi/group['count'])
        operation = matrix @ operation @ np.linalg.inv(matrix)
        exact = set()
        # Round primitives are analytic. Their arbitrary polygon tessellation
        # must not force the mirror plane or a five-spoke base onto a 64-gon.
        for name in names & analytic.keys():
            value = analytic[name]
            target = operation[:3,:3] @ value['center'] + operation[:3,3]
            axis = operation[:3,:3] @ value['axis']
            for candidate in names & analytic.keys():
                other = analytic[candidate]
                if (value['kind'] == other['kind'] and value['radius'] == other['radius'] and
                        value['length'] == other['length'] and np.allclose(target, other['center'], atol=1e-7, rtol=1e-6) and
                        (value['kind'] == 'Sphere' or abs(np.dot(axis, other['axis'])) > 1-1e-7)):
                    exact.add(name); break
        meshes = [visuals[n] for n in sorted(names-exact)]
        if meshes:
            mesh = trimesh.util.concatenate(meshes)
            result = surface_error(mesh.vertices, mesh.faces, group)
        else:
            result = dict(max_distance=0., tolerance=0., samples=0, passed=True)
        result['analytic_visuals'] = len(exact)
        if not result['passed']:
            raise ValueError('Furniture symmetry failed for %s: surface distance %.6g > numerical tolerance %.6g; '
                             'use common centers and mirrored/repeated parameters' %
                             (group['name'], result['max_distance'], result['tolerance']))
        results.append(dict(name=group['name'], **result))
    return results
