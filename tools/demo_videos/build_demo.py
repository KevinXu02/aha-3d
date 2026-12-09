"""Build an animated demo scene from a final room scene: moving camera + scripted object actions.

    blender -b ROOM.blend --python build_demo.py -- SPEC.json OUT_DIR

Writes OUT_DIR/demo_scene.blend (never the source), OUT_DIR/animation.json (per-frame camera and
moving-group matrices, trace sample points) and OUT_DIR/build.json (spec, pinned materials, metrics).

Spec actions (times in seconds):
  slide : {"root", "offset": [x,y,z], "yaw_deg", "start", "end"}  rigid move about the footprint centre
  hinge : {"root", "leaves": "all"|[panel names], "angle_deg", "start", "end"}  open then close each
          door leaf (panel + knob/rails/stiles on it) about its hinge edge (side away from the knob).
          Optional "hinge_side": "low"|"high" (min/max world x or y edge) and "swing": -1 (open the
          other way) override the automatic choice. "carry": [roots] move with the first leaf
          (e.g. a towel hanging on the handle).
  drawer: {"root", "leaves", "travel", "start", "end"}  slide leaves out along their front normal and back
  drop  : {"roots", "lift", "tilt_deg", "start", "release"}  lift, hold, Bullet fall from `release`
  physics: {"start", "end", "substeps", "settle_check", "bodies", "pour"}  simulate together and bake.
           Each body takes {"root", "copy", "offset", "rotate_deg", "release", "velocity", "spin",
           "mass", "friction", "restitution", "rolling"}. Offsets and XYZ rotation apply around
           the hull centre at the held pose. Velocity (m/s) and spin (rad/s) are in world axes.
           Mass in kg defaults to the drop heuristic, including when null. Rolling reduces angular damping.
           Optional "pour": {"roots", "count", "from", "spread", "every", "start", "seed"} cycles
           through copied roots and spawns their centres within +/- spread on each axis.
           The held pose lasts until release. In build.json, each body's metrics cover release through
           end. Substeps default to 10. The settle check lists bodies finishing above 0.05 m/s.
           Optional "contact_skin_m" builds exact convex hulls with a small external contact allowance.
           Set "sleep" to allow slow bodies to deactivate after settling.
  layouts: {"support", "pool", "hide", "times", "count", "seed", "margin", "transition", "layouts"}
           Replace an authored tabletop arrangement at each switch. Use seeded placements or supply
           one list of {"root", "xy", "yaw_deg"} placements per switch. Transition is "cut" or "drop".

Hinge and drawer actions build interiors by default. Set "interior": false on an action to disable
its recess and added geometry. Set "interior_color": [r,g,b] on the action or spec to override the
carcass-derived colour. Hinge actions accept "shelves": N (default: one for openings taller than .45 m).

Camera defaults to the orbit spec. Set {"type": "path", "points", "focus" or "focus_points", "ease"}
for an arc-length camera spline (a straight dolly with two position points), or {"type": "shots", "shots",
"transition_s"} for a highlight reel (see highlight_spec.py).
Physics clips can use {"type": "follow", "azimuth_deg": [start, end], "elevation_deg": 32,
                      "distance": [.8, 2.2], "smoothing_s": .65, "fill": .52}.
Follow frames the setup and settled result, tracks recently moving bodies during the action, and
checks the camera position and sightline against static geometry. Distance limits are in metres.
Optional "lens_mm" selects the follow camera focal length. Fill is the fraction of the frame
occupied along the limiting axis.
Optional lighting {"states": [{"time", "preset"}, ...], "blend_s", "presets"} switches or blends
lighting relative to fitted values. Presets are fitted, sunset, evening, night and overcast.
Within lighting, "window_lights" lists object-name prefixes (default ["Window daylight"]).
"window_materials" lists material-name prefixes for fitted emissive glazing. Presets scale its
"glazing" and multiply its original colour or texture by "window_tint", independently of screens.
"practicals" is a list of {root, part, kind, energy, color, on_s, ramp_s}. Each matching mesh
(part is an object-name glob under the instance root) anchors an emitter at its world box centre.
Energy in watts is shared among matches. Use kind "point", "area" or "spot", world-space "offset" in
metres, "direction", "cone_deg" and "radius" to shape the pool. "glow_parts" overrides the
default glowing part(s) with a list of globs. "glow" sets added surface radiance. An optional
"off_s" starts the fade out. Kind "shade" adds a point light and blends warm transmission into
the fabric while lit. Camera paths can specify "lens_mm" for a particular composition.
"""
from bisect import bisect_right
from fnmatch import fnmatchcase
import json
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
from bpy_extras.anim_utils import action_get_channelbag_for_slot
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import convex_hull_2d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cabinet_interiors import build_interior, leaf_frame  # noqa: E402
from pin_textures import pin_textures  # noqa: E402

SPEC_PATH, OUT = (Path(a) for a in sys.argv[sys.argv.index('--') + 1:][:2])
SPEC = json.loads(SPEC_PATH.read_text())
if (OUT / 'demo_scene.blend').resolve() == Path(bpy.data.filepath).resolve():
    raise ValueError('Choose a build directory distinct from the input scene')
OUT.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
FPS = SPEC.get('fps', 24)
FRAMES = int(round(SPEC['seconds'] * FPS))
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, FRAMES
log = {'source_scene': bpy.data.filepath, 'spec': SPEC, 'frames': FRAMES, 'fps': FPS, 'actions': []}


def root(name):
    found = [o for o in scene.objects if o.get('instance_id') == name] or ([scene.objects[name]] if name in scene.objects else [])
    if len(found) != 1:
        raise ValueError('Expected one root for ' + name)
    return found[0]


def meshes_of(obj):
    return [o for o in [obj, *obj.children_recursive] if o.type == 'MESH' and not o.hide_render]


def box(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    return (Vector([min(p[i] for p in pts) for i in range(3)]), Vector([max(p[i] for p in pts) for i in range(3)]))


def triangles_world(objs):
    verts, polys = [], []
    graph = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        ev = o.evaluated_get(graph)
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        base = len(verts)
        verts.extend(o.matrix_world @ v.co for v in mesh.vertices)
        polys.extend(tuple(base + i for i in t.vertices) for t in mesh.loop_triangles)
        ev.to_mesh_clear()
    return verts, polys


def bvh_world(objs):
    verts, polys = triangles_world(objs)
    return BVHTree.FromPolygons(verts, polys) if polys else None


def owner(o):
    while o.parent is not None and not o.get('instance_id'):
        o = o.parent
    return o.get('instance_id') or o.name


def frame_of(t):
    return 1 + int(round(t * FPS))


def ease(u):
    u = min(1., max(0., u))
    return u * u * (3 - 2 * u)


def set_interpolation(id_block, paths, mode):
    ad = id_block.animation_data
    bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
    for curve in bag.fcurves:
        if curve.data_path in paths:
            for key in curve.keyframe_points:
                key.interpolation = mode


def pivot_for(objs, at):
    """New empty at world point `at`; objs keep their world placement under it."""
    pivot = bpy.data.objects.new('demo pivot ' + objs[0].name, None)
    scene.collection.objects.link(pivot)
    pivot.matrix_world = Matrix.Translation(at)
    bpy.context.view_layer.update()
    for o in objs:
        world = o.matrix_world.copy()
        o.parent = pivot
        o.matrix_parent_inverse = pivot.matrix_world.inverted()
        o.matrix_world = world
    return pivot


GROUPS = []  # (name, pivot, meshes, per-frame matrix function or table)


def add_group(name, pivot, meshes, matrices):
    GROUPS.append({'name': name, 'pivot': pivot, 'meshes': meshes, 'matrices': matrices})


# --- actions ------------------------------------------------------------------------------
def slide(a):
    obj = root(a['root'])
    carried = [root(n) for n in a.get('carry', [])]  # objects resting on it move with it
    ms = meshes_of(obj)
    lo, hi = box(ms)
    centre = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    pivot = pivot_for([obj, *carried], centre)
    ms = ms + [m for c in carried for m in meshes_of(c)]
    rest = pivot.matrix_world.copy()
    f0, f1 = frame_of(a['start']), frame_of(a['end'])
    back = a.get('return', False)

    def m(f):
        u = (f - f0) / max(1, f1 - f0)
        k = ease(u) if not back else (ease(2 * u) if u < .5 else ease(2 - 2 * u))
        return Matrix.Translation(Vector(a['offset']) * k) @ rest @ Matrix.Rotation(math.radians(a.get('yaw_deg', 0) * k), 4, 'Z')
    add_group(a['root'], pivot, ms, m)
    log['actions'].append({**a, 'frames': [f0, f1]})


def leaves_of(obj, wanted):
    """Door leaves: each panel plus small parts lying on it (knobs, rails, stiles)."""
    parts = meshes_of(obj)
    panels = [p for p in parts if 'door panel' in p.name.lower() or 'door' == p.name.lower().split('.')[0].split(' ')[-1]
              or p.name.lower().startswith(('door ', 'brushed steel door'))]
    if wanted != 'all':
        panels = [p for p in parts if p.name in wanted]
    leaves = []
    used = set()
    for panel in panels:
        lo, hi = box([panel])
        size = hi - lo
        thin = min(range(2), key=lambda i: size[i])
        members = [panel]
        for p in parts:
            if p is panel or p in panels or p.name in used or 'carcass' in p.name.lower() or 'toe kick' in p.name.lower():
                continue
            plo, phi = box([p])
            c = (plo + phi) / 2
            inside = all(lo[i] - .02 <= c[i] <= hi[i] + .02 for i in range(3) if i != thin) and abs(c[thin] - (lo[thin] + hi[thin]) / 2) < .08
            if inside and (phi - plo).length < size.length * 1.05:
                members.append(p)
                used.add(p.name)
        leaves.append(members)
    return leaves


def hinge_geometry(obj, members, side=None, swing=None):
    panel = members[0]
    lo, hi = box([panel])
    size = hi - lo
    thin = min(range(2), key=lambda i: size[i])
    wide = 1 - thin
    knob = [m for m in members[1:] if any(k in m.name.lower() for k in ('knob', 'pull', 'handle'))]
    clo, chi = box(meshes_of(obj))
    body = (clo + chi) / 2
    if knob:
        kc = sum(((lambda b: (b[0] + b[1]) / 2)(box([k])) for k in knob), Vector()) / len(knob)
        hinge_low = kc[wide] > (lo[wide] + hi[wide]) / 2  # hinge on the side away from the knob
    else:
        hinge_low = abs(lo[wide] - clo[wide]) < abs(hi[wide] - chi[wide])
    if side:
        hinge_low = side == 'low'
    mid = (lo[thin] + hi[thin]) / 2
    if knob and abs(kc[thin] - mid) > .003:  # a one-sided handle marks the front
        front = 1. if kc[thin] > mid else -1.
    else:
        front = 1. if mid > body[thin] else -1.
    at = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    at[wide] = lo[wide] if hinge_low else hi[wide]
    at[thin] = hi[thin] if front > 0 else lo[thin]
    free = Vector(at)
    free[wide] = hi[wide] if hinge_low else lo[wide]
    # sign: a small positive rotation about +Z must move the free edge to the front
    moved = Matrix.Rotation(.1, 3, 'Z') @ (free - at)
    sign = 1. if (moved[thin] - (free - at)[thin]) * front > 0 else -1.
    if swing:
        sign *= swing
    return at, sign, {'hinge_side': 'low' if hinge_low else 'high', 'wide_axis': 'xy'[wide], 'front_axis': 'xy'[thin], 'front_sign': front}


def set_up_interior(a, obj, members, parts, frame, pivot, details):
    if not a.get('interior', True):
        return
    report, drawer_mesh = build_interior(obj, members, parts, frame, pivot,
                                         color=a.get('interior_color', SPEC.get('interior_color')),
                                         shelves=a.get('shelves'), drawer=a['type'] == 'drawer')
    details['interior'] = report
    if drawer_mesh is not None:
        members.append(drawer_mesh)


def front_hint(info):
    direction = Vector((0, 0, 0))
    direction['xy'.index(info['front_axis'])] = info['front_sign']
    return direction


def hinge(a):
    obj = root(a['root'])
    f0, f1 = frame_of(a['start']), frame_of(a['end'])
    details = []
    parts = meshes_of(obj)
    carried = [root(n) for n in a.get('carry', [])]  # e.g. a towel hanging on the door handle (first leaf)
    for members in leaves_of(obj, a.get('leaves', 'all')):
        at, sign, info = hinge_geometry(obj, members, a.get('hinge_side'), a.get('swing'))
        pivot = pivot_for(members, at)
        for c in carried:
            world = c.matrix_world.copy()
            c.parent, c.matrix_parent_inverse = pivot, pivot.matrix_world.inverted()
            c.matrix_world = world
        carry_meshes = [m for c in carried for m in meshes_of(c)]
        carried = []
        rest = pivot.matrix_world.copy()
        angle = math.radians(a.get('angle_deg', 85)) * sign
        detail = {'hinge_point': [round(v, 3) for v in at], **info}
        frame = leaf_frame(members[0], front_hint(info))
        set_up_interior(a, obj, members, parts, frame, pivot, detail)

        def m(f, rest=rest, angle=angle):
            u = (f - f0) / max(1, f1 - f0)
            k = ease(2 * u) if u < .5 else ease(2 - 2 * u)
            return rest @ Matrix.Rotation(angle * k, 4, 'Z')
        add_group(a['root'] + ':' + members[0].name, pivot, members + carry_meshes, m)
        details.append({'leaf': [x.name for x in members], 'carried': [x.name for x in carry_meshes], **detail})
    log['actions'].append({**a, 'frames': [f0, f1], 'leaves': details})


def drawer(a):
    obj = root(a['root'])
    f0, f1 = frame_of(a['start']), frame_of(a['end'])
    details = []
    parts = meshes_of(obj)
    for members in leaves_of(obj, a.get('leaves', 'all')):
        at, _, info = hinge_geometry(obj, members)
        frame = leaf_frame(members[0], front_hint(info))
        direction = -frame.col[1].xyz
        pivot = pivot_for(members, at)
        rest = pivot.matrix_world.copy()
        detail = {}
        set_up_interior(a, obj, members, parts, frame, pivot, detail)

        def m(f, rest=rest, direction=direction):
            u = (f - f0) / max(1, f1 - f0)
            k = ease(2 * u) if u < .5 else ease(2 - 2 * u)
            return Matrix.Translation(direction * a.get('travel', .3) * k) @ rest
        add_group(a['root'] + ':' + members[0].name, pivot, members, m)
        details.append({'leaf': [x.name for x in members], **detail})
    log['actions'].append({**a, 'frames': [f0, f1], 'leaves': details})


def hull_proxy(obj, collection=None, skin=0.):
    graph = bpy.context.evaluated_depsgraph_get()
    points = []
    for o in meshes_of(obj):
        ev = o.evaluated_get(graph)
        mesh = ev.to_mesh()
        points.extend(o.matrix_world @ v.co for v in mesh.vertices)
        ev.to_mesh_clear()
    centre = sum(points, Vector()) / len(points)
    golden = math.pi * (3 - math.sqrt(5))
    dirs = [Vector((math.cos(golden * i) * math.sqrt(1 - (1 - 2 * (i + .5) / 98) ** 2),
                    math.sin(golden * i) * math.sqrt(1 - (1 - 2 * (i + .5) / 98) ** 2), 1 - 2 * (i + .5) / 98)) for i in range(98)]
    if len(points) > 98 and not skin:
        points = list({id(q): q for q in (max(points, key=lambda q: (q - centre).dot(d)) for d in dirs)}.values())
    bm = bmesh.new()
    for p in points:
        bm.verts.new(p - centre)
    hull = bmesh.ops.convex_hull(bm, input=bm.verts)
    if skin:
        # Minkowski sum of the exact hull and a small cube. Padding the
        # support planes also protects thin book covers at grazing contacts.
        extremes = [v.co.copy() for v in hull['geom'] if isinstance(v, bmesh.types.BMVert)]
        bm.clear()
        for p in extremes:
            for dx in (-skin, skin):
                for dy in (-skin, skin):
                    for dz in (-skin, skin):
                        bm.verts.new(p + Vector((dx, dy, dz)))
        bmesh.ops.convex_hull(bm, input=bm.verts)
    mesh = bpy.data.meshes.new(obj.name + ' physics proxy')
    bm.to_mesh(mesh)
    bm.free()
    proxy = bpy.data.objects.new(obj.name + ' physics proxy', mesh)
    proxy.matrix_world = Matrix.Translation(centre)
    (collection if collection is not None else scene.collection).objects.link(proxy)
    proxy.hide_render = True
    return proxy


def add_body(obj, kind, **settings):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.rigidbody.object_add(type=kind)
    for key, value in settings.items():
        setattr(obj.rigid_body, key, value)


def drop(a):
    """Bullet drop, simulated before the keyframed actions exist; recorded and frozen into the track."""
    dynamic = [root(n) for n in a['roots']]
    f_start, f_release = frame_of(a['start']), frame_of(a['release'])
    lo, hi = box([m for o in dynamic for m in meshes_of(o)])
    region_lo, region_hi = lo - Vector((1., 1., 0)), hi + Vector((1., 1., .8))
    region_lo.z = -.2
    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    world = scene.rigidbody_world
    world.substeps_per_frame, world.solver_iterations = 10, 30
    world.point_cache.frame_start, world.point_cache.frame_end = 1, FRAMES
    excluded = {m.name for o in dynamic for m in meshes_of(o)}
    decimated = []
    passive = []
    for obj in list(scene.objects):
        if obj.type != 'MESH' or obj.hide_render or obj.name in excluded or obj.rigid_body:
            continue
        olo, ohi = box([obj])
        if all(olo[i] <= region_hi[i] and ohi[i] >= region_lo[i] for i in range(3)):
            faces = len(obj.data.polygons)
            if faces > 3000:
                mod = obj.modifiers.new('demo collider decimate', 'DECIMATE')
                mod.ratio = max(.02, 3000 / faces)
                decimated.append((obj, mod.name))
            passive.append(obj)
    if passive:
        # Register the same passive meshes with one depsgraph update.
        bpy.ops.object.select_all(action='DESELECT')
        for obj in passive:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = passive[-1]
        bpy.ops.rigidbody.objects_add(type='PASSIVE')
        for obj in passive:
            body = obj.rigid_body
            body.collision_shape, body.mesh_source = 'MESH', 'FINAL'
            body.friction, body.restitution, body.collision_margin = .8, .1, .0005
    rng = random.Random(a.get('seed', 11))
    proxies, rest = [], {}
    for obj in dynamic:
        size = box(meshes_of(obj))[1] - box(meshes_of(obj))[0]
        mass = max(.05, min(3., 250. * size.x * size.y * size.z * .5))
        proxy = hull_proxy(obj)
        obj.parent, obj.matrix_parent_inverse = proxy, proxy.matrix_world.inverted()
        add_body(proxy, 'ACTIVE', mass=mass, collision_shape='CONVEX_HULL', friction=.7, restitution=.15,
                 collision_margin=.0005, linear_damping=.1, angular_damping=.4)
        rest[proxy.name] = proxy.matrix_world.copy()
        proxies.append(proxy)
    lifted = {}
    for proxy in proxies:
        axis = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)).normalized()
        tilt = Matrix.Rotation(math.radians(rng.uniform(-a.get('tilt_deg', 20), a.get('tilt_deg', 20))), 4, axis)
        lifted[proxy.name] = Matrix.Translation(rest[proxy.name].translation + Vector((0, 0, a.get('lift', .35)))) @ tilt
    # Kinematic until release: rest pose, then eased lift until `lift_end`, hold, release.
    f_lift_end = frame_of(a.get('lift_end', (a['start'] + a['release']) / 2))
    for proxy in proxies:
        proxy.rigid_body.kinematic = True
        proxy.rotation_mode = 'QUATERNION'
        for f in range(1, f_release + 1):
            u = ease((f - f_start) / max(1, f_lift_end - f_start))
            r, l = rest[proxy.name], lifted[proxy.name]
            loc = r.translation.lerp(l.translation, u)
            rot = r.to_quaternion().slerp(l.to_quaternion(), u)
            proxy.location, proxy.rotation_quaternion = loc, rot
            proxy.keyframe_insert('location', frame=f)
            proxy.keyframe_insert('rotation_quaternion', frame=f)
        proxy.keyframe_insert('rigid_body.kinematic', frame=f_release)
        proxy.rigid_body.kinematic = False
        proxy.keyframe_insert('rigid_body.kinematic', frame=f_release + 1)
    track = []
    for f in range(1, FRAMES + 1):
        scene.frame_set(f)
        track.append({p.name: p.matrix_world.copy() for p in proxies})
    bpy.ops.rigidbody.world_remove()
    for proxy in proxies:
        proxy.animation_data_clear()
        proxy.matrix_world = rest[proxy.name]
    for obj, name in decimated:
        obj.modifiers.remove(obj.modifiers[name])
    metrics = {}
    for proxy, obj in zip(proxies, dynamic):
        last, earlier = track[-1][proxy.name].translation, track[-7][proxy.name].translation
        metrics[obj.name] = {'final_offset_from_rest_m': [round(v, 3) for v in last - rest[proxy.name].translation],
                             'speed_last_quarter_second_m_per_s': round((last - earlier).length / (6 / FPS), 4)}
        add_group(obj.name, proxy, meshes_of(obj), lambda f, p=proxy.name: track[f - 1][p])
    log['actions'].append({**a, 'frames': [f_start, f_release], 'metrics': metrics, 'decimated_colliders': [o.name for o, _ in decimated]})


# --- tabletop layouts ----------------------------------------------------------------------
def covers_footprint(footprint, triangles):
    """Subtract the projected top triangles. Any area left over is unsupported."""
    # Use Python floats for clipping so rounding at a shared triangulation edge
    # does not introduce gaps between neighbouring faces.
    uncovered = [[tuple(p) for p in footprint]]
    for triangle in triangles:
        remaining = []
        for polygon in uncovered:
            # Each edge clips off a convex piece outside this triangle.
            for (ax, ay), (bx, by) in zip(triangle, triangle[1:] + triangle[:1]):
                if not polygon:
                    break
                dx, dy = bx - ax, by - ay
                inner, outer = [], []
                px, py = polygon[-1]
                d0 = dx * (py - ay) - dy * (px - ax)
                for x, y in polygon:
                    d1 = dx * (y - ay) - dy * (x - ax)
                    if (d0 >= 0) != (d1 >= 0):
                        u = d0 / (d0 - d1)
                        crossing = (px + (x - px) * u, py + (y - py) * u)
                        inner.append(crossing)
                        outer.append(crossing)
                    (inner if d1 >= 0 else outer).append((x, y))
                    px, py, d0 = x, y, d1
                if len(outer) >= 3:
                    x0, y0 = outer[0]
                    area = sum((x - x0) * (v - y0) - (y - y0) * (u - x0)
                               for (x, y), (u, v) in zip(outer[1:], outer[2:]))
                    if abs(area) > 1e-12:
                        remaining.append(outer)
                polygon = inner
        uncovered = remaining
        if not uncovered:
            return True
    return False


def tabletop(meshes):
    verts, polys = triangles_world(meshes)
    if not polys:
        raise ValueError('The tabletop support has no mesh triangles')
    tree = BVHTree.FromPolygons(verts, polys, all_triangles=True)
    highest = max(v.z for v in verts)

    def ray(xy):
        hit, _, _, _ = tree.ray_cast(Vector((*xy, highest + 1)), Vector((0, 0, -1)))
        return hit.z if hit is not None else -math.inf

    # Keep triangles in the top surface band. The projection lets us check gaps between rays.
    top, heights = [], []
    for indices in polys:
        a, b, c = (verts[i] for i in indices)
        if min(a.z, b.z, c.z) < highest - .002:
            continue
        normal_z = (b - a).cross(c - a).z
        if abs(normal_z) <= 1e-12:
            continue
        heights.append(ray(((a + b + c) / 3).xy))
        xy = [(a.x, a.y), (b.x, b.y), (c.x, c.y)]
        top.append(xy if normal_z > 0 else xy[::-1])
    if not top or not math.isfinite(max(heights)):
        raise ValueError('No tabletop surface found on ' + meshes[0].name)
    points = [p for tri in top for p in tri]
    lo = [min(p[i] for p in points) for i in range(2)]
    hi = [max(p[i] for p in points) for i in range(2)]
    return ray, max(heights), top, lo, hi


def visibility_keys(objects, keys):
    paths = ('hide_render', 'hide_viewport')
    for obj in dict.fromkeys(objects):
        authored = [getattr(obj, path) for path in paths]
        for frame, hidden in keys:
            for path, value in zip(paths, authored):
                setattr(obj, path, value if hidden is None else hidden)
                obj.keyframe_insert(path, frame=frame)
        set_interpolation(obj, paths, 'CONSTANT')


def layout_copy(obj, meshes, label, at=None):
    """Copy the root and mesh hierarchy at its authored world pose under a new pivot."""
    pivot = bpy.data.objects.new(label, None)
    scene.collection.objects.link(pivot)
    rest = Matrix.Identity(4) if at is None else Matrix.Translation(at)
    pivot.matrix_world = rest
    copies = {}
    for source in dict.fromkeys([obj, *meshes]):
        copy = source.copy()
        copy.name = label + ' | ' + source.name
        if 'instance_id' in copy:
            del copy['instance_id']
        copy.animation_data_clear()
        copy.constraints.clear()
        scene.collection.objects.link(copy)
        copies[source] = copy
    for source, copy in copies.items():
        parent = source.parent if source != obj else None
        while parent is not None and parent not in copies:
            parent = parent.parent
        parent_world = parent.matrix_world if parent is not None else rest
        copy.parent = copies.get(parent, pivot)
        copy.parent_type = 'OBJECT'
        copy.matrix_parent_inverse = parent_world.inverted() @ source.matrix_world @ copy.matrix_basis.inverted()
    return pivot, list(copies.values()), [copies[m] for m in meshes]


def layouts(a):
    scene.frame_set(1)
    support = a['support']
    ray, top_z, top, lo, hi = tabletop(meshes_of(root(support)))
    authored = []
    hidden = []
    names = list(a.get('hide', []))
    # Objects resting on (or in) a hidden object are hidden with it, e.g. apples in a fruit bowl.
    roots_all = [o for o in scene.objects if o.get('instance_id') and not (o.parent and o.parent.get('instance_id'))
                 and meshes_of(o) and o.get('instance_id') != support]
    boxes = {o.get('instance_id'): box(meshes_of(o)) for o in roots_all}
    grow = True
    while grow:
        grow = False
        for o in roots_all:
            n = o.get('instance_id')
            if n in names:
                continue
            clo, chi = boxes[n]
            c = (clo + chi) / 2
            for h in names:
                if h not in boxes:
                    continue
                hlo, hhi = boxes[h]
                if (hlo.x <= c.x <= hhi.x and hlo.y <= c.y <= hhi.y and hlo.z + .005 <= clo.z <= hhi.z + .02
                        and (chi.x - clo.x) * (chi.y - clo.y) <= 1.2 * (hhi.x - hlo.x) * (hhi.y - hlo.y)):
                    names.append(n)
                    grow = True
                    break
    a['hide_resolved'] = names
    for name in names:
        obj = root(name)
        meshes = meshes_of(obj)
        authored.append({'root': name, 'position': list(obj.matrix_world.translation),
                         'yaw_deg': math.degrees(obj.matrix_world.to_euler().z), 'meshes': [m.name for m in meshes]})
        hidden.extend([obj, *obj.children_recursive])  # meshes and also curves (e.g. wire dividers)
    hidden_set = set(hidden)
    static = [(o, *box([o])) for o in scene.objects if o.type == 'MESH' and not o.hide_render and o not in hidden_set]
    trees, assets = {}, {}
    starts = [frame_of(t) for t in a['times']]
    if any(not 1 <= f <= FRAMES for f in starts) or any(b <= f for f, b in zip(starts, starts[1:])):
        raise ValueError('Layout switch frames must increase within the clip')
    explicit = a.get('layouts')
    if explicit is not None and len(explicit) != len(starts):
        raise ValueError('Supply one explicit layout per switch')
    transition = a.get('transition', 'cut')
    if transition not in ('cut', 'drop'):
        raise ValueError('Expected cut or drop for layout transition')
    rng = random.Random(a.get('seed', 0))
    margin = a.get('margin', .04)
    ranges = [(x + margin, y - margin) for x, y in zip(lo, hi)]
    room_for_centres = all(x <= y for x, y in ranges)
    report = [{'index': 0, 'frames': [1, starts[0] - 1 if starts else FRAMES],
               'objects': authored, 'skipped': []}]
    for i, (start, stop) in enumerate(zip(starts, starts[1:] + [FRAMES + 1]), 1):
        layout = {'index': i, 'frames': [start, stop - 1], 'objects': [], 'skipped': [], 'overlaps': []}
        report.append(layout)
        entries = explicit[i - 1] if explicit is not None else [
            {'root': name} for name in rng.sample(a['pool'], rng.randint(*a['count']))]
        placed = []
        for entry in entries:
            name = entry['root']
            if name not in assets:
                obj = root(name)
                meshes = meshes_of(obj)
                verts, polys = triangles_world(meshes)
                if not polys:
                    assets[name] = None
                else:
                    lower = [min(v[j] for v in verts) for j in range(3)]
                    upper = [max(v[j] for v in verts) for j in range(3)]
                    centre = Vector(((lower[0] + upper[0]) / 2, (lower[1] + upper[1]) / 2, lower[2]))
                    points = [(v - centre).xy for v in verts]
                    hull = [points[j] for j in convex_hull_2d(points)]
                    assets[name] = obj, meshes, [v - centre for v in verts], polys, centre, hull
            if assets[name] is None:
                layout['skipped'].append({'root': name, 'reason': 'no mesh triangles'})
                continue
            if explicit is None and not room_for_centres:
                layout['skipped'].append({'root': name, 'reason': 'margin leaves no placement area'})
                continue
            obj, meshes, verts, polys, centre, hull = assets[name]
            failures = {}
            hits = {}
            for _ in range(1 if explicit is not None else 200):
                xy = Vector(entry['xy'] if explicit is not None else [rng.uniform(x, y) for x, y in ranges])
                yaw = entry.get('yaw_deg', 0.) if explicit is not None else rng.uniform(0, 360)
                rotation = Matrix.Rotation(math.radians(yaw), 2)
                footprint = [xy + rotation @ p for p in hull]
                heights = [ray(p) for p in [xy, *footprint]]
                if len(footprint) < 3 or min(heights) < top_z - .002 or not covers_footprint(footprint, top):
                    failures['unsupported footprint'] = failures.get('unsupported footprint', 0) + 1
                    continue
                at = Vector((*xy, max(heights) + .001))
                turn = Matrix.Rotation(math.radians(yaw), 4, 'Z')
                points = [at + turn @ v for v in verts]
                lower = [min(v[j] for v in points) for j in range(3)]
                upper = [max(v[j] for v in points) for j in range(3)]
                mine = BVHTree.FromPolygons(points, polys, all_triangles=True)
                overlaps = {}
                for other, olo, ohi in static + placed:
                    if any(olo[j] > upper[j] or ohi[j] < lower[j] for j in range(3)):
                        continue
                    if other in trees:
                        tree = trees[other]
                    else:
                        tree = trees[other] = bvh_world([other])
                    pairs = len(mine.overlap(tree)) if tree is not None else 0
                    if pairs:
                        key = other if isinstance(other, str) else owner(other)
                        overlaps[key] = overlaps.get(key, 0) + pairs
                if overlaps:
                    hits = overlaps
                    failures['triangle overlap'] = failures.get('triangle overlap', 0) + 1
                    continue
                placement = Matrix.Translation(at) @ turn @ Matrix.Translation(-centre)
                label = 'Demo layout %s %d | %s' % (support, i, name)
                pivot, copies, copy_meshes = layout_copy(obj, meshes, label)
                log.setdefault('pinned_textures', {}).update(pin_textures(copy_meshes))
                pivot.matrix_world = placement
                if transition == 'drop':
                    duration = .3 * FPS
                    steps = math.ceil(duration)
                    for step in range(steps + 1):
                        u = step / steps
                        pivot.location = placement.translation + Vector((0, 0, .12 * (1 - ease(u))))
                        pivot.keyframe_insert('location', frame=start + duration * u)
                    set_interpolation(pivot, ('location',), 'LINEAR')
                visibility_keys(copies, ([(1, True)] if start > 1 else []) + [(start, False), (stop, True)])
                layout['objects'].append({'root': name, 'position': list(at), 'yaw_deg': yaw, 'pivot': pivot.name,
                                          'meshes': [m.name for m in copy_meshes]})
                trees[pivot.name] = mine
                placed.append((pivot.name, lower, upper))
                break
            else:
                layout['skipped'].append({'root': name, 'reason': ', '.join(failures), 'attempts_by_reason': failures})
                if hits:
                    layout['overlaps'].append({'root': name, 'triangle_pairs': hits})
    if starts:
        visibility_keys(hidden, ([(1, None)] if starts[0] > 1 else []) + [(starts[0], True)])
    scene.frame_set(1)
    log['actions'].append({**a, 'tabletop_z': top_z, 'layout_results': report})



# --- launched and poured rigid bodies -------------------------------------------------------
def physics_entries(a, start, end):
    entries = [(entry, frame_of(entry.get('release', a['start'])), None)
               for entry in a.get('bodies', [])]
    pour = a.get('pour')
    if pour is not None:
        names, count = pour['roots'], pour['count']
        if type(count) is not int or count < 0 or (count and not names) or pour['every'] < 0 or pour['spread'] < 0:
            raise ValueError('physics pour needs roots, a nonnegative count, interval and spread')
        rng = random.Random(pour.get('seed', 0))
        origin = Vector(pour['from'])
        for i in range(count):
            jitter = Vector([rng.uniform(-pour['spread'], pour['spread']) for _ in range(3)])
            release = frame_of(pour['start'] + i * pour['every'])
            entries.append(({'root': names[i % len(names)], 'copy': True}, release, origin + jitter))
    if not entries or any(not start <= release < end for _, release, _ in entries):
        raise ValueError('physics needs at least one body and releases within [start, end)')
    return entries


def physics_launch(proxy, pose, release, velocity, spin, poured, sim_start):
    proxy.rotation_mode = 'QUATERNION'
    rotation = pose.to_quaternion()
    proxy.location, proxy.rotation_quaternion = pose.translation, rotation
    paths = ('location', 'rotation_quaternion')
    for path in paths:
        proxy.keyframe_insert(path, frame=release)
    last_kinematic = release
    # Bullet preserves the velocity of the final animated step. Move forward from the
    # release pose so a toss never has to back up into its support to gain velocity.
    if velocity.length or spin.length:
        last_kinematic += 1
        proxy.location += velocity / FPS
        if spin.length:
            proxy.rotation_quaternion = Quaternion(spin.normalized(), spin.length / FPS) @ rotation
        for path in paths:
            proxy.keyframe_insert(path, frame=last_kinematic)
    set_interpolation(proxy, paths, 'LINEAR')
    proxy.rigid_body.kinematic = True
    proxy.keyframe_insert('rigid_body.kinematic', frame=last_kinematic)
    proxy.rigid_body.kinematic = False
    proxy.keyframe_insert('rigid_body.kinematic', frame=last_kinematic + 1)
    if poured and release > sim_start:
        # A hidden but kinematic body would otherwise block earlier drops at the spout.
        for frame, enabled in ((sim_start, False), (release, True)):
            proxy.rigid_body.collision_collections[0] = enabled
            proxy.keyframe_insert('rigid_body.collision_collections', index=0, frame=frame)
        set_interpolation(proxy, ('rigid_body.collision_collections',), 'CONSTANT')


def physics_pose(matrix):
    return {'position_m': list(matrix.translation), 'rotation_wxyz': list(matrix.to_quaternion())}


def physics_metrics(track, release, captured, supports):
    points = [m.translation for m in track]
    steps = [b - a for a, b in zip(points, points[1:])]
    speeds = [step.length * FPS for step in steps]
    lo, hi = captured
    left = any(any(p[i] < lo[i] or p[i] > hi[i] for i in range(3)) for p in points)

    # Check the descending path against upward-facing passive surfaces. A floor
    # landing after rolling off a table should not be reported as table penetration.
    through = False
    if supports:
        for p, step in zip(points, steps):
            if step.z >= 0:
                continue
            hit, normal, _, _ = supports.ray_cast(p, step.normalized(), step.length)
            if hit is not None and normal.z > .65 and points[-1].z < hit.z - .05:
                through = True
                break
    return {'release_frame': release,
            'release_pose': physics_pose(track[0]), 'final_pose': physics_pose(track[-1]),
            'travel_m': sum(speeds) / FPS, 'displacement_m': (points[-1] - points[0]).length,
            'peak_speed_m_per_s': max(speeds, default=0.), 'final_speed_m_per_s': speeds[-1] if speeds else 0.,
            'left_captured_area': left, 'fell_through_surface': through}


def physics(a):
    """Simulate a set of launched or poured bodies and bake their world transforms."""
    start, end = frame_of(a['start']), min(FRAMES, frame_of(a['end']))
    if not 1 <= start < end or a['end'] > SPEC['seconds']:
        raise ValueError('physics start and end must define a window within the clip')
    entries = physics_entries(a, start, end)
    skin = a.get('contact_skin_m', 0.)
    if skin < 0:
        raise ValueError('contact_skin_m must be nonnegative')
    substeps = a.get('substeps', 10)
    if type(substeps) is not int or substeps < 1:
        raise ValueError('physics substeps must be a positive integer')
    source_frame, source_subframe = scene.frame_current, scene.frame_subframe
    scene.frame_set(1)
    window = bpy.context.window
    sim = bpy.data.scenes.new('Demo physics simulation')
    sim.render.fps, sim.render.fps_base = FPS, 1.
    sim.use_gravity, sim.gravity = scene.use_gravity, scene.gravity
    sim_start = min(1, min(release for _, release, _ in entries) - 2)
    sim.frame_start, sim.frame_end = sim_start, end
    bodies, decimated, excluded = {}, [], set()
    local_bounds = {}
    region_lo, region_hi = Vector((math.inf,) * 3), Vector((-math.inf,) * 3)
    try:
        for i, (entry, release, spawn) in enumerate(entries, 1):
            name = entry['root']
            obj = root(name)
            meshes = meshes_of(obj)
            if not meshes:
                raise ValueError('physics root has no renderable meshes: ' + name)
            proxy = hull_proxy(obj, sim.collection, skin)
            centre = proxy.matrix_world.translation.copy()
            lo, hi = box(meshes)
            size = hi - lo
            local_bounds[proxy] = (lo - centre, hi - centre)
            mass = entry.get('mass')
            if mass is None:
                mass = max(.05, min(3., 125. * size.x * size.y * size.z))
            velocity = Vector(entry.get('velocity', (0, 0, 0)))
            spin = Vector(entry.get('spin', (0, 0, 0)))
            rotation = Euler([math.radians(v) for v in entry.get('rotate_deg', (0, 0, 0))], 'XYZ')
            at = spawn if spawn is not None else centre + Vector(entry.get('offset', (0, 0, 0)))
            pose = Matrix.Translation(at) @ rotation.to_matrix().to_4x4()
            if entry.get('copy', False):
                label = 'Demo physics %d.%d | %s' % (len(log['actions']) + 1, i, name)
                pivot, copies, meshes = layout_copy(obj, meshes, label, at=centre)
                log.setdefault('pinned_textures', {}).update(pin_textures(meshes))
            else:
                if excluded.intersection(meshes):
                    raise ValueError('physics moves the same authored mesh twice: ' + name)
                pivot = pivot_for([obj], centre)
                copies = []
            excluded.update(meshes)
            bodies[proxy] = (entry, pivot, meshes, copies, release, pose, velocity, spin, mass, spawn is not None)
            # Bound both endpoints of a conservative launch estimate and allow for
            # rotation, bounces and rolling outside the direct launch line.
            radius = max(v.co.length for v in proxy.data.vertices)
            destination = at + velocity * ((end - release) / FPS)
            for axis in range(3):
                region_lo[axis] = min(region_lo[axis], min(at[axis], destination[axis]) - radius - 1.)
                region_hi[axis] = max(region_hi[axis], max(at[axis], destination[axis]) + radius + 1.)

        graph = bpy.context.evaluated_depsgraph_get()
        passive = []
        for obj in scene.objects:
            if obj in excluded or obj.type != 'MESH' or obj.hide_render:
                continue
            lo, hi = box([obj])
            if any(lo[i] > region_hi[i] or hi[i] < region_lo[i] for i in range(2)) or lo.z > region_hi.z:
                continue
            # Capture meshes all the way down to the floor beneath the launch area.
            region_lo.z = min(region_lo.z, lo.z - .2)
            evaluated = obj.evaluated_get(graph)
            mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=graph)
            collider = bpy.data.objects.new('Demo collider | ' + obj.name, mesh)
            sim.collection.objects.link(collider)
            collider.matrix_world = evaluated.matrix_world
            faces = len(mesh.polygons)
            if faces > 3000:
                mod = collider.modifiers.new('Demo collider decimate', 'DECIMATE')
                mod.ratio = max(.02, 3000 / faces)
                decimated.append(obj.name)
            passive.append(collider)

        # Blender advances Bullet only for the active window scene, even in background mode.
        window.scene = sim
        with bpy.context.temp_override(scene=sim, view_layer=sim.view_layers[0]):
            bpy.context.view_layer.update()
            bpy.ops.rigidbody.world_add()
            world = sim.rigidbody_world
            if substeps > world.bl_rna.properties['substeps_per_frame'].hard_max:
                raise ValueError('physics substeps exceeds Blender rigid-body limit')
            world.substeps_per_frame, world.solver_iterations = substeps, 30
            world.point_cache.frame_start, world.point_cache.frame_end = sim_start, end
            if passive:
                bpy.ops.object.select_all(action='DESELECT')
                for collider in passive:
                    collider.select_set(True)
                bpy.context.view_layer.objects.active = passive[-1]
                bpy.ops.rigidbody.objects_add(type='PASSIVE')
                for collider in passive:
                    body = collider.rigid_body
                    body.collision_shape, body.mesh_source = 'MESH', 'FINAL'
                    body.friction, body.restitution = .8, .1
                    body.use_margin, body.collision_margin = True, .0005
            supports = bvh_world(passive)
            for proxy, (entry, _, _, _, release, pose, velocity, spin, mass, poured) in bodies.items():
                add_body(proxy, 'ACTIVE', mass=mass, collision_shape='CONVEX_HULL',
                         friction=entry.get('friction', .7), restitution=entry.get('restitution', .15),
                         use_margin=True, collision_margin=.0005, linear_damping=.1,
                         angular_damping=.02 if entry.get('rolling') else .4)
                if a.get('sleep'):
                    proxy.rigid_body.use_deactivation = True
                    proxy.rigid_body.deactivate_linear_velocity = .025
                    proxy.rigid_body.deactivate_angular_velocity = .10
                physics_launch(proxy, pose, release, velocity, spin, poured, sim_start)

            tracks = {proxy: [] for proxy in bodies}
            for f in range(sim_start, end + 1):
                sim.frame_set(f)
                if f >= 1:
                    for proxy, track in tracks.items():
                        track.append(proxy.matrix_world.copy())
        window.scene = scene
        metrics = {}
        for proxy, (entry, pivot, meshes, copies, release, pose, _, _, mass, poured) in bodies.items():
            track = tracks[proxy]
            # Hold the specified pose before release and the last simulated pose after end.
            track[:release] = [pose] * release
            if poured and release > 1:
                visibility_keys(copies, [(1, True), (release, False)])
            name = pivot.name if copies else entry['root']
            add_group(name, pivot, meshes, lambda f, track=track: track[min(f, end) - 1])
            GROUPS[-1].update(physics_bounds=local_bounds[proxy], release_frame=release)
            if poured:
                GROUPS[-1]['visible_from_frame'] = release
            metrics[name] = {'root': entry['root'], 'copy': bool(copies), 'mass_kg': mass,
                             **physics_metrics(track[release - 1:], release, (region_lo, region_hi), supports)}
        report = {**a, 'frames': [start, end], 'metrics': metrics, 'passive_colliders': len(passive),
                  'decimated_colliders': decimated, 'capture_bounds_m': [list(region_lo), list(region_hi)]}
        if a.get('settle_check', True):
            report['still_moving'] = [name for name, m in metrics.items() if m['final_speed_m_per_s'] > .05]
        log['actions'].append(report)
    finally:
        if window.scene != scene:
            window.scene = scene
        for obj in list(sim.objects):
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
        bpy.data.scenes.remove(sim)
        scene.frame_set(source_frame, subframe=source_subframe)


# --- lighting ------------------------------------------------------------------------------
# Multipliers/tints relative to the base lighting (fitted, with lamps set to the spec's `lamp_color`).
# Tints stay mild: strong orange tints read as unrealistic.
LIGHTING_PRESETS = {
    'fitted': {},
    'sunset': {'lamps': 0., 'windows': 6., 'window_tint': (1., .82, .64), 'screens': .7,
               'world': .6, 'world_tint': (1., .88, .74)},
    'evening': {'lamps': 5.0, 'lamp_tint': (1., .92, .82), 'windows': .05, 'screens': .08, 'world': .3},
    'night': {'lamps': 4.5, 'lamp_tint': (1., .95, .9), 'windows': 0., 'screens': .02, 'world': .12},
    'overcast': {'lamps': .3, 'windows': 2., 'window_tint': (.93, .97, 1.), 'screens': 1.25,
                 'world': 1.1, 'world_tint': (.95, .97, 1.)},
}


def glazing_tracks(tree):
    for node in list(tree.nodes):
        if node.type not in ('EMISSION', 'BSDF_PRINCIPLED'):
            continue
        color, strength = (('Color', 'Strength') if node.type == 'EMISSION'
                           else ('Emission Color', 'Emission Strength'))
        socket = node.inputs[color]
        if socket.is_linked:
            original = socket.links[0].from_socket
            tint = tree.nodes.new('ShaderNodeMixRGB')
            tint.label = 'Time of day tint'
            tint.blend_type = 'MULTIPLY'
            tint.inputs[0].default_value = 1.
            tint.inputs[2].default_value = (1., 1., 1., 1.)
            tree.links.new(original, tint.inputs[1])
            tree.links.new(tint.outputs[0], socket)
            socket = tint.inputs[2]
        yield socket, 'default_value', 'window_tint'
        yield node.inputs[strength], 'default_value', 'glazing'


def lighting_tracks(spec):
    """Yield property owners, paths and the preset key for each fitted value."""
    lights = {}
    for obj in scene.objects:
        if obj.type != 'LIGHT':
            continue
        window = obj.name.startswith(tuple(spec.get('window_lights', ['Window daylight'])))
        data = obj.data
        if (data, not window) in lights and (data, window) not in lights:
            lights[data, window] = data.copy()
        obj.data = lights.setdefault((data, window), data)
    for (_, window), data in lights.items():
        yield data, 'energy', 'windows' if window else 'lamps'
        yield data, 'color', 'window_tint' if window else 'lamp_tint'
    for mat in bpy.data.materials:
        if mat.node_tree and mat.name.startswith(tuple(spec.get('window_materials', []))):
            yield from glazing_tracks(mat.node_tree)
        elif mat.name.startswith('Screen |') and mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == 'EMISSION':
                    yield node.inputs['Strength'], 'default_value', 'screens'
    if scene.world and scene.world.use_nodes and scene.world.node_tree:
        for node in scene.world.node_tree.nodes:
            if node.type == 'BACKGROUND':
                yield node.inputs['Strength'], 'default_value', 'world'
                yield node.inputs['Color'], 'default_value', 'world_tint'


def practical_light(cfg):
    fixture = root(cfg['root'])
    meshes = meshes_of(fixture)

    def parts(pattern):
        matches = [m for m in meshes if fnmatchcase(m.name, pattern)]
        if not matches:
            raise ValueError(f"No part {pattern!r} under {fixture.name}")
        return matches

    anchors = parts(cfg['part'])
    color = cfg['color']
    ramp = cfg.get('ramp_s', .4)
    on = cfg['on_s']
    keys = [(on, 0.), (on + ramp, 1.)]
    if 'off_s' in cfg:
        off = cfg['off_s']
        keys.extend([(off, 1.), (off + ramp, 0.)])
    frames = [(frame_of(t), k) for t, k in keys]
    if (frames[0][0] < 1 or frames[-1][0] > FRAMES or
            any(a[0] >= b[0] for a, b in zip(frames, frames[1:]))):
        raise ValueError(f"Invalid practical switch times for {fixture.name}")

    def switch(target, path, full):
        for frame, fraction in frames:
            setattr(target, path, full * fraction)
            target.keyframe_insert(path, frame=frame)
        set_interpolation(target.id_data, {target.path_from_id(path)}, 'LINEAR')

    positions = []
    light_type = 'POINT' if cfg['kind'] == 'shade' else cfg['kind'].upper()
    for anchor in anchors:
        lo, hi = box([anchor])
        pos = (lo + hi) / 2 + Vector(cfg.get('offset', (0, 0, 0)))
        data = bpy.data.lights.new('Practical | ' + anchor.name, light_type)
        data.color = color
        if data.type == 'AREA':
            data.shape = 'DISK'
            data.size = 2 * cfg.get('radius', .15)
        else:
            data.shadow_soft_size = cfg.get('radius', .04)
        lamp = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(lamp)
        lamp.parent = anchor
        lamp.matrix_parent_inverse = anchor.matrix_world.inverted()
        lamp.location = pos
        if data.type in ('AREA', 'SPOT'):
            lamp.rotation_euler = Vector(cfg.get('direction', (0, 0, -1))).to_track_quat('-Z', 'Y').to_euler()
        if data.type == 'SPOT':
            data.spot_size = math.radians(cfg.get('cone_deg', 105))
            data.spot_blend = .72
        switch(data, 'energy', cfg['energy'] / len(anchors))
        positions.append(list(pos))

    surfaces = {m for pattern in cfg.get('glow_parts', [cfg['part']]) for m in parts(pattern)}
    for mesh in sorted(surfaces, key=lambda m: m.name):
        for slot in mesh.material_slots:
            mat = slot.material.copy()
            slot.link, slot.material = 'OBJECT', mat
            tree = mat.node_tree
            out = tree.get_output_node('ALL')
            surface = out.inputs['Surface']
            original = surface.links[0].from_socket
            if cfg['kind'] == 'shade':
                fabric = tree.nodes.new('ShaderNodeBsdfTranslucent')
                fabric.inputs['Color'].default_value = (*color, 1.)
                mix = tree.nodes.new('ShaderNodeMixShader')
                tree.links.new(original, mix.inputs[1])
                tree.links.new(fabric.outputs[0], mix.inputs[2])
                switch(mix.inputs[0], 'default_value', .26)
                original = mix.outputs[0]
            emit = tree.nodes.new('ShaderNodeEmission')
            emit.inputs['Color'].default_value = (*color, 1.)
            add = tree.nodes.new('ShaderNodeAddShader')
            tree.links.new(original, add.inputs[0])
            tree.links.new(emit.outputs[0], add.inputs[1])
            tree.links.new(add.outputs[0], surface)
            switch(emit.inputs['Strength'], 'default_value', cfg.get('glow', 1.))
    return {'root': cfg['root'], 'anchors': [o.name for o in anchors], 'world_positions': positions,
            'frames': frames}


def animate_lighting(spec):
    presets = dict(LIGHTING_PRESETS)
    for name, preset in spec.get('presets', {}).items():
        presets[name] = {**presets.get(name, {}), **preset}
    states = spec['states']
    if not states or states[0]['time'] > 0:
        states = [{'time': 0, 'preset': 'fitted'}, *states]
    blend = spec.get('blend_s', 0.)
    if blend < 0:
        raise ValueError('Lighting blend_s must be nonnegative')
    timeline = []
    for state in states:
        end = frame_of(state['time'])
        if not 1 <= end <= FRAMES or (timeline and end <= timeline[-1]['frame']):
            raise ValueError('Lighting state frames must increase within the clip')
        start = max(timeline[-1]['frame'], end - blend * FPS) if timeline else end
        timeline.append({**state, 'frame': end, 'blend_start_frame': start})
    paths = {}
    for target, path, key in lighting_tracks(spec):
        value = getattr(target, path)
        fitted = value if isinstance(value, (int, float)) else tuple(value)
        previous = None
        for state in timeline:
            preset = presets[state['preset']]
            end, start = state['frame'], state['blend_start_frame']
            if previous is not None and blend and start < end:
                setattr(target, path, previous)
                target.keyframe_insert(path, frame=start)
            if isinstance(fitted, tuple):
                tint = preset.get(key, (1., 1., 1.))
                previous = tuple(v * k for v, k in zip(fitted[:3], tint)) + fitted[3:]
            else:
                previous = fitted * preset.get(key, 1.)
            setattr(target, path, previous)
            target.keyframe_insert(path, frame=end)
        paths.setdefault(target.id_data, set()).add(target.path_from_id(path))
    for id_block, animated in paths.items():
        set_interpolation(id_block, animated, 'LINEAR' if blend else 'CONSTANT')
    result = {'blend_s': blend, 'states': timeline, 'presets': presets}
    if 'practicals' in spec:
        result['practicals'] = [practical_light(cfg) for cfg in spec['practicals']]
    return result


# --- camera ---------------------------------------------------------------------------------
def arc_spline(coords):
    points = [Vector(p) for p in coords]
    if not points:
        raise ValueError('A camera spline needs at least one point')
    if len(points) == 1:
        return lambda u: points[0]
    if len(points) == 2:
        return lambda u: points[0].lerp(points[1], u)

    def sample(t):
        i = min(int(t), len(points) - 2)
        v = t - i
        a, b, c, d = points[max(0, i - 1)], points[i], points[i + 1], points[min(i + 2, len(points) - 1)]
        return b + .5 * v * ((c - a) + v * ((2 * a - 5 * b + 4 * c - d) + v * (-a + 3 * b - 3 * c + d)))

    steps = 64
    lengths = [0.]
    prev = points[0]
    for j in range(1, (len(points) - 1) * steps + 1):
        pos = sample(j / steps)
        lengths.append(lengths[-1] + (pos - prev).length)
        prev = pos

    def at(u):
        distance = u * lengths[-1]
        j = bisect_right(lengths, distance)
        if j == len(lengths):
            return points[-1]
        fraction = (distance - lengths[j - 1]) / (lengths[j] - lengths[j - 1])
        return sample((j - 1 + fraction) / steps)

    return at


def follow_camera_path(c, cam):
    """Frame baked rigid bodies and avoid static obstacles without cutting."""
    bodies = [g for g in GROUPS if 'physics_bounds' in g]
    if not bodies:
        raise ValueError('follow camera requires a physics action')
    angles = c.get('azimuth_deg', [-140., -100.])
    elevation = math.radians(c.get('elevation_deg', 32.))
    near, far = c.get('distance', [.8, 2.2])
    smoothing = c.get('smoothing_s', .65)
    fill = c.get('fill', .52)
    if not (0 < near <= far and smoothing > 0 and 0 < fill < 1 and 0 < elevation < math.pi / 2):
        raise ValueError('invalid follow camera distance, smoothing, fill or elevation')
    decay = math.exp(-1 / (FPS * smoothing))
    yaw_step = 15. / FPS
    max_pan = yaw_step * (FRAMES - 1)
    yaw_travel = max(-max_pan, min(max_pan, angles[1] - angles[0]))
    view = cam.data.view_frame(scene=scene)
    half_slopes = [min(max(p[i] / -p.z for p in view), -min(p[i] / -p.z for p in view))
                   for i in (0, 1)]
    if cam.data.type != 'PERSP' or min(half_slopes) <= 0:
        raise ValueError('follow camera requires a perspective lens with the target inside the frame')

    samples = []
    for g in bodies:
        low, high = g['physics_bounds']
        corners = [Vector((x, y, z)) for x in (low.x, high.x) for y in (low.y, high.y)
                   for z in (low.z, high.z)]
        samples.append((g, corners, max(p.length for p in corners)))

    state, sight_targets, focus = [], [], None
    memory = [0.] * len(bodies)
    for frame in range(1, FRAMES + 1):
        visible = []
        for i, (g, corners, radius) in enumerate(samples):
            if frame < g.get('visible_from_frame', 1):
                continue
            matrix = g['matrices'](frame)
            speed = 0.
            if frame > g['release_frame']:
                previous = g['matrices'](frame - 1)
                angle = previous.to_quaternion().rotation_difference(matrix.to_quaternion()).angle
                speed = FPS * max((matrix.translation - previous.translation).length,
                                  radius * min(angle, math.tau - angle))
            memory[i] = max(max(0., speed - .035), memory[i] * decay)
            visible.append((matrix, corners, memory[i]))
        if not visible:  # A pure pour can start with an empty set.
            visible = [(g['matrices'](g['release_frame']), corners, 0.) for g, corners, _ in samples]
        points = [matrix @ p for matrix, corners, _ in visible for p in corners]
        active = [matrix @ p for matrix, corners, weight in visible if weight > .045 for p in corners]
        centre = Vector([(min(p[i] for p in points) + max(p[i] for p in points)) * .5 for i in range(3)])
        weight = sum(w for _, _, w in visible)
        mix = min(1., weight / .3)
        if active:
            centroid = sum((matrix.translation * w for matrix, _, w in visible), Vector()) / weight
            centre = centre.lerp(centroid, mix)
        focus = centre if focus is None else focus.lerp(centre, 1 - decay)
        state.append((focus, points, active or points, mix))
        sight_targets.append([matrix.translation for matrix, _, _ in visible])

    # Limit the ray tree to the swept area. Scene objects participating in the
    # simulation must not be mistaken for static obstructions.
    centres = [item[0] for item in state]
    lower = [min(p[i] for p in centres) - far - .12 for i in range(3)]
    upper = [max(p[i] for p in centres) + far + .12 for i in range(3)]
    scene.frame_set(1)
    moving = {m for g in GROUPS for m in g['meshes']}
    static = []
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.hide_render or obj in moving:
            continue
        low, high = box([obj])
        if all(low[i] <= upper[i] and high[i] >= lower[i] for i in range(3)):
            static.append(obj)
    tree = bvh_world(static)

    def axes(azimuth):
        az = math.radians(azimuth)
        outward = Vector((math.cos(elevation) * math.cos(az), math.cos(elevation) * math.sin(az),
                          math.sin(elevation)))
        right = Vector((-outward.y, outward.x, 0.)).normalized()
        return outward, right, outward.cross(right)

    def fit(centre, points, basis, fraction):
        z, x, y = basis
        sx, sy = (fraction * slope for slope in half_slopes)
        offsets = (p - centre for p in points)
        return max(q.dot(z) + max(abs(q.dot(x)) / sx, abs(q.dot(y)) / sy) for q in offsets)

    def clear(position, outward, distance, previous, targets):
        if tree is None:
            return True
        if tree.find_nearest(position, .08)[0] is not None:
            return False
        if tree.ray_cast(position, -outward, max(0., distance - .012))[0] is not None:
            return False
        for target in targets:
            ray = target - position
            if tree.ray_cast(position, ray.normalized(), max(0., ray.length - .012))[0] is not None:
                return False
        if previous is not None:
            step = position - previous
            if step.length and tree.ray_cast(previous, step.normalized(), step.length)[0] is not None:
                return False
        return True

    nominal = [angles[0] + yaw_travel * f / max(1, FRAMES - 1) for f in range(FRAMES)]
    # Try continuous arcs before correcting an individual frame. Testing the
    # baked future avoids entering a clear pocket with no clear way out.
    for offset in [0, *(sign * d for d in range(5, 181, 5) for sign in (-1, 1))]:
        bases = [axes(yaw + offset) for yaw in nominal]
        desired, minimum = [], []
        for (centre, points, active, mix), basis in zip(state, bases):
            minimum.append(fit(centre, points, basis, .96))
            desired.append(mix * fit(centre, active, basis, fill) +
                           (1 - mix) * fit(centre, points, basis, .57))
        if max(minimum) > far:
            continue
        # Forward/backward filtering anticipates fast tosses. The second pass
        # propagates required pullbacks early enough to preserve the frame.
        for indices, prev in ((range(1, FRAMES), -1), (range(FRAMES-2, -1, -1), 1)):
            for i in indices:
                desired[i] = desired[i] * (1-decay) + desired[i+prev] * decay
        for scale in (1., .88, .75, .6):
            radii = [min(far, max(near, lo, d * scale)) for lo, d in zip(minimum, desired)]
            for indices, prev in ((range(1, FRAMES), -1), (range(FRAMES-2, -1, -1), 1)):
                for i in indices:
                    radii[i] = max(radii[i], radii[i+prev] - .85 / FPS)
            mats, previous = [], None
            for (centre, _, _, _), (outward, _, _), distance, targets in zip(state, bases, radii, sight_targets):
                position = centre + distance * outward
                if not clear(position, outward, distance, previous, targets):
                    break
                mats.append(Matrix.LocRotScale(position, (-outward).to_track_quat('-Z', 'Y'), Vector((1,1,1))))
                previous = position
            if len(mats) == FRAMES:
                log['follow_camera'] = {'azimuth_adjusted_frames': list(range(1, FRAMES+1)) if offset else [],
                                        'azimuth_offset_deg': offset, 'tight_framing_frames': [],
                                        'distance_m': [min(radii), max(radii)]}
                return mats
    required = [fit(centre, points, axes(yaw), .92) for (centre, points, _, _), yaw in zip(state, nominal)]
    lookahead = round(.45 * FPS)
    mats, reframed, narrow = [], [], []
    previous, azimuth, radius = None, angles[0], far
    for index, ((centre, points, active, mix), target_yaw) in enumerate(zip(state, nominal)):
        if previous is None:
            yaws = [target_yaw] + [target_yaw + sign * d for d in range(5, 181, 5) for sign in (-1, 1)]
        else:
            step = min(yaw_step, max(-yaw_step, (target_yaw - azimuth) * (1 - decay)))
            yaws = [azimuth + step, azimuth, azimuth - yaw_step, azimuth + yaw_step,
                    azimuth - .5 * yaw_step, azimuth + .5 * yaw_step]
        chosen = fallback = None
        for yaw in yaws:
            basis = axes(yaw)
            outward = basis[0]
            desired = mix * fit(centre, active, basis, fill) + (1 - mix) * fit(centre, points, basis, .57)
            desired = max(desired, max(required[index:index + lookahead + 1]))
            wanted = desired if previous is None else radius * decay + desired * (1 - decay)
            safe_fit = fit(centre, points, basis, .96)
            wanted = min(far, max(near, wanted, safe_fit))
            # Try the closest usable distance, preferring slight pullbacks to
            # an avoidable crop when there's a foreground obstruction.
            distances = [wanted] + sorted({near, far, *(near + (far-near)*i/16 for i in range(1, 16))},
                                          key=lambda d: (abs(d-wanted), -d))
            if previous is not None:
                max_step = .85 / FPS
                distances = list(dict.fromkeys(min(radius + max_step, max(radius - max_step, d))
                                               for d in distances))
            for distance in distances:
                position = centre + distance * outward
                if clear(position, outward, distance, previous, sight_targets[index]):
                    candidate = (position, yaw, distance)
                    if distance >= safe_fit - .001:
                        chosen = candidate
                        break
                    if fallback is None:
                        fallback = candidate
            if chosen is not None:
                break
        if chosen is None:
            if fallback is None:
                raise ValueError(f'follow camera cannot find a clear view at frame {index + 1}')
            chosen = fallback
            narrow.append(index + 1)
        position, azimuth, radius = chosen
        if abs(azimuth - target_yaw) > 3.:
            reframed.append(index + 1)
        rotation = (centre - position).to_track_quat('-Z', 'Y')
        mats.append(Matrix.LocRotScale(position, rotation, Vector((1, 1, 1))))
        previous = position
    log['follow_camera'] = {'azimuth_adjusted_frames': reframed, 'tight_framing_frames': narrow}
    return mats


def camera_path(c):
    src = scene.camera
    cam_data = src.data.copy()
    cam_data.animation_data_clear() if cam_data.animation_data else None
    cam = bpy.data.objects.new('Demo camera', cam_data)
    scene.collection.objects.link(cam)
    kind = c.get('type', 'orbit')
    if kind == 'path':
        position = arc_spline(c['points'])
        look_at = arc_spline(c['focus_points'] if 'focus_points' in c else [c['focus']])
    elif kind == 'orbit':
        focus = Vector(c['focus'])
        a0, a1 = (math.radians(x) for x in c['angle_deg'])
        r0, r1 = c['radius']
        h0, h1 = c['height']
        shift = Vector(c.get('focus_shift', (0, 0, 0)))

        def position(u):
            ang, r, h = a0 + (a1 - a0) * u, r0 + (r1 - r0) * u, h0 + (h1 - h0) * u
            return Vector((focus.x + r * math.cos(ang), focus.y + r * math.sin(ang), h))

        def look_at(u):
            return focus + shift * math.sin(math.pi * u)
    elif kind == 'shots':
        # Highlight reel: shots {"from", "to", "focus_from", "focus_to", "seconds"} joined by "transition_s"
        # seconds, one time-parametrised spline (shot_path.py), so speed changes smoothly between shots.
        from shot_path import shot_keys, shot_pose
        keys = shot_keys(c)

        def position(u):
            return shot_pose(keys, u * keys[-1][0])[0]

        def look_at(u):
            return shot_pose(keys, u * keys[-1][0])[1]
    elif kind != 'follow':
        raise ValueError('Unknown camera type ' + kind)
    if 'lens_mm' in c:
        cam_data.lens = c['lens_mm']
    if kind == 'follow':
        mats = follow_camera_path(c, cam)
    else:
        mats = []
        for f in range(1, FRAMES + 1):
            u = (f - 1) / max(1, FRAMES - 1)
            if c.get('ease', kind != 'shots'):
                u = ease(u)
            pos = position(u)
            rot = (look_at(u) - pos).to_track_quat('-Z', 'Y')
            mats.append(Matrix.LocRotScale(pos, rot, Vector((1, 1, 1))))
    cam.rotation_mode = 'QUATERNION'
    for f, m in enumerate(mats, 1):
        cam.matrix_world = m
        cam.keyframe_insert('location', frame=f)
        cam.keyframe_insert('rotation_quaternion', frame=f)
    if kind == 'follow':
        set_interpolation(cam, ('location', 'rotation_quaternion'), 'LINEAR')
    for marker in scene.timeline_markers:
        marker.camera = None
    scene.camera = cam
    return cam, mats


# --- run ----------------------------------------------------------------------------------
if 'lamp_color' in SPEC:  # neutral base colour for every non-window lamp (fitted lamps can be very orange)
    window_names = tuple(SPEC.get('lighting', {}).get('window_lights', ['Window daylight']))
    for o in scene.objects:
        if o.type == 'LIGHT' and not o.name.startswith(window_names):
            o.data.color = SPEC['lamp_color'][:3]
    log['lamp_color'] = SPEC['lamp_color']
actions = SPEC['actions']
moving_roots = []
for a in actions:
    if a['type'] == 'physics':
        moving_roots.extend(b['root'] for b in a.get('bodies', []) if not b.get('copy', False))
    elif a['type'] != 'layouts':
        moving_roots.extend(([a['root']] if 'root' in a else a['roots']) + a.get('carry', []))
if SPEC.get('pin', True):
    log['pinned_textures'] = pin_textures([m for n in dict.fromkeys(moving_roots) for m in meshes_of(root(n))])
for a in [x for x in actions if x['type'] == 'drop']:
    drop(a)
for a in [x for x in actions if x['type'] == 'physics']:
    physics(a)
for a in actions:
    if a['type'] not in ('drop', 'physics'):
        {'slide': slide, 'hinge': hinge, 'drawer': drawer, 'layouts': layouts}[a['type']](a)

if 'lighting' in SPEC:
    scene.frame_set(1)
    log['lighting'] = animate_lighting(SPEC['lighting'])

cam, cam_mats = camera_path(SPEC['camera'])

# Keyframe every moving pivot on every frame (frame-exact, no interpolation ambiguity).
for g in GROUPS:
    p = g['pivot']
    p.rotation_mode = 'QUATERNION'
    for f in range(1, FRAMES + 1):
        p.matrix_world = g['matrices'](f)
        p.keyframe_insert('location', frame=f)
        p.keyframe_insert('rotation_quaternion', frame=f)
        p.keyframe_insert('scale', frame=f)

# Overlap check of every moving group against static meshes at a few frames (report only).
moving_names = {m.name for g in GROUPS for m in g['meshes']}

def fixed_collider(obj):
    if obj.data.shape_keys or obj.data.animation_data or any(
            m.type not in {'BEVEL', 'WEIGHTED_NORMAL'} for m in obj.modifiers):
        return False
    while obj is not None:
        if obj.animation_data or obj.constraints or obj.rigid_body or obj.parent_type != 'OBJECT':
            return False
        obj = obj.parent
    return True


scene.frame_set(1)
colliders = [o for o in scene.objects if o.type == 'MESH' and o.name not in moving_names]
fixed_boxes = {o: box([o]) for o in colliders if fixed_collider(o)}
fixed_trees = {}
group_hits = [{} for g in GROUPS]
rest_pairs = [{} for g in GROUPS]
for f in range(1, FRAMES + 1, 6):
    scene.frame_set(f)
    static = [(o, *(fixed_boxes[o] if o in fixed_boxes else box([o])))
              for o in colliders if not o.hide_render]
    frame_trees = {}
    for g, hits, rest in zip(GROUPS, group_hits, rest_pairs):
        if f < g.get('visible_from_frame', 1):
            continue
        lo, hi = box(g['meshes'])
        near = [o for o, a, b in static if all(a[i] <= hi[i] + .005 and b[i] >= lo[i] - .005 for i in range(3))]
        mine = bvh_world(g['meshes'])
        counts = {}
        for o in near:
            cache = fixed_trees if o in fixed_boxes else frame_trees
            if o not in cache:
                cache[o] = bvh_world([o])
            other = cache[o]
            n = len(mine.overlap(other)) if mine and other else 0
            if n:
                counts[owner(o)] = counts.get(owner(o), 0) + n
        if f == 1:
            rest.update(counts)  # Contacts already present at rest are not new.
        else:
            new = {k: v for k, v in counts.items() if v > rest.get(k, 0)}
            if new:
                hits[f] = new
overlaps = {g['name']: hits for g, hits in zip(GROUPS, group_hits)}
log['overlap_triangle_pairs_by_frame'] = overlaps

# Trace samples: area-weighted surface points in each pivot's local coordinates.
rng = random.Random(5)
trace = []
for g in GROUPS:
    sample_frame = g.get('visible_from_frame', 1)
    if scene.frame_current != sample_frame:
        scene.frame_set(sample_frame)
    tris = []
    for o in g['meshes']:
        ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        for t in mesh.loop_triangles:
            a, b, c = (o.matrix_world @ mesh.vertices[i].co for i in t.vertices)
            tris.append((a, b, c, ((b - a).cross(c - a)).length / 2))
        ev.to_mesh_clear()
    total = sum(t[3] for t in tris) or 1.
    inv = g['matrices'](sample_frame).inverted()
    pts = []
    for _ in range(SPEC.get('trace_points', 60)):
        x = rng.uniform(0, total)
        for a, b, c, area in tris:
            x -= area
            if x <= 0:
                break
        u, v = rng.random(), rng.random()
        if u + v > 1:
            u, v = 1 - u, 1 - v
        pts.append(list(inv @ (a + (b - a) * u + (c - a) * v)))
    entry = {'name': g['name'], 'points_local': pts,
             'matrices': [[list(r) for r in g['matrices'](f)] for f in range(1, FRAMES + 1)]}
    if 'visible_from_frame' in g:
        entry['visible_from_frame'] = g['visible_from_frame']
    trace.append(entry)

scene.frame_set(1)
render = scene.render
anim = {'fps': FPS, 'frames': FRAMES, 'resolution': [render.resolution_x, render.resolution_y],
        'lens_mm': cam.data.lens, 'sensor_mm': cam.data.sensor_width, 'sensor_fit': cam.data.sensor_fit,
        'shift': [cam.data.shift_x, cam.data.shift_y],
        'camera_world': [[list(r) for r in m] for m in cam_mats], 'groups': trace}
if 'lighting' in log:
    anim['lighting'] = log['lighting']
(OUT / 'animation.json').write_text(json.dumps(anim))
(OUT / 'build.json').write_text(json.dumps(log, indent=1, default=str))
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / 'demo_scene.blend'), copy=True)
print('build complete', FRAMES, 'frames', len(GROUPS), 'moving groups', 'overlaps', {k: v for k, v in overlaps.items() if v}, flush=True)
