"""Highlight-reel spec: slow push-ins on chosen signature objects joined by fast transitions.

    blender -b SCENE.blend --python highlight_spec.py -- WALK_SPEC.json OUT_SPEC.json GROUP[,GROUP...] [SHOT_S] [TRANS_S]

A GROUP is one or more instance ids joined by '+' (e.g. a table and its chairs), framed together as one subject.

Each object gets a slow arc of ARC degrees around it (moving slightly closer), at a height a little above it, from
the free viewpoint with the clearest view. The first group opens the reel. Remaining shots are ordered nearest-first and joined by the smooth
time spline of shot_path.py. The spec reports blocked sight lines and transitions.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shot_path import shot_keys, shot_pose  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:]
walk, out, names = json.load(open(argv[0])), argv[1], argv[2].split(',')
SHOT_S = float(argv[3]) if len(argv) > 3 else 2.2
TRANS_S = float(argv[4]) if len(argv) > 4 else 1.3
ARC = math.radians(16)
CLOSER = .1
scene = bpy.context.scene
graph = bpy.context.evaluated_depsgraph_get()
HALF = scene.camera.data.angle / 2
route = [Vector(p) for p in walk['camera']['points']]


def root(name):
    return next(o for o in scene.objects if o.get('instance_id') == name)


def meshes(o):
    return [c for c in [o, *o.children_recursive] if c.type == 'MESH' and not c.hide_render]


def first_hit(a, b):
    d = b - a
    hit, loc, _, _, obj, _ = scene.ray_cast(graph, a, d.normalized(), distance=d.length)
    return obj if hit else None


def clear(a, b):
    return first_hit(a, b) is None


def sees(cam, centre, own):
    obj = first_hit(cam, centre)
    return obj is None or obj.name in own


def free(p, gap=.3):
    dirs = [Vector(d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    return all(scene.ray_cast(graph, p, d, distance=gap)[0] is False for d in dirs)


def foreground(cam, centre, own, dist):
    """Fraction of a 5x4 ray grid over the frame that hits non-target geometry closer than 55% of dist."""
    rot = (centre - cam).to_track_quat('-Z', 'Y').to_matrix()
    ratio = scene.render.resolution_y / scene.render.resolution_x
    bad = 0
    for i in range(5):
        for j in range(4):
            x, y = math.tan(HALF) * (i / 2 - 1) * .9, math.tan(HALF) * ratio * (j / 1.5 - 1) * .9
            d = (rot @ Vector((x, y, -1))).normalized()
            hit, loc, _, _, obj, _ = scene.ray_cast(graph, cam, d, distance=.55 * dist)
            bad += hit and obj.name not in own
    return bad / 20


shots, notes = [], []
for name in names:
    ms = [m for member in name.split('+') for m in meshes(root(member))]
    own = {m.name for m in ms}
    pts = [m.matrix_world @ Vector(c) for m in ms for c in m.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    centre, size = (lo + hi) / 2, (hi - lo)
    radius = max(size.x, size.y, size.z * .8) / 2
    dist = min(3.2, max(1.1, 1.5 * radius / math.tan(HALF)))
    height = min(1.65, max(1.0, centre.z + .25 + .2 * radius))
    best = None
    for k in range(24):
        a = math.radians(15 * k)
        r = Vector((math.cos(a), math.sin(a), 0))
        ra, rb = r.copy(), r.copy()
        ra.rotate(Euler((0, 0, -ARC / 2)))
        rb.rotate(Euler((0, 0, ARC / 2)))
        far = Vector((centre.x + ra.x * dist * (1 + CLOSER), centre.y + ra.y * dist * (1 + CLOSER), height))
        near = Vector((centre.x + rb.x * dist, centre.y + rb.y * dist, height))
        reach = min(route, key=lambda q: (q - far).length)
        if not (free(far) and free(near) and clear(reach, far) and clear(far, near)):
            continue
        sight = sees(far, centre, own) + sees(near, centre, own)
        blocked = foreground(far, centre, own, dist) + foreground(near, centre, own, dist)
        score = (sight, -round(blocked, 2), -(reach - far).length)
        if best is None or score > best[0]:
            best = (score, far, near, r)
    if best is None:
        notes.append(f'{name}: no free viewpoint'); continue
    score, far, near, r = best
    focus = centre + Vector((0, 0, -.08 * radius))
    focus.z = max(focus.z, .6)  # never aim at the floor
    shots.append({'object': name.split('+')[0], 'group': name.split('+'), 'from': list(far), 'to': list(near), 'focus_from': list(focus),
                  'focus_to': list(focus), 'seconds': SHOT_S})
    notes.append(f'{name}: sight {score[0]}/2, foreground {-score[1]}')
if not shots:
    raise ValueError(f"No unobstructed highlight viewpoints for {names}")
order = [shots.pop(0)]  # visit shots nearest-first from the first one, so transitions stay short
while shots:
    last = Vector(order[-1]['to'])
    order.append(shots.pop(min(range(len(shots)), key=lambda i: (Vector(shots[i]['from']) - last).length)))
shots = order
keys = shot_keys({'shots': shots, 'transition_s': TRANS_S})
prev = None
for k in range(int(keys[-1][0] * 24) + 1):
    pos = shot_pose(keys, k / 24)[0]
    if not free(pos, .12) or (prev is not None and not clear(prev, pos)):
        notes.append(f'camera path hits geometry at {k / 24:.2f} s')
        break
    prev = pos
seconds = len(shots) * SHOT_S + (len(shots) - 1) * TRANS_S
spec = {k: walk[k] for k in ('room', 'scene', 'astra_scene', 'fps', 'lamp_color') if k in walk}
spec.update({'seconds': round(seconds, 3), 'actions': [],
             'camera': {'type': 'shots', 'transition_s': TRANS_S, 'shots': shots}, 'highlight_notes': notes})
json.dump(spec, open(out, 'w'), indent=1)
print('HIGHLIGHT', out, round(seconds, 2), 's', notes)
