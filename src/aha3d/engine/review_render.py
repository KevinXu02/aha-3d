"""Geometry-review renders of a saved version (background Blender, Workbench; the scene file is never saved).

blender -b room.blend --python review_render.py -- OUT_DIR [--top REFERENCE_BEV_JSON]

At the source camera and raster: mesh_source.png (unlit grey mesh: fixed studio light, cavity, no scene lights or
materials), id_source.png (one flat colour per semantic root, the visible parts), solo_clay_<ROOT>.png (same-camera
clay with other roots hidden) and solo_source_<ROOT>.png (each
root alone: its whole silhouette, including parts hidden behind others). With --top (reference_bev.py's JSON) the
same orthographic top camera renders id_top.png (all roots except the room shell) and solo_top_<ROOT>.png; geometry
above the cut height (the ceiling) is clipped by the camera's near plane. views.json holds the roots, their palette,
the source camera and the top-view mapping.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.preview_size import blender_preview_size
from aha3d.blender.workbench import preview_raster
from aha3d.engine.review_images import authored_ceiling_cut, structural_root

args = sys.argv[sys.argv.index('--') + 1:]
out = Path(args[0])
out.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
if scene.camera is None:
    raise SystemExit('REVIEW_RENDER_ERROR: the scene has no camera')
GEOMETRY = ('MESH', 'CURVE', 'SURFACE', 'FONT', 'META')


def owner(obj):
    while obj is not None:
        if obj.get('instance_id'):
            return obj
        obj = obj.parent
    return None


objects = [o for o in scene.objects if o.type in GEOMETRY and not o.hide_render]
owned = {obj: owner(obj) for obj in objects}
members = {}
for obj, root in owned.items():
    if root is not None:
        members.setdefault(root['instance_id'], []).append(obj)
roots = sorted(members)
# Root i is index i+1 in 8-level steps of red and green (Raw view transform keeps the stored values; 1023 roots).
palette = {root: ((i + 1) % 32 * 8, (i + 1) // 32 * 8, 200) for i, root in enumerate(roots)}

scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
source_size = preview_raster(scene.render)
scene.render.film_transparent = False
shading = scene.display.shading
shading.show_shadows = False
shading.show_specular_highlight = False
shading.show_object_outline = False
shading.show_xray = False
if scene.world is None:
    scene.world = bpy.data.worlds.new('review_world')


def mesh_pass():
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.display.render_aa = '8'
    shading.light = 'STUDIO'
    shading.studio_light = 'paint.sl'
    shading.studiolight_rotate_z = 0.0
    # The bundled studio preset contains warm fill lights; neutralize its runtime copy.
    studio = bpy.context.preferences.studio_lights[shading.studio_light]
    for light in studio.solid_lights:
        level = sum(light.diffuse_color) / 3
        light.diffuse_color = (level, level, level)
        light.specular_color = (0, 0, 0)
    shading.color_type = 'SINGLE'
    shading.single_color = (0.78, 0.78, 0.78)
    shading.show_cavity = True
    shading.cavity_type = 'BOTH'
    scene.world.color = (0.02, 0.02, 0.02)


def id_pass():
    scene.view_settings.view_transform = 'Raw'
    scene.view_settings.look = 'None'
    scene.display.render_aa = 'OFF'
    shading.light = 'FLAT'
    shading.color_type = 'OBJECT'
    shading.show_cavity = False
    scene.world.color = (0, 0, 0)


def render(path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def solo(prefix, clay=False):
    """ID render of each root alone (all other geometry hidden)."""
    for obj in objects:
        obj.hide_render = True
    for root in roots:
        for obj in members[root]:
            obj.hide_render = False
        render(out / ('%s_%s.png' % (prefix, root)))
        if clay:
            mesh_pass()
            render(out / ('solo_clay_%s.png' % root))
            id_pass()
        for obj in members[root]:
            obj.hide_render = True
    for obj in objects:
        obj.hide_render = False


cam = scene.camera
forward = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
camera = dict(location=list(cam.matrix_world.translation), forward=list(forward), angle_x=cam.data.angle_x)
mesh_pass()
render(out / 'mesh_source.png')
for obj, root in owned.items():
    rgb = palette[root['instance_id']] if root is not None else (0, 0, 0)
    obj.color = (rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, 1)
id_pass()
render(out / 'id_source.png')
solo('solo_source', clay=True)

top = None
if '--top' in args:
    bev = json.loads(Path(args[args.index('--top') + 1]).read_text())
    bounds = {}
    for obj in objects:
        o = owned[obj]
        if o is None:
            continue
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        lo, hi = bounds.get(o['instance_id'], (Vector((1e9,) * 3), Vector((-1e9,) * 3)))
        bounds[o['instance_id']] = (Vector([min([lo[k]] + [c[k] for c in corners]) for k in range(3)]),
                                    Vector([max([hi[k]] + [c[k] for c in corners]) for k in range(3)]))
    classes = {owner(o)['instance_id']: owner(o).get('semantic_class', '') for o in objects if owner(o) is not None}
    structure = {r for r in bounds if structural_root(r, classes[r])}
    clip = authored_ceiling_cut([dict(id=r, semantic_class=classes[r], bbox_min=list(lo), bbox_max=list(hi))
                                 for r, (lo, hi) in bounds.items()], bev['cut_z'])
    view = bpy.data.objects.new('review_top', bpy.data.cameras.new('review_top'))
    view.data.type, view.data.ortho_scale = 'ORTHO', bev['extent']
    view.data.clip_start, view.data.clip_end = 50.0, 1000.0
    view.location = (bev['centre'][0], bev['centre'][1], clip + 50.0)
    scene.collection.objects.link(view)
    scene.camera = view
    top_size, _ = blender_preview_size(bev['size'], bev['size'])
    scene.render.resolution_x = scene.render.resolution_y = top_size
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    id_pass()
    saved = {o: o.hide_render for o in objects}
    for o in objects:
        if owner(o) is None or owner(o)['instance_id'] in structure:
            o.hide_render = True
    render(out / 'id_top.png')
    for o, value in saved.items():
        o.hide_render = value
    solo('solo_top')
    top = dict(centre=bev['centre'], extent=bev['extent'], size=top_size, clip_z=clip, reference_cut_z=bev['cut_z'],
               structure=sorted(structure))

(out / 'views.json').write_text(json.dumps(dict(roots=roots, palette=palette, source_size=source_size, camera=camera,
                                                top=top), indent=1))
print('REVIEW_RENDER_DONE', len(roots), 'roots')
