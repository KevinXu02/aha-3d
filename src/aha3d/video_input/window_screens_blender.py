"""Blender side of window_screens.py.

blender -b -P window_screens_blender.py -- --mode export|apply --spec SPEC --out DIR

export: opens the source scene and writes the window and blind parts, every input camera and the
camera-visible triangles (DIR/scene_data.json, DIR/scene_data.npz); window_screens.analyze casts the
per-object visibility from them. Saves nothing.

apply: opens the source scene again and, for every item of DIR/plan.json, assigns the screen
material (rectified photo texture through a planar UV of the pane, or a constant colour) with the
room-light emission, and saves DIR/scene.blend. Geometry, cameras and lights are unchanged.
"""
import argparse
from collections import defaultdict
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance import source_texture_blender as stb
from aha3d.video_input import camera as video_camera
from aha3d.video_input import window_screens as ws

UV = 'WindowScreenUV'


def world_vertices(obj):
    return np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])


def screen_material(name, group, light_color, image=None, visible_color=None):
    """Camera/glossy/transmission rays see the photograph (or a constant colour); other rays get a
    constant-colour emission for the room."""
    mat = bpy.data.materials.new('Screen | ' + name); mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    for node in list(nodes): nodes.remove(node)
    output = nodes.new('ShaderNodeOutputMaterial'); mix = nodes.new('ShaderNodeMixShader'); path = nodes.new('ShaderNodeLightPath')
    seen = nodes.new('ShaderNodeMath'); seen.operation = 'MAXIMUM'; seen_all = nodes.new('ShaderNodeMath'); seen_all.operation = 'MAXIMUM'
    links.new(path.outputs['Is Camera Ray'], seen.inputs[0]); links.new(path.outputs['Is Glossy Ray'], seen.inputs[1])
    links.new(seen.outputs[0], seen_all.inputs[0]); links.new(path.outputs['Is Transmission Ray'], seen_all.inputs[1])
    visible = nodes.new('ShaderNodeEmission'); visible.label = 'Photographed exterior (fixed)'
    visible.inputs['Strength'].default_value = 1.
    if image is not None:
        uv = nodes.new('ShaderNodeUVMap'); uv.uv_map = UV
        tex = nodes.new('ShaderNodeTexImage'); tex.image = image; tex.extension = 'EXTEND'
        links.new(uv.outputs['UV'], tex.inputs['Vector']); links.new(tex.outputs['Color'], visible.inputs['Color'])
    else:  # keep the visible color separate from room lighting
        rgb = nodes.new('ShaderNodeRGB'); rgb.outputs[0].default_value = (*visible_color, 1.)
        links.new(rgb.outputs[0], visible.inputs['Color'])
    light = nodes.new('ShaderNodeEmission'); light.label = 'Room light'
    light.inputs['Color'].default_value = (*light_color, 1.); light.inputs['Strength'].default_value = 1.
    links.new(seen_all.outputs[0], mix.inputs['Fac']); links.new(light.outputs[0], mix.inputs[1]); links.new(visible.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], output.inputs['Surface'])
    mat['appearance_light_group'] = group
    return mat


def assign(obj, mat):
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    if not len(obj.material_slots):
        obj.data.materials.append(mat)
    for slot in obj.material_slots:
        slot.material = mat


def plane_uvs(obj, rect):
    """Planar UV of the pane: exact for a flat face (UV is affine in world position)."""
    mesh = obj.data
    layer = mesh.uv_layers.get(UV) or mesh.uv_layers.new(name=UV)
    world = np.array([tuple(obj.matrix_world @ mesh.vertices[l.vertex_index].co) for l in mesh.loops])
    layer.data.foreach_set('uv', ws.plane_uv(world, rect).astype(np.float32).ravel())


def export(spec, out):
    """Window and blind parts, every input camera and the camera-visible triangles, for ws.analyze.

    Triangles follow the visibility render's rules: only instances camera rays render, and mesh faces
    with clear-glass material are dropped so rays continue behind them. Each triangle is labelled with
    its object. Writes DIR/scene_data.json and, when any part qualifies, DIR/scene_data.npz."""
    scene = bpy.context.scene
    manifest = json.loads(Path(spec['frames']).read_text()); frames = manifest['frames']
    parts, windows = {}, defaultdict(list)
    for obj in scene.objects:
        if obj.type != 'MESH' or not obj.data.polygons:
            continue
        root = stb.top_root(obj); cls = str(bpy.data.objects[root].get('semantic_class', ''))
        role = ws.part_role(cls, obj.name, [s.material.name for s in obj.material_slots if s.material])
        if role:
            parts[obj.name] = dict(root=root, semantic_class=cls, role=role)
            if role in ('glazing', 'window_other'):
                windows[root].append((obj.name, role))
    glazing = {n for items in windows.values() for n in ws.resolve_glazing(items)}
    candidates = sorted(glazing | {n for n, p in parts.items() if p['role'] == 'blind'})
    data = dict(frames=frames, size_wh=manifest['size_wh'], candidates=candidates,
                parts={n: parts[n] for n in candidates})
    if not candidates:
        (out / 'scene_data.json').write_text(json.dumps(data))
        return
    camera = scene.camera
    saved = (scene.frame_current, camera.data.lens, camera.data.shift_x, camera.data.shift_y,
             scene.render.pixel_aspect_x, scene.render.pixel_aspect_y)
    cameras = []
    try:
        for frame in frames:
            video_camera.set_frame(scene, frame['timeline_frame'])
            cameras.append(dict(slot=frame['slot'], path=frame['path'], matrix=np.array(stb.projection_matrix(scene)).tolist(),
                                location=list(camera.matrix_world.translation)))
    finally:
        scene.frame_set(saved[0])
        camera.data.lens, camera.data.shift_x, camera.data.shift_y = saved[1:4]
        scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = saved[4:6]
    dg = bpy.context.evaluated_depsgraph_get()
    visible = stb.render_instance_visibility(scene, dg)
    objects, vertices, faces, labels = {}, [], [], []
    offset = 0
    for inst, world, tri, mat in stb.instance_triangles(dg):
        original = inst.object.original
        if not visible.get(stb.instance_key(original, inst.matrix_world), False):
            continue
        if original.type == 'MESH':
            glass = np.array([stb.clear_glass(slot.material) for slot in original.material_slots] + [False])
            tri = tri[~glass[np.minimum(mat, len(glass) - 1)]]
        if not len(tri):
            continue
        vertices.append(world); faces.append(tri + offset)
        # Instanced copies only occlude: a part's pixels and rectangle belong to its own placement.
        name = '' if inst.is_instance else original.name
        labels.append(np.full(len(tri), objects.setdefault(name, len(objects)), np.int32))
        offset += len(world)
    if faces:
        np.savez(out / 'scene_data.npz', vertices=np.concatenate(vertices), faces=np.concatenate(faces),
                 labels=np.concatenate(labels))
    data.update(cameras=cameras, clip=[camera.data.clip_start, camera.data.clip_end],
                objects=list(objects),
                part_vertices={n: world_vertices(bpy.data.objects[n]).tolist() for n in candidates})
    (out / 'scene_data.json').write_text(json.dumps(data))


def apply(spec, out):
    plan = json.loads((out / 'plan.json').read_text())['items']
    for item in plan:
        obj = bpy.data.objects[item['object']]
        color = tuple(item['mean_linear'])
        if item['action'] == 'screen':
            image = bpy.data.images.load(item['texture'], check_existing=False)
            image.colorspace_settings.name = 'sRGB'; image.pack()
            plane_uvs(obj, item['rect'])
            assign(obj, screen_material(item['object'], item['light_group'], color, image=image))
        else:
            assign(obj, screen_material(item['object'], item['light_group'], color, visible_color=color))
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'), copy=True)
    print('WINDOW_SCREENS_APPLY', len(plan))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('export', 'apply'), required=True)
    parser.add_argument('--spec', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    spec = json.loads(args.spec.read_text())
    bpy.ops.wm.open_mainfile(filepath=spec['source_scene'])
    (export if args.mode == 'export' else apply)(spec, args.out)


if __name__ == '__main__':
    main()
