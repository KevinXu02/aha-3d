"""Export a saved static scene and camera without importing human modules.

blender -b source.blend --python-exit-code 1 --python blender_export.py -- --out DIR --furniture-ids FILE
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.io import file_record, write
from aha3d.blender.portable_paths import portable_packed_images


def calibration(scene):
    camera = scene.camera
    if camera is None or camera.data.type != 'PERSP':
        raise ValueError('A static perspective input camera is required')
    w = round(scene.render.resolution_x * scene.render.resolution_percentage / 100)
    h = round(scene.render.resolution_y * scene.render.resolution_percentage / 100)
    dg = bpy.context.evaluated_depsgraph_get()
    camera = camera.evaluated_get(dg)
    projection = camera.calc_matrix_camera(dg, x=w, y=h,
        scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y)
    K = [[w*.5*projection[0][0], 0, w*.5*(1-projection[0][2])],
         [0, h*.5*projection[1][1], h*.5*(1+projection[1][2])], [0, 0, 1]]
    cv = Matrix.Diagonal((1, -1, -1, 1))
    c2w = camera.matrix_world @ cv
    return dict(width_px=w, height_px=h, K=K, c2w=[list(row) for row in c2w],
                convention='OpenCV camera-to-world; integer image raster', camera_condition='method recovered input viewpoint')


def export(out, furniture_ids, render=True, *, save_scene=True):
    source = Path(bpy.data.filepath).resolve()
    out = Path(out).resolve()
    if not source.is_file() or out == source.parent:
        raise ValueError('Open a saved source and choose a distinct output directory')
    if bpy.data.libraries or any(o.type == 'ARMATURE' or 'person_id' in o for o in bpy.data.objects):
        raise ValueError('Static benchmark requires localized scene data and no human actors')
    if any(o.animation_data and o.animation_data.action for o in bpy.data.objects):
        raise ValueError('Static benchmark does not accept object animation')
    ids = list(furniture_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Declare distinct furniture root IDs')
    roots = {}
    for name in ids:
        found = [o for o in bpy.context.scene.objects if o.get('instance_id', o.get('aha3d_id', o.name)) == name]
        if len(found) != 1:
            raise ValueError('Furniture root is missing or ambiguous: ' + name)
        roots[name] = found[0]
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    scene.render.use_border = False
    config = calibration(scene)
    out.mkdir(parents=True, exist_ok=False)
    bpy.ops.file.pack_all()
    if save_scene:
        portable_packed_images(out/'scene.blend')
        bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'), relative_remap=True)
    bpy.ops.export_scene.gltf(filepath=str(out/'scene_full.glb'), export_format='GLB',
        export_animations=False, export_apply=True)
    bpy.ops.object.select_all(action='DESELECT')
    # Realize evaluated collection instances and bake node transforms explicitly.
    # RoomKit assets are often instances rather than mesh children of the root.
    allowed = {o.name for root in roots.values() for o in [root, *root.children_recursive]}
    temporary = bpy.data.collections.new('Benchmark furniture export')
    scene.collection.children.link(temporary)
    meshes = []
    dg = bpy.context.evaluated_depsgraph_get()
    # DepsgraphObjectInstance wrappers expire when advancing the iterator.
    # Copy evaluated meshes before linking any new scene objects.
    baked_data = []
    for instance in dg.object_instances:
        obj = instance.object
        parent = instance.parent.original if instance.is_instance and instance.parent else obj.original
        if obj.type not in {'MESH','CURVE','SURFACE','FONT','META'} or parent.name not in allowed or parent.hide_render or obj.original.hide_render:
            continue
        mesh = bpy.data.meshes.new_from_object(obj, preserve_all_data_layers=True, depsgraph=dg)
        mesh.transform(instance.matrix_world)
        baked_data.append((obj.name, mesh))
    for name, mesh in baked_data:
        baked = bpy.data.objects.new(name+'_baked', mesh)
        temporary.objects.link(baked)
        meshes.append(baked)
    if not meshes:
        raise ValueError('Declared furniture roots contain no visible mesh')
    for obj in meshes:
        obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out/'furniture.glb'), export_format='GLB',
        use_selection=True, export_animations=False, export_apply=True)
    for obj in meshes:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    bpy.data.collections.remove(temporary)
    config['source_scene_file'] = file_record(source)
    write(out/'camera.json', config)
    if render:
        scene.render.image_settings.file_format = 'PNG'
        scene.render.filepath = str(out/'render.png')
        bpy.ops.render.render(write_still=True)
    write(out/'export.json', dict(schema_version=1, source=source.name, exporter_file=file_record(__file__),furniture_ids=ids, camera=config,
        files={p.name: file_record(p) for p in out.iterdir() if p.is_file()},
        status='exported; source fidelity and visual review required'))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--furniture-ids', type=Path, required=True)
    p.add_argument('--no-render', action='store_true')
    a = p.parse_args(sys.argv[sys.argv.index('--')+1:])
    export(a.out, json.loads(a.furniture_ids.read_text()), not a.no_render)


if __name__ == '__main__':
    main()
