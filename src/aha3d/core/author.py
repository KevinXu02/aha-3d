"""Author an explicit static RoomKit scene specification in background Blender."""
import argparse
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.blender.workbench import preview_raster
from aha3d.blender import roomkit
from aha3d.blender.semantics import tag_root
from aha3d.core.blender_export import calibration
from aha3d.io import file_record, read, write


def make_material(name, spec):
    mat = bpy.data.materials.new(name); mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    color = spec.get('color', [.5,.5,.5])
    bsdf.inputs['Base Color'].default_value = (*color, 1)
    bsdf.inputs['Roughness'].default_value = spec.get('roughness', .5)
    bsdf.inputs['Metallic'].default_value = spec.get('metallic', 0)
    mat.diffuse_color = (*color, 1)
    if spec.get('noise'):
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        texture = nodes.new('ShaderNodeTexNoise'); texture.inputs['Scale'].default_value = spec['noise']
        texture.inputs['Detail'].default_value = 4
        ramp = nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = (*(c*.7 for c in color), 1)
        ramp.color_ramp.elements[1].color = (*(min(1,c*1.25) for c in color), 1)
        links.new(texture.outputs['Fac'], ramp.inputs['Fac']); links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
        bump = nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = .15
        bump.inputs['Distance'].default_value = .008
        links.new(texture.outputs['Fac'], bump.inputs['Height']); links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def camera(scene, bundle, source_size):
    meta = read(bundle)
    record = meta['frames'][0]
    if len(meta['frames']) != 1:
        raise ValueError('Static authoring requires a single input camera')
    k = np.asarray(record['intrinsics'], float).copy()
    sx, sy = np.asarray(source_size)/np.asarray(meta['processed_size_wh'])
    k[0] *= sx; k[1] *= sy; k[0,2] += .5*sx; k[1,2] += .5*sy
    cam = bpy.data.objects.new('Input photograph camera', bpy.data.cameras.new('Input photograph camera'))
    scene.collection.objects.link(cam); scene.camera = cam
    cam.matrix_world = Matrix((np.asarray(record['c2w']) @ np.diag([1,-1,-1,1])).tolist())
    w,h = source_size
    cam.data.sensor_fit='HORIZONTAL'; cam.data.sensor_width=36
    cam.data.lens=k[0,0]*36/w
    ratio=k[0,0]/k[1,1]
    scene.render.pixel_aspect_x=1/ratio if ratio<1 else 1
    scene.render.pixel_aspect_y=ratio if ratio>=1 else 1
    aspect=scene.render.pixel_aspect_y/scene.render.pixel_aspect_x
    cam.data.shift_x=(w/2-k[0,2])/w;cam.data.shift_y=(k[1,2]-h/2)*aspect/w
    cam.data.clip_start=.02;cam.data.clip_end=200
    scene.render.resolution_x=w;scene.render.resolution_y=h;scene.render.resolution_percentage=100
    bpy.context.view_layer.update()
    actual = calibration(scene)
    if not np.allclose(actual['K'],k,atol=.02):
        raise ValueError('Saved camera intrinsics do not represent the input camera')
    return k, np.asarray(record['c2w'])


def tufted(part, mat):
    w,h=part['size'];nx,nz=80,48
    vertices=[];faces=[]
    for j in range(nz+1):
        v=j/nz
        for i in range(nx+1):
            u=i/nx;x=(u-.5)*w
            z=.15+v*h+.04*math.sin(math.pi*u)*v
            y=-.055-.045*math.sin(math.pi*u*10)**2*math.sin(math.pi*v*6)**2
            vertices.append((x,y,z))
    for j in range(nz):
        for i in range(nx):
            a=j*(nx+1)+i;faces.append((a,a+1,a+nx+2,a+nx+1))
    mesh=bpy.data.meshes.new('Tufted upholstered panel');mesh.from_pydata(vertices,[],faces);mesh.update()
    obj=bpy.data.objects.new('Tufted upholstered panel',mesh);bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    for poly in mesh.polygons:poly.use_smooth=True
    solid=obj.modifiers.new('Upholstery thickness','SOLIDIFY');solid.thickness=.07
    return obj


def projected_texture(obj, image_path, K, pose, size):
    """Image-derived appearance for genuinely planar art and window scenery."""
    mat=bpy.data.materials.new(obj.name+' source texture');mat.use_nodes=True
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    nodes.clear();image=nodes.new('ShaderNodeTexImage');image.image=bpy.data.images.load(str(image_path),check_existing=True)
    emission=nodes.new('ShaderNodeEmission');output=nodes.new('ShaderNodeOutputMaterial')
    links.new(image.outputs['Color'],emission.inputs['Color']);links.new(emission.outputs[0],output.inputs[0])
    obj.data.materials.clear();obj.data.materials.append(mat)
    uv=obj.data.uv_layers.new(name='Source projection')
    obj.data.uv_layers.active=uv;uv.active_render=True
    inverse=np.linalg.inv(pose)
    for loop in obj.data.loops:
        point=obj.matrix_world@obj.data.vertices[loop.vertex_index].co
        local=inverse@np.r_[point,1]
        pixel=K@local[:3]
        uv.data[loop.index].uv=(pixel[0]/pixel[2]/size[0],1-pixel[1]/pixel[2]/size[1])


def build(spec, out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=spec.get('samples',16)
    scene.cycles.use_denoising=True;scene.render.threads_mode='FIXED';scene.render.threads=8
    scene.view_settings.view_transform='Standard';scene.view_settings.look='None'
    scene.world=bpy.data.worlds.new('Indoor ambient');scene.world.use_nodes=True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.7,.75,.85,1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value=spec.get('ambient_strength',.2)
    K,pose=camera(scene,spec['camera'],spec['image_size_wh'])
    mats={name:make_material(name,settings) for name,settings in spec['materials'].items()}
    ids=set()
    for item in spec['objects']:
        identity=item['id']
        if identity in ids:raise ValueError('Duplicate semantic object ID')
        ids.add(identity)
        if item.get('asset_id'):
            root=roomkit.place_asset(item['asset_id'],location=item['location'],rotation=item.get('yaw',0),
                scale=item.get('scale',1),instance_id=identity,project_root=spec['project_root'])
            continue
        root=bpy.data.objects.new(identity,None);scene.collection.objects.link(root)
        root.location=item['location'];root.rotation_euler.z=math.radians(item.get('yaw',0))
        tag_root(root,item['class'],identity)
        for index,part in enumerate(item['parts']):
            if part.get('kind')=='tufted':
                obj=tufted(part,mats[part['material']])
            else:
                obj=roomkit.box(identity+' part '+str(index),(0,0,0),part['size'],mats[part['material']],edge=part.get('edge',.015))
            obj.parent=root;obj.location=part.get('center',[0,0,0])
            if part.get('rotation'):obj.rotation_euler=tuple(math.radians(x) for x in part['rotation'])
            bpy.context.view_layer.update()
            if part.get('source_texture'):
                projected_texture(obj,spec['image'],K,pose,spec['image_size_wh'])
    for light in spec['lights']:
        roomkit.area_light(light['id'],light['position'],light['target'],light.get('energy',500),light.get('size',2))
    scene.frame_start=scene.frame_end=1
    bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(out/'room.blend'))
    write(out/'authoring.json',dict(spec=spec,input_file=file_record(spec['image']),
        author_file=file_record(__file__),camera=calibration(scene),status='authored; source and object review required'))
    if spec.get('render',True):
        preview_raster(scene.render)
        scene.render.image_settings.file_format='PNG';scene.render.filepath=str(out/'input_view.png')
        bpy.ops.render.render(write_still=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);build(read(a.spec),a.out)


if __name__=='__main__':main()
