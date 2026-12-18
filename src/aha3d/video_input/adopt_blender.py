"""Verify and copy an agent-produced scene without re-running its author script."""
import sys
from pathlib import Path
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from aha3d.io import read,write
from aha3d.video_input import camera, shell_fit
from aha3d.engine.author_runner import summary


def main(spec,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    bpy.ops.wm.open_mainfile(filepath=spec['scene'],load_ui=False)
    scene=bpy.context.scene;calibration=read(spec['camera'])
    if spec.get('replacements'):
        from aha3d.video_input.coverage_merge_blender import replace_roots
        for source, ids in spec['replacements']:
            replace_roots(scene, source, ids)
        bpy.context.view_layer.update()
    if [o for o in scene.objects if o.type=='CAMERA'] != [scene.camera]:
        raise ValueError('Preserve the single frozen source camera')
    camera.check(scene,calibration['keys'],calibration['K'])
    k,pose=camera.evaluated(scene,calibration['keys'][0]['timeline_frame'])
    info=summary(scene,k,pose,tuple(spec['size']))
    classes = spec['root_classes']
    expected = set(classes)
    actual = {r['id'] for r in info['roots']}
    if info['untagged'] or actual != expected:
        mismatch = dict(missing=sorted(expected - actual), extra=sorted(actual - expected),
                        untagged=info['untagged'][:10])
        write(out/'ownership.json', mismatch)
        raise ValueError('Saved scene ownership differs from declarations: ' + str(mismatch))
    for root in scene.objects:
        identity = root.get('instance_id')
        if identity in classes:
            tag = root.get('semantic_class') or ''
            if bool(shell_fit.kind(tag)) != bool(shell_fit.kind(classes[identity])):
                raise ValueError(f'Structural status differs for {identity}: Blender {tag!r}, declared {classes[identity]!r}')
    from aha3d.video_input.scene_dependencies import capture
    capture(out)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'room.blend'))
    write(out/'camera.json',calibration)
    write(out/'summary.json',info)

if __name__=='__main__':
    spec,out=sys.argv[sys.argv.index('--')+1:];main(read(spec),out)
