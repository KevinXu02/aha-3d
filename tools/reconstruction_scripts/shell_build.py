"""Build an editable structural shell in the supplied scene."""
import bpy

from aha3d.video_input.shell_blender import Shell


DEFAULTS = {
    'wall': (.15, [.82, .80, .76]),
    'floor': (.05, [.55, .45, .35]),
    'ceiling': (.05, [.90, .90, .88]),
}


def run(spec, out):
    if not bpy.data.filepath:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    parts = []
    for part in spec['parts']:
        thickness, color = DEFAULTS[part['kind']]
        parts.append({'thickness': thickness, 'color': color, **part})
    shell = Shell(bpy.context.scene, dict(parts=parts, structural_frame=spec.get('structural_frame')))
    for opening in spec.get('openings', []):
        shell.opening(**opening)
    result = shell.finish()
    path = str(out / 'room.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path)
    return dict(result, scene=path)
