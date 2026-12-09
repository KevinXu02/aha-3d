"""Persist external resource identity when a Blender scene is saved."""
from pathlib import Path
from aha3d.io import file_record,write


def capture(out):
    import bpy
    bpy.ops.file.pack_all()
    dependencies={}
    for raw in bpy.utils.blend_paths(absolute=True,packed=False):
        path=Path(raw).resolve()
        if path.is_file():dependencies[str(path)]=file_record(path)
        elif str(raw):raise ValueError('Unresolved external scene dependency: '+str(raw))
    write(Path(out)/'dependencies.json',dependencies)
    return dependencies
