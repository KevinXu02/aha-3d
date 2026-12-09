"""Publish a Blender scene with portable image and appearance-recipe paths."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


def portable_packed_images(output_blend_path):
    """Prepare local image and recipe paths immediately before a relative-remapping save."""
    import bpy

    destination = Path(output_blend_path).resolve().parent
    if bpy.data.filepath:
        bpy.ops.file.make_paths_relative()
    for scene in bpy.data.scenes:
        if scene.library:
            continue
        name = bpy.path.basename(scene.render.filepath)
        scene.render.filepath = '//renders/' + name
    aliases = {}
    for index, image in enumerate(bpy.data.images):
        if image.library:
            continue
        raw = image.filepath_raw
        original = Path(bpy.path.abspath(raw)).resolve() if raw else None
        packed = image.packed_files
        folder = f'//textures/image-{index:03d}/'
        for member in packed:
            member.filepath = folder + bpy.path.basename(member.filepath.replace('\\', '/'))
        all_packed = bool(packed) and (image.source in {'FILE', 'GENERATED'} or
                                       (image.source == 'TILED' and len(packed) >= len(image.tiles)))
        if original is None:
            continue
        if all_packed:
            alias = folder + bpy.path.basename(raw.replace('\\', '/'))
            aliases[str(original)] = alias
            # Blender rebases ordinary image paths during the save, but leaves packed member paths as given.
            image.filepath_raw = bpy.path.relpath(str(destination / alias[2:]))
        elif os.path.isabs(raw) and not raw.startswith('//'):
            image.filepath_raw = bpy.path.relpath(str(original))

    def relocate(value):
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, str) and os.path.isabs(value):
            source = str(Path(bpy.path.abspath(value)).resolve())
            return aliases.get(source) or bpy.path.relpath(source, start=str(destination))
        return value

    for datablocks, keys in ((bpy.data.materials, ('source_texture_spec',)),
                             (bpy.data.scenes, ('appearance_recipe', 'appearance_object_mix', 'variant_provenance'))):
        for block in datablocks:
            if block.library:
                continue
            for key in keys:
                if key in block:
                    block[key] = json.dumps(relocate(json.loads(block[key])), sort_keys=True)


def publish_scene(blender, source, destination):
    """Save the selected scene in its delivery directory and reuse a completed publication on retry."""
    from aha3d.io import file_record, read, write

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError('Publish to a distinct Blender file')
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt = destination.with_suffix('.publication.json')
    binding = dict(source=os.path.relpath(source, destination.parent), source_file=file_record(source))
    if destination.exists():
        saved = read(receipt) if receipt.is_file() else {}
        if saved.get('input') == binding and saved.get('output') == file_record(destination):
            return
        raise ValueError('A different final scene is already published: ' + str(destination))
    with NamedTemporaryFile(dir=destination.parent, prefix='.publish-', suffix='.blend', delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        subprocess.run([str(blender), '-b', '--disable-autoexec', str(source), '-t', '1',
                        '--python-exit-code', '1', '--python', str(Path(__file__).resolve()), '--', str(temporary)],
                       check=True)
        write(receipt, dict(input=binding, output=file_record(temporary)))
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    import bpy

    target = sys.argv[sys.argv.index('--') + 1]
    bpy.context.preferences.filepaths.save_version = 0
    portable_packed_images(target)
    bpy.ops.wm.save_as_mainfile(filepath=target, relative_remap=True)
