"""Jobs of a video apply's keyframe groups that were separate Blender processes (Blender side).

view: from the open master scene (the stage input, or the previous group's restored scene), the group's
      keyframe view and its baseline inventory: what `views_blender view` and then the per-view
      `source_texture_blender --inventory` job do, in one process and with the same files (the saved view and its
      receipt; the saved copy is reopened, so the inventory describes it).
      appearance.py records the inventory as that job's cache.
pack: the registered scene when the group that would have packed it failed: the latest applied group's saved
      view, every image packed again (appearance_blender.repack: saved, reopened and checked as an apply checks
      its scene, then rendered), restored to the master camera with its saved-scene check (views_blender.restore_saved).

  blender -b MASTER [--python-expr <configure_gpu>] --python texture_apply_blender.py -- view SPEC.json
      SPEC: {frame, view, result, store?, report}
  blender -b VIEW_SCENE [--python-expr <configure_gpu>] --python texture_apply_blender.py -- pack SPEC.json
      SPEC: {out, restore_out, cameras, frames, report}
"""
import json
from pathlib import Path
import sys
import time

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.io import write  # noqa: E402


def view(spec):
    from aha3d.appearance.source_texture_blender import inventory
    from aha3d.video_input.views_blender import make_view, receipt
    seconds, start = {}, time.time()
    out, master = Path(spec['view']), bpy.data.filepath
    if out.exists():
        raise ValueError('Output exists: ' + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    make_view(spec['frame'], out)
    receipt(out, dict(mode='view', frame=spec['frame']), master)
    seconds['view'] = round(time.time() - start, 2); start = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(out))
    # With a view's inventory store (`store`), the inventory is written in that store's form, as its own job writes it.
    inventory(bpy.context.scene, spec['result'], **({'store': spec['store']} if spec.get('store') else {}))
    seconds['inventory'] = round(time.time() - start, 2)
    return dict(master=master, view=str(out), result=spec['result'], seconds=seconds)


def pack(spec):
    from aha3d.appearance.appearance_blender import repack
    from aha3d.video_input.views_blender import restore_saved
    seconds, start, source = {}, time.time(), bpy.data.filepath
    expected = repack(spec['out'])
    seconds['repack'] = round(time.time() - start, 2); start = time.time()
    restored = restore_saved(Path(spec['out']) / 'scene.blend', spec['cameras'], spec['frames'], spec['restore_out'], expected)
    seconds['restore'] = round(time.time() - start, 2)
    return dict(source=source, out=spec['out'], restore_out=spec['restore_out'], restore=restored, seconds=seconds)


def main():
    mode, path = sys.argv[sys.argv.index('--') + 1:][:2]
    spec = json.loads(Path(path).read_text())
    write(spec['report'], dict(mode=mode, **dict(view=view, pack=pack)[mode](spec)))


if __name__ == '__main__':
    main()
