"""Keyframe cameras and scene triangles for occlusion-aware root visibility (Blender side).

Writes every keyframe's evaluated camera (K and OpenCV c2w) and, once, the evaluated scene's
triangles in world space, each tagged with its owning scene root (the instancer for collection
instances). Only the camera moves between keyframes, so one geometry serves every frame.
keyframes.py casts the rays.

  blender -b MASTER.blend --python keyframes_blender.py -- --frames F --out OUT.npz
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.source_texture_blender import instance_triangles, top_root  # noqa: E402
from aha3d.io import read  # noqa: E402
from aha3d.video_input import camera as video_camera  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frames', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    scene = bpy.context.scene
    manifest = read(a.frames)
    cameras = [video_camera.evaluated(scene, frame['timeline_frame']) for frame in manifest['frames']]
    dg = bpy.context.evaluated_depsgraph_get()
    roots, vertices, faces, face_root = {}, [], [], []
    offset = 0
    for inst, world, tri, _ in instance_triangles(dg):
        root = top_root(inst.parent.original if inst.is_instance and inst.parent else inst.object.original)
        vertices.append(world)
        faces.append(tri + offset)
        face_root.append(np.full(len(tri), roots.setdefault(root, len(roots)), np.int32))
        offset += len(world)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, K=np.stack([K for K, _ in cameras]), c2w=np.stack([c2w for _, c2w in cameras]),
             vertices=np.concatenate(vertices), faces=np.concatenate(faces), face_root=np.concatenate(face_root))
    names = sorted(roots, key=roots.get)
    Path(str(a.out) + '.json').write_text(json.dumps(dict(
        roots=names, classes={n: bpy.data.objects[n].get('semantic_class') for n in names if n in bpy.data.objects},
        scene=bpy.data.filepath), indent=1))


if __name__ == '__main__':
    main()
