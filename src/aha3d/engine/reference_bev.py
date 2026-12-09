"""Top view of a source-only reference mesh with the ceiling removed, in photo colours (background Blender).

blender -b --python reference_bev.py -- LAYERS_NPZ OUT_PNG [--size 720] [--display] [--include X Y]

Faces of the static layer above (99th-percentile height - 0.3 m) are dropped, so the floor, rugs, beds and
furniture tops are visible from above. Grid references have faces only over confident pixels (Pi3X confidence
>= 0.5); their other static points are drawn as small greyed squares. --display uses the fused display mesh of a
video reference when the layers carry one; --include keeps a world point (the camera) in the frame. Writes OUT_PNG and OUT_PNG.json (cut height and the pixel mapping:
centre, extent and size of the orthographic top camera). Nothing is saved to a .blend.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.preview_size import blender_preview_size

args = sys.argv[sys.argv.index('--') + 1:]
layers, out = Path(args[0]), Path(args[1]).resolve()
size = int(args[args.index('--size') + 1]) if '--size' in args else 900
size, _ = blender_preview_size(size, size)
d = np.load(layers)
display = '--display' in args and 'display_vertices' in d.files
if display:
    V, C, F, layer = d['display_vertices'], d['display_colors'], d['display_faces'], d['display_face_layer']
    keep = layer == 0
else:
    V, C, F, layer = d['vertices'], d['colors'], d['faces'], d['face_layer']
    # Grid meshes join neighbouring pixels across depth jumps: drop faces touching depth-edge vertices.
    keep = (layer == 0) & d['non_edge'][F].all(axis=1)
V = V.astype(np.float64)
ceiling = float(np.percentile(V[np.isfinite(V).all(axis=1), 2], 99))
cut = ceiling - 0.3
tri = V[F]
edge = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
keep &= (tri[:, :, 2] < cut).all(axis=1) & (edge < 0.2)
F = F[keep]
used = np.unique(F)
remap = np.full(len(V), -1)
remap[used] = np.arange(len(used))
V0, C0 = V, C
V, C, F = V[used], C[used], remap[F]
low = 0
if not display:
    points = (~d['geometry_valid']) & d['finite'] & d['non_edge'] & (d['layer'] == 0) & (V0[:, 2] < cut)
    P, PC = V0[points], C0[points].astype(np.float64) * 0.55 + 150 * 0.45
    h = 0.0125
    corners = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]])
    QV = (P[:, None, :] + corners[None]).reshape(-1, 3)
    base = len(V) + 4 * np.arange(len(P))[:, None]
    QF = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
    V, C, F = np.concatenate([V, QV]), np.concatenate([C, np.repeat(PC, 4, axis=0)]), np.concatenate([F, QF])
    low = int(len(P))
if not len(F):
    raise SystemExit('REFERENCE_BEV_ERROR: no reference geometry below the ceiling cut')

mesh = bpy.data.meshes.new('reference')
mesh.from_pydata(V.tolist(), [], F.astype(int).tolist())
attr = mesh.color_attributes.new('photo', 'FLOAT_COLOR', 'POINT')
rgb = np.asarray(C, float) / 255.0
linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
rgba = np.concatenate([linear, np.ones((len(C), 1))], axis=1).astype(np.float32)
attr.data.foreach_set('color', rgba.ravel())
obj = bpy.data.objects.new('reference', mesh)
scene = bpy.context.scene
for o in list(scene.objects):
    bpy.data.objects.remove(o, do_unlink=True)
scene.collection.objects.link(obj)

# Frame the 1-99th percentiles (depth outliers smear far behind walls) and the camera position when given.
lo, hi = np.percentile(V[:, :2], 1, axis=0), np.percentile(V[:, :2], 99, axis=0)
if '--include' in args:
    point = np.array([float(v) for v in args[args.index('--include') + 1:args.index('--include') + 3]])
    lo, hi = np.minimum(lo, point - 0.4), np.maximum(hi, point + 0.4)
centre = (lo + hi) / 2
extent = float(max(hi - lo)) * 1.08
cam = bpy.data.objects.new('top', bpy.data.cameras.new('top'))
cam.data.type = 'ORTHO'
cam.data.ortho_scale = extent
cam.data.clip_end = 1000
cam.location = (centre[0], centre[1], cut + 20)
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.resolution_x = scene.render.resolution_y = size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.view_settings.view_transform = 'Standard'
shading = scene.display.shading
shading.light = 'FLAT'
shading.color_type = 'VERTEX'
shading.show_shadows = False
shading.show_cavity = False
shading.show_specular_highlight = False
if scene.world is None:
    scene.world = bpy.data.worlds.new('w')
scene.world.color = (0.03, 0.03, 0.035)
scene.render.filepath = str(out)
bpy.ops.render.render(write_still=True)
Path(str(out) + '.json').write_text(json.dumps(dict(
    layers=str(layers), mesh='display (fused)' if display else 'grid', ceiling_z=ceiling, cut_z=cut, faces=int(len(F)),
    low_confidence_points=low, size=size, centre=centre.tolist(), extent=extent), indent=1))
print('REFERENCE_BEV_DONE', len(F), 'faces, cut at z <', round(cut, 3))
