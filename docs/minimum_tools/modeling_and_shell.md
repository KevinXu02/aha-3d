# Modeling and shell

From `<out>/minimum/work/`, substitute absolute paths for `<ROOT>`, `<PYTHON>` and `<BLENDER>`.
The Blender runner opens `--scene`. Omit it only to start an empty shell without cameras.

```bash
cat > shell.json <<'JSON'
{
  "parts": [
    {"id":"floor","kind":"floor","xy":[[0,0],[4,0],[4,3],[0,3]],"z":[0]},
    {"id":"north","kind":"wall","xy":[[4,3],[0,3]],"z":[0,2.7]},
    {"id":"lid","kind":"ceiling","xy":[[0,0],[4,0],[4,3],[0,3]],"z":[2.7]}
  ],
  "openings":[{"wall_id":"north","start":1,"end":2,"bottom":0.9,"top":2.1}]
}
JSON
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --blender "<BLENDER>" --scene ../starter_cameras.blend --script "<ROOT>/tools/reconstruction_scripts/shell_build.py" --spec shell.json --out shell
```

Adapt the example dimensions to the evidence. `shell_build` writes `shell/room.blend`, locked IDs and opening bounds.
A wall uses two XY points or a polyline with three or more points. Supply an optional inward `normal` for a straight wall.
Opening start/end are arc lengths from the first vertex. Bottom/top use wall Z coordinates.
Slabs use polygon vertices and one elevation. Optional `thickness` defaults to 0.15 m for walls and 0.05 m for slabs.
Override RGB `color` per part or set a rigid 4×4 `structural_frame.world_from_parts` for the whole layout.

## Furnishings

Run `pillow_craft.py` or `cloth_drape.py` with the same runner and a furnished input scene.
Supply `items` with IDs, create/replace mode, kind, dimensions, pose and supports.
Read the adjacent JSON manifest for the chosen kind's fields. Build supports first.
Inside a compatible build context import `pillow_craft` and `cloth_drape` from
`aha3d.blender.soft_furnishings` and call the chosen function with `(ctx, item)`.

For custom Blender scripts add `<ROOT>/src` to `sys.path` inside Blender.
Use `aha3d.blender.roomkit`, `furniture_symmetry` and `cabinets` for editable components.
Keep the root returned by `aha3d.blender.semantics.tag_root(obj, semantic_class, instance_id)`.
Use `aha3d.video_input.camera.set_frame(scene, timeline_frame)` for calibrated views.
