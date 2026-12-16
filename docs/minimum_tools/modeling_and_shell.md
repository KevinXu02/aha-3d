# Modeling and shell

```python
from aha3d.blender.grounding import place_on_support, flush_to_wall
chair_contact = place_on_support(chair, floor, feet=casters)
prop_contact = place_on_support(remote, table, surfaces=[tabletop])
mount = flush_to_wall(outlet, wall, normal)
```

Build the shell, then large furniture with named supports, then loose objects by zone.
Orient and size independent tagged roots first. Use a bounded local `semantics.tag_support`
plane or select exact evaluated surface meshes, especially for shelves.
`flush_to_wall(outlet, wall, normal)` takes the world normal pointing into the room.
Support placement uses world +Z, including in tilted rooms. Both solvers translate once in world space with 0.1 mm clearance and 15 cm maximum travel.
Inspect `status`, `delta_m`, pre-move hits, unresolved samples and signed final `feet` gaps.
Missing required contacts, ambiguous levels or excessive motion leave the pose unchanged.
Recheck the floor after lateral moves and re-place props after moving their support.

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
Supply nonempty `items` with distinct IDs, kind, dimensions, pose and support. Mode defaults to `create`.
Use `replace` for an existing ID. Check `status` and `scene` before adopting. Failed fits save `diagnostic_scene`.
Read the adjacent JSON manifest for the chosen kind's fields. Build supports first.
Inside a compatible build context import `pillow_craft` and `cloth_drape` from
`aha3d.blender.soft_furnishings` and call the chosen function with `(ctx, item)`.

For custom Blender scripts add `<ROOT>/src` to `sys.path` inside Blender.
Use `aha3d.blender.roomkit`, `furniture_symmetry` and `cabinets` for editable components.
Keep the root returned by `aha3d.blender.semantics.tag_root(obj, semantic_class, instance_id)`.
Use `aha3d.video_input.camera.set_frame(scene, timeline_frame)` for calibrated views.
