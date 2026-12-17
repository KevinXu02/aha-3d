# Inspection and verification

```python
from aha3d.video_input.quick_review import Review
r = Review("../context.json", "scene.blend", "inspect/r2", before="r1.blend")
table = r.depth_table()
views = r.xray_view(17, roots=["stool"], crop=True)
local = r.inspect_objects(["stool", "chair"], k=3)
cuts = r.sections(["stool", "chair"])
fit = r.suggest_fit(["chair"])
zone = r.inspect_objects([[0, 0, 0], [2, 1, 1.5]])
```

Reuse one Review per static save. Omit `before` for live triage. The helper takes
`config`, `scene`, optional `before` and `action` equal to a method name. Use `slots`
(zero-based), optional `roots` and `crop` for views, `roots` or `bbox` in world metres
and optional `k` for inspection, or optional `stride` (default 2) for the table.
Open each `images` entry by `path`. The helper groups entries into `pages`.
For tables and views see `details` for all rows, native half-open pixel boxes, colors and coverage.

`Review.inspect_objects(roots_or_bbox, k=3)` automatically calls `best_views` to
choose and crop the `k` best complementary views of the targets.
`inspect_objects` and `xray_view` pair the first retained V5b X-ray with a
`depth_map` for the same `slot` and crop when paired measurements exist.
Orange means the current model is nearer, cyan means farther, and charcoal marks no pair.
Each badge shows the local median in mm for one X-ray color, with at least 20 original rays.
White rims mark coherent errors of **+80 mm or more**, including outside the targets.
Check the photo for missing foreground. Misalignment, glass and noisy measurements can also produce these patches.

Request `sections` with `roots` or a world `bbox` and optional `slot` to measure yaw and
clearance in world-axis plan and elevation. Grid lines are 10 cm apart with 50 cm ticks in metres.
The slot selects the viewing side. Reuse the same Review and slot to match the X-ray colors.
Gray lines show context. With Embree, dashed lines trace hidden target silhouettes.

`suggest_fit` uses measured depth and the current mesh without SAM3 masks or scene edits.
Pass `roots`, optionally an exact `part_name`, `stride` (2), `max_rays` (14,000 per target)
and `ground` (pivot Z in world metres, default the target bottom clamped to zero).
Read `rows` directly in `result.json`. Full Pipeline workers can run
`"$AHA3D_PYTHON" -m aha3d.video_input.worker_tools suggest_fit chair` on their active candidate.
Each row suggests independent local XYZ scale **percentage changes** (`scale_pct`) about `pivot_world_m`, then world Z yaw (`dyaw_deg`) and world XY translation in mm (`dx_mm`, `dy_mm`). `rays` counts sampled target
hits. Positive `improvement` means lower regularized depth cost on that sample.
Check X-rays, sections and contacts before editing the model. Full-pipeline `pose_icp`
remains separate.

`p50_signed_mm` is median model minus measured optical Z in predicted scale
(**+ farther / − nearer**). MAE and P90 use absolute errors. Check ray counts and
`best_slots` before interpreting a shift. Paired rows use identical rays hitting both
scenes and owned by the root on either side. First hits include glass and untagged
occluders up to 30 m. Plan and elevation show measured colors under visible contours.
Sections cannot establish contact. Use `depth_compare` for registered exclusions,
animated scenes and ROI panels.

```python
from aha3d.blender.room_audit import audit_room
report = audit_room(scene, feet={"chair": {"leg1": "floor"}}, mounts={"outlet": "wall"})
```

In Blender, use `contact_report` with `--scene scene.blend` and `{"scope":"room"}` for the
same audit. Set `tol_m` (default .003) and optional `feet`, `mounts`, `leads` by root ID.
Foot targets can also be `{"support":"rack","surfaces":["lower shelf"]}`. Each lead takes
a list of `[world_xyz_m, target_id]` endpoint pairs. Declare both ends and inspect each gap.
Tag structural roots to exclude shell seams. Review penetrations, unresolved crossings,
manifold defects and gravity gaps separately. Open interiors are unknown. Sampled contacts
do not certify stability. Targeted mode keeps 5 mm penetration and 3/20 mm hard/soft support tolerances.

Run from `<out>/minimum/work/` with absolute replacements for `<ROOT>`, `<PYTHON>` and `<BLENDER>`.
These examples use the shell guide's output. Choose slots that exist in the manifest.

```bash
echo '{"config":"../context.json","scene":"shell/room.blend","slots":[0]}' > compare.json
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --python "<PYTHON>" --script "<ROOT>/tools/reconstruction_scripts/preview_compare.py" --spec compare.json --out preview
echo '{"root_ids":["north"],"fields":["bounds","transform"]}' > query.json
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --blender "<BLENDER>" --scene shell/room.blend --script "<ROOT>/tools/reconstruction_scripts/scene_query.py" --spec query.json --out query
```

- **preview_compare** writes matched RGB JPEG pages and `comparison.png`. Slots alone give full-frame rows. Add `roots` for object crops
  or supply `crops` entries with `slot`, `bbox_xyxy` and optional `id`.
  Boxes are half-open diagnostic pixels from the upper left. For another crop reuse `preview` and `config`.
- **depth_compare** takes `config`, `scene` and optional `slots`. With no slots it spreads up to `max_views` (default six).
  Optional `roi_xyxy` uses native pixels. Check joint coverage in `depth_report.json` alongside residual panels.
  Missing paired Pi3X files produce `unavailable`.
- **scene_query** accepts `root_ids`, `names`, `contains`, world `bounds` and `fields` such as surfaces or boundary.
- **contact_report** uses the Blender runner and `{"blend":"shell/room.blend","roots":["north"]}`.
  Supply a nonempty list, optional Blender timeline `frame` and optional `partners` to filter reported contacts.

Before delivery reopen the saved file and examine several views. Pack FILE textures and every UDIM tile.
The host checks calibration, resolution, timeline, packing and linked libraries. Mesh, light and root counts
are informative. Passing these checks does not establish source fidelity.
