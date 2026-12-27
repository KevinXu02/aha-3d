---
name: aha3d-plugins
description: Create, install, test or remove local AHA-3D directory plugins, including RoomPlan and floor plan hooks, catalog tools, and LiDAR or RGB-D converters for prepared camera bundles.
---

# AHA-3D plugins

Use this workflow in Codex, Claude Code or Antigravity. Read [the plugin contract](../../../docs/PLUGINS.md) for path rules, runtime profiles and exact array shapes. Keep core code unchanged.

1. **Choose when data is needed.** Convert cameras and measurements before reconstruction. Use `after_prep` for derived files once observations exist. Expose optional tools through role guides.
2. **Package** in-run plugins and converters intended for installation or distribution in a self-contained folder with `plugin.json`, `scripts/`, `SKILL.md` for the installing agent (venv, dependencies, local config, removal), and `USAGE.md` for reconstruction agents (when to use it, command, outputs, alignment, limitations). Put no installation steps in the reconstruction prompt. A standalone converter can skip packaging and installation and write the prepared bundle directly. Still test it with a fresh fixture.
3. **Install** only trusted code. Use `aha3d plugin install SOURCE` and `aha3d plugin list`, or use an external folder directly. Add one unique ID and path to the scene's `plugins` array for an in-run plugin. Put named input paths in `files`, options in `params`, and any separate interpreter and weights in `configs/runtime.local.json` under `plugins.<runtime_key>`. Keep tool names unique. Use `python -m aha3d.gpu_run --context CONTEXT --log NEW_LOG -- CMD ...` from the host environment for GPU tools. Never reacquire an inherited GPU.
4. **Test** with a small known fixture and a new output directory. Preserve source media, prepared bundles and saved scenes. Run `aha3d check-config --config run.json` and `aha3d run --config run.json --dry-run`. Inspect the plan, roles and paths. A dry run executes no hooks. Test actual publication separately with the fixture below. Never launch a paid reconstruction just to test a plugin.
5. **Uninstall** by removing the invocation from `run.json`. Delete an installed copy with `aha3d plugin remove NAME`. Remove a private runtime entry only if unused. Preserve run outputs. Use a new run for changes to inputs, scripts or guides.

## Blueprint 1 — RoomPlan or FloorPlan

Create `floorplan/plugin.json` as follows.

```json
{
  "schema_version": 1, "name": "floorplan", "version": "1",
  "description": "Advisory wall and opening layout",
  "hook": "after_prep",
  "command": ["${PLUGIN_PYTHON}", "scripts/plan.py", "${CONTEXT}"],
  "provides": ["structural_priors"],
  "guides": {"shell": "USAGE.md", "geometry": "USAGE.md", "minimum": "USAGE.md"}
}
```

Use the invocation `{"id":"plan","path":"plugins/floorplan","files":{"plan":"data/plan.json"},"params":{"diagram":true}}`. For raw RoomPlan, convert each wall's center and local horizontal axis to endpoints using half its width, projecting onto a consistent floor plane. Preserve wall IDs, parent walls of openings, units and known heights. For 2D drawings trace the annotated endpoints. The script accepts this normalized JSON with `walls[].xy` polylines. Install Pillow for diagrams.

`scripts/plan.py`

```python
import json
import sys
from pathlib import Path

ctx = json.loads(Path(sys.argv[1]).read_text())
out = Path(ctx["out"])
plan = json.loads(Path(ctx["files"]["plan"]).read_text())
plan.setdefault("world_from_plan", None)
for key in ("rooms", "walls", "openings", "limitations"):
    plan.setdefault(key, [])
plan.pop("preview_image", None)
artifacts = [{"kind": "structural_priors", "path": "floorplan_reference.json"}]
if ctx["params"].get("diagram") and plan["walls"]:
    from PIL import Image, ImageDraw
    lines = [wall["xy"] for wall in plan["walls"]]
    xs, ys = zip(*(pt for line in lines for pt in line))
    k = 720 / max(max(xs) - min(xs), max(ys) - min(ys))
    img = Image.new("RGB", (800, 800), "white")
    draw = ImageDraw.Draw(img)
    for line in lines:
        draw.line([(40+k*(x-min(xs)), 760-k*(y-min(ys))) for x,y in line], fill="black", width=4)
    img.save(out / "plan.png")
    plan["preview_image"] = "plan.png"
    artifacts.append({"kind": "plan_preview", "path": "plan.png"})
(out / "floorplan_reference.json").write_text(json.dumps(plan))
(out / "output.json").write_text(json.dumps({"artifacts": artifacts}))
```

In `USAGE.md`, explain that `world_from_plan: null` means unaligned. Use counts, returns, relative lengths and opening order. Leave unknown ceiling height absent. Default to advisory `structural_priors`. Report scale uncertainty and adjust only the overlay for visual comparison.

For trustworthy physical dimensions, compare several matched spans. If their ratios agree, add `metric_scale` to `provides` and insert the following before writing `output.json`. Set `params.matched_spans` to pairs of measured metres and corresponding bundle lengths, for example `[[3, 2.4], [5, 4]]`. Only one hook may emit one scale per run.

```python
from statistics import median
matched_spans = ctx["params"]["matched_spans"]
s = median(physical_length / current_bundle_length for physical_length, current_bundle_length in matched_spans)
(out / "scale.json").write_text(json.dumps({"scale": s, "reason": "Matched measured wall spans"}))
artifacts.append({"kind": "metric_scale", "path": "scale.json"})
```

Leave all inputs untouched. The host applies the scale after all hooks finish.

Test a two-wall plan with a missing ceiling and a 5% mismatch. Use a validated fixture run.json with an explicit `input.frames` manifest file and either `input.cameras` or `input.pi3x` (for example the bundle below). Run this snippet from the project root. Confirm the preview and both declared files, then repeat against the same output to check reuse.

```python
from pathlib import Path
from aha3d import oss_config as cfg, plugins
from aha3d.video_input.fixed_inputs import load_inputs

root = Path.cwd()
run = cfg.load_run_config("run.json", root)
rt = cfg.load_runtime(run["runtime"], root)
config = cfg.compile_pipeline_config(run, rt, root)
config["project_root"] = str(root)
data = load_inputs(config["frames"], config["cameras"])
print(plugins.run_after_prep(config, root / "runs/plan-fixture", data))
```

## Blueprint 2 — laser scan or LiDAR converter

With NumPy and Pillow installed, run `python scripts/convert.py capture.json scan.npy NEW_BUNDLE` before `aha3d run`. Select the bundle through `input`. A standalone converter needs no manifest, hook or plugin entry.

Only for installation or distribution, use `{"schema_version":1,"name":"scan","version":"1","description":"Convert a registered scan"}` in `plugin.json` and document the dependencies, source adapter and command in the plugin's `SKILL.md`.

Use a finite metric XYZ array `scan.npy` of shape `[M,3]` registered to the calibrated camera world. Supply `capture.json` with `frames` ordered by increasing `source_frame`, each containing `path`, `timestamp_seconds`, OpenCV `c2w` and native `intrinsics`. Use same-size undistorted photos. For this small converter the processed raster equals the native raster. For large captures use a reduced grid with correspondingly scaled intrinsics and stream the arrays.

The example uses identity `world_transform` only for an already Z-up world. For other inputs, align both the camera poses and the scan points to the same Z-up world before using this example. If keeping dense predictions in the original world, follow the [transform contract](../../../docs/PLUGINS.md#files-and-coordinates) for both `c2w` and reference vertices.

`scripts/convert.py`

```python
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

capture, scan, out = map(Path, sys.argv[1:])
out.mkdir(parents=True)
rows = json.loads(capture.read_text())["frames"]
xyz = np.load(scan, allow_pickle=False)
ids = [r["source_frame"] for r in rows]
times = [r["timestamp_seconds"] for r in rows]
poses = np.asarray([r["c2w"] for r in rows], float)
K = np.asarray([r["intrinsics"] for r in rows], float)
frames = [dict(slot=i, source_frame=ids[i], timeline_frame=i+1, timestamp_seconds=times[i],
               path=str((capture.parent/r["path"]).resolve())) for i,r in enumerate(rows)]
rgb = np.stack([np.asarray(Image.open(f["path"]).convert("RGB")) for f in frames])
n,h,w,_ = rgb.shape
world = np.full((n,h,w,3), np.nan, np.float32)
local = np.full_like(world, np.nan)
for i,T in enumerate(poses):
    q = (xyz - T[:3,3]) @ T[:3,:3]
    j = np.flatnonzero(q[:,2] > 0)
    uvz = q[j] @ K[i].T
    u,v = np.floor(uvz[:,:2] / uvz[:,2:]).astype(int).T
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    j, u, v = j[inside], u[inside], v[inside]
    order = np.argsort(q[j,2])
    _, first = np.unique((v*w+u)[order], return_index=True)
    hit = order[first]
    world[i,v[hit],u[hit]] = xyz[j[hit]]
    local[i,v[hit],u[hit]] = q[j[hit]]
valid = np.isfinite(local[...,2])
slot,y,x = np.nonzero(valid)
I = np.eye(4)
meta = dict(frame_indices=ids, processed_size_wh=[w,h], timestamps_seconds=times)
(out/"inputs.json").write_text(json.dumps(meta))
(out/"observations.json").write_text(json.dumps(dict(
    source_kind="posed_rgb_sequence", size_wh=[w,h], frames=frames)))
(out/"cameras.json").write_text(json.dumps(dict(calibration_mode="per_frame", units="m",
    processed_size_wh=[w,h], world_transform=I.tolist(), frames=rows)))
np.savez(out/"inputs.npz", rgb=rgb, frame_indices=ids, timestamps_seconds=times)
np.savez(out/"reference_samples.npz", vertices=world[valid], colors=rgb[valid],
         pixel_yx=np.column_stack((y,x)), frame_slot=slot, frame_indices=ids, world_transform=I)
np.savez(out/"predictions.npz", points=world, local_points=local, camera_poses=poses,
         intrinsics=K, conf=np.where(valid[...,None], 1., -1.).astype("f4"), non_edge=valid)
```

Record scan provenance, registration residuals and coverage alongside the bundle or in the packaged plugin's `USAGE.md`. The example retains nearest positive Z per pixel and leaves holes. Its binary confidence and non-edge mask assume prefiltered samples. Reject unreliable boundaries in the adapter. For aligned RGB-D, unproject measured Z per pixel in its own frame instead of projecting the merged scan. Convert range to Z first.

Point `input.frames` at `NEW_BUNDLE/observations.json`, `input.pi3x` at `NEW_BUNDLE` and `input.reference` at its `reference_samples.npz`. Remove stale camera/video overrides. Test with two points on one ray, a hole and a second pose. Use `fixed_inputs.load_inputs`, `object_context.validate_reference` and `aha3d.reference_inputs.load_reference_bundle`. Check that the nearer point wins, missing depth stays invalid, and reprojected corners align with the photos before using the bundle.

### Unit-scale models and scan measurements

For VGGT, DUSt3R or COLMAP, export the same prepared arrays. Use the RoomPlan snippet in an `after_prep` hook only for a reliable matched scan distance. Otherwise keep any layout advice in `structural_priors` and omit the scale. For standalone conversion run `python -m aha3d.scale_bundle --pi3x NEW_BUNDLE --out NEW_RUN --scale FACTOR` and use the printed paths without a second scale hook. Already metric captures need no correction.
