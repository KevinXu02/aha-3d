# AHA-3D plugins

**Why plugins?** A floor plan can tell you where a doorway belongs when the video barely shows it. A laser scan may already give you the depth you need. Plugins let you bring that evidence into one reconstruction, or give the agents a favorite tool, without changing AHA-3D itself. You choose what each scene uses in `run.json`.

## What you can plug in

| What you have | How to use it |
| --- | --- |
| **Floor plans / Apple RoomPlan** | [Guide the room layout](#floor-plans-and-roomplan) with walls and openings. A plugin can also calibrate scale automatically when it matches known dimensions to the scene. |
| **Laser scans / LiDAR / RGB-D** | [Replace Pi3X](#prepared-bundles) with your own registered measurements and calibrated photos. |
| **Unit-scale reconstruction models** | Convert VGGT, DUSt3R or COLMAP output to [meters](#metric-scale) with a known distance and either `metric_scale` or `python -m aha3d.scale_bundle`. |
| **On-demand AI tools & libraries** | Connect TRELLIS for image-to-3D in geometry, diffusion inpainting or PBR texture generation in appearance, or your own 3D model and material libraries. [Run GPU tools](#gpu-tools) in separate CUDA environments with `aha3d.gpu_run`. |

## Agent-assisted authoring

**Need a plugin for your own data?** Paste this into your coding agent and substitute your use case.

> Read `.agents/skills/aha3d-plugins/SKILL.md` and build an AHA-3D plugin for my Apple RoomPlan export. Use walls and openings as layout hints. Calibrate scale only if several measured spans agree.

The skill includes a floor plan hook and a registered scan converter. Give the agent a sample input and tell it which units and coordinate system you use. The tools in the table are examples of integrations you can build.

## Quickstart for users

**Installing a plugin does not enable it.** Enable hooks, tools and guides per scene in `run.json`. Standalone converters need no `run.json` entry. Run them first and point `input` at the [prepared bundle](#prepared-bundles).

### 1. Install a plugin or use an external folder

Copy a trusted local folder or supply an HTTPS or SSH Git URL. The installer reads the name from `plugin.json` and places a copy in `plugins/<name>/` under the project root.

```bash
aha3d plugin install ./my-floorplan
aha3d plugin list
```

To use an external folder directly, skip installation and set `path` below to its location, such as `~/my-floorplan`. Review scripts and licenses before running the plugin with your permissions. Follow its `SKILL.md` for dependencies and input format.

### 2. Enable it in your scene

Merge this block into your [run configuration](CONFIG.md). This example reads a plan with wall endpoints in `walls[].xy` and asks for a preview. The example script in the authoring skill uses Pillow to draw it.

```json
{
  "plugins": [
    {
      "id": "plan",
      "path": "plugins/floorplan",
      "files": {"plan": "data/room/plan.json"},
      "params": {"diagram": true}
    }
  ]
}
```

Each entry needs an `id` and a `path` and is enabled by default. Use `files` for named input paths and `params` for JSON options. Relative paths in the scene config start at the project root. You can also use `~` and environment variables such as `${MY_PLUGINS}`.

**Optional virtual environment.** If `plugin.json` specifies `"runtime_key": "plans"`, add the matching profile to `configs/runtime.local.json`. Set `PLAN_VENV` to the environment directory. The example manifest below omits `runtime_key` and uses the host Python.

```json
{
  "plugins": {
    "plans": {"python": "${PLAN_VENV}/bin/python"}
  }
}
```

### 3. Verify the plan

```bash
aha3d check-config --config run.json
aha3d run --config run.json --dry-run
```

Look for `plan` in the dry run’s `plugin_plan`. Check the resolved paths, roles and order. Neither command runs the hook. To skip it temporarily, set `"enabled": false` in its entry.

**Uninstall** the local copy with `aha3d plugin remove floorplan`. Remove stale entries from `run.json` and unused profiles from `configs/runtime.local.json` by hand. Previous runs and external folders stay intact.

## Writing a plugin

Choose when the data needs to be available. A **converter** supplies cameras and measurements before the run. An **`after_prep` hook** runs once the views are ready. An **on-demand tool** waits for an agent to call it.

```text
floorplan/
├── plugin.json       Manifest read by AHA-3D
├── SKILL.md          Installation and removal instructions
├── USAGE.md          Commands, coordinates and limitations for agents
└── scripts/
    └── plan.py       Reads the hook context and writes the plan
```

### Manifest

Here is `plugins/floorplan/plugin.json` for the quickstart.

```json
{
  "schema_version": 1,
  "name": "floorplan",
  "version": "1.0",
  "description": "Wall layout and door openings",
  "hook": "after_prep",
  "command": ["${PLUGIN_PYTHON}", "scripts/plan.py", "${CONTEXT}"],
  "provides": ["structural_priors"],
  "guides": {"shell": "USAGE.md", "geometry": "USAGE.md", "minimum": "USAGE.md"}
}
```

| Field | Contract |
| --- | --- |
| `schema_version`, `name`, `version` | Required. Use integer `1`, a name matching `[a-z][a-z0-9_-]*` and a nonempty version string. Scene entry IDs follow the same pattern as names and must be unique, even for disabled entries. |
| `description` | Short string shown to agents. |
| `runtime_key` | Selects a required profile in the runtime’s `plugins` object. AHA-3D resolves `python` and `checkpoint` paths, checks the interpreter and passes other fields through. Run metadata records profiles, so keep secrets out. |
| `hook`, `command` | The only hook is `after_prep`. It requires a nonempty array of command strings. For on-demand tools, omit `hook` or set it to `null`. |
| `provides` | Array of strings describing outputs, such as `structural_priors`, `metric_scale`, `asset_catalog`, `material_catalog` or `geometry_reference`. A geometry reference leaves the input cameras and depth unchanged. |
| `guides` | Map any of `shell`, `geometry`, `appearance` and `minimum` to relative `.md` files. Only listed roles get the guide. With no map, asset and material catalogs use `USAGE.md` for appearance if the file exists inside the plugin and is tracked in its records. |
| `tools` | Array of [on-demand tools](#on-demand-tools-and-libraries). Keep tool scripts, command scripts and guides inside the plugin folder. |

### The `after_prep` hook

During `aha3d run`, AHA-3D keeps an already normalized frame manifest and writes `observations.json` only when normalization changes the frame records. Read the manifest path from `inputs.frames` in the hook context. Enabled hooks run in `run.json` order before the selected stages. Each command runs from its plugin directory without a shell. AHA-3D expands these placeholders in the command arguments.

| Placeholder | Value |
| --- | --- |
| `${PYTHON}` | Host Python |
| `${PLUGIN_PYTHON}` | Profile Python, falling back to host Python |
| `${PLUGIN_DIR}` | Plugin directory |
| `${CONTEXT}` | Path to `RUN/plugins/ID/input.json` |
| `${OUT}` | Private directory `RUN/plugins/ID/` under the scene’s output folder |

Use only the five placeholders above. AHA-3D resolves local files, `.py` and `.sh` scripts and paths starting with `./`, `scripts/` or `${PLUGIN_DIR}/` inside the plugin directory. AHA-3D rejects `..` path components. Other arguments such as `3/4` stay literal.

**Read `input.json`.** It contains `id`, project `root`, run directory `run`, private directory `out`, resolved `files`, `params` and `runtime_plugin` (profile or `null`). The `inputs` object holds `frames`, `cameras`, `reference`, `pi3x`, `video` and `source_scene`. It also records the observation binding and file metadata for `predictions.npz` when present. The `artifacts` map lists earlier hooks’ results by invocation ID.

**Write `output.json` last.** Write only inside `out`. Each artifact needs a string `kind` and a `path` resolving to an existing file inside that directory. List preview images separately. For the quickstart, the hook writes two files and publishes them together.

```json
{
  "artifacts": [
    {"kind": "structural_priors", "path": "floorplan_reference.json"},
    {"kind": "plan_preview", "path": "plan.png"}
  ]
}
```

**Resuming a run.** AHA-3D saves `manifest.json` and passes absolute paths to agents in `plugin_artifacts`. It reuses matching inputs, plugin metadata and artifacts. File records track size only. Same-size edits can go undetected. Keep the same full config across separate `--stage geometry` and `--stage appearance` calls. Choose a new output directory after changes or an incomplete hook.

## Floor plans and RoomPlan

A plan can still help when it has no known alignment to the cameras. For example, the shell agent can check whether a door sits near the end of a wall even if the drawing is slightly out of scale. Publish a small `structural_priors` file such as `floorplan_reference.json`.

```json
{
  "units": "m",
  "world_from_plan": null,
  "preview_image": "plan.png",
  "rooms": [{"id": "study", "walls": ["north"]}],
  "walls": [{"id": "north", "xy": [[0, 3], [4, 3]]}],
  "openings": [{"wall": "north", "start": 1.2, "end": 2.1, "kind": "door"}],
  "limitations": ["Partial plan", "Ceiling height unknown"]
}
```

Use `world_from_plan: null` for an unaligned plan. Otherwise document the axes and plan-to-world transform. The shell agent can query the JSON and see an optional `preview_image` relative to that file. The image must be inside the prior’s directory and published by the same hook invocation.

**Layout hints are advisory.** Compare wall counts, proportions and openings against calibrated photos. Record discrepancies and leave unknown heights unspecified. A plan alone never moves the cameras or rescales the scene. Source photos, calibrated cameras, scene ownership rules and user instructions take precedence over plugin guidance.

## Metric scale

Suppose a wall measures **3 meters** on site and spans **2.4 units** in your reconstruction. Divide the physical length in meters by the reconstructed length. Here, `3 / 2.4 = 1.25`, so each bundle unit represents 1.25 meters.

Check several matching spans when possible. If the ratios disagree or the units are uncertain, keep the plan advisory. Skip scaling entirely for a scan already in meters. For a unit-scale reconstruction, export the [prepared bundle](#prepared-bundles) first, then choose **one** of the following methods.

### Let a plugin calibrate each run

The plugin matches the measurements and computes the factor. Add `"metric_scale"` to its `provides` array. Write `scale.json` with a finite, positive number in `scale`. Include a `reason` so another researcher can check the match.

```json
{"scale": 1.25, "reason": "A measured 3 m wall spans 2.4 bundle units."}
```

Append this entry to the `artifacts` array in `output.json`, alongside any layout hints.

```json
{"kind": "metric_scale", "path": "scale.json"}
```

All hooks see the original inputs. AHA-3D accepts **at most one** `metric_scale` artifact across the run. After the last hook, it applies the factor before Minimum Mode, geometry or appearance starts. Appearance can reuse geometry from the same run. For an external `input.source_scene`, supply cameras and measurements that already match the scene and omit the scale hook.

### Apply a known factor before the run

Use `aha3d.scale_bundle` from the AHA-3D environment. The simplest command reads `cameras.json` and `reference_samples.npz` from the same bundle.

```bash
python -m aha3d.scale_bundle --pi3x data/scan --out runs/metric --scale 1.25
```

For a separate camera and reference pair, pass both paths. Include `--pi3x` as shown if you also have a dense bundle.

```bash
python -m aha3d.scale_bundle --out runs/aligned --scale 1.25 \
  --cameras data/alignment/cameras.json --reference data/mesh/layers.npz \
  --pi3x data/scan
```

Merge the printed JSON paths into `run.json` under `input`. Keep the original `frames` path and disable any scale hook to avoid applying the factor twice.

Both methods write to `scaled_inputs/` inside the chosen output directory. They scale camera translations, reference vertices and dense 3D points together, preserving rotations, intrinsics, photos and source files. Use a fresh output directory if the inputs or scale change.

## Prepared bundles

To replace Pi3X, convert your registered scan or model output **before** reconstruction. AHA-3D needs to know which camera and pixel saw each point. A point cloud alone lacks those correspondences.

- **Laser scan or LiDAR.** Project the registered points into each calibrated view. Keep the nearest positive optical Z at each pixel. Reject unreliable boundaries and leave holes invalid.
- **RGB-D.** Convert millimeters to meters and radial range to optical Z if needed. Unproject using the depth intrinsics, then register the points to RGB.
- **VGGT, DUSt3R or COLMAP.** Export poses and points in one consistent coordinate system. Preserve the image measurements for each point. Use a known distance for [metric scale](#metric-scale).

Check that projected edges line up with the photos. Record the measurement source, registration error and gaps in coverage. Keep evaluation data separate.

### Use the bundle in a scene

For indexed photos, replace the `input` block with the following example and skip `aha3d prep`. The key `pi3x` names the bundle directory, regardless of which tool produced it. AHA-3D reads `cameras.json` there and uses the explicit `frames` manifest instead of extracting video.

```json
{
  "input": {
    "frames": "data/scan/observations.json",
    "pi3x": "data/scan",
    "reference": "data/scan/reference_samples.npz"
  }
}
```

### Files and coordinates

Let `N` be the number of views, `W × H` the processed image size and `M` the number of retained point observations. Use the same view order everywhere. Store numeric arrays in C order without pickle. The simplest converter uses the native image size and an identity world transform `T`.

| File | What to write |
| --- | --- |
| `observations.json` | Set `source_kind` to `"posed_rgb_sequence"`. Give native `size_wh` as `[width,height]` and ordered `frames` for equal-sized, undistorted photos. Each row has an image `path` (absolute or relative to this JSON) and a strictly increasing nonnegative integer `source_frame`. Use zero-based `slot` and increasing positive integer `timeline_frame`. Optional `timestamp_seconds` records capture time. |
| `cameras.json` | Set `calibration_mode` to `"per_frame"`. Include `processed_size_wh: [W,H]`, rigid `world_transform[4,4]` and matching `frames`. Use `units: "m"` for metric data. Each row has the same `source_frame`, rigid camera-to-world `c2w[4,4]` and processed pinhole `intrinsics[3,3]`. |
| `reference_samples.npz` | Store `vertices[M,3]` in the camera world after applying `T`, integer processed `pixel_yx[M,2]` (row, column), integer `frame_slot[M]` indexing the views, `frame_indices[N]` equal to the source IDs and the same `world_transform[4,4]`. Optional arrays are `colors[M,3]`, `confidence[M]`, `non_edge[M]`, `measurement_valid[M]` and `layer[M]` (0 for static). |

Use OpenCV camera axes (right, down, forward), positive focal lengths and zero skew. Supply `intrinsics_source` for native photos or let the loader scale the processed intrinsics by the image size ratios.

**For dense depth tools**, include the following files. Sparse observations alone do not provide per-pixel depth.

| File | What to write |
| --- | --- |
| `inputs.json` | `frame_indices`, `processed_size_wh` and matching `timestamps_seconds`. |
| `inputs.npz` | `rgb[N,H,W,3]`, `frame_indices[N]` and `timestamps_seconds[N]` for the dense bundle reader. |
| `predictions.npz` | Camera-space `local_points[N,H,W,3]`, `points[N,H,W,3]` before `T`, `camera_poses[N,4,4]` with `T @ camera_poses[i] = c2w[i]`, matching `intrinsics[N,3,3]`, confidence logits `conf[N,H,W,1]` and boolean `non_edge[N,H,W]`. |

Valid depth needs finite points, positive camera Z and a finite positive confidence logit. Mark reliable interior pixels in `non_edge`. Leave missing measurements invalid.

### Existing RGB-D manifests

The public [run configuration](CONFIG.md) has no `provided_rgbd` switch. For the public pipeline, convert these captures to the bundle above. If you already use the internal readers, the two formats are distinct.

- **Capture manifest.** Use `schema_version: 1`, `reference_source: "provided_rgbd"`, `registration: "same_camera"` and `camera_convention` of `opencv_z_up` or `arkit`. Set `depth_encoding.unit` to `m` or `mm` and `depth_encoding.type` to `z` or `range`. Each frame carries `rgb`, `depth`, `rgb_size_wh`, `depth_size_wh`, `K_rgb`, `K_depth`, `c2w`, `source_frame` and increasing `timestamp_seconds`.
- **Dense bundle.** The internal reader also accepts `provided_reference.json` with artifact digests for `geometry.npz` (`valid` and `sensor_confidence` in place of logits), `inputs.npz`, `cameras.json`, `rgb_cameras.json` and `observations.json`.

## On-demand tools and libraries

A geometry agent might use a photo crop to generate a chair mesh with TRELLIS. An appearance agent might fill a gap in a wood texture with diffusion or look up a matching PBR material. Give each agent the relevant guide and let it call the tool when needed.

For example, this `plugin.json` exposes a local texture tool to Direct Appearance.

```json
{
  "schema_version": 1,
  "name": "textures",
  "version": "1.0",
  "runtime_key": "textures",
  "guides": {"appearance": "USAGE.md"},
  "tools": [
    {
      "name": "swatches",
      "description": "Find a matching finish in the local material library",
      "script": "scripts/swatches.py",
      "gpu": true
    }
  ]
}
```

Give each tool a nonempty name unique across enabled plugins, a description string and a relative script path. The optional `gpu` boolean describes the tool. In `USAGE.md`, show the agent how to invoke it, what it returns and where to save results.

### GPU tools

Keep the tool’s CUDA dependencies in its own virtual environment. For the example above, add a `textures` profile in `configs/runtime.local.json`.

```json
{
  "plugins": {
    "textures": {
      "python": "${TEXTURE_VENV}/bin/python",
      "checkpoint": "${MODEL_DIR}/textures.pt"
    }
  }
}
```

Launch `aha3d.gpu_run` with **host Python** and a fresh log path. Pass the tool’s interpreter and script after `--`. This example runs from `appearance/author/` with `TEXTURE_VENV` and `MY_PLUGINS` set in the shell.

```bash
python -m aha3d.gpu_run --context context.json --log work/swatches.log -- \
  "${TEXTURE_VENV}/bin/python" "${MY_PLUGINS}/textures/scripts/swatches.py"
```

Use the stage context (`reconstruction_context.json` for geometry, `minimum/context.json` or `appearance/author/context.json`). It must contain `runtime` and `gpu_lock`. The launcher reserves a configured GPU or reuses the one held by Direct Appearance when `gpu_lock` is `null`. It redirects caches and temporary files to `.plugin_cache/` beside the log. Normal child exit codes pass through unchanged. For signal termination, Python returns the negative signal number and `SystemExit` converts it to a process exit status. CPU-only runs cannot use this launcher.

### Working in Blender

- **Geometry.** Import a licensed local GLB with `bpy.ops.import_scene.gltf(filepath=str(path))`. Check dimensions, transforms and ownership. Attach intended meshes to the declared root, remove imported cameras and lights, and preserve calibration.
- **Direct Appearance.** Use only explicitly enabled local tools and catalogs. Transfer materials without adding objects. Preserve geometry, names, visibility, transforms, calibration and timing. Keep the session offline and exclude unrelated assets, prior reconstructions, evaluation data and camera-dependent tricks. Put scene-specific requests in `appearance.task_instructions`.

For appearance edits, capture `original = direct_joint_blender.geometry(scene, frames)` first. Pack textures with `image.pack()` or `bpy.ops.file.pack_all()`. Save a distinct `authored.blend`, reopen it and run `direct_joint_blender.verify(scene, frames, original)`.
