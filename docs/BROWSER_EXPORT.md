# Interactive Browser Export

AHA-3D can convert a saved Blender room scene into a self-contained interactive WebGL page (`demo.html`) with zero runtime CDN dependencies.

## Features

- **Photo-textured colour atlases (`albedo_bake.py`)** — Automatically bakes image-driven materials (camera projections, rectified swatches, planar atlases, emissive screens) onto world-scale UV atlases (up to 4096 px per atlas, embedded as sRGB JPEG) so complex Blender shader graphs display accurately in Three.js.
- **Optional baked lighting (`lighting_bake.py`)** — Bake Cycles scene lighting (`--bake-lighting`) or indirect daylight GI (`--bake-indirect`) into lightmap atlases.
- **Interactive scene controls** — Orbit and top-down plan views, roof/ceiling cutaway, click-to-select with fitted outlines, hold-to-lift furniture dragging with swept bounding-box collision limits, Escape cancellation, layout reset, cabinet/joint controls, and playback of any existing baked mesh animation.
- **Fixed architecture** — Walls, floors, ceilings, doors, windows, and structural roots stay locked in place while furniture remains interactive.
- **Automated Playwright QA** — Every export validates atlas decoding, camera framing, structure locking, and responsive mobile layout in headless Chromium before recording overall status `validated` in `run.json`. The generic QA report records `"passed": true` in `validation.json`.

## Prerequisites

Install the browser bundler and Playwright Chromium once from the repository root:

```bash
npm ci --prefix tools/roomkit_browser
(cd tools/roomkit_browser && npx playwright install chromium)
```

## Usage

### Via `aha3d export-browser`

```bash
scene=$(python -c 'import json; print(json.load(open("runs/my_room/appearance/materials_result.json"))["scene"])')
aha3d export-browser \
  --scene "$scene" \
  --out runs/my_room/browser_demo
```

For a reconstructed room, the `scene` field in `appearance/materials_result.json` gives the selected Blender file.

Common flags:

| Flag | Description |
| --- | --- |
| `--scene <path>` | Input `.blend` file (read-only; never overwritten). |
| `--out <dir>` | New output directory for exported assets and `demo.html`. |
| `--runtime <path>` | Runtime JSON profile providing the Blender binary. |
| `--bake-lighting` | Bake Cycles direct + indirect lighting into lightmap atlases. |
| `--bake-indirect` | Bake indirect daylight GI into lightmap atlases. |
| `--no-albedo-bake` | Disable colour atlas baking and export simplified solid base colours. |
| `--static` | Static showroom mode: mark all objects non-movable and disable joint controls; with `--bake-lighting`, omit the extra realtime contact-shadow overlay so baked Cycles shadows are not double-darkened; with `--bake-indirect`, include furniture meshes in the room indirect lightmap while keeping switchable lights live. |
| `--serve <path>` | Atomically mirror the validated `demo.html` to an existing web server path. |
| `--dry-run` | Print the resolved export command without running Blender or Node. |

### Automatically after `aha3d run`

Set `export_browser.enabled: true` in `run.json`, or pass `--export-browser` on the command line:

```bash
aha3d run --config runs/my_room/run.json --stage all --export-browser
```

### Direct script invocation

`aha3d export-browser` wraps `tools/roomkit_browser/demo.py`, which can also be called directly:

```bash
scene=$(python -c 'import json; print(json.load(open("runs/my_room/appearance/materials_result.json"))["scene"])')
python3 tools/roomkit_browser/demo.py \
  --source "$scene" \
  --out runs/my_room/browser_demo \
  --blender blender
```

Set `ROOMKIT_BAKE_DEVICE=CUDA` or `OPTIX` to accelerate Cycles atlas baking on a GPU.

## Output Artifacts & Local Preview

A completed export directory contains:

- `demo.html` — Self-contained interactive viewer (bundles JS, geometry, and compressed atlases via `build.mjs`)
- `scene.json`, `discovery.json`, `albedo-bake.json` — Exported scene graph and baking reports
- `validation.json`, `pipeline.log` — Playwright QA verification report and execution logs
- Orbit, plan, and mobile QA screenshots

`tools/roomkit_browser/pack_artifact.py` packages the validated offline/streaming export as a multipart artifact, including animated mesh segments and texture atlases. Run `python tools/roomkit_browser/pack_artifact.py EXPORT_DIR OUT_DIR "Room title"` and serve the resulting directory together.

Serve locally and open in a modern WebGL browser:

```bash
python3 -m http.server 8766 --bind 127.0.0.1 --directory runs/my_room/browser_demo
# Open http://127.0.0.1:8766/demo.html
```
