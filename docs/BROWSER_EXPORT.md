# Interactive Browser Export

## Browser Export vs Real-Time Showcase

| | Browser Export | Real-Time Showcase |
| --- | --- | --- |
| Use it for | Inspecting rooms and rearranging furniture | Walking through rooms in first person with interactive objects, lighting and spatial audio |
| Start with | [`aha3d export-browser`](#usage) | [`aha3d-realtime-showcase` skill](https://github.com/KevinXu02/aha-3d/blob/1.1/.agents/skills/aha3d-realtime-showcase/SKILL.md) |
| Deliverable | Standalone WebGL2 `demo.html` with no runtime CDN dependencies | WebGL2 site served over HTTP and a packaged archive |
| Setup | Blender, Node.js 20+ and Playwright Chromium | Node.js 24, Python and separate Blender baking dependencies |
| Checks | Automated browser checks and manual visual review | Static budget audit and optional browser regression |

Even a silent showcase needs `media/` and `licenses.txt` for assembly. The budget audit expects `audio.clips` and a two-value `irSends` array per room.

## Browser Export features

- **Photo-textured colour atlases (`albedo_bake.py`)** — Automatically bakes image-driven materials (camera projections, rectified swatches, planar atlases, emissive screens) onto world-scale UV atlases (up to 4096 px per atlas, embedded as sRGB JPEG) so complex Blender shader graphs display accurately in Three.js.
- **Optional baked lighting (`lighting_bake.py`)** — Bake Cycles scene lighting (`--bake-lighting`) or indirect daylight GI (`--bake-indirect`) into lightmap atlases.
- **Interactive scene controls** — Orbit and top-down plan views, roof/ceiling cutaway, click-to-select with fitted outlines, hold-to-lift furniture dragging with swept bounding-box collision limits, Escape cancellation, layout reset, cabinet/joint controls, and playback of any existing baked mesh animation.
- **Fixed architecture** — Walls, floors, ceilings, doors, windows, and structural roots stay locked in place while furniture remains interactive.

## Prerequisites

With [Blender and Node.js 20+](SETUP.md#prerequisites) installed, run these commands once from the repository root.

```bash
npm ci --prefix tools/roomkit_browser
(cd tools/roomkit_browser && npx playwright install chromium)
```

## Usage

For the [Quickstart](https://github.com/KevinXu02/aha-3d/blob/1.1/README.md#manual-quickstart-cli) room, read the selected Blender scene from the appearance result and choose a new output directory.

```bash
scene=$(python -c 'import json; print(json.load(open("runs/my_room/appearance/materials_result.json"))["scene"])')
aha3d export-browser \
  --scene "$scene" \
  --out runs/my_room/browser_demo
```

For any other saved room, pass its `.blend` path directly to `--scene`. To export automatically after reconstruction, set `export_browser.enabled` to `true` in the scene config or include `--export-browser` in both the preview and run.

| Flag | Description |
| --- | --- |
| `--scene <path>` | Read-only input `.blend` file. |
| `--out <dir>` | New output directory for exported assets and `demo.html`. |
| `--runtime <path>` | Runtime JSON profile providing the Blender binary. |
| `--bake-lighting` | Bake Cycles direct + indirect lighting into lightmap atlases. |
| `--bake-indirect` | Bake indirect daylight GI into lightmap atlases. |
| `--no-albedo-bake` | Disable colour atlas baking and export simplified solid base colours. |
| `--static` | Lock all objects and disable joints. With `--bake-lighting`, suppress the extra contact-shadow overlay. With `--bake-indirect`, include furniture in the indirect lightmap and keep switchable lights live. |
| `--serve <path>` | Copy the validated `demo.html` to the specified file, atomically replacing it if it exists. |
| `--dry-run` | Print the resolved export command without running Blender or Node. |

The CLI wraps `tools/roomkit_browser/demo.py`. See the [direct script example](https://github.com/KevinXu02/aha-3d/blob/1.1/tools/roomkit_browser/README.md#setup-and-conversion) for its arguments. Set `ROOMKIT_BAKE_DEVICE=CUDA` or `OPTIX` for GPU baking.

## Check the export

The standard export runs `qa-lighting.mjs`, `qa-generic.mjs`, `qa-scene-graph.mjs` and `qa-streaming.mjs` in headless Chromium. It runs `qa-albedo.mjs` only when `scene.json` contains `albedo_atlases`. The generic check exercises discovered joints, available animation and mobile page width. Its `validation.json` records `"passed": true` on success. Check the export directory’s `run.json` for overall status `validated` and `pipeline.log` for errors.

**Automated checks do not establish visual framing.** Inspect `orbit.png`, `plan.png` and `mobile.png` for cropped rooms, occlusion and texture issues. Check structural locking separately in the viewer.

## Output artifacts and local preview

Open `demo.html` for the standalone viewer. The directory also contains the scene graph (`scene.json`), discovery metadata (`discovery.json`) and, when baked, the color atlas report (`albedo-bake.json`).

`tools/roomkit_browser/pack_artifact.py` packages the validated offline/streaming export as a multipart artifact, including animated mesh segments and texture atlases. Run `python tools/roomkit_browser/pack_artifact.py EXPORT_DIR OUT_DIR "Room title"` and serve the resulting directory together.

For local preview, run the server and open the address below in a WebGL2 browser.

```bash
python3 -m http.server 8766 --bind 127.0.0.1 --directory runs/my_room/browser_demo
# Open http://127.0.0.1:8766/demo.html
```
