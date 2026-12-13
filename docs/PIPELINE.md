# Pipeline Architecture

AHA-3D reconstructs editable Blender rooms from video or multi-view photos across four stages orchestrated by `aha3d.video_input.fixed_pipeline` and the `aha3d` CLI.

```text
Video / Photos
  │
  ▼
[1. Prep]        tools/pi3x/reconstruct.py (aha3d prep)
  │              -> frames, calibrated cameras.json, reference_samples.npz
  ▼
[2. Geometry]    src/aha3d/video_input/agent_geometry.py
  │              -> room shell -> initial layout -> geometry refinement (G1..GN)
  │              -> geometry/geometry_result.json + scene.blend
  ▼
[3. Appearance]  src/aha3d/video_input/compact_materials.py + src/aha3d/appearance/
  │              -> window screens -> lighting fit -> inline materials and source-photo textures
  │              -> appearance/materials_result.json with the selected scene.blend path
  ▼
[4. Browser]     tools/roomkit_browser/demo.py (aha3d export-browser)
                 -> albedo/lighting atlases + WebGL scene -> standalone demo.html
```

## Stage 1: Prep (`tools/pi3x/reconstruct.py`)

`aha3d prep` invokes `tools/pi3x/reconstruct.py` in the configured Pi3X environment:

- Samples a video at 32 or 64 frames (or processes a single photograph) with a bounded processed pixel budget (`--pixel-limit`).
- Predicts per-frame camera intrinsics/extrinsics (`cameras.json`), confidence-filtered reference point clouds (`reference_samples.npz`), and metadata (`inputs.json`).
- Outputs are treated strictly as read-only reference geometry; the authored Blender room is constructed cleanly in Stage 2.

## Stage 2: Geometry (`src/aha3d/video_input/agent_geometry.py`)

Geometry reconstruction builds an editable, semantically grouped Blender room aligned to the recovered source cameras:

1. **Source Inventory & Optional Room Shell Stage** (`source_inventory.py`, `shell_fit.py`, `geometry_support/structure.py`):
   - Defaults to `gpt-6.2-sol` (`geometry.shell_stage.model`) to build a thorough initial source-object inventory and fit the room shell.
   - Controlled by `geometry.object_coverage`: `all` (**default**, includes all visible tabletop/shelf/wall/floor small objects) or `main` (major/obvious furniture and structure only).
   - **Optional Room Shell (`geometry.shell_stage.enabled`, default `true`)**: enabled by default (with Pi3X `reference_samples.npz`) to fit and lock structural room surfaces (walls, floors, ceilings, columns, openings) against multi-view depth and camera clearance checks before furniture authoring. Set `enabled: false` to skip the separate shell stage and author the room directly.
2. **Geometry Refinement: Parallel and Single-Agent Modes** (`agent_geometry.py`, `coverage_dispatch.py`, `coverage_queue.py`, `coverage_merge_blender.py`):
   - **Single-agent (`coverage_mode: "agent"`)**: a single geometry controller (`gpt-6.2-astra` by default) refines the scene across `max_refinement_rounds` episodes.
   - **Default (`coverage_mode: "parallel"`, one refinement round)**: partitions remaining roots into balanced groups of `<=30` roots refined concurrently by scoped worker conversations and deterministically merged by root (`coverage_merge_blender.py`), with selective `G2+` reopening of severe/deferred contacts. Because parallel mode spawns multiple worker conversations per round, it is **significantly more expensive** in API tokens — **`gpt-6.2-sol` is strongly recommended** when using `parallel`.
   - Each revision is verified for structural ownership, placement/contact stability (`placement_check.py`), and source alignment before selection.
3. **Built-in Verification & Query Helpers** (`tools/reconstruction_scripts/`):
   - Shared helper scripts discovered and executed by geometry agents without rewriting boilerplate:
     - `preview_compare.py` — renders matched source-vs-render comparisons for target roots and slots.
     - `contact_report.py` — computes support gaps, penetrations, and clearance metrics.
     - `scene_query.py` and `json_query.py` — structured inspection of Blender objects and JSON receipts.

### Reuse a reconstruction helper

```sh
PYTHONPATH=src python -m aha3d.video_input.reconstruction_scripts list --query "native crop"
```

Try a new spec first. To improve a shared helper, edit a task-owned copy named
`NAME.py` and run it with `--share "purpose and improvement"`. Only the executed
file is registered. Concurrent shares of identical source in the same runtime
reuse one entry. Built-in names are reserved.

Call `$aha3d-curate-scripts` to select one implementation per capability.
The skill writes a local `families.json` mapping each capability to a single
`name/version`. Discovery searches only these selections and built-ins.
`list --all` removes the result limit and includes observed spec keys.
A new share stays available by path for evaluation until selected. Before
the first curation, discovery uses the latest version of each name.

## Stage 3: Appearance (`src/aha3d/video_input/compact_materials.py`, `src/aha3d/appearance/`)

Appearance reconstruction takes the finalized geometry `.blend` and fits physically plausible materials and illumination while preserving scene geometry and camera calibration:

- **Compact Multi-View Material Controller** (`compact_materials.py`, `fixed_appearance.py`): builds bounded per-root appearance context and dispatches lighting and material passes across calibrated keyframes.
- Inline procedural shaders use measured floor direction and plank spacing when available. Texture keyframes rank visible 3D surface area, weighted by pixel support and view quality.
- **Photo-Texturing & Rectification** (`src/aha3d/appearance/source_texture.py`, `texture_completion.py`, `tile_frame.py`, `texture_guards.py`):
  - Projects calibrated camera crops, rectifies oblique planar patches (`box_repeat`), builds seamless tiles with edge-margin erosion, and completes occluded planar regions while preserving observed pixels.
- **Brightness Fit & De-lighting Gate** (`src/aha3d/workflow/appearance_fit.py`, `src/aha3d/appearance/delight.py`):
  - Uses gated de-lighting on source swatches and damped RGB albedo gains on eligible materials. The joint stage refits light intensities on the textured scene, reviews gains per root, then fits color temperature per light group.
- **SAM3 Object Measurement & Masks** (`object_context.py`, `geometry_review.py`, `engine/object_masks.py`, `geometry_support/structure_patches.py`):
  - Uses SAM3 by default to segment target objects in source views for agent measurement/alignment and to extract structural wall/floor/ceiling patches during optional shell fitting.
- **Window Screens** (`src/aha3d/video_input/window_screens.py`, `window_glass_sam3.py`):
  - Before fitting lighting, uses SAM3 glazing masks to install clean exterior window screens showing the photographed outdoor view through window panes.
- **GPU Execution & Denoising** (`src/aha3d/blender/gpu_execution.py`, `src/aha3d/workbench_runtime.py`):
  - Runs Cycles on the configured CUDA/OptiX GPU with GPU denoising (`OPENIMAGEDENOISE` / `OPTIX`) while leaving the saved scene's original device metadata untouched.
- **Run time** (results are unchanged by each of these):
  - Several keyframe views of one candidate render in one Blender process (`video_input/batch_views_blender.py`); Blender jobs hold the GPU lock only while rendering (`runtime.gpu_job_places`).
  - While the agent decides, keyframe views that the next step needs are rendered ahead (`video_input/prefetch.py`); the main flow adopts them instead of rendering again.
  - The controller's concurrent work (that prefetch, texture lanes, keyframe views, scorer processes) runs on one asyncio job loop (`src/aha3d/jobs.py`); blocking Blender and scorer steps run in its daemon worker threads.
  - Texture proposals are written as files in each decision's work directory and checked by a self-check command before submission (`video_input/appearance_decisions.py`, `proposal_check.py`); a correction re-applies only the roots it names.
  - Texture keyframe groups apply in two Blender processes each and pack the candidate scene once (`video_input/texture_apply_blender.py`); per-view inventories store their scene-wide parts once (`appearance/inventory_store.py`).
  - Crop scoring prepares crops in worker threads and makes the model calls in region order.
  - With several GPUs in `runtime.gpus`, concurrent Blender jobs render on different devices and a large compare is scored by one scorer process per GPU.
  - The keyframe groups of a texture apply gate de-lighting against the stage input, so groups that change different surface roots apply at the same time in lanes and are merged per root (`video_input/appearance.py` `group_lanes`, `merge_groups`); a gated group waits only for the stage input's render of its own keyframe, started while its lane's previous group runs. Groups run one by one when the lanes would save nothing or the preflight cannot tell which roots an operation changes.
  - A compare renders the lighting views whole; at its other keyframes a candidate no step has rendered whole gets only what the view's plan needs (`video_input/appearance.py` `region_plan`, `small_frame`, `render_regions`; `video_input/regions_blender.py`): big roots in one 1080p frame of the view, scored in their own packet against the photo resized to it (the same frame for every option), the other planned roots in regions of the full raster. Their scores are on that frame's scale and region pixels differ from whole-frame ones at render-noise level.

## Stage 4: Browser Export (`tools/roomkit_browser/`)

`aha3d export-browser` converts the reconstructed `.blend` scene into a portable, zero-CDN interactive web application:

- Bakes image-driven material graphs (including camera projections and photo swatches) into sRGB colour atlases (`albedo_bake.py`).
- Optionally bakes direct/indirect Cycles scene lighting into lightmap atlases (`lighting_bake.py`, `lightmap_uv.py`).
- Exports evaluated meshes, semantic groups, movement limits, and camera presets, bundles them into `demo.html` with `build.mjs`, and validates the viewer in headless Chromium via Playwright.

See [docs/BROWSER_EXPORT.md](BROWSER_EXPORT.md) for usage and options.
