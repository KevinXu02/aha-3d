# Pipeline Architecture

AHA-3D reconstructs editable Blender rooms from video or multi-view photos across four stages orchestrated by `aha3d.video_input.fixed_pipeline` and the `aha3d` CLI.

```text
Video / Photos
  │
  ▼
[1. Prep]        aha3d prep (tools/pi3x/reconstruct.py, diagnostics.py, partition.py)
  │              -> SSIM frame selection -> observations.json, cameras.json, reference_samples.npz
  │              -> diagnostics.json + diagnostics_bev.png (+ on_anomaly 1-pass repair)
  │              -> (--multi-room: house_manifest.json -> rooms/<room_id>/run.json)
  ▼
[2. Geometry]    src/aha3d/video_input/agent_geometry.py
  │              -> room shell -> initial layout -> geometry refinement (G1..GN)
  │              -> geometry/geometry_result.json + scene.blend
  ▼
[3. Appearance]  src/aha3d/video_input/direct_appearance.py
  │              -> author materials and lights -> check packed scene -> optional selective fit
  │              -> appearance/materials_result.json with the selected Blender path
  ▼
[4. Browser]     tools/roomkit_browser/demo.py (aha3d export-browser)
                 -> albedo/lighting atlases + WebGL scene -> standalone demo.html
```

## Stage 1: Prep (`tools/pi3x/reconstruct.py`)

`aha3d prep` runs native hybrid Pi3X preparation in the configured Pi3X environment:

- **Unified `--source <video | image | directory>`**: accepts a video file, a single photograph, or a directory of images (`--video` and `--image` remain accepted) with a bounded processed pixel budget (`--pixel-limit`).
- **Adaptive frame selection (`--num-frames auto|N`)**: removes the old 32/64 cap and defaults to `auto` using built-in 32×32 patch-SSIM selection (`tools/pi3x/selection.py`, VRAM-aware cap in `auto` mode; or pass any integer `N >= 2` or explicit `--frame-indices`).
- **Calibrated bundle outputs**: predicts per-frame camera intrinsics/extrinsics (`cameras.json`), confidence-filtered reference point clouds (`reference_samples.npz`), and metadata (`inputs.json`). Image directories also emit native `observations.json`, which `input.pi3x` resolves automatically when `input.frames` is omitted.
- **Automatic post-diagnostics & `on_anomaly` 1-pass repair**: `tools/pi3x/diagnostics.py` writes `diagnostics.json` and a 3-panel bird's-eye/elevation plot (`diagnostics_bev.png`). When `needs_review` is true, `src/aha3d/video_input/prep.py` escalates once to a Codex repair pass (`gpt-6.3-astra`) that inspects `diagnostics_bev.png`, archives attempt 1, repairs floor alignment or bad frames, and re-runs diagnostics (restoring attempt 1 if repair fails).
- **Multi-room partitioning (`--multi-room`)**: `aha3d prep --source house/ --out data/house --multi-room` (`src/aha3d/video_input/partition.py`) renders numbered contact sheets for a Master GPT-6.3 Agent, splits multi-room captures (merging non-contiguous revisits) into `house_manifest.json` (`room_frames`, `bridge_frames`, `detail_frames`, `rejected_frames`), runs per-room Pi3X + post-diagnostics, and emits standard single-room `rooms/<room_id>/run.json` files ready for `aha3d run`.
- Outputs are treated strictly as read-only reference geometry; the authored Blender room is constructed cleanly in Stage 2.

## Stage 2: Geometry (`src/aha3d/video_input/agent_geometry.py`)

Geometry reconstruction builds an editable, semantically grouped Blender room aligned to the recovered source cameras:

1. **Source Inventory & Optional Room Shell Stage** (`source_inventory.py`, `shell_fit.py`, `geometry_support/structure.py`):
   - Defaults to `gpt-6.3-astra` (`geometry.shell_stage.model`) to build a thorough initial source-object inventory and fit the room shell.
   - Controlled by `geometry.object_coverage`: `all` (**default**, includes all visible tabletop/shelf/wall/floor small objects) or `main` (major/obvious furniture and structure only).
   - **Optional Room Shell (`geometry.shell_stage.enabled`, default `true`)**: enabled by default (with Pi3X `reference_samples.npz`) to fit and lock structural room surfaces (walls, floors, ceilings, columns, openings) against multi-view depth and camera clearance checks before furniture authoring. Set `enabled: false` to skip the separate shell stage and author the room directly.
2. **Geometry Refinement: Parallel and Single-Agent Modes** (`agent_geometry.py`, `coverage_dispatch.py`, `coverage_queue.py`, `coverage_merge_blender.py`):
   - **Single-agent (`coverage_mode: "agent"`)**: a single geometry controller (`gpt-6.3-astra` by default) refines the scene across `max_refinement_rounds` episodes.
   - **Default (`coverage_mode: "parallel"`, one refinement round)**: zone workers (`gpt-6.3-astra` by default) refine the same verified parent concurrently, up to `geometry.parallel_workers` (default 6). The controller merges edits by root (`coverage_merge_blender.py`). Because parallel mode spawns multiple worker conversations per round, it uses more API tokens than single-agent mode or Minimum Mode.
   - From Round 2 onward, both modes reopen the full scene for re-audit, including previously accepted roots. Each round has [separate mandatory reviews](CONFIG.md#geometry) for unresolved issues, contacts and depth evidence. The final round must clear the queue.
   - Each revision is verified for structural ownership, placement/contact stability (`placement_check.py`), and source alignment before selection.
   - Static `inspect_xray`, room `compare_depth` without slots, and targeted `diagnose` share [Review](minimum_tools/inspection_and_verification.md). Triggered geometry defaults to V5b X-rays and signed depth (**+ farther / − nearer**). Use exact object IDs or a world-space `bbox` for local context. Workers can run `inspect_bounds`, `inspect_objects`, `measure_depth`, `suggest_fit`, `check_contacts` and `compare_candidate`. Fit suggestions are read-only.
   - Request `rgb` for matched appearance and omission checks. Explicit depth slots retain formal exclusions and routing. Request `visual:true` for panels. Finish needs every source/neutral Workbench pair from each cited receipt for the selected candidate. Ask for up to 12 slots per receipt.
   - Each automatic evidence page fits up to 12 images, 9 MP and 3.5 MB of encoded files. Use `aha3d.engine.evidence.display` and `pages` for custom crops. Read originals and exact cameras from `source_views.json`.
3. **Built-in Verification & Query Helpers** (`tools/reconstruction_scripts/`):
   - See the [helper catalog](minimum_tools/INDEX.md). Geometry sessions use their supplied `reconstruction_context.json`. Direct appearance uses `context.json` in the author directory.
   - Inside `build(ctx)`, use `place_on_support` for world-Z placement, `flush_to_wall` for wall mounts and `pillow_craft` or `cloth_drape` after building supports.
   - Shared inspection scripts include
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

## Stage 3: Direct appearance

The pipeline checks the selected geometry and its input binding before starting `agent_direct`. For an appearance-only run, supply a calibrated `input.source_scene` with its matching observations or reuse saved geometry in the same bound run.

1. **Author the scene.** `video_input/direct_appearance.py` starts one Codex session with the native photos and calibrated cameras. The author edits materials, UVs, lighting and color management, handles windows, and reviews paired renders. The packed file is saved to `appearance/author/authored.blend`. The host records the author receipt and usage in `appearance/author.json`.
2. **Verify the saved file.** `video_input/direct_joint_blender.py` reopens both scenes and compares non-light objects, evaluated geometry, camera keys, resolution and timing. It checks for unpacked images and linked libraries.
3. **Optionally fit and select.** The default keeps the authored file. With `joint_fit: "selective"`, the host fits lighting and material changes, reserving every third sampled view for validation. It keeps a change only if mean absolute RGB error falls on those views. With fewer than three views it keeps the authored scene.
4. **Read the result.** `appearance/review_result.json` records the checks and selection. The `scene` field in `appearance/materials_result.json` points to the file used for browser export. Reopening a completed run verifies the saved file metadata.

See [appearance settings](CONFIG.md#appearance) and [Minimum Mode tools](minimum_tools/appearance_and_scoring.md) for de-lighting, window screens, selective fitting and optional CLIP and LPIPS scoring.

## Stage 4: Browser Export (`tools/roomkit_browser/`)

`aha3d export-browser` converts the reconstructed `.blend` scene into a portable, zero-CDN interactive web application:

- Bakes image-driven material graphs (including camera projections and photo swatches) into sRGB colour atlases (`albedo_bake.py`).
- Optionally bakes direct/indirect Cycles scene lighting into lightmap atlases (`lighting_bake.py`, `lightmap_uv.py`).
- Exports evaluated meshes, semantic groups, movement limits, and camera presets, bundles them into `demo.html` with `build.mjs`, and validates the viewer in headless Chromium via Playwright.

See [docs/BROWSER_EXPORT.md](BROWSER_EXPORT.md) for usage and options.
