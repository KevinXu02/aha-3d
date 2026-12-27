# Pipeline Architecture

The [single-room Quickstart](https://github.com/KevinXu02/aha-3d/blob/1.1/README.md) prepares observations, reconstructs geometry and authors appearance. Browser export is optional. [Minimum Mode](CONFIG.md#minimum-mode) uses the same calibrated inputs in a separate workflow.

## Stage 1: Prep (`tools/pi3x/reconstruct.py`)

For raw media, `aha3d prep` runs Pi3X on a video, photo or image directory. See [prep options](CONFIG.md#aha3d-prep) for frame selection and pixel limits. Each bundle contains camera calibration (`cameras.json`), reference points (`reference_samples.npz`) and source metadata (`inputs.json`). Image directories also produce a native `observations.json`. Keep the original media available for frame extraction. Treat prepared bundles as read-only during reconstruction.

### Diagnostics and repair

Read `diagnostics.json` and the bundle’s `prep_result.json`. The latter records `initial_diagnostics`, final `diagnostics` and `repair.status`. Plot generation can fail with a `bev_plot_warning`, leaving `diagnostics_bev.png` unavailable.

When `needs_review` is true, prep can invoke the [selected agent](HARNESSES.md) once to inspect anomalies, correct floor alignment or remove outlier frames and repeat diagnostics. Prep saves the first attempt before repair and restores a previously valid original if the repair fails or fails basic bundle validation (`restored_original`). Basic bundle validation checks file presence, nonempty reference data and JSON object types; it does not establish calibration correctness or NPZ integrity. If the agent executable is absent from `PATH`, prep warns, keeps the initial bundle and records `skipped`. Check the final anomalies even when prep succeeds.

### Multi-room preparation

> **Execution access.** Agents can run local commands during preparation and reconstruction. Native Codex uses `--sandbox danger-full-access`. ACP permissions depend on the agent and task. The working directory does not confine filesystem access. Use only trusted agents, inputs and repositories.

Start from a video or image directory and a fresh house output path.

```bash
aha3d prep --source data/house.mp4 --out data/house --multi-room
```

1. For video, partitioning samples up to **300 frames** across the capture. The selected agent reviews numbered contact sheets and groups revisits in `house_manifest.json`.
2. Prep takes per-room candidates only from `room_frames`. Each room needs at least two indices. `bridge_frames`, `detail_frames` and `rejected_frames` are separate annotations. Prep writes `rooms/<room_id>/selection_master.json` and prepares the room’s `pi3x/` bundle.
3. A retry can reuse a validated manifest and existing room bundles that pass basic bundle validation, skipping Pi3X and repair for those bundles. This check does not compare changed inputs or settings or establish calibration correctness. Use a fresh house directory after any change.
4. Inspect the **`failed_rooms` list in `multi_room_result.json`** and each room’s status. The command can succeed when only some rooms prepared successfully. If every room fails, it reports an error. For each successful room, use its own `rooms/<room_id>/run.json` for `check-config`, `run --dry-run` and `run`.

## Stage 2: Geometry (`src/aha3d/video_input/agent_geometry.py`)

Geometry builds an editable room aligned to the source cameras. Inventory and modeling agents are instructed to stop at the target room’s shell and the planes of doorways, archways and windows. Openings, frames, glazing and room-side fixtures belong to the room. Adjoining rooms and outdoors are excluded unless explicitly requested. This guidance does not enforce geometric clipping.

### Inventory and optional room shell

`geometry.object_coverage` defaults to `all`, including small objects on tables, shelves, walls and floors. Choose `main` for room structure, major furniture and appliances. Inventory and shell fitting use `geometry.shell_stage.model`.

By default, the shell stage uses reference points and camera clearance checks to fit and lock walls, floors, ceilings, columns and openings before furniture authoring. Set `geometry.shell_stage.enabled` to false to author the room directly.

### Refinement and selection

In [parallel mode](CONFIG.md#geometry) the controller can handle a single group directly or assign zones to workers. Workers refine the same verified parent concurrently and the controller merges edits by root. Each worker makes its own model calls. In `agent` mode one controller handles all groups.

Each revision is checked for structural ownership, placement, contact stability and source alignment. From round two onward, both modes reopen the full scene, including previously accepted roots, and require reviews for unresolved issues, contacts and depth evidence. The final round must clear the queue. Material feedback uses the remaining refinement budget. A deadline, budget limit or explicit stop can end a run early.

Read `geometry/geometry_result.json` for the selected scene. `completed_G` records coverage and render review. Check `quality_status` and `unresolved_quality_findings` separately for open issues. Formal acceptance remains pending. A partial result goes to `geometry/geometry_partial.json`.

### Inspection and modeling tools

Use the [helper catalog](minimum_tools/INDEX.md) with the supplied `reconstruction_context.json` for geometry or `context.json` in the Direct Appearance author directory.

- Static `inspect_xray`, room `compare_depth` without slots and targeted `diagnose` share the [Review helper](minimum_tools/inspection_and_verification.md). Geometry uses V5b X-rays and signed optical depth by default. Positive values mean farther and negative values mean nearer. Use exact object IDs or a world-space `bbox`. Workers can run `inspect_bounds`, `inspect_objects`, `measure_depth`, `suggest_fit`, `check_contacts` and `compare_candidate`. Fit suggestions are read-only.
- Request `rgb` to check appearance and omissions, and `visual:true` for panels. Explicit depth slots retain formal exclusions and routing. Finish requires every source and neutral Workbench pair from each cited receipt for the selected candidate. Request up to 12 slots per receipt.
- Default single-view reference renders cap the short side at 720 pixels. Calibration and source coordinates use native dimensions. Read originals and exact cameras from `source_views.json`. Use `aha3d.engine.evidence.display` and `pages` for custom crops. Automatic pages fit up to 12 images, 9 MP and 3.5 MB.
- Inside `build(ctx)`, use `place_on_support` for world-Z placement, `flush_to_wall` for wall mounts and `pillow_craft` or `cloth_drape` after building supports. Use `preview_compare.py` for matched views, `contact_report.py` for gaps and penetrations, and `scene_query.py` or `json_query.py` for structured inspection.

### Reuse a reconstruction helper

The shared library defaults to `runs/_tools/reconstruction-scripts/library`. Set `AHA3D_SCRIPT_LIBRARY` to an absolute path to reuse it across worktrees.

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

1. **Author the scene.** `video_input/direct_appearance.py` starts one agent session with the native photos and calibrated cameras. The author edits materials, UVs, lighting and color management, handles windows, and reviews paired renders. The author inspects shared helpers before use and keeps the library read-only. The packed file is saved to `appearance/author/authored.blend`. The host records the author receipt and usage in `appearance/author.json`. Read `appearance/report.md` for limitations.
2. **Verify the saved file.** `video_input/direct_joint_blender.py` reopens both scenes and compares non-light objects, evaluated geometry, camera keys, resolution and timing. It checks for unpacked images and linked libraries.
3. **Optionally fit and select.** The default keeps the authored file. With `joint_fit: "selective"`, the host fits lighting and material changes, reserving every third sampled view for validation. It keeps a change only if mean absolute RGB error falls on those views. With fewer than three views it keeps the authored scene.
4. **Read the result.** `appearance/review_result.json` records the checks and selection. The `scene` field in `appearance/materials_result.json` points to the file used for browser export. Reopening a completed run verifies the saved file metadata.

See [appearance settings](CONFIG.md#appearance) and [Minimum Mode tools](minimum_tools/appearance_and_scoring.md) for de-lighting, window screens, selective fitting and optional CLIP and LPIPS scoring.

## Stage 4: Browser Export (`tools/roomkit_browser/`)

[Browser Export](BROWSER_EXPORT.md) bakes color and optional lighting atlases, exports evaluated meshes, groups, movement limits and camera presets, and packages a standalone `demo.html`. Review the exported views after automated browser checks.
