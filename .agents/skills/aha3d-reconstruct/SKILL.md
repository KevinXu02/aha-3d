---
name: aha3d-reconstruct
description: End-to-end user guide for coding agents to install AHA-3D, interactively configure runtime/run JSON profiles, explain optional room shell and experimental parallel mode costs, validate inputs, and run reconstruction plus optional browser export.
---

# AHA-3D Setup & Reconstruction Skill

Use this skill whenever a user wants to set up AHA-3D on their machine or reconstruct a room directly from a video, photos, prepared Pi3X bundle, or existing `.blend` scene.

Your job is to **handle installation, configuration, validation, and execution on the user's behalf**, asking only for decisions that cannot be auto-detected.

Preserve source media, prepared bundles and saved `.blend` files. Use fresh output directories and never overwrite existing outputs.

## Step 1: Check the environment and machine profile

1. Verify Python 3.11+ and `aha3d --help`. If needed, offer to run `pip install -e ".[pipeline]"`. For optional CLIP and LPIPS, see [scoring setup](../../../docs/SETUP.md#optional-scoring).
2. Check `configs/runtime.local.json` (git-ignored). If missing or incomplete, detect `blender`, `nvidia-smi`, the selected agent and `node`. Ask only for missing paths and choices.
   - Locate Blender 5.x, the CUDA GPU index (default 0) and the authenticated [agent harness](../../../docs/HARNESSES.md). Use the native Codex CLI by default. If any role uses ACP, install `pip install -e ".[pipeline,acp]"` and its adapter. Respect explicit `--harness` or `--native` choices throughout preparation, validation, preview and execution.
   - For raw video, photos or image directories, collect Pi3X `python`, `repo` and `checkpoint`.
   - Configure SAM3 `python` and `checkpoint` for shell patches, geometry measurements or optional Minimum Mode object and window masks. Appearance alone needs no SAM3.
   - For browser export, ensure the [Node dependencies and Playwright Chromium](../../../docs/BROWSER_EXPORT.md#prerequisites) are installed.
3. Only for a missing profile, run [`aha3d init --non-interactive`](../../../docs/SETUP.md#machine-profile) with the detected paths and GPU. Omit unused Pi3X or SAM3 flags. For an incomplete profile, fill in missing fields in place. Preserve existing `gpus`, `service_tier`, `appearance_metrics`, `plugins` and other settings. Avoid `--force` because it overwrites existing settings and any requested scaffold.

## Step 2: Confirm scene choices and write `run.json`

Confirm unresolved choices with the user and explain the defaults and costs.

- **Input.** For raw media, prepare a new Pi3X bundle before validation. For an existing `input.pi3x` with no `input.video`, null `input.frames` prefers `observations.json`, then extracts indexed frames from the recorded source. Alternatively supply an `input.frames` manifest and `input.cameras`. Appearance alone needs a calibrated `input.source_scene` with its source camera and matching observations, or saved geometry from the same bound run. Browser export alone can use a saved `.blend`.
- **Stages.** Use `--stage geometry`, `--stage appearance`, `--stage all` or `--stage minimum`. `aha3d prep` and `aha3d export-browser` are separate commands.
- **Optional shell.** `geometry.shell_stage.enabled` defaults to true. It fits and locks walls, floor and ceiling before furniture authoring and requires reference points such as Pi3X `reference_samples.npz`. Set it to false to skip the separate shell stage and author the room directly.
- **Coverage and cost.** `geometry.object_coverage` defaults to `all`, including small items on tables, shelves, walls and floors in the target room. Offer `main` for structure and major furniture. Explain the high potential API cost of experimental parallel mode, even at the default of one refinement round (`coverage_mode: "parallel"`, `max_refinement_rounds: 1`). Offer `coverage_mode: "agent"` for one controller.
- **Models and appearance.** Codex defaults to `gpt-6.3-astra`. Other agents can use their own model defaults. Direct appearance uses one high-effort `agent_direct` Blender session for materials, textures and lighting, six review views and `joint_fit: "off"` to keep the authored scene. Selective fitting uses separate fitting and validation views.

Confirm the output directory (default `runs/<scene_name>`). Start `runs/<scene_name>/run.json` from [configs/run.example.json](../../../configs/run.example.json) or, for `"joint_fit": "selective"`, [configs/run.gpt-6.3-astra.example.json](../../../configs/run.gpt-6.3-astra.example.json). Set the scene name, paths and runtime. Specify only user-requested overrides. Preserve existing scene settings when updating a profile.

## Step 3: Validate, preview and run

> **Execution access.** Before running `aha3d prep` or `aha3d run`, explain that agents can run local commands, ACP permissions vary by agent and task, and native Codex uses `--sandbox danger-full-access`. The working directory does not confine access. Use only trusted agents, inputs and repositories.

1. For raw media only, run prep first. The following example uses a fresh bundle path.

   ```bash
   aha3d prep --source data/my_room.mp4 --out data/my_room/pi3x --runtime configs/runtime.local.json
   ```

2. Validate the configuration and executables. Resolve errors and review warnings, including parallel mode cost, with the user before proceeding.

   ```bash
   aha3d check-config --config runs/my_room/run.json
   ```

3. Preview the compiled plan and inspect it before launching. Use the same stage and runtime for validation, preview and execution. Repeat any requested run overrides in preview and execution, including `--model`, `--rounds`, `--coverage-mode` and `--export-browser`.

   ```bash
   aha3d run --config runs/my_room/run.json --dry-run
   ```

4. Launch the requested reconstruction.

   ```bash
   aha3d run --config runs/my_room/run.json
   ```

5. If requested separately, follow [Browser Export](../../../docs/BROWSER_EXPORT.md#usage) with the selected scene and a fresh output directory. Add `--bake-lighting` only when requested.
