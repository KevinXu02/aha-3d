---
name: aha3d-reconstruct
description: End-to-end user guide for coding agents to install AHA-3D, interactively configure runtime/run JSON profiles, explain optional room shell and experimental parallel mode costs, validate inputs, and run reconstruction plus optional browser export.
---

# AHA-3D Setup & Reconstruction Skill

Use this skill whenever a user wants to set up AHA-3D on their machine or reconstruct a room directly from a video, photos, prepared Pi3X bundle, or existing `.blend` scene.

Your job is to **handle installation, configuration, validation, and execution on the user's behalf**, asking only for decisions that cannot be auto-detected.

## Defaults & Important Policy Notes

Always keep these defaults and warnings clear when advising the user:

- **Default models**: `geometry.model: "gpt-6.2-astra"`, `geometry.shell_stage.model: "gpt-6.2-sol"` (initial source-object inventory + room shell), `appearance.model: "gpt-6.2-sol"` (`reasoning_effort: "high"`).
- The default appearance controller first fits lighting, then applies inline materials and source-photo textures, then jointly refines the textured scene. Leave `appearance.lighting_fit_views` at `null` to target 3–8 lighting views adaptively.
- **Object coverage (`geometry.object_coverage`)**:
  - **`main` (recommended for the user's first try)**: reconstruct room structure and major/obvious furniture only (much faster and lower token cost). Always recommend `"main"` when a user is trying AHA-3D for the first time.
  - `all` (**template default**, used in our experiments): reconstruct all visible objects including tabletop/shelf/wall/floor small items.
- **Paper / experiment settings vs. starter defaults**:
  - Starter templates default `max_refinement_rounds` to `1` to keep initial cost lower.
  - Our experiments use **2 geometry refinement rounds (`max_refinement_rounds: 2` / `--rounds 2`)**, **full stages** (`aha3d prep`, `geometry.shell_stage.enabled: true`, `--stage all`, `object_coverage: "all"`, `coverage_mode: "parallel"`), and **`appearance.mode: "full"`**. Remind the user to use a distinct `out` directory (`--out`) whenever changing run options.
- **Geometry mode (`geometry.coverage_mode`)**:
  - `agent` runs one geometry controller.
  - `parallel` (default) dispatches multiple worker conversations per refinement round. Explain the potentially high API cost.
- **Optional Room Shell stage (`geometry.shell_stage.enabled`, default `true`)**:
  - Room shell fitting is **optional** (enabled by default).
  - Explain this clearly to the user: leaving it `true` (requires a Pi3X `reference_samples.npz`) fits and locks the architectural room envelope (walls/floor/ceiling) before furniture authoring; setting it `false` skips the separate shell stage and authors the room directly.
- **SAM3 (`runtime.sam3`)**: enabled by default for geometry object measurement & masks, room shell surface patches, and exterior window glazing. Configure `sam3.python` and `sam3.checkpoint` in `configs/runtime.local.json`.

## Step 1: Check Environment & Create `configs/runtime.local.json`

1. Verify Python (`>=3.11`) and `aha3d` installation (`aha3d --help`). If not installed yet, offer to run `pip install -e ".[pipeline,metrics]"`.
2. Check whether `configs/runtime.local.json` exists.
3. If missing or incomplete, auto-detect local tools (`blender`, `nvidia-smi`, `codex`, `node`) and ask the user concisely only for what is missing:
   - **Blender 5.x executable path** (if not found on `PATH`)
   - **CUDA GPU index** (default `0`)
   - **SAM3 paths** (`python`, `checkpoint`) — used by default for object measurement/masks, shell patches, and window glazing
   - **Optional Pi3X paths** (`python`, `repo`, `checkpoint`) — only needed if running `aha3d prep` from a raw video or photograph
   - If the user wants browser export (`aha3d export-browser`), ensure `npm ci --prefix tools/roomkit_browser` and Playwright Chromium are installed.
4. Write `configs/runtime.local.json` (git-ignored) using:

```bash
aha3d init --non-interactive \
  --out configs/runtime.local.json \
  --blender blender \
  --gpu 0 \
  [--pi3x-python "${PI3X_PYTHON}" --pi3x-repo "${PI3X_REPO}" --pi3x-checkpoint "${PI3X_CHECKPOINT}"] \
  [--sam3-python "${SAM3_PYTHON}" --sam3-checkpoint "${SAM3_CHECKPOINT}"] \
  --force
```

## Step 2: Confirm Scene Options & Write `run.json`

Ask the user concisely for:

1. **Input source**:
   - Raw video or photograph -> run `aha3d prep` first to create a Pi3X bundle (`inputs.json`, `cameras.json`, `reference_samples.npz`).
   - Existing Pi3X bundle directory (`input.pi3x`, with `input.frames: null` to extract native frames from its source) or pre-extracted frames manifest + cameras JSON (`input.frames`, `input.cameras`).
   - Existing `.blend` scene (`input.source_scene`) for appearance-only or browser export runs. Appearance-only runs also need matching observations (Pi3X or frames and cameras) and the calibrated source camera in this scene.
2. **Stages to run**: `prep`, `geometry`, `appearance`, `all`, and/or `export-browser` (optional `--bake-lighting`).
3. **Optional Room Shell stage**: let the user know `geometry.shell_stage.enabled` is **optional** (`true` by default to fit/lock the room shell from Pi3X reference geometry; can be set to `false` to skip).
4. **Execution mode, coverage & rounds**:
   - Recommend `object_coverage: "main"` (`--object-coverage main`) for a **first try**, and mention `coverage_mode: "agent"` as a lower-cost single-controller alternative to `"parallel"`.
   - Starter templates use `max_refinement_rounds: 1`; offer `max_refinement_rounds: 2` + `object_coverage: "all"` + `appearance.mode: "full"` + all stages when reproducing full paper/experiment quality.
5. **Output directory** (default `runs/<scene_name>`).

Write `runs/<scene_name>/run.json` (starting from `configs/run.example.json` or `aha3d init --scaffold-run`):

```json
{
  "schema_version": 1,
  "name": "my_room",
  "out": "runs/my_room",
  "runtime": "configs/runtime.local.json",
  "input": {
    "video": null,
    "frames": null,
    "cameras": "data/my_room/pi3x/cameras.json",
    "pi3x": "data/my_room/pi3x",
    "reference": "data/my_room/pi3x/reference_samples.npz",
    "source_scene": null
  },
  "geometry": {
    "enabled": true,
    "model": "gpt-6.2-astra",
    "reasoning_effort": "high",
    "coverage_mode": "parallel",
    "object_coverage": "all",
    "max_refinement_rounds": 1,
    "shell_stage": {
      "enabled": true,
      "record": null,
      "model": "gpt-6.2-sol"
    }
  },
  "appearance": {
    "enabled": true,
    "model": "gpt-6.2-sol",
    "reasoning_effort": "high",
    "lighting_fit_views": null
  },
  "export_browser": {
    "enabled": false,
    "bake_lighting": false,
    "out": null
  }
}
```

## Step 3: Validate, Preview, and Run

1. **If starting from raw video/photo**, run Pi3X preparation first:
   ```bash
   aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x --runtime configs/runtime.local.json
   ```
2. **Validate config and executables**:
   ```bash
   aha3d check-config --config runs/my_room/run.json
   ```
   Resolve any reported errors and review any warnings (such as experimental `parallel` mode cost) with the user.
3. **Preview compiled pipeline config**:
   ```bash
   aha3d run --config runs/my_room/run.json --dry-run
   ```
4. **Launch reconstruction**:
   ```bash
   aha3d run --config runs/my_room/run.json
   ```
   Handy overrides: `--stage geometry|appearance|all`, `--model <id>`, `--rounds <N>`, `--coverage-mode agent|parallel`, `--export-browser`.
5. **Export an interactive browser demo** (if requested):
   ```bash
   aha3d export-browser --scene runs/my_room/appearance/closed_loop/stages/material_lighting/scene.blend --out runs/my_room/browser_demo [--bake-lighting]
   ```
