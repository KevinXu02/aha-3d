# Agent-Guided Setup

AHA-3D ships with a built-in coding-agent skill at `.agents/skills/aha3d-reconstruct/SKILL.md` so users can go straight from a room video to a reconstructed Blender scene without hand-editing JSON configs.

## Recommended Prompt

Open this repository in **Codex**, **Claude Code**, or **Antigravity** and paste:

> Read `.agents/skills/aha3d-reconstruct/SKILL.md` and help me set up AHA-3D and reconstruct my room from `data/my_room.mp4`.

## What the Agent Handles For You

1. **Dependencies & Machine Runtime Profile (`configs/runtime.local.json`)**
   - Checks `aha3d` installation, Blender 5.x, CUDA GPU, SAM3 (for object measurement, shell patches, and window glazing), and optional Pi3X / Node.js dependencies.
   - Prompts only for missing machine paths and writes `configs/runtime.local.json` via `aha3d init --non-interactive ...` (git-ignored).
2. **Scene Configuration (`runs/<scene>/run.json`)**
   - Asks for your input source (raw video/photo, prepared Pi3X bundle, frames+cameras, or existing `.blend`) and desired stages (`prep`, `geometry`, `appearance`, `all`, `export-browser`).
   - Explains that the **Room Shell stage (`geometry.shell_stage.enabled`) is optional** (`true` by default to lock walls/floor/ceiling from Pi3X reference points first; can be set to `false` to skip).
   - Recommends **`object_coverage: "main"`** (`--object-coverage main`) for a user's **first try** (major furniture and room structure first, faster and lower cost).
   - Starter templates default to **one parallel refinement round (`coverage_mode: "parallel"`, `max_refinement_rounds: 1`)** with **`gpt-6.2-astra`** for geometry authoring, **`gpt-6.2-sol`** for initial inventory + optional room shell (`shell_stage.model`) and appearance (`appearance.model`), and **`object_coverage: "all"`**. For our paper/experiment setting, use **two refinement rounds (`max_refinement_rounds: 2`)**, full stages (`prep` + `shell_stage.enabled: true` + `--stage all` + `object_coverage: "all"`), and **`appearance.mode: "full"`**.
   - For appearance only, pairs a calibrated source scene with its observations. Appearance prefits light intensities, reviews lighting proposals, then applies inline shaders and source-photo textures before the joint fit. Keep `appearance.lighting_fit_views` at `null` for an adaptive target of 3–8 views.
   - Explains the cost of parallel workers and the single-controller option (`coverage_mode: "agent"`).
3. **Validation, Dry-Run, and Execution**
   - Runs `aha3d check-config --config runs/<scene>/run.json` to catch missing paths or executables before spending GPU/API budget.
   - Previews the compiled config with `aha3d run --config runs/<scene>/run.json --dry-run`.
   - Runs `aha3d prep` (when starting from raw media), `aha3d run`, and optionally `aha3d export-browser`.

## Manual Alternative

You can run the exact same steps directly without an agent:

```bash
aha3d init --scaffold-run runs/my_room/run.json
aha3d check-config --config runs/my_room/run.json
aha3d run --config runs/my_room/run.json --dry-run
aha3d run --config runs/my_room/run.json --stage all --object-coverage main
```
