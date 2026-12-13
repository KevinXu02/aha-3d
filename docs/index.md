# AHA-3D

**AHA-3D** turns an ordinary room video or multi-view image sequence into an editable 3D Blender scene — with refined furniture geometry, photo-textured materials, fitted lighting, and an optional standalone interactive browser viewer.

```mermaid
flowchart LR
    A["Video / Photos"] --> B["1. Prep<br/>Pi3X cameras & point cloud"]
    B --> C["2. Geometry<br/>Optional shell + agent refinement"]
    C --> D["3. Appearance<br/>Lighting fit + photo textures + window screens"]
    D --> E["4. Browser Export<br/>Baked atlases + standalone demo.html"]
```

!!! tip "Fastest way to start: let your coding agent set up and run it"
    Open this repo in **Codex**, **Claude Code**, or **Antigravity** and ask it to follow `.agents/skills/aha3d-reconstruct/SKILL.md`. It will check dependencies, generate `configs/runtime.local.json` and `run.json`, validate everything, and launch the run. See [Agent-Guided Setup](AGENT_GUIDE.md).

## Key Defaults & Recommended Settings

- **GPT-Astra 6.3 preset**: Start from `configs/run.gpt-6.3-astra.example.json` to run all stages with `gpt-6.3-astra`, using `gpt-6.3-astra` for geometry and `agent_direct` (`joint_fit: "selective"`) for appearance/materials, with per-stage reasoning efforts preconfigured.
- **Recommended first try (`main` mode)**: Pass `--object-coverage main` (`geometry.object_coverage: "main"`) so geometry reconstructs room structure and major furniture first before scaling up to small props (`"all"`).
- **Paper / experiment settings**: Two geometry refinement rounds (`geometry.max_refinement_rounds: 2` / `--rounds 2`), full stages (`aha3d prep`, `geometry.shell_stage.enabled: true`, `--stage all`, `geometry.object_coverage: "all"`, `geometry.coverage_mode: "parallel"`), and `appearance.mode: "full"` (`--appearance-mode full`).
- **Default models**: `geometry.model: "gpt-6.2-astra"`, `geometry.shell_stage.model: "gpt-6.2-sol"` (initial inventory + optional room shell), `appearance.model: "gpt-6.2-sol"` (`reasoning_effort: "high"`). Override with `--model <id>` or in `run.json` if your Codex account uses different model IDs.
- **Geometry mode (`geometry.coverage_mode`)**: `parallel` (default; starter config runs `1` round to save cost) or `agent` (single lower-cost controller).
- **Object coverage (`geometry.object_coverage`)**: `all` (**default**, all visible objects including small items) or `main` (**recommended for your first try**, major/obvious furniture and structure only).
- **Room Shell stage (`shell_stage.enabled`)**: **optional** (`true` by default — fits and locks the architectural wall/floor/ceiling envelope from Pi3X reference geometry; set `false` to skip).
- **SAM3 (`runtime.sam3`)**: required by default when shell fitting or appearance is enabled (object measurement & masks, shell patches, and exterior window glazing).

!!! warning "Experimental Parallel Mode (`coverage_mode: "parallel"`)"
    Parallel coverage dispatch is **experimental** and consumes **significantly more tokens/API cost** than single-agent mode. For parallel runs, **`gpt-6.2-sol` is strongly recommended**.

## Quickstart (CLI)

```bash
# 1. Install AHA-3D pipeline dependencies
pip install -e ".[pipeline,metrics]"

# 2. Initialize your machine-local runtime profile & starter run config
aha3d init --scaffold-run runs/my_room/run.json

# 3. Extract calibrated cameras & reference geometry from a video (optional if already prepared)
aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x

# 4. Validate paths, executables, and JSON schema
aha3d check-config --config runs/my_room/run.json

# 5. Preview compiled settings, then run your first try in `main` mode
aha3d run --config runs/my_room/run.json --dry-run
aha3d run --config runs/my_room/run.json --stage all --object-coverage main

# (Optional) Full experiment setting: 2 refinement rounds, `all` objects, full stages & `full` appearance
aha3d run --config runs/my_room/run.json --out runs/my_room_full --stage all --object-coverage all --rounds 2 --appearance-mode full

# 6. Export an interactive standalone HTML viewer
aha3d export-browser --scene runs/my_room/appearance/closed_loop/stages/material_lighting/scene.blend --out runs/my_room/browser_demo
```

## Documentation Map

| Guide | What it covers |
| --- | --- |
| [Agent-Guided Setup](AGENT_GUIDE.md) | Let your coding agent interactively install, configure, and run AHA-3D |
| [Setup & Installation](SETUP.md) | Linux/WSL2, Python 3.11+, Blender 5.x, CUDA GPU, SAM3, optional Pi3X, Node.js/Playwright |
| [Configuration & CLI](CONFIG.md) | `runtime.json` & `run.json` schemas, `${ENV}` expansion, and all `aha3d` subcommands |
| [Pipeline Architecture](PIPELINE.md) | Internals of Prep, Geometry (optional shell & agent/parallel modes), Appearance, and Browser Export |
| [Browser Export](BROWSER_EXPORT.md) | Colour/lighting atlas baking, Playwright QA, and serving standalone `demo.html` |
| Demo video skill (`.agents/skills/aha3d-demo-videos/SKILL.md`) | Design camera shots, animate lights and objects, render interaction traces, and compare aligned source views |

## Preview Docs Locally

```bash
pip install -e ".[docs]"
mkdocs serve
```
