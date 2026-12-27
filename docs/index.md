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

## Key Defaults

- Native Codex is the default. See [Agent harnesses](HARNESSES.md) for optional ACP agents, models and effort settings.
- The preset in `configs/run.gpt-6.3-astra.example.json` uses Astra 6.3 throughout and enables selective fitting. The standard preset keeps the authored scene after review.
- Geometry, the optional room shell, and appearance default to `gpt-6.3-astra` with `high` reasoning effort; initial source inventory defaults to `medium`.
- **Geometry mode (`geometry.coverage_mode`)**: `parallel` (default, one refinement round) or `agent` (single controller).
- **Object coverage (`geometry.object_coverage`)**: `all` (**default**, all visible objects including small items) or `main` (major/obvious furniture and structure only).
- **Room Shell stage (`shell_stage.enabled`)**: **optional** (`true` by default — fits and locks the architectural wall/floor/ceiling envelope from Pi3X reference geometry; set `false` to skip).
- Configure `runtime.sam3` for shell patches and geometry measurements. Minimum Mode can use it for object and window masks. Appearance alone needs no SAM3 setup.

!!! warning "Experimental Parallel Mode (`coverage_mode: "parallel"`)"
    Parallel coverage dispatch is **experimental** and consumes **significantly more tokens/API cost** than single-agent mode. For parallel runs, **`gpt-6.3-astra` is strongly recommended**.

## Quickstart (CLI)

```bash
# 1. Install AHA-3D pipeline dependencies
pip install -e ".[pipeline]"

# 2. Initialize your machine-local runtime profile & starter run config
aha3d init --scaffold-run runs/my_room/run.json

# 3. Extract calibrated cameras & reference geometry from a video (optional if already prepared)
aha3d prep --source data/my_room.mp4 --out data/my_room/pi3x

# 4. Validate paths, executables, and JSON schema
aha3d check-config --config runs/my_room/run.json

# 5. Preview compiled settings, then run geometry + appearance reconstruction
aha3d run --config runs/my_room/run.json --dry-run
aha3d run --config runs/my_room/run.json --stage all

# 6. Export an interactive standalone HTML viewer
scene=$(python -c 'import json; print(json.load(open("runs/my_room/appearance/materials_result.json"))["scene"])')
aha3d export-browser --scene "$scene" --out runs/my_room/browser_demo
```

## Documentation Map

| Guide | What it covers |
| --- | --- |
| [Agent-Guided Setup](AGENT_GUIDE.md) | Let your coding agent interactively install, configure, and run AHA-3D |
| [Setup & Installation](SETUP.md) | Linux/WSL2, Python 3.11+, Blender 5.x, CUDA GPU, SAM3, optional Pi3X, Node.js/Playwright |
| [Configuration & CLI](CONFIG.md) | `runtime.json` & `run.json` schemas, `${ENV}` expansion, and all `aha3d` subcommands |
| [Local Plugins](PLUGINS.md) | Add floor plans, tools and catalogs or convert registered scans into prepared inputs |
| [Pipeline Architecture](PIPELINE.md) | Internals of Prep, Geometry (optional shell & agent/parallel modes), Appearance, and Browser Export |
| [Browser Export](BROWSER_EXPORT.md) | Colour/lighting atlas baking, Playwright QA, and serving standalone `demo.html` |
| Demo video skill (`.agents/skills/aha3d-demo-videos/SKILL.md`) | Design camera shots, animate lights and objects, render interaction traces, and compare aligned source views |

## Preview Docs Locally

```bash
pip install -e ".[docs]"
mkdocs serve
```
