# AHA-3D

<p>
  <a href="https://kevinxu02.github.io/real2sim-indoor-site/aha3d/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-green?style=for-the-badge"></a>
  <a href="https://arxiv.org/abs/2612.15487"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.15487-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="docs/index.md"><img alt="Docs" src="https://img.shields.io/badge/Docs-read-blue?style=for-the-badge"></a>
  <a href="configs/run.example.json"><img alt="Example config" src="https://img.shields.io/badge/Example_config-run.example.json-teal?style=for-the-badge"></a>
</p>

Turn an ordinary room video or set of photos into an **editable 3D Blender scene** — complete with refined furniture geometry, photo-textured materials, fitted lighting, and an optional standalone interactive web viewer.

## News

- **2026-12 — [Extensible Plugins](docs/PLUGINS.md)** let you use Apple RoomPlan or a 2D floor plan to guide the layout and automatically set the scale in meters from matching measurements. Replace Pi3X with your own laser scan or a unit-scale reconstruction from VGGT or COLMAP. To connect a custom tool, ask your coding agent to [build a plugin for you](.agents/skills/aha3d-plugins/SKILL.md).
- **2026-12 — [AHA-3D 1.1](https://github.com/KevinXu02/aha-3d/tree/v1.1)** reconstructs rooms **~4× faster** with sharper geometry and cleaner materials and lighting. Across rooms, the full pipeline cut depth error by ~50% compared with Minimum Mode. The [WebGL2 Showcase skills](.agents/skills/aha3d-realtime-showcase/SKILL.md) turn rooms into walkable demos with dynamic lighting, interactive objects and spatial audio.
- **2026-12 — [AHA-3D 1.0](https://github.com/KevinXu02/aha-3d/tree/v1.0)** introduced Minimum Mode for ~30-minute reconstructions, room shell fitting and standalone browser export.

For the paper release, use [`v1.0`](https://github.com/KevinXu02/aha-3d/tree/v1.0) (`git checkout v1.0`). You can also switch to [`main`](https://github.com/KevinXu02/aha-3d/tree/main).

## How It Works

> [!TIP]
> **Choosing a mode (Quick try vs. GPT-Astra 6.3 full pipeline vs. paper release)**
> - **Want to try AHA-3D quickly? Use [Minimum Mode](docs/CONFIG.md#minimum-mode)** ([`configs/run.minimum.example.json`](configs/run.minimum.example.json) or `--stage minimum`). Starts from calibrated photos, cameras, and optional Pi3X points with [importable tools](docs/minimum_tools/INDEX.md) — finishing a typical room in **~30 minutes** (or set `--rounds 2` for a fresh refinement pass on small objects, contacts, and appearance).
> - **Want the highest geometric accuracy? Use the full pipeline** ([`configs/run.gpt-6.3-astra.example.json`](configs/run.gpt-6.3-astra.example.json)), running `gpt-6.3-astra` for geometry and **`agent_direct` appearance** (`"joint_fit": "selective"`). On typical rooms it takes **~1–1.5 hours** and **cuts depth error by ~50%** compared to Minimum Mode.
> - **Paper experiments** — Check out the frozen [v1.0](https://github.com/KevinXu02/aha-3d/tree/v1.0) release (`git checkout v1.0`) and follow the benchmark-specific settings reported in the paper.

```text
Full pipeline                                 Optional plugins

1. Prep
   Pi3X / laser scan / unit-scale model   ←   Scan or model converter
   │
   │  Calibrated photos + 3D points       ←   Floor plan + metric scale
   ▼
2. Geometry Loop
   Optional room shell + parallel zones   ←   3D models and tools
   │  Build → compare with photos → refine
   ▼
3. Direct Appearance
   Materials, textures and lighting       ←   Texture tools and materials
   │  Editable Blender scene (.blend)
   ▼
4. Browser Export / WebGL2 Showcase (optional)
   Standalone viewer or interactive walkthrough
```

Geometry in the full pipeline runs one parallel refinement round by default. The coordinator chooses 1 to `parallel_workers` zones (up to 6 by default). It can merge proposed zones, handle one group directly or dispatch one worker per zone and merge their edits. **Parallel mode can be very costly.** Each worker makes its own model calls, even within a single round. Use `--coverage-mode agent` to run with one geometry controller.

Appearance uses one `agent_direct` session with `gpt-6.3-astra` to author materials, textures and lighting in Blender. The default keeps the packed scene after checking geometry and cameras. The [Astra 6.3 preset](configs/run.gpt-6.3-astra.example.json) also tests lighting and surface edits on held-out views.

### Who does what

| Role | Responsibilities |
| --- | --- |
| **You** | Record the room and run `aha3d prep` or [bring your own scan](docs/PLUGINS.md#prepared-bundles). Edit the [example run config](configs/run.example.json), pick models and options, and inspect the final renders. |
| **Inventory / shell agent** (`geometry.shell_stage.model`, default `gpt-6.3-astra`) | Lists the source objects to reconstruct and fits the room shell before furniture authoring. |
| **Geometry agent** (`geometry.model`, default `gpt-6.3-astra`) | Writes and edits the Blender scene, calls the built-in helpers (`preview_compare`, `contact_report`, `scene_query`) to compare against the photos, and decides which verified revision to keep. In `parallel` mode, each worker owns one spatial zone with no object count cap. Set the worker limit with `--parallel-workers` (default 6). Their edits merge by root. |
| **Appearance agent** (`appearance.model`, default `gpt-6.3-astra`) | Edits UVs, materials and lighting in a separate Blender file and compares renders with the input photos. |
| **Program** | Verifies geometry and camera calibration, checks packed assets, runs optional selective fitting and records the selected scene. |

Each stage writes its result (`geometry/geometry_result.json`, `appearance/materials_result.json`) under the run's `out` folder, so you can rerun one stage with `--stage geometry` or `--stage appearance`. A `completed_G` result records completed coverage and render review. Check `quality_status` and `unresolved_quality_findings` separately. Formal acceptance remains pending. See [Pipeline Architecture](docs/PIPELINE.md) for details.

## Run with a coding agent

Open this repository in **Codex**, **Claude Code**, **Antigravity**, or any coding agent and paste:

> Read `.agents/skills/aha3d-reconstruct/SKILL.md` and help me set up AHA-3D and reconstruct my room from `data/my_room.mp4`.

The agent will

1. Check your Python, Blender, GPU, SAM3, and optional Pi3X setup and generate `configs/runtime.local.json`.
2. Ask a few quick questions about your input, desired stages, whether to enable the **optional room shell stage**, and your model/mode preference.
3. Validate everything with `aha3d check-config`, preview the compiled plan with `--dry-run`, and run reconstruction end-to-end.

To connect your own data or tools, see the [Plugins Guide](docs/PLUGINS.md) or ask your agent to use the [plugin authoring skill](.agents/skills/aha3d-plugins/SKILL.md).

> Read `.agents/skills/aha3d-plugins/SKILL.md` and build an AHA-3D plugin for my Apple RoomPlan export. Use the walls and doorways to guide the room layout.

For **native USD reconstruction in Isaac Sim**, use the [Isaac Sim plugin guide](tools/aha3d-isaacsim/SKILL.md) and [example run](configs/run.isaacsim.example.json). This independent stage requires a working local Isaac Sim installation and runs without Blender. The example renders a desk, checks the clearance beneath it, drops a probe onto its top and drives the drawer joint.

To turn a reconstructed `.blend` into a walkable **WebGL2 showcase** with dynamic lighting, interactive doors and props, mobile controls and spatial audio, try this prompt.

> Read `.agents/skills/aha3d-realtime-showcase/SKILL.md` and build an interactive WebGL2 showcase from my reconstructed scene.

## Key Defaults & Options

| Option | Default | Notes |
| --- | --- | --- |
| **Geometry model** (`geometry.model`) | `gpt-6.3-astra` | Default for geometry authoring (`reasoning_effort: "high"`). |
| **Shell / inventory model** (`geometry.shell_stage.model`) | `gpt-6.3-astra` | Default for initial source-object inventory and optional room shell fitting. |
| **Appearance model** (`appearance.model`) | `gpt-6.3-astra` | Authors materials and lighting with high reasoning effort. |
| **Geometry mode** (`geometry.coverage_mode`) | `parallel` | The coordinator can dispatch up to `geometry.parallel_workers` workers or handle one group directly. Use `agent` for a single controller. |
| **Refinement rounds** (`geometry.max_refinement_rounds`) | `1` | Set `--rounds N` to change the number of rounds. |
| **Appearance review** | `review_views: 6`, `joint_fit: "off"` | Set `appearance.joint_fit` to `"selective"` to test edits using at least three views. |
| **Object coverage** (`geometry.object_coverage`) | `all` | `all` (reconstruct all visible objects including small items, default) or `main` (major furniture & structure only; for faster runs, prefer **Minimum Mode**). |
| **Room Shell stage** (`geometry.shell_stage.enabled`) | `true` *(optional)* | Uses reference points from Pi3X or a prepared bundle to fit and lock walls, floor and ceiling before furniture refinement. Set to `false` to skip. |
| **SAM3** (`runtime.sam3`) | Required for shell patches | Also supports geometry measurements and optional Minimum Mode window masks. |
| **Browser export** (`export_browser.enabled`) | `false` *(optional)* | Packages the final `.blend` into a standalone interactive `demo.html` (`aha3d export-browser`). |

## Manual Quickstart (CLI)

### 1. Install dependencies

Requires **Linux** (or WSL2), **Python 3.11+**, **Blender 5.x**, an **NVIDIA CUDA GPU**, **SAM3**, an authenticated `codex` CLI, and **Node.js 20+** (only for browser export). Headless Linux Workbench previews require `Xvfb` with `-displayfd` support. Geometry runs Codex with full local command access. Direct appearance uses a writable author workspace. See [docs/SETUP.md](docs/SETUP.md) for full prerequisites and optional Pi3X setup.

```bash
pip install -e ".[pipeline]"
```

### 2. Initialize your machine profile and starter run config

```bash
aha3d init --scaffold-run runs/my_room/run.json
```

This auto-detects local tools and writes `configs/runtime.local.json` (git-ignored) plus a starter `runs/my_room/run.json`.

The two config files follow these templates:

| File | Template | What it holds |
| --- | --- | --- |
| `configs/runtime.local.json` | [`configs/runtime.example.json`](configs/runtime.example.json) | Machine paths: Python, Blender, GPU, Pi3X, SAM3. One per machine. |
| `runs/<scene>/run.json` | [`configs/run.example.json`](configs/run.example.json) | One scene: input paths, output folder, models, stages and options. One per room. |

You can also copy a template by hand (`cp configs/run.example.json runs/my_room/run.json`) and edit `name`, `out` and the `input` paths. Every field is described in [Configuration & CLI Reference](docs/CONFIG.md).

### 3. Prepare inputs from video, photo, or image folder *(skip if you already have frames + cameras)*

```bash
# Single room: video, single photo, or image directory (--video and --image remain accepted)
aha3d prep --source data/my_room.mp4 --out data/my_room/pi3x

# Multi-room capture: Master GPT-6.3 Agent splits rooms and writes rooms/<room_id>/run.json
aha3d prep --source house/ --out data/house --multi-room
```

`aha3d prep` uses built-in 32×32 patch-SSIM frame selection (`--num-frames auto|N`, no 32/64 cap), writes `diagnostics.json` and `diagnostics_bev.png`, and triggers a built-in `on_anomaly` 1-pass repair when anomalies are detected. Setting `input.pi3x` in `run.json` automatically resolves `observations.json` (when present), `cameras.json`, and `reference_samples.npz`.

### 4. Validate and run

```bash
# Check paths, executables, and config schema
aha3d check-config --config runs/my_room/run.json

# Preview resolved settings without executing
aha3d run --config runs/my_room/run.json --dry-run

# Run geometry + appearance reconstruction
aha3d run --config runs/my_room/run.json --stage all

# Optional: export an interactive standalone HTML viewer
scene=$(python -c 'import json; print(json.load(open("runs/my_room/appearance/materials_result.json"))["scene"])')
aha3d export-browser --scene "$scene" --out runs/my_room/browser_demo
```

## What Each Stage Produces

Single-view agent reference renders use up to 720 pixels on the shorter side (1280 × 720 for a 16:9 view). Comparison sheets keep each panel at its intended size. Camera calibration and source-pixel coordinates use the original image dimensions.

1. **Prep (`aha3d prep`)** — Runs `--source <video | image | directory>` with 32×32 patch-SSIM selection (`--num-frames auto|N`), writes `observations.json` (for image folders), `cameras.json`, `reference_samples.npz`, and post-diagnostics (`diagnostics.json`, `diagnostics_bev.png`, with `on_anomaly` 1-pass repair). With `--multi-room`, a Master GPT-6.3 Agent writes `house_manifest.json` and emits per-room `rooms/<room_id>/run.json` files ready for `aha3d run`.
2. **Geometry (`--stage geometry`)** — Optionally fits a locked room shell (`shell_stage.enabled: true`), then authors and refines editable Blender furniture meshes with built-in visual (`preview_compare`) and physical contact (`contact_report`) checks.
3. **Appearance (`--stage appearance`)** — The author works from calibrated photos and the selected geometry or `input.source_scene`. Use the `scene` field in `appearance/materials_result.json` for the selected Blender file.
4. **Browser Export (`aha3d export-browser`)** — Bakes photo textures (and optional Cycles lighting) into atlases and packs an interactive zero-CDN `demo.html` viewer.

## Documentation

- [Documentation Site Home](docs/index.md) — Visual overview and quickstart
- [Agent-Guided Setup](docs/AGENT_GUIDE.md) — Let your coding agent configure and run AHA-3D for you
- [Setup & Installation](docs/SETUP.md) — Python, Blender, CUDA, Pi3X, SAM3, and Node.js prerequisites
- [Configuration & CLI Reference](docs/CONFIG.md) — `runtime.json`, `run.json`, `${ENV}` expansion, and all CLI flags
- [Plugins Guide](docs/PLUGINS.md) — Add floor plans, use your own scans, calibrate scale or connect local tools and libraries
- [Pipeline Architecture](docs/PIPELINE.md) — Detailed walkthrough of Prep, Geometry, Appearance, and Browser Export
- [Browser Export Guide](docs/BROWSER_EXPORT.md) — Converting `.blend` scenes to interactive standalone HTML demos
- [Real-Time Showcase Coordinator](.agents/skills/aha3d-realtime-showcase/SKILL.md) — Build and package WebGL2 walkthroughs from saved Blender rooms. Run [Visual](.agents/skills/aha3d-showcase-visual/SKILL.md), [Interaction](.agents/skills/aha3d-showcase-interaction/SKILL.md), [Sound Design](.agents/skills/aha3d-showcase-sound/SKILL.md) and [Performance](.agents/skills/aha3d-showcase-perf/SKILL.md) in parallel after measurements or individually for focused edits.

Preview the MkDocs documentation site locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```

## Repository Layout

```text
aha-3d/
├── .agents/skills/aha3d-reconstruct/ Agent skill for interactive setup & execution
├── configs/
│   ├── runtime.example.json         Machine-local runtime template
│   └── run.example.json             Per-scene run config template
├── src/aha3d/
│   ├── cli.py & oss_config.py       Unified `aha3d` CLI & JSON config system
│   ├── video_input/                 Geometry, coverage dispatch, direct appearance, window screens
│   ├── appearance/                  Photo sampling, de-lighting, tiling and scoring
│   ├── engine/ & workflow/          Decision threads, camera handling, review and metrics
│   ├── blender/ & placement/        Camera, Cycles GPU execution, Workbench, contact checks
│   └── core/                        Subprocess helpers, grids and token tracking
├── tools/
│   ├── pi3x/                        Pi3X reference geometry & camera extraction
│   ├── reconstruction_scripts/      Built-in preview_compare, contact_report & query helpers
│   ├── roomkit_browser/             WebGL viewer, albedo/lighting bakers & HTML packer
│   └── gpu_blender.py & env.sh      GPU Blender launcher & portable env helper
└── docs/ & mkdocs.yml               User & developer documentation (GitHub Pages ready)
```

## Citation

If you find AHA-3D useful in your research, please cite:

```bibtex
@misc{xu2026aha3d3dbasedfeedbackrefinement,
      title={AHa-3D: 3D-Based Feedback and Refinement Loop for Agentic Real2Sim},
      author={Congrong Xu and Siyuan Bian and Jun Gao},
      year={2026},
      eprint={2612.15487},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.15487},
}
```

## License

Project-authored code and skills are licensed under the [Apache License 2.0](LICENSE). See [DISTRIBUTION.md](DISTRIBUTION.md) for scope and [THIRD_PARTY.md](THIRD_PARTY.md) for external models and dependencies obtained separately.
