# AHA-3D

<p>
  <a href="https://kevinxu02.github.io/real2sim-indoor-site/aha3d/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-green?style=for-the-badge"></a>
  <a href="https://arxiv.org/abs/2612.15487"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.15487-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="docs/index.md"><img alt="Docs" src="https://img.shields.io/badge/Docs-read-blue?style=for-the-badge"></a>
  <a href="configs/run.example.json"><img alt="Example config" src="https://img.shields.io/badge/Example_config-run.example.json-teal?style=for-the-badge"></a>
</p>

> [!WARNING]
> **Please stick to [Minimum Mode](docs/CONFIG.md#minimum-mode) ([`configs/run.minimum.example.json`](configs/run.minimum.example.json)) for now.** We found that by tuning the **GPT-Astra 6.3** (`gpt-6.3-astra`) prompt, Minimum Mode can achieve results close to our full pipeline.

Turn an ordinary room video or set of photos into an **editable 3D Blender scene** — complete with refined furniture geometry, photo-textured materials, fitted lighting, and an optional standalone interactive web viewer.

## News

- **2026-12** — Adapted **AHA-3D** for **GPT-Astra 6.3** (`gpt-6.3-astra`): added **Minimum Mode** (`configs/run.minimum.example.json`) for fast ~30-minute single-session runs with on-demand tools, the **`agent_direct` appearance mode** with selective photometric fitting, curved/polyline wall shell support, parallel preparation and runtime speedups, per-stage reasoning-effort controls, and an all-6.3 full-pipeline preset in [`configs/run.gpt-6.3-astra.example.json`](configs/run.gpt-6.3-astra.example.json).
- **2026-12** — Released **AHA-3D 1.0** with the unified `aha3d` CLI and JSON config system, optional room-shell fitting, single-agent and parallel geometry refinement, photo-textured appearance fitting, and standalone interactive browser export. For the previous version of the codebase, see the [`main` branch](https://github.com/KevinXu02/aha-3d/tree/main).

## How It Works

> [!TIP]
> **Choosing a mode (Quick try vs. GPT-Astra 6.3 full pipeline vs. paper settings)**
> - **Want to try AHA-3D quickly? Use [Minimum Mode](docs/CONFIG.md#minimum-mode)** ([`configs/run.minimum.example.json`](configs/run.minimum.example.json) or `--stage minimum`). It launches a single autonomous `gpt-6.3-astra` session from calibrated photos, cameras, and Pi3X reference points with on-demand [reconstruction tools](docs/minimum_tools/INDEX.md) — finishing a complex room in **~30 minutes** (full local Codex access). For quick runs, **prefer Minimum Mode over the legacy `--object-coverage main` mode**, which skips small objects while still paying multi-stage overhead.
> - **Want the highest geometric accuracy? Use the GPT-Astra 6.3 full pipeline** ([`configs/run.gpt-6.3-astra.example.json`](configs/run.gpt-6.3-astra.example.json)), which runs `gpt-6.3-astra` for geometry and **`agent_direct` mode with `gpt-6.3-astra`** (`"joint_fit": "selective"`) for appearance with tuned per-stage reasoning efforts (`medium` for `source_inventory`, shell reviews, small-object workers and merges; `high` for shell layout, geometry and `agent_direct` appearance). On complex scenes the full pipeline takes **~2 hours** and **cuts depth error by ~50%** compared to Minimum Mode.
> - **Paper experiments (`gpt-6.2-sol`)**: The results reported in the paper were run with **GPT-6.2 Sol** (`gpt-6.2-sol`), using **two geometry refinement rounds** (`--rounds 2` / `"max_refinement_rounds": 2`), **full stages** (`aha3d prep`, room shell fitting `"shell_stage": {"enabled": true}`, and `--stage all` with `"object_coverage": "all"` and `"coverage_mode": "parallel"`), and **`full` appearance mode** (`--appearance-mode full` / `"mode": "full"`). Starter templates default `max_refinement_rounds` to `1` to keep initial run costs lower.

Geometry in the full pipeline runs one parallel refinement round by default. Workers refine separate groups of objects, then the controller merges their edits. **Parallel mode can be very costly.** Each worker makes its own model calls, even within a single round. Use `--coverage-mode agent` to run with one geometry controller.

Choose among three appearance modes with `--appearance-mode`.

- `full` (default) uses an agent to propose lights and materials, compares renders with the source photos, and refines the selected scene.
- `agent_direct` (**recommended with `gpt-6.3-astra`**) launches a native Blender authoring session with shared texture helpers (`delight`, etc.) followed by optional selective lighting and surface fitting (`joint_fit: "selective"`).
- `fast_analytical` fits light intensities, color temperatures and material colors directly, with zero appearance-agent calls.

The diagram shows the default `full` pipeline.

```mermaid
flowchart TD
    V["Room video / photos"] --> P["1. Prep (Pi3X)<br/>cameras.json · frames · reference_samples.npz"]
    P --> I["Source-object inventory<br/>+ optional room shell (walls / floor / ceiling locked)"]

    subgraph G["2. Geometry loop · max_refinement_rounds"]
        direction TB
        G1["Agent: author or edit Blender scene<br/>(create_scene / edit_scene)"] --> G2["Program: verify revision<br/>ownership · placement/contact · source alignment"]
        G2 --> G3["Agent: inspect evidence<br/>preview_compare · contact_report · diagnose"]
        G3 --> G4{"Agent: select candidate<br/>or start another round"}
        G4 -- "repair" --> G1
    end

    subgraph A["3. Appearance loop · lighting → texture → joint"]
        direction TB
        A1["Agent: propose lights or<br/>photo-texture crops per root"] --> A2["Program: apply, fit light intensities<br/>and brightness, gated de-lighting"]
        A2 --> A3["Program: render keyframes,<br/>score CLIP / LPIPS vs. photos"]
        A3 --> A4{"Agent: review renders + scores<br/>select or correct"}
        A4 -- "correction (bounded)" --> A1
    end

    I --> G1
    G4 -- "selected geometry" --> A1
    A4 -- "selected scene.blend" --> B["4. Browser export (optional)<br/>baked atlases → demo.html"]
```

### Who does what

| Role | Responsibilities |
| --- | --- |
| **You** | Record the room, run `aha3d prep`, copy and edit the [example run config](configs/run.example.json), pick models and options, and inspect the final renders. |
| **Inventory / shell agent** (`geometry.shell_stage.model`, default `gpt-6.2-sol`) | Lists the source objects to reconstruct and fits the room shell before furniture authoring. |
| **Geometry agent** (`geometry.model`, default `gpt-6.2-astra`) | Writes and edits the Blender scene, calls the built-in helpers (`preview_compare`, `contact_report`, `scene_query`) to compare against the photos, and decides which verified revision to keep. In `parallel` mode, scoped workers each own a disjoint group of `<=30` roots and are merged by root. |
| **Appearance agent** (`appearance.model`, default `gpt-6.2-sol`) | Proposes light sources, inline procedural materials and per-root photo-texture crops, reviews rendered candidates with their scores, and selects or corrects them. |
| **Program (deterministic)** | Applies every proposal, verifies geometry revisions, fits light intensities and brightness, renders on the GPU, scores renders against the photos, and records each selection. Agents can only select revisions the program has verified. |

Each stage writes its result (`geometry/geometry_result.json`, `appearance/materials_result.json`) under the run's `out` folder, so you can rerun one stage with `--stage geometry` or `--stage appearance`. See [Pipeline Architecture](docs/PIPELINE.md) for details.

## Run with a coding agent

Open this repository in **Codex**, **Claude Code**, **Antigravity**, or any coding agent and paste:

> Read `.agents/skills/aha3d-reconstruct/SKILL.md` and help me set up AHA-3D and reconstruct my room from `data/my_room.mp4`.

The agent will

1. Check your Python, Blender, GPU, SAM3, and optional Pi3X setup and generate `configs/runtime.local.json`.
2. Ask a few quick questions about your input, desired stages, whether to enable the **optional room shell stage**, and your model/mode preference.
3. Validate everything with `aha3d check-config`, preview the compiled plan with `--dry-run`, and run reconstruction end-to-end.

## Key Defaults & Options

| Option | Default | Notes |
| --- | --- | --- |
| **Geometry model** (`geometry.model`) | `gpt-6.2-astra` | Default for geometry authoring (`reasoning_effort: "high"`). Override with `--model <id>` or in `run.json` if your Codex account uses different model IDs. |
| **Shell / inventory model** (`geometry.shell_stage.model`) | `gpt-6.2-sol` | Default for initial source-object inventory and optional room shell fitting. |
| **Appearance model** (`appearance.model`) | `gpt-6.2-sol` | Default for lighting, inline shaders and source-photo textures (`reasoning_effort: "high"`). |
| **Geometry mode** (`geometry.coverage_mode`) | `parallel` | Multiple workers refine separate object groups (used in our experiments). Use `agent` for a single lower-cost controller. |
| **Refinement rounds** (`geometry.max_refinement_rounds`) | `1` | Starter default is `1` to save cost; **our experiments use `2`** (`--rounds 2`). |
| **Appearance mode** (`appearance.mode`) | `full` | Choose `agent_direct` (recommended with `gpt-6.3-astra`), `full` (used in our experiments: agent-guided lighting, textures, and joint fit), or `fast_analytical` (numerical fitting only). |
| **Object coverage** (`geometry.object_coverage`) | `all` | `all` (all visible objects including small items, default and used in our experiments) or `main` (major furniture & structure only; for faster runs, prefer **Minimum Mode**). |
| **Room Shell stage** (`geometry.shell_stage.enabled`) | `true` *(optional)* | Enabled by default and in our experiments (requires Pi3X `reference_samples.npz`) to fit and lock walls/floor/ceiling before furniture refinement. Set to `false` to skip. |
| **SAM3** (`runtime.sam3`) | *Required by default* | Used for geometry object measurement & masks, room shell surface patches, and exterior window glazing (`check-config` requires `runtime.sam3` whenever shell fitting or appearance is enabled). |
| **Browser export** (`export_browser.enabled`) | `false` *(optional)* | Packages the final `.blend` into a standalone interactive `demo.html` (`aha3d export-browser`). |

## Manual Quickstart (CLI)

### 1. Install dependencies

Requires **Linux** (or WSL2), **Python 3.11+**, **Blender 5.x**, an **NVIDIA CUDA GPU**, **SAM3** (required whenever room-shell fitting or appearance is enabled), **Pi3X** (only if running `aha3d prep` from raw video/photos), an authenticated `codex` CLI (`codex login`), and **Node.js 20+ with Playwright Chromium** (only for `aha3d export-browser`). Headless Linux Workbench previews require `Xvfb` with `-displayfd` support (`sudo apt-get install -y xvfb` on Ubuntu/WSL2). Autonomous geometry and appearance run Codex with full local workspace and command access, without interactive approval prompts.

```bash
python -m pip install -U pip
pip install -e ".[pipeline,metrics]"
```

See [docs/SETUP.md](docs/SETUP.md) for step-by-step instructions to install Blender, set up the dedicated **SAM3** and optional **Pi3X** environments, download their local checkpoints (`sam3.pt` and `model.safetensors`), and install browser export dependencies.

### 2. Initialize your machine profile and starter run config

```bash
aha3d init --scaffold-run runs/my_room/run.json
```

This interactively detects local tools (and asks for your SAM3 / optional Pi3X paths), then writes `configs/runtime.local.json` (git-ignored) plus a starter `runs/my_room/run.json` pre-configured for `out: "runs/my_room"` and `input.pi3x: "data/my_room/pi3x"`.

The two config files follow these templates:

| File | Template | What it holds |
| --- | --- | --- |
| `configs/runtime.local.json` | [`configs/runtime.example.json`](configs/runtime.example.json) | Machine paths: Python, Blender, GPU, Pi3X, SAM3. One per machine. |
| `runs/<scene>/run.json` | [`configs/run.example.json`](configs/run.example.json) | One scene: input paths, output folder, models, stages and options. One per room. |

- **Prefer `aha3d init` over copying `configs/runtime.example.json` verbatim**: `runtime.example.json` uses `${ENV_VAR}` placeholders for every block, and any unset `${VAR}` fails `aha3d check-config`. If editing by hand, replace placeholders with real paths and set unused optional blocks (`pi3x`, `appearance_metrics`) to `null`.
- You can also copy `configs/run.example.json` by hand (`cp configs/run.example.json runs/my_room/run.json`) and edit `name`, `out`, and `input`. Every field is described in [Configuration & CLI Reference](docs/CONFIG.md).

### 3. Prepare inputs from video/photo *(skip if you already have frames + cameras)*

```bash
aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x
```

Leave `input.frames` at `null` to extract native frames from the source recorded in the prepared Pi3X bundle. *(If you skip `aha3d prep` and supply pre-extracted observations instead, set `"pi3x": null`, fill `"frames"` and `"cameras"` in `run.json`, and set `"shell_stage": {"enabled": false}` unless you also provide `"reference"`.)*

### 4. Validate and run

```bash
# Check paths, executables, checkpoints, and config schema
aha3d check-config --config runs/my_room/run.json

# Preview resolved settings without executing
aha3d run --config runs/my_room/run.json --dry-run

# Recommended first try: `main` mode (room structure + major furniture first)
aha3d run --config runs/my_room/run.json --stage all --object-coverage main

# Paper / full experiment setting: full stages, `all` objects, 2 refinement rounds, `full` appearance
# (each output folder binds one config for safe resume, so pass a fresh --out when changing options)
aha3d run --config runs/my_room/run.json --out runs/my_room_full --stage all --object-coverage all --rounds 2 --appearance-mode full

# Optional: export an interactive standalone HTML viewer (use runs/my_room_full/... for the full run)
aha3d export-browser --scene runs/my_room/appearance/closed_loop/stages/material_lighting/scene.blend --out runs/my_room/browser_demo
```

## What Each Stage Produces

Single-view agent reference renders use up to 720 pixels on the shorter side (1280 × 720 for a 16:9 view). Comparison sheets keep each panel at its intended size. Camera calibration and source-pixel coordinates use the original image dimensions.

1. **Prep (`aha3d prep`)** — Extracts calibrated cameras (`cameras.json`), frames, and Pi3X reference point clouds (`reference_samples.npz`).
2. **Geometry (`--stage geometry`)** — Optionally fits a locked room shell (`shell_stage.enabled: true`), then authors and refines editable Blender furniture meshes with built-in visual (`preview_compare`) and physical contact (`contact_report`) checks.
3. **Appearance (`--stage appearance`)** — Fits the input lights before the first lighting proposal, then fits textures on the lighting winner. Adaptive lighting selection targets 3–8 views (`appearance.lighting_fit_views: null`). The controller authors inline procedural shaders, measures wood floors in 3D, and projects or repeats clean photo crops for patterned surfaces. It reviews damped RGB gains per root and refits light intensity and color temperature on the textured scene.
4. **Browser Export (`aha3d export-browser`)** — Bakes photo textures (and optional Cycles lighting) into atlases and packs an interactive zero-CDN `demo.html` viewer.

## Documentation

- [Documentation Site Home](docs/index.md) — Visual overview and quickstart
- [Agent-Guided Setup](docs/AGENT_GUIDE.md) — Let your coding agent configure and run AHA-3D for you
- [Setup & Installation](docs/SETUP.md) — Python, Blender, CUDA, Pi3X, SAM3, and Node.js prerequisites
- [Configuration & CLI Reference](docs/CONFIG.md) — `runtime.json`, `run.json`, `${ENV}` expansion, and all CLI flags
- [Pipeline Architecture](docs/PIPELINE.md) — Detailed walkthrough of Prep, Geometry, Appearance, and Browser Export
- [Browser Export Guide](docs/BROWSER_EXPORT.md) — Converting `.blend` scenes to interactive standalone HTML demos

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
│   ├── video_input/                 Geometry agent, coverage dispatch, compact appearance, window screens
│   ├── appearance/                  Photo-texturing, de-lighting, texture guards, Blender backends
│   ├── engine/ & workflow/          Decision threads, photometric fit, review & metrics
│   ├── blender/ & placement/        Camera, Cycles GPU execution, Workbench, contact checks
│   └── core/ & materials/           Subprocess helpers, grids, token tracking, PolyHaven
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
