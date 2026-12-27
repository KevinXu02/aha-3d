# AHA-3D

<p>
  <a href="https://kevinxu02.github.io/real2sim-indoor-site/aha3d/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-green?style=for-the-badge"></a>
  <a href="https://arxiv.org/abs/2612.15487"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.15487-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="docs/index.md"><img alt="Docs" src="https://img.shields.io/badge/Docs-read-blue?style=for-the-badge"></a>
  <a href="configs/run.example.json"><img alt="Example config" src="https://img.shields.io/badge/Example_config-run.example.json-teal?style=for-the-badge"></a>
</p>

AHA-3D turns a room video or photos into an **editable Blender scene** with furniture, materials and lighting. You can inspect the result in a browser or build a first-person walkthrough.

These instructions cover the current [`1.1` branch](https://github.com/KevinXu02/aha-3d/tree/1.1). Hybrid `prep --source`, `--num-frames auto`, `--multi-room` and the `gpt-6.3-astra` geometry and shell defaults arrived after the [`v1.1` tag](https://github.com/KevinXu02/aha-3d/tree/v1.1). The [paper release](https://github.com/KevinXu02/aha-3d/tree/v1.0) is `v1.0`.

## Quickstart

> **Execution access.** Agents can run local commands during preparation and reconstruction. Native Codex uses `--sandbox danger-full-access`. ACP permissions depend on the agent and task. The working directory does not confine filesystem access. Use only trusted agents, inputs and repositories.

**Native Codex is the default.** Install the Codex CLI and sign in. The quickstart uses its built-in app-server and `exec`.

For [optional ACP agents](docs/HARNESSES.md), install `pip install -e ".[pipeline,acp]"` and your chosen adapter. Pass `--harness codex`, `--harness opencode`, `--harness claude` or `--harness omp` to `prep`, `check-config` and `run`.

### Run with a coding agent

Open the repository in Codex, Claude Code or Antigravity and paste this prompt.

> Read `.agents/skills/aha3d-reconstruct/SKILL.md` and help me set up AHA-3D and reconstruct my room from `data/my_room.mp4`.

The [reconstruction skill](.agents/skills/aha3d-reconstruct/SKILL.md) checks dependencies, asks for missing paths and scene choices, and sets up the machine and scene profiles. It prepares raw media, validates the configuration and previews the plan before launching the requested stages.

### Manual Quickstart (CLI)

For one room, start at the repository root with `data/my_room.mp4`. Follow [Setup](docs/SETUP.md) for Linux or WSL2, Python 3.11+, Blender 5.x, an NVIDIA CUDA GPU, Pi3X, SAM3 and your chosen agent. Headless Linux previews need Xvfb.

This example assumes a new machine profile and unused bundle and run directories. If you already have a profile, [keep it and create just the scene file](docs/SETUP.md#machine-profile). Otherwise enter both Pi3X and SAM3 paths at the prompts. Run one line at a time, stop on errors and review the preview before the last command.

**Parallel geometry can be expensive.** The default is one refinement round with up to six workers, each making model calls. To use one controller, set `geometry.coverage_mode` to `"agent"` in the generated run file before validation.

```bash
pip install -e ".[pipeline]"
aha3d init --scaffold-run runs/my_room/run.json
aha3d prep --source data/my_room.mp4 --out data/my_room/pi3x
aha3d check-config --config runs/my_room/run.json
aha3d run --config runs/my_room/run.json --dry-run
aha3d run --config runs/my_room/run.json
```

Open the Blender file named by **`scene` in `runs/my_room/appearance/materials_result.json`**. In `geometry/geometry_result.json`, `completed_G` records coverage and render review. Formal acceptance remains pending. Check `quality_status` and `unresolved_quality_findings` separately.

By default, agents inventory and model visible objects down to small items. They are instructed to stop at the target room’s shell and the planes of doorways, archways and windows, excluding adjoining rooms and outdoors unless requested. This instruction does not enforce geometric clipping.

## Other workflows

| Goal | Where to start |
| --- | --- |
| Use one or two sessions with calibrated photos | [Minimum Mode](docs/CONFIG.md#minimum-mode) |
| Split a house capture with `--multi-room` | [Multi-room preparation](docs/PIPELINE.md#multi-room-preparation) |
| Start from a prepared bundle or frames and cameras | [Input settings](docs/CONFIG.md#input) and [bundle format](docs/PLUGINS.md#prepared-bundles) |
| Change the optional room shell, models, stages or fitting | [Configuration and CLI](docs/CONFIG.md) and [pipeline outputs](docs/PIPELINE.md) |
| Add a floor plan, scan or local tool | [Plugins](docs/PLUGINS.md) and [plugin skill](.agents/skills/aha3d-plugins/SKILL.md) |
| Inspect a layout in a standalone `demo.html` | [Browser Export](docs/BROWSER_EXPORT.md) |
| Build a walkable WebGL2 site | [Real-Time Showcase](.agents/skills/aha3d-realtime-showcase/SKILL.md) |

See the [documentation index](docs/index.md) for tool guides and local site preview.

## Citation

Please cite AHA-3D if you use it in your research.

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
