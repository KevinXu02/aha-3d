# AHA-3D

Turn a room video or photos into an editable Blender scene. The [README Quickstart](https://github.com/KevinXu02/aha-3d/blob/1.1/README.md) includes a coding agent prompt and the single-room CLI workflow. Both cover preparation, validation, preview and reconstruction.

## Choose a workflow

| Task | Guide |
| --- | --- |
| Install dependencies or complete an existing machine profile | [Setup and installation](SETUP.md) |
| Choose stages, models, GPU settings or CLI overrides | [Configuration and CLI](CONFIG.md) |
| Prepare a video or photos of several rooms | [Multi-room preparation](PIPELINE.md#multi-room-preparation) |
| Use a prepared bundle, frames and cameras, or a calibrated scene | [Scene inputs](CONFIG.md#input) |
| Reconstruct with one or two sessions | [Minimum Mode](CONFIG.md#minimum-mode) and [tool index](minimum_tools/INDEX.md) |
| Bring a scan, floor plan, material catalog or GPU tool | [Local plugins](PLUGINS.md) |
| Interpret stage outputs and compare renders | [Pipeline](PIPELINE.md) and [appearance scoring](minimum_tools/appearance_and_scoring.md) |
| Inspect a layout or build a walkable site | [Browser Export and Real-Time Showcase](BROWSER_EXPORT.md) |
| Render camera shots and interaction videos | [Demo video skill](https://github.com/KevinXu02/aha-3d/blob/1.1/.agents/skills/aha3d-demo-videos/SKILL.md) |

## What the default run does

The inventory uses `medium` reasoning effort. Geometry, the optional room shell and Direct Appearance use `high`. Codex defaults to `gpt-6.3-astra`. See [Agent harnesses](HARNESSES.md) for other agents, models and effort settings.

The shell stage fits and locks walls, floor and ceiling from reference points before furniture authoring. [Parallel geometry](CONFIG.md#geometry) can incur substantial API costs. Choose `agent` for one controller. [Direct Appearance](CONFIG.md#appearance) authors materials and lighting in one Blender session. The default keeps the authored scene after review. The selective preset tests changes on held-out views.

## Preview Docs Locally

```bash
pip install -e ".[docs]"
mkdocs serve
```
