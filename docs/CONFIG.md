# Configuration & CLI reference

Create one machine profile with `aha3d init`, then one run file per scene. The runtime profile holds executable paths, checkpoints and GPU choices. The run file binds the source observations, selected stages and output directory. Use a distinct output directory for each configuration. Start from `configs/runtime.example.json` and `configs/run.example.json` (or `configs/run.gpt-6.3-astra.example.json` for an explicit preset with `"joint_fit": "selective"`).

A standard run file needs only 5 fields (`configs/run.example.json`), and Minimum Mode adds one block (`configs/run.minimum.example.json`):

```json
{
  "schema_version": 1,
  "name": "example_room",
  "out": "runs/example_room",
  "runtime": "configs/runtime.local.json",
  "input": { "pi3x": "data/example_room/pi3x" }
}
```

```json
{
  "schema_version": 1,
  "name": "example_room_minimum",
  "out": "runs/example_room_minimum",
  "runtime": "configs/runtime.local.json",
  "input": { "pi3x": "data/example_room/pi3x" },
  "minimum": { "enabled": true }
}
```

Setting `input.pi3x` automatically resolves `observations.json` (when present), `cameras.json`, and `reference_samples.npz`. Omitted `geometry`, `appearance`, and `export_browser` sections use their `gpt-6.3-astra` defaults below.

## Run modes

| Mode | Settings in `run.json` | Inputs and result |
| --- | --- | --- |
| Geometry and appearance (default) | Both stages enabled | Reconstruct geometry from calibrated frames, then fit materials and lighting to the selected scene. |
| Minimum Mode | `minimum.enabled = true` | One or two sessions starting with calibrated cameras and photos. |
| Native Isaac Sim | `isaacsim.enabled = true` | Independent headless USD, RTX and PhysX workflow. See `configs/run.isaacsim.example.json` and `tools/aha3d-isaacsim/SKILL.md` in the checkout. |
| Geometry only | `appearance.enabled = false` | Stop after geometry authoring and refinement. |
| Appearance only | `geometry.enabled = false` | Supply `input.source_scene` with the calibrated source camera, plus the corresponding frames and cameras or Pi3X bundle. Appearance can also reuse the saved geometry result in the same bound run. |
| Optional room shell | `geometry.shell_stage.enabled = true` (default) | Fit and lock walls, floor and ceiling before furniture authoring. Supply reference points or a Pi3X bundle. Set the switch to false to author the room directly. |
| Optional browser export | `export_browser.enabled = true` | Export the selected scene after the requested stages. Use `aha3d export-browser --scene … --out …` to export an existing scene independently. |

Use `aha3d prep` first if you have raw media without calibrated observations. Validate and preview the scene before launching it.

```bash
aha3d check-config --config runs/my_room/run.json
aha3d run --config runs/my_room/run.json --dry-run
aha3d run --config runs/my_room/run.json
```

`--stage geometry|appearance|all|minimum` overrides Blender stage selection for `run` and `check-config`. Choose an explicit stage if all stages are disabled or minimum and standard stages are enabled together. Use a dedicated run file for `--stage isaacsim`. Its plugin runtime, GPU and input settings are independent of the Blender prerequisites below.

## Minimum Mode

Copy [run.minimum.example.json](https://github.com/KevinXu02/aha-3d/blob/v1.1/configs/run.minimum.example.json) and set a fresh output path.
Supply a prepared `input.pi3x` or `input.frames` and `input.cameras`. A reference cloud and predictions
are optional. An explicit `input.reference` must exist. SAM3 is optional unless using text masks or
extracting window or blind masks. See the [tool index](minimum_tools/INDEX.md) for dependencies.

`minimum.enabled` defaults to false. Enabling it disables omitted geometry and appearance sections.
`minimum.model` defaults to `gpt-6.3-astra` when omitted or null. Override it with `--model`.
`reasoning_effort` accepts low, medium, high (default) or xhigh. Optional `task_instructions` adds text
to both prompts. `minimum.rounds` counts **total sessions**, 1 (default) or 2. Override it with
`--stage minimum --rounds 2`. Geometry still takes zero or more refinement rounds.
Optional `timeout_seconds` is a positive integer shared across sessions and nested jobs within
one invocation. Both `task_instructions` and `timeout_seconds` default to null.

Round 0 delivers a complete room. With two sessions its verified scene stays read-only in
`minimum/work_round0/`. A fresh agent inventories small objects, repairs contacts and polishes
matched views in `minimum/work/`. Retry an interrupted second round with the unchanged configuration
and output path to reuse verified round 0. Each `minimum/roundN/` holds the prompt, trace, report
and verification. Failed attempts record `failure.json` and are archived on retry.

Sessions run `codex exec --sandbox danger-full-access` with local tools, files and the shared
library. Use trusted inputs and helpers. The host checks camera calibration and portable assets.
The final scene is always `minimum/work/scene.blend`. After success, `minimum/minimum_result.json`
records sessions, timings and aggregate usage. Repeating the completed run reuses its scene.
Source fidelity remains unaccepted.

## Machine profile

The default file is `configs/runtime.local.json` (git-ignored). The tables give defaults for **omitted fields**. A required field has no implicit value. `aha3d init` suggests the current Python, Blender from `BLENDER_BIN` or PATH, and the first detected GPU index (otherwise 0). Executable names can be looked up on PATH. Config path fields resolved by the loader accept `~`, `$VAR`, and `${VAR}`. Relative paths resolve against the project root selected by `--root`.

| Runtime field | Default | Allowed values and meaning |
| --- | --- | --- |
| `schema_version` | Required | Integer `1`. |
| `python` | Required | Executable for the core environment (Python 3.11+). Virtualenv symlinks are preserved. |
| `blender` | Required | Blender 5.x executable for scene editing and rendering. |
| `workbench_blender` | `null` → `blender` | Executable or `null`. Select a separate Vulkan Workbench binary for geometry previews. |
| `gpu` | `0` | Nonnegative integer CUDA GPU index for a single-device run. |
| `gpus` | `null` → single `gpu` | Nonempty list of distinct nonnegative integer indices, or `null`. Spread CUDA jobs across the listed GPUs. |
| `threads` | `null` → automatic | Positive integer or `null`. CPU thread count for jobs using the runtime thread setting. `INDOOR_THREADS` takes precedence. |
| `service_tier` | `null` → `"default"` | `"default"`, `"fast"`, or `null`. Propagated to `codex exec` and `codex app-server` sessions. |
| `gpu_lock` | `null` → `<tempdir>/aha3d-locks/gpu{gpu}.lock` | Lock path or `null`. Include the literal `{gpu}` for a lock per device. A single path uses the first chosen GPU. |
| `pi3x` | `null` | Object or `null`. Environment for preparing a bundle from raw media. |
| `pi3x.python` | Required in `pi3x` | Pi3X Python executable. Without a Pi3X block, prep uses `runtime.python`. |
| `pi3x.repo` | Required in `pi3x` | Directory containing the upstream Pi3X code. Prep also takes `--upstream`. |
| `pi3x.checkpoint` | `null` | Weights file or `null`. Prep requires this file or `--checkpoint`. |
| `sam3` | `null` | Required for geometry with shell fitting. Also used for geometry measurements and optional Minimum Mode masks. |
| `sam3.python` | Required in `sam3` | SAM3 Python executable. |
| `sam3.checkpoint` | Required in `sam3` | SAM3 checkpoint file. |
| `plugins` | `{}` | Named [plugin profiles](PLUGINS.md#gpu-tools) with optional `python` and `checkpoint` paths. Only enabled plugins require their interpreters. |
| `appearance_metrics` | `null` | Optional environment for OpenCLIP and LPIPS in `score_views`. Direct fitting uses RGB error. |
| `appearance_metrics.python` | `null` → `runtime.python` | Scorer executable or `null`. |
| `appearance_metrics.HF_HOME` | `null` → inherited cache settings | Directory or `null` for Hugging Face caches. An explicit directory selects its `hub` subdirectory for model downloads. |
| `appearance_metrics.TORCH_HOME` | `null` → inherited cache settings | Directory or `null` for PyTorch model caches. |

`aha3d run --gpus` accepts `cpu`, one GPU index, or a comma-separated list. CUDA jobs use the CPU when no usable NVIDIA GPU is visible. Geometry Workbench uses Vulkan when the host exposes one NVIDIA GPU to NVML and the run resolves to it, and uses software rendering for CPU runs or hosts exposing multiple GPUs to NVML. GPU Workbench requires one visible NVIDIA GPU matching the Vulkan device. Its workers share eleven Workbench slots per GPU, including one reserved for standalone tools. Vulkan and CUDA jobs may share VRAM.

## Scene file

| Top-level field | Default | Allowed values and meaning |
| --- | --- | --- |
| `schema_version` | Required | Integer `1`. |
| `name` | Required | Nonempty scene name. |
| `out` | Required | Nonempty output directory path. The scaffold writes `runs/<name>`. |
| `runtime` | `null` | Runtime JSON path, profile name, or `null`. Without a selection, use `configs/runtime.local.json`, or `configs/runtime.json` if only that file exists. A name searches `configs/<name>.local.json`, `configs/<name>.json`, then `configs/runtime.<name>.json`. |
| `input` | Required | Object with calibrated observations. |
| `plugins` | `[]` | Ordered [plugin invocations](PLUGINS.md#quickstart-for-users). Each takes `id`, `path` and optional `enabled`, `files` and `params`. |
| `minimum` | Disabled | Optional object described under [Minimum Mode](#minimum-mode). |
| `geometry`, `appearance`, `export_browser` | Section defaults below | Objects. Omitting a section or supplying `null` uses its defaults. |

### Input

All six fields accept a nonempty path or `null`. Supply either a prepared Pi3X directory or both frames and cameras. Supplying `input.pi3x` automatically resolves `observations.json` (when present), `cameras.json`, and `reference_samples.npz`.

| Input field | Default | Meaning |
| --- | --- | --- |
| `video` | `null` | Original source media. During extraction, the path must match the Pi3X source recorded in `inputs.json`. |
| `frames` | `null` → `<pi3x>/observations.json` when present | Native frame manifest or directory containing `manifest.json`. When omitted with `input.pi3x`, resolves `<pi3x>/observations.json` if present, otherwise extracts the indexed frames from the source recorded in the bundle. |
| `cameras` | `null` → `<pi3x>/cameras.json` with a bundle | Calibrated cameras matching the frame slots. |
| `pi3x` | `null` | Prepared bundle directory. Auto-resolves `observations.json` (when present), `cameras.json`, and `reference_samples.npz`. Direct appearance needs photos and cameras and can run without depth predictions. |
| `reference` | `null` → `<pi3x>/reference_samples.npz` when available for shell fitting or Minimum Mode | Reference point samples for geometry and measurement. |
| `source_scene` | `null` | Existing calibrated Blender scene for appearance-only reconstruction. A full run uses the newly selected geometry. |

### Geometry

Defaults: `enabled: true`, `model: "gpt-6.3-astra"`, `shell_stage.model: "gpt-6.3-astra"` (`shell_stage.enabled: true`), `coverage_mode: "parallel"` (up to 6 workers), `object_coverage: "all"`, and `max_refinement_rounds: 1`.

<details markdown="1">
<summary>Advanced geometry parameters</summary>

| Geometry field | Default | Allowed values and meaning |
| --- | --- | --- |
| `enabled` | `true` | Boolean. Include geometry in the default run mode. |
| `model` | `"gpt-6.3-astra"` | Nonempty model ID or `null` for the default. Authors and reviews geometry. |
| `reasoning_effort` | `"high"` | `low`, `medium`, `high`, `xhigh`. Main geometry controller and major furniture coverage workers. |
| `source_inventory_reasoning_effort` | `"medium"` (`"low"` if `reasoning_effort` is `"low"`) | `low`, `medium`, `high`, `xhigh`, or `null` for default. Initial source-object inventory pass. |
| `small_object_reasoning_effort` | `"medium"` (`"low"` if `reasoning_effort` is `"low"`) | `low`, `medium`, `high`, `xhigh`, or `null` for default. Non-furniture / small-object coverage workers. |
| `merge_reasoning_effort` | `"medium"` (`"low"` if `reasoning_effort` is `"low"`) | `low`, `medium`, `high`, `xhigh`, or `null` for default. Coverage merge conversations. |
| `coverage_mode` | `"parallel"` | `agent` uses one controller. `parallel` lets the controller delegate coverage and typically costs more than single-agent or Minimum Mode. |
| `parallel_workers` | `6` | Positive upper bound N. The coordinator chooses 1 to N zones, can merge or repartition the proposal and may dispatch up to N workers. It can handle a single group directly at any size. |
| `object_coverage` | `"all"` | `all` includes visible small objects. `main` focuses on room structure, major furniture and appliances. |
| `max_refinement_rounds` | `1` | Nonnegative integer episode limit, or `null` for no configured limit. `0` skips refinement. An aborted episode spends a round. |
| `view_candidates_per_object` | `5` | Positive integer. Number of ranked recommendations for each object and default proposal page size. |
| `diagnostic_views_per_object` | `3` | Positive integer. Target for automatic diagnostics, fallback source views and worker depth or edit probes. Explicit slots and frozen comparisons keep their own views. |
| `auto_image_limit` | `12` | Positive integer. Automatic pages stop at the first of 12 images, 9 MP or 3.5 MB before base64. Lower this setting for smaller batches. JPEG previews use a 1280 px long side at most, quality 86 for RGB and 95 with 4:4:4 sampling for overlays. Originals stay on disk. |
| `context_rotate_tokens` | `200000` | Positive integer or `null` for default. Check the last turn’s input tokens at group and merge boundaries and before delivering a new render review or diagnostics. Rotation waits for queued pages. This is a soft threshold. |
| `episode_rotate_tokens` | `200000` | Positive integer or `null` for default. Rotate the geometry controller conversation at an episode boundary once the last turn's `input_tokens` reaches this threshold. |
| `shell_stage` | `{"enabled":true,"record":null,"model":"gpt-6.3-astra","reasoning_effort":"high","review_reasoning_effort":"medium"}` | Object or `null` to skip. In shared agent mode the default shell model is the geometry model. |
| `shell_stage.enabled` | `true` in the default block | Boolean, required when supplying a shell object. Enables structural shell fitting. |
| `shell_stage.record` | `null` | Reviewed shell record file or `null`. Requires an enabled shell and matching source/reference bindings. |
| `shell_stage.model` | `"gpt-6.3-astra"` in separate mode | Nonempty model ID or `null` for the default. Covers source-object inventory and shell preparation. Shared mode requires the geometry model. |
| `shell_stage.reasoning_effort` | Inherit `geometry.reasoning_effort` (`"high"`) | `low`, `medium`, `high`, `xhigh`, or `null` to inherit. Applies to shell inventory and layout decisions. |
| `shell_stage.review_reasoning_effort` | `"medium"` (`"low"` if `shell_stage.reasoning_effort` is `"low"`) | `low`, `medium`, `high`, `xhigh`, or `null` for default. Applies to shell patch, layout and repair reviews. |
| `shell_stage.save_raw_candidates` | `false` | Set to `true` to save full SAM3 candidate masks for offline reselection. Selected masks and review evidence are always retained. |
| `shell_stage.repair_seed` | `null` | Prepared shell directory for a fresh review using its saved patches and planes. |
| `shell_stage.recovery_attempts` | `0` | Integer `0`, `1` or `2`. Extra attempts after a blocked shell validation. |
| `geometry_agent_mode` | `"separate"` | `separate` uses a preparation conversation. `shared` runs preparation in the modeling conversation. |
| `task_instructions` | `null` | Scene-specific instruction string for the geometry agent. |
| `model_budget` | `null` | Model admission budget object described below, or `null`. |
| `geometry_deadline_unix` | `null` | Positive Unix timestamp in seconds, or `null` for no configured deadline. |
| `initial_candidate` | `null` | Saved candidate JSON path or `null`. Seeds geometry from a candidate with matching source and scene bindings. |

For five automatic views per object, set `diagnostic_views_per_object` to `5` and keep `view_candidates_per_object` at `5` or higher. Automatic single-object ranking can only use visible candidates. Parallel workers have shortcuts for bounds, contacts, depth and scratch edits. Depth and edit probes reuse assigned views when available. Repeat views use compact edit comparisons and retain the full comparison on disk. The image limit controls delivery independently of how many views are measured.

Observed support and penetration keep local objects together, including nested stacks. Shared surfaces such as walls, floor finishes and rugs do not join separate assemblies. The controller groups assemblies by distance, inventory region and estimated review effort. Parallel mode leaves protected shell roots with the coordinator and dispatches all pending zones from one parent by default. The coordinator can adjust the proposed partition before dispatch. In agent mode the controller reviews the entire queue, including shell roots.

From Round 2 onward, the controller reopens every root in the coverage queue, including earlier acceptances. Previous decisions remain available for context. A nonempty queue requires at least one group review on the selected revision in the current round. The final round must clear all pending groups.

Each later round also has mandatory reviews before it can end. These cover object audit issues, unresolved targeted concerns, penetrations of at least 20 mm and deferred roots with a current penetration or surface overlap. A support gap alone does not make a review mandatory. Depth evidence adds affected roots in those furniture units and in up to four more units ranked by predicted-depth error. A usable view with no editable hits adds none. Without usable depth, all furniture units require review. Direct supports and penetration partners in the same cluster can also be required. A revision without its own observation checks the nearest inspected ancestor’s slots once at the round boundary.

Only rounds ending in selection on the final candidate’s lineage count toward completion. A material-feedback repair uses the remaining episode budget. A deadline, resource budget or explicit partial stop can end the run early.

A `model_budget` object requires a `ledger` file path, positive finite `limit_usd`, `reserve_usd` and `request_timeout_seconds`, positive integer `max_answer_chars` and `max_requests`, and `rates_per_million` mapping each model ID to three nonnegative prices for uncached input, cached input and output tokens. Optional `stage_allowances` entries override the per-stage reservation floor (default `reserve_usd`) and `output_tokens` (default `8000`). Optional `long_context` applies `input_multiplier` and `output_multiplier` above `threshold_input_tokens` (default no threshold). These advanced settings pass through to the geometry controller. Use absolute paths for `initial_candidate`, `repair_seed` and the budget ledger when launching outside the project root.

</details>

### Appearance

Defaults: `enabled: true`, `model: "gpt-6.3-astra"`, `reasoning_effort: "high"`, `joint_fit: "off"`, and `review_views: 6`.

<details markdown="1">
<summary>Advanced appearance parameters</summary>

| Appearance field | Default | Allowed values and meaning |
| --- | --- | --- |
| `enabled` | `true` | Boolean. Include appearance in the default run mode. |
| `model` | `"gpt-6.3-astra"` | Nonempty model ID or `null` for the default. Authors materials and lighting in Blender. |
| `reasoning_effort` | `"high"` | `low`, `medium`, `high`, `xhigh`. |
| `task_instructions` | `null` | Scene-specific instruction string for the appearance agent. |
| `joint_fit` | `"off"` | Choose `off` to keep the authored result or `selective` to fit regional lighting, material gains, roughness and bump strength. |
| `review_views` | `6` | Positive integer. Suggested direct author review count and maximum input views for selective fitting and validation together. |

</details>

### Direct appearance

The all-Astra 6.3 preset in `configs/run.gpt-6.3-astra.example.json` enables selective fitting. To enable it in another run, use these settings under `appearance`.

```json
{
  "model": "gpt-6.3-astra",
  "reasoning_effort": "high",
  "joint_fit": "selective",
  "review_views": 6
}
```

`agent_direct` launches one Codex session with local code execution in the author directory. It reads the native input photos and edits UVs, materials and light sources in a separate Blender file. The author handles windows and preview selection. The host checks the packed scene, surface geometry and calibrated cameras. The packed file stays in `appearance/author/authored.blend`. The host records usage in `appearance/author.json` and the author writes `appearance/report.md`. Use the scene path in `appearance/materials_result.json` for the selected result.

The authoring prompt asks the author to check for a shared camera color cast across multiple views before changing lamp colors or albedo. It suggests one global white balance and tint, with common fixture and daylight temperatures as starting points. These are authoring hints. Selective fitting leaves camera color management unchanged.

The author can search and run built-ins and shared helpers with the reconstruction script CLI. The shared library defaults to `runs/_tools/reconstruction-scripts/library`. Set `AHA3D_SCRIPT_LIBRARY` to an absolute path to reuse it across worktrees. The authoring prompt asks the author to inspect helpers and keep the library read-only.

For a crop with uneven illumination, the author can use the built-in `delight` helper. The JSON spec takes a `source` image path and optional `mask` (white pixels select the surface), `radius` in pixels and `render` aligned to the same crop. It divides out broad luminance variation in linear RGB. Providing a render enables the shading agreement check. The output includes `texture.png` and the decision in `result.json`. Use on selected swatches only. This approximation can also remove real color gradients.

Selective fitting reserves every third evenly spaced input view for validation. Fewer than three views keep the authored file. The host uses Cycles light group passes to estimate a separate power gain per lamp data block and World, jointly with RGB gains for diffuse materials supported by at least two views. Set the lamp object's `appearance_light_group` property to tie lamps in the same zone. Emissive materials remain fixed.

The host probes roughness (+0.14) and bump strength (×0.4) separately on supported Principled shaders, retaining texture links. Each change needs better highlight contrast or fine detail agreement in at least two fitting views and a 10% mean reduction in that error. The host compares the authored, calibrated and surface-adjusted results by mean absolute RGB error on reserved views. It keeps the authored scene unless a candidate improves that score. See `appearance/review_result.json` for trials and selection. No additional model calls or external evaluation images are used.

### Browser export

| Export field | Default | Allowed values and meaning |
| --- | --- | --- |
| `enabled` | `false` | Boolean. Export the selected scene at the end of the run. |
| `bake_lighting` | `false` | Boolean. Bake scene lighting into material atlases in Cycles. Requires albedo baking. |
| `bake_indirect` | `false` | Boolean. Bake indirect daylight and a diffuse room probe. |
| `no_albedo_bake` | `false` | Boolean. Skip color atlases and use a single color for image-driven materials. |
| `static` | `false` | Boolean. Make all objects immovable, disable joints, include furniture in the indirect bake and suppress realtime shadow overlays on baked lighting. |
| `out` | `null` → `<run.out>/browser_demo` | Destination directory path or `null`. |

## CLI Commands

Global option: `--root <dir>` (defaults to repository root or `$AHA3D_ROOT`).

### `aha3d init`

Generate a machine-local runtime profile and optional starter `run.json`.

```bash
aha3d init [--out configs/runtime.local.json] [--scaffold-run runs/my_room/run.json]
aha3d init --non-interactive --blender blender --gpu 0 [--force]
```

Flags: `--non-interactive`, `--python`, `--blender`, `--gpu`, `--threads`, `--pi3x-python`, `--pi3x-repo`, `--pi3x-checkpoint`, `--sam3-python`, `--sam3-checkpoint`, `--scaffold-run`, `--force`.

### `aha3d check-config`

Validate schema, resolve `${ENV}` placeholders, and verify executables and input files on disk.

```bash
aha3d check-config --config runs/my_room/run.json [--stage geometry|appearance|all|minimum] [--runtime configs/runtime.local.json]
aha3d check-config --runtime configs/runtime.local.json
```

### `aha3d prep`

Run native hybrid Pi3X prep on a video, single photograph, or image directory to produce calibrated cameras, reference point clouds, and post-reconstruction diagnostics.

```bash
aha3d prep --source data/my_room.mp4 --out data/my_room/pi3x [--num-frames auto|N]
aha3d prep --source data/my_room_photos/ --out data/my_room/pi3x
aha3d prep --source data/my_room.jpg --out data/my_room/pi3x
aha3d prep --source house/ --out data/house --multi-room
```

- **Unified input**: `--source <video | image | directory>` accepts a video file, single photograph, or directory of images (`--video` and `--image` remain accepted).
- **Frame selection (`--num-frames auto|N`)**: removes the old 32/64 cap and defaults to `auto` using built-in 32×32 patch-SSIM adaptive selection (or pass any integer `N >= 2`). Image directories emit a native `observations.json` that `input.pi3x` resolves automatically.
- **Post-diagnostics & `on_anomaly` repair**: every prep run writes `diagnostics.json` and `diagnostics_bev.png`. When anomalies are flagged (`needs_review: true`), built-in `on_anomaly` 1-pass agentic repair invokes Codex (`gpt-6.3-astra`) to inspect `diagnostics_bev.png`, fix floor alignment or drop outlier frames, archive attempt 1, and re-run diagnostics.
- **Multi-room mode (`--multi-room`)**: `aha3d prep --source house/ --out data/house --multi-room` uses a Master GPT-6.3 Agent to split a multi-room capture into individual rooms, writes `house_manifest.json` (`room_frames`, `bridge_frames`, `detail_frames`, `rejected_frames`), runs per-room Pi3X + diagnostics, and emits standard single-room `rooms/<room_id>/run.json` files ready for `aha3d run`.

Flags: `--source` (or `--video` / `--image`), `--out`, `--multi-room`, `--emit-run-json`, `--model` (default `gpt-6.3-astra`), `--runtime`, `--upstream`, `--checkpoint`, `--num-frames` (`auto` or integer `>= 2`), `--max-frames`, `--frame-indices`, `--pixel-limit` (default `255000`), `--confidence` (default `0.5`), `--dry-run`.

### `aha3d run`

Execute the selected reconstruction stages from a `run.json`.

```bash
aha3d run --config runs/my_room/run.json [--stage geometry|appearance|all|minimum] [--dry-run]
```

Run overrides include `--out`, `--runtime`, `--gpus`, `--stage`, `--model`, `--rounds`, `--coverage-mode parallel|agent`, `--parallel-workers N`, `--object-coverage all|main`, `--export-browser`, and `--dry-run`.

`--gpus` chooses the devices of this run: one index (`--gpus 2`), several (`--gpus 1,3`) or the CPU (`--gpus cpu`); a GPU the machine does not offer is an error. Without it a run uses the runtime's `gpus`, else its single `gpu`, and the CPU when no usable GPU is found.

When several rooms run on one machine, give every room the same list of all GPUs (for example, `--gpus 0,1,2,3`) so the shared GPU locks can balance jobs across devices.

### `aha3d export-browser`

Convert any saved `.blend` scene into a standalone interactive HTML demo.

```bash
scene=$(python -c 'import json; print(json.load(open("runs/my_room/appearance/materials_result.json"))["scene"])')
aha3d export-browser --scene "$scene" --out runs/my_room/browser_demo [--bake-lighting]
```

Flags: `--scene`, `--out`, `--runtime`, `--bake-lighting`, `--bake-indirect`, `--no-albedo-bake`, `--static`, `--pack-html`, `--serve`, `--dry-run`.

## Agent-Guided Configuration

Coding agents can walk users through creating and modifying `runtime.local.json` and `run.json` automatically using `.agents/skills/aha3d-reconstruct/SKILL.md` (see [Agent-Guided Setup](AGENT_GUIDE.md)). The skill prompts only for missing machine paths and scene choices, runs `aha3d check-config`, previews with `--dry-run`, and launches the requested stages.
