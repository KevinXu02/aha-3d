# Configuration & CLI reference

Create one machine profile with `aha3d init`, then one run file per scene. The runtime profile holds executable paths, checkpoints and GPU choices. The run file binds the source observations, selected stages and output directory. Each output directory (`out`) is bound to its resolved configuration (`pipeline_binding.json`) for safe resume — always use a distinct `out` directory (or `--out`) when changing modes, object coverage, or refinement rounds. Prefer `aha3d init` over copying `configs/runtime.example.json` directly: unset `${ENV_VAR}` placeholders fail `aha3d check-config`, so set unused optional blocks (`pi3x`, `appearance_metrics`) to `null` if editing by hand.

!!! tip "First try vs. paper / experiment vs. GPT-Astra 6.3 configuration"
    - **Recommended first try (`main` mode)**: Pass `--object-coverage main` (or `"object_coverage": "main"` in `run.json`) to reconstruct the room shell and major furniture first at much lower runtime and token cost (optionally paired with `--coverage-mode agent`).
    - **Our experiments**: Use two geometry refinement rounds (`"max_refinement_rounds": 2` / `--rounds 2`), full stages (`aha3d prep`, `"shell_stage": {"enabled": true}`, `--stage all`, `"object_coverage": "all"`, `"coverage_mode": "parallel"`), and `"appearance": {"mode": "full"}` (`--appearance-mode full`).
    - **GPT-Astra 6.3 (`gpt-6.3-astra`)**: When using GPT-Astra 6.3, use `gpt-6.3-astra` for geometry and **`agent_direct` mode with `gpt-6.3-astra`** (`"joint_fit": "selective"`) for appearance/materials. Start directly from `configs/run.gpt-6.3-astra.example.json`, which configures all stages on `gpt-6.3-astra` with tuned per-stage reasoning efforts.

## Run modes

| Mode | Settings in `run.json` | Inputs and result |
| --- | --- | --- |
| Geometry and appearance (default) | Both stages enabled | Reconstruct geometry from calibrated frames, then fit materials and lighting to the selected scene. |
| Minimum Mode | `minimum.enabled = true` | One autonomous session starting with calibrated cameras and source photos. |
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

`--stage geometry|appearance|all|minimum` overrides stage selection for `run` and `check-config`. Choose an explicit stage if all stages are disabled or minimum and standard stages are enabled together.

## Minimum Mode

Copy [run.minimum.example.json](../configs/run.minimum.example.json) and set a fresh output path.
Supply a prepared `input.pi3x` or `input.frames` and `input.cameras`. A reference cloud and predictions
are optional. An explicit `input.reference` must exist. SAM3 is optional unless using text masks or
extracting window or blind masks. See the [tool index](minimum_tools/INDEX.md) for dependencies.

`minimum.enabled` defaults to false. Enabling it disables omitted geometry and appearance sections.
`minimum.model` defaults to `gpt-6.3-astra` when omitted or null. Override it with `--model`.
`reasoning_effort` accepts low, medium, high (default) or xhigh. Optional `task_instructions` adds text
to the prompt. Set `timeout_seconds` to a positive integer to limit the agent session and nested jobs.
Both optional fields default to null.

The session runs `codex exec --sandbox danger-full-access` with access to local tools, files and the
shared library. Use trusted inputs and helpers. The host checks the camera and portable assets in
`minimum/work/scene.blend` and writes `minimum_result.json`. Source fidelity remains unaccepted.
Repeating an unchanged completed run reuses its recorded scene.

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
| `gpu_job_places` | `null` → `3` | Positive integer or `null`. Maximum concurrent appearance Blender jobs per GPU. Their render sections take the exclusive GPU lock. |
| `gpu_lock` | `null` → `<tempdir>/aha3d-locks/gpu{gpu}.lock` | Lock path or `null`. Include the literal `{gpu}` for a lock per device. A single path uses the first chosen GPU. |
| `pi3x` | `null` | Object or `null`. Environment for preparing a bundle from raw media. |
| `pi3x.python` | Required in `pi3x` | Pi3X Python executable. Without a Pi3X block, prep uses `runtime.python`. |
| `pi3x.repo` | Required in `pi3x` | Directory containing the upstream Pi3X code. Prep also takes `--upstream`. |
| `pi3x.checkpoint` | `null` | Weights file or `null`. Prep requires this file or `--checkpoint`. |
| `sam3` | `null` | Object or `null`. Configure for object masks and measurements. `check-config` requires it for appearance or enabled geometry with shell fitting. |
| `sam3.python` | Required in `sam3` | SAM3 Python executable. |
| `sam3.checkpoint` | Required in `sam3` | SAM3 checkpoint file. |
| `appearance_metrics` | `null` | Object or `null`. Environment for OpenCLIP and LPIPS scoring. |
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
| `minimum` | Disabled | Optional object described under [Minimum Mode](#minimum-mode). |
| `geometry`, `appearance`, `export_browser` | Section defaults below | Objects. Omitting a section or supplying `null` uses its defaults. |

### Input

All six fields accept a nonempty path or `null`. Supply either a prepared Pi3X directory or both frames and cameras.

| Input field | Default | Meaning |
| --- | --- | --- |
| `video` | `null` | Original source media. During extraction, the path must match the Pi3X source recorded in `inputs.json`. |
| `frames` | `null` | Native frame manifest or directory containing `manifest.json`. If omitted, extract the indexed frames from the source in the bundle. |
| `cameras` | `null` → `<pi3x>/cameras.json` with a bundle | Calibrated cameras matching the frame slots. |
| `pi3x` | `null` | Prepared bundle directory. Appearance uses its `predictions.npz` for depth agreement when a bundle is supplied. |
| `reference` | `null` → `<pi3x>/reference_samples.npz` when available for shell fitting or Minimum Mode | Reference point samples for geometry and measurement. |
| `source_scene` | `null` | Existing calibrated Blender scene for appearance-only reconstruction. A full run uses the newly selected geometry. |

### Geometry

| Geometry field | Default | Allowed values and meaning |
| --- | --- | --- |
| `enabled` | `true` | Boolean. Include geometry in the default run mode. |
| `model` | `"gpt-6.2-astra"` | Nonempty model ID or `null` for the default. Authors and reviews geometry. |
| `reasoning_effort` | `"high"` | `low`, `medium`, `high`, `xhigh`. Main geometry controller and major furniture coverage workers. |
| `source_inventory_reasoning_effort` | `"medium"` (`"low"` if `reasoning_effort` is `"low"`) | `low`, `medium`, `high`, `xhigh`, or `null` for default. Initial source-object inventory pass. |
| `small_object_reasoning_effort` | `"medium"` (`"low"` if `reasoning_effort` is `"low"`) | `low`, `medium`, `high`, `xhigh`, or `null` for default. Non-furniture / small-object coverage workers. |
| `merge_reasoning_effort` | `"medium"` (`"low"` if `reasoning_effort` is `"low"`) | `low`, `medium`, `high`, `xhigh`, or `null` for default. Coverage merge conversations. |
| `coverage_mode` | `"parallel"` | `agent` uses one controller. `parallel` dispatches multiple coverage workers per round and costs significantly more tokens. `gpt-6.2-sol` is recommended for experimental parallel coverage. |
| `object_coverage` | `"all"` | **`"main"` is recommended for your first try** (room structure, major furniture and appliances only). `"all"` (used in our experiments) includes visible small objects. |
| `max_refinement_rounds` | `1` | Nonnegative integer episode limit, or `null` for no configured limit. Starter default is `1` to save cost; **our experiments use `2`** (`--rounds 2`). `0` skips refinement. An aborted episode spends a round. |
| `view_candidates_per_object` | `5` | Positive integer. Number of ranked recommendations for each object and default proposal page size. |
| `diagnostic_views_per_object` | `3` | Positive integer. Target for automatic diagnostics, fallback source views and worker depth or edit probes. Explicit slots and frozen comparisons keep their own views. |
| `auto_image_limit` | `8` | Positive integer. Limits automatic diagnostic previews, coverage source attachments and material return pages. Full evidence stays on disk. |
| `context_rotate_tokens` | `272000` | Positive integer or `null` for default. Rotate the geometry controller conversation at completed group/merge boundaries once the last turn's `input_tokens` reaches this threshold. At `272000`, Codex native `contextCompaction` takes precedence automatically (with host workflow/tool auto-resync); lower this value to force earlier fresh-thread rotation. |
| `episode_rotate_tokens` | `272000` | Positive integer or `null` for default. Rotate the geometry controller conversation at an episode boundary once the last turn's `input_tokens` reaches this threshold. |
| `shell_stage` | `{"enabled":true,"record":null,"model":"gpt-6.2-sol","reasoning_effort":"high","review_reasoning_effort":"medium"}` | Object or `null` to skip. In shared agent mode the default shell model is the geometry model. |
| `shell_stage.enabled` | `true` in the default block | Boolean, required when supplying a shell object. Enables structural shell fitting. |
| `shell_stage.record` | `null` | Reviewed shell record file or `null`. Requires an enabled shell and matching source/reference bindings. |
| `shell_stage.model` | `"gpt-6.2-sol"` in separate mode | Nonempty model ID or `null` for the default. Covers source-object inventory and shell preparation. Shared mode requires the geometry model. |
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

Refinement schedules major furniture and its coupled objects first. The initial run completes the configured rounds. An empty episode can close without a group review. From round two, the controller carries forward pending coverage and reopens object audit issues, unresolved targeted concerns and penetrations of at least 20 mm. Coupled furniture members reopen together. Up to four additional furniture units reopen by their best full-frame predicted-depth component score. A usable view with no editable hits selects zero additional units. Without a usable view, all furniture units reopen. A revision without its own observation checks the nearest inspected ancestor’s slots once at the episode boundary. Deferred roots reopen on a current penetration or surface overlap. A support gap alone does not reopen one. Only rounds ending in selection on the final candidate’s lineage count toward completion. A material-feedback repair uses the remaining episode budget. A deadline, resource budget or explicit partial stop can end the run early.

A `model_budget` object requires a `ledger` file path, positive finite `limit_usd`, `reserve_usd` and `request_timeout_seconds`, positive integer `max_answer_chars` and `max_requests`, and `rates_per_million` mapping each model ID to three nonnegative prices for uncached input, cached input and output tokens. Optional `stage_allowances` entries override the per-stage reservation floor (default `reserve_usd`) and `output_tokens` (default `8000`). Optional `long_context` applies `input_multiplier` and `output_multiplier` above `threshold_input_tokens` (default no threshold). These advanced settings pass through to the geometry controller. Use absolute paths for `initial_candidate`, `repair_seed` and the budget ledger when launching outside the project root.

### Appearance

| Appearance field | Default | Allowed values and meaning |
| --- | --- | --- |
| `enabled` | `true` | Boolean. Include appearance in the default run mode. |
| `mode` | `"full"` | `full`, `fast_analytical` or `agent_direct`. `fast_lighting` is deprecated and rejected. Override with `aha3d run --appearance-mode MODE`. |
| `model` | `"gpt-6.2-sol"` | Nonempty model ID or `null` for the default. Proposes and reviews lighting and materials. |
| `reasoning_effort` | `"high"` | `low`, `medium`, `high`, `xhigh`. |
| `joint_fit` | `"off"` | In `agent_direct`, choose `off` to keep the authored result or `selective` to fit regional lighting, material gains, roughness and bump strength. |
| `review_views` | `6` | Positive integer. Suggested direct author review count and maximum input views for selective fitting and validation together. |
| `lighting_fit_views` | `null` | Positive integer target view count, or `null` for adaptive selection targeting 3–8 fit views. Coverage, available frames and spacing can yield fewer views. |

- `full` (default) prefits initial light intensities, runs model proposals and reviews for lighting then textures, and finishes with joint light-intensity, albedo and 3D color-temperature fits.
- `fast_analytical` runs the joint fits without any appearance model calls. It starts with the geometry scene's lights and World and adds one soft ceiling-level area light if the scene has no Blender light objects. It holds material emission fixed and applies every fitted base-color gain without render scoring.

`fast_analytical` publishes without final keyframe renders, so its `final_metrics` are `null`. Score the published scene separately. The full and fast analytical modes use window glazing and visibly backlit blinds for window screens, run the usual keyframe preparation, and record the mode in `appearance_result.json`. Use a separate output directory when changing modes. The lighting agent authors fixture lights.

### Direct appearance

For a calibrated static scene, set the following fields under `appearance` in the run configuration (or start from the complete all-`gpt-6.3-astra` preset in `configs/run.gpt-6.3-astra.example.json`).

```json
{
  "mode": "agent_direct",
  "model": "gpt-6.3-astra",
  "reasoning_effort": "high",
  "joint_fit": "selective",
  "review_views": 6
}
```

Direct mode launches one Codex session with local code execution in the author directory. It reads the native input photos and edits UVs, materials and light sources in a separate Blender file. The author handles windows and preview selection. The host checks the packed scene, surface geometry and calibrated cameras. The original author file and report stay under `appearance/`. Use the scene path in `appearance/materials_result.json` for the selected result.

The Direct prompt asks the author to check for a shared camera color cast across multiple views before changing lamp colors or albedo. It suggests one global white balance and tint, with common fixture and daylight temperatures as starting points. These are authoring hints. Selective fitting leaves camera color management unchanged.

The author can search and run built-ins and shared helpers with the reconstruction script CLI. The shared library defaults to `runs/_tools/reconstruction-scripts/library`. Set `AHA3D_SCRIPT_LIBRARY` to an absolute path to reuse it across worktrees. The Direct prompt asks the author to inspect helpers and keep the library read-only.

For a crop with uneven illumination, the author can use the built-in `delight` helper. The JSON spec takes a `source` image path and optional `mask` (white pixels select the surface), `radius` in pixels and `render` aligned to the same crop. It divides out broad luminance variation in linear RGB. Providing a render enables the Full shading agreement check. The output includes `texture.png` and the decision in `result.json`. Use on selected swatches only. This approximation can also remove real color gradients.

Selective fitting reserves every third evenly spaced input view for validation. Fewer than three views keep the authored file. The host uses Cycles light group passes to estimate a separate power gain per lamp data block and World, jointly with RGB gains for diffuse materials supported by at least two views. Set the lamp object's `appearance_light_group` property to tie lamps in the same zone. Emissive materials remain fixed.

The host probes roughness (+0.14) and bump strength (×0.4) separately on supported Principled shaders, retaining texture links. Each change needs better highlight contrast or fine detail agreement in at least two fitting views and a 10% mean reduction in that error. The host compares the authored, calibrated and surface-adjusted results by mean absolute RGB error on reserved views. It keeps the authored scene unless a candidate improves that score. See `appearance/review_result.json` for trials and selection. No additional model calls or external evaluation images are used.

### Full appearance textures

The texture pass ranks keyframes by estimated visible 3D surface area and image quality. It authors inline Cycles materials for solid or uniform surfaces and foliage. For checks, stripes, chunky knit, rugs, wicker and textured floors, it favors a clean source-photo crop when one is available.

`box_repeat` measures and repeats a rectified swatch. When a proposal omits `auto_region`, large horizontal floor crops automatically qualify for enlargement to an evenly lit region. The proposal can also request `auto_region: true` explicitly. Gated de-lighting uses the measured tile size to choose a physical blur radius and skips tiles shorter than 0.65 m on either axis. `planar_complete` preserves observed pixels and fills missing parts from a rectified sample. For inline wood floors, calibrated floor measurements can supply the plank direction and spacing.

Eligible opaque textures receive damped RGB albedo gains, reviewed per root against rendered crops. `lock_color: true` on a material operation preserves its authored color. Joint fitting first attempts a light-intensity refit on the textured scene (`joint_light_fit_0`), then selects albedo gains, then attempts a 3D color-temperature fit per light group (`joint_light_cct_0`). Both light fits run on every joint pass and keep the incumbent when the fit does not improve it.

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

Run Pi3X on a video or single photograph to produce calibrated cameras and reference point clouds.

```bash
aha3d prep --video data/my_room.mp4 --out data/my_room/pi3x [--num-frames 32|64]
aha3d prep --image data/my_room.jpg --out data/my_room/pi3x
```

Flags: `--video` / `--image`, `--out`, `--runtime`, `--upstream`, `--checkpoint`, `--num-frames` (`32` or `64`), `--frame-indices`, `--pixel-limit` (default `255000`), `--confidence` (default `0.5`), `--dry-run`.

### `aha3d run`

Execute the selected reconstruction stages from a `run.json`.

```bash
aha3d run --config runs/my_room/run.json [--stage geometry|appearance|all|minimum] [--dry-run]
```

Run overrides include `--out`, `--runtime`, `--gpus`, `--stage`, `--model`, `--rounds`, `--coverage-mode parallel|agent`, `--object-coverage all|main`, `--appearance-mode full|fast_analytical|agent_direct`, `--export-browser`, and `--dry-run`. The `--appearance-mode` flag rejects the deprecated `fast_lighting` mode.

`--gpus` chooses the devices of this run: one index (`--gpus 2`), several (`--gpus 1,3`) or the CPU (`--gpus cpu`); a GPU the machine does not offer is an error. Without it a run uses the runtime's `gpus`, else its single `gpu`, and the CPU when no usable GPU is found.

When several rooms run on one machine, give every room the same list of all GPUs (for example, `--gpus 0,1,2,3`) so the shared GPU locks can balance jobs across devices.

### `aha3d export-browser`

Convert any saved `.blend` scene into a standalone interactive HTML demo.

```bash
aha3d export-browser --scene runs/my_room/appearance/closed_loop/stages/material_lighting/scene.blend --out runs/my_room/browser_demo [--bake-lighting]
```

Flags: `--scene`, `--out`, `--runtime`, `--bake-lighting`, `--bake-indirect`, `--no-albedo-bake`, `--static`, `--pack-html`, `--serve`, `--dry-run`.

## Agent-Guided Configuration

Coding agents can walk users through creating and modifying `runtime.local.json` and `run.json` automatically using `.agents/skills/aha3d-reconstruct/SKILL.md` (see [Agent-Guided Setup](AGENT_GUIDE.md)). The skill prompts only for missing machine paths and scene choices, runs `aha3d check-config`, previews with `--dry-run`, and launches the requested stages.
