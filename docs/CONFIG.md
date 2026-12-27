# Configuration & CLI reference

This reference covers the current [`1.1` branch](https://github.com/KevinXu02/aha-3d/tree/1.1). Hybrid `prep --source`, `--num-frames auto`, `--multi-room` and the `gpt-6.3-astra` geometry and shell defaults postdate the [`v1.1` tag](https://github.com/KevinXu02/aha-3d/tree/v1.1).

> **Execution access.** Agents can run local commands during preparation and reconstruction. Native Codex uses `--sandbox danger-full-access`. ACP permissions depend on the agent and task. The working directory does not confine filesystem access. Use only trusted agents, inputs and repositories.

Follow the [single-room Quickstart](https://github.com/KevinXu02/aha-3d/blob/1.1/README.md#manual-quickstart-cli) for raw video. Prepare the bundle before validating the scene. For calibrated data, go directly to [Input](#input).

Keep executable paths, checkpoints and GPU choices in one [machine profile](SETUP.md#machine-profile) based on `configs/runtime.example.json`. Give each scene a `run.json` and each configuration a distinct output directory. The standard [run.example.json](https://github.com/KevinXu02/aha-3d/blob/1.1/configs/run.example.json) needs only five fields.

```json
{
  "schema_version": 1,
  "name": "example_room",
  "out": "runs/example_room",
  "runtime": "configs/runtime.local.json",
  "input": { "pi3x": "data/example_room/pi3x" }
}
```

## Agent selection

The run-level `harness` defaults to `"native"` (Codex CLI). Set it to `"codex"` for Codex over ACP. `--harness NAME` or `--native` overrides the run default. Explicit `minimum.harness`, `geometry.harness`, `geometry.shell_stage.harness`, `geometry.workers.harness`, `geometry.merge.harness` and `appearance.harness` take precedence.

The model and effort defaults below describe Codex. Other ACP agents use their own model IDs and supported effort levels. For configuration examples and the effect of `--model`, see [Agent harnesses](HARNESSES.md).

For ACP, an optional positive integer `token_budget` on `geometry`, `minimum` or `appearance` limits reported tokens across that stage. A turn can exceed the remaining allowance. [Token accounting](HARNESSES.md#token-accounting) explains missing usage, parallel workers and budget limits.

## Run modes

| Mode | Settings in `run.json` | Inputs and result |
| --- | --- | --- |
| Geometry and appearance (default) | Both stages enabled | Reconstruct geometry from calibrated frames, then fit materials and lighting to the selected scene. |
| Minimum Mode | `minimum.enabled = true` | One or two sessions starting with calibrated cameras and photos. |
| Geometry only | `appearance.enabled = false` | Stop after geometry authoring and refinement. |
| Appearance only | `geometry.enabled = false` | Supply `input.source_scene` with the calibrated source camera, plus the corresponding frames and cameras or Pi3X bundle. Appearance can also reuse the saved geometry result in the same bound run. |
| Optional room shell | `geometry.shell_stage.enabled = true` (default) | Fit and lock walls, floor and ceiling before furniture authoring. Supply reference points or a Pi3X bundle. Set the switch to false to author the room directly. |
| Optional browser export | `export_browser.enabled = true` | Export the selected scene after the requested stages. For a saved scene, use [Browser Export](BROWSER_EXPORT.md). |

Validate the scene with `check-config` and preview the plan with `run --dry-run` before launching. Keep the same scene file, stage and runtime throughout. If all stages are disabled or Minimum Mode and standard stages are enabled together, choose an explicit `--stage` (`geometry`, `appearance`, `all` or `minimum`).

## Minimum Mode

Copy [run.minimum.example.json](https://github.com/KevinXu02/aha-3d/blob/1.1/configs/run.minimum.example.json) or add `"minimum": {"enabled": true}` to the five-field example. Set a fresh output path.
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

Each session uses the selected harness with local tools, files and the shared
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
| `harnesses` | [Presets](HARNESSES.md#choose-one-harness) | Map ACP harness names to executable and argument arrays. `native` is reserved. |
| `service_tier` | `null` | `"fast"` selects the native Codex tier or requests fast mode when advertised over ACP. `"default"` and `null` leave settings unchanged. A non-null `geometry.model_budget.service_tier` takes precedence for budgeted geometry calls. |
| `gpu_lock` | `null` → `<tempdir>/aha3d-locks/gpu{gpu}.lock` | Lock path or `null`. Include the literal `{gpu}` for a lock per device. A single path uses the first chosen GPU. |
| `pi3x` | `null` | Object or `null`. Environment for preparing a bundle from raw media. |
| `pi3x.python` | Required in `pi3x` | Pi3X Python executable. Without a Pi3X block, prep uses `runtime.python`. |
| `pi3x.repo` | Required in `pi3x` | Directory containing the upstream Pi3X code. Prep also takes `--upstream`. |
| `pi3x.checkpoint` | `null` | Weights file or `null`. Prep requires this file or `--checkpoint`. |
| `sam3` | `null` | Required for geometry with shell fitting. Also used for geometry measurements and optional Minimum Mode masks. |
| `sam3.python` | Required in `sam3` | SAM3 Python executable. |
| `sam3.checkpoint` | Required in `sam3` | SAM3 checkpoint file. |
| `plugins` | `{}` | Named [plugin profiles](PLUGINS.md#gpu-tools) with optional `python` and `checkpoint` paths. Only enabled plugins require their interpreters. |
| `appearance_metrics` | `null` | A [nonempty profile](SETUP.md#optional-scoring) enables OpenCLIP and LPIPS in `score_views`. Direct fitting uses RGB error. |
| `appearance_metrics.python` | `null` → `runtime.python` | Scorer executable or `null`. |
| `appearance_metrics.HF_HOME` | `null` → inherited cache settings | Directory or `null` for Hugging Face caches. An explicit directory selects its `hub` subdirectory for model downloads. |
| `appearance_metrics.TORCH_HOME` | `null` → inherited cache settings | Directory or `null` for PyTorch model caches. |

Geometry Workbench defaults to Vulkan for resolved GPU runs, including multi-GPU runs, and software rendering for CPU runs. Ambiguous NVIDIA device matches may require `vulkaninfo`. Vulkan and CUDA jobs can share VRAM. Set [`geometry.workbench_device`](#geometry) to choose the preview device explicitly.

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

All six fields accept a nonempty path or `null`. For a [prepared bundle](PLUGINS.md#prepared-bundles), set `input.pi3x` to its directory and clear stale overrides. For separate observations, replace the bundle path with `input.frames` and `input.cameras`. Supply `input.reference` for the default shell or set `geometry.shell_stage.enabled` to false. Both workflows skip raw prep.

| Input field | Default | Meaning |
| --- | --- | --- |
| `video` | `null` | Original source media. During extraction, the path must match the Pi3X source recorded in `inputs.json`. |
| `frames` | `null` → `<pi3x>/observations.json` when present | Native frame manifest or directory containing `manifest.json`. With null or omitted `frames` and no `video` override, prefer the bundle’s `observations.json`. Otherwise frame extraction uses the indexed source in `inputs.json` when no manifest is supplied. |
| `cameras` | `null` → `<pi3x>/cameras.json` with a bundle | Calibrated cameras matching the frame slots. |
| `pi3x` | `null` | Prepared bundle directory. Direct appearance can use photos and cameras without depth predictions. |
| `reference` | `null` → `<pi3x>/reference_samples.npz` when available for shell fitting or Minimum Mode | Reference point samples for geometry and measurement. |
| `source_scene` | `null` | Existing calibrated Blender scene for appearance-only reconstruction. A full run uses the newly selected geometry. |

### Geometry

Geometry and the optional shell are enabled by default and use `gpt-6.3-astra`. The default is one experimental parallel refinement round with up to six workers. Multiple workers can incur substantial API costs. Choose `coverage_mode: "agent"` for one controller.

For both coverage levels, agents are instructed to stop at the target room shell and the planes of doorways, archways and windows. They include frames, glazing and room-side fixtures and exclude adjoining rooms and outdoors unless explicitly requested. This instruction does not enforce geometric clipping.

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
| `parallel_workers` | `6` | Positive integer. Maximum zones and concurrent workers. The controller can handle a single group directly. |
| `object_coverage` | `"all"` | `all` includes visible small objects. `main` focuses on room structure, major furniture and appliances. |
| `max_refinement_rounds` | `1` | Nonnegative integer episode limit, or `null` for no configured limit. `0` skips refinement. An aborted episode spends a round. |
| `view_candidates_per_object` | `5` | Positive integer. Number of ranked recommendations for each object and default proposal page size. |
| `diagnostic_views_per_object` | `3` | Positive integer. Target for automatic diagnostics, fallback source views and worker probes. Explicit slots and frozen comparisons keep their own views. |
| `auto_image_limit` | `12` | Positive integer. Caps images per automatic evidence page. The 9 MP and 3.5 MB limits still apply. Originals stay on disk. |
| `context_rotate_tokens` | `200000` | Positive integer or `null` for default. Soft input-token threshold for changing conversations between groups, merges and reviews. |
| `episode_rotate_tokens` | `200000` | Positive integer or `null` for default. Rotate the geometry controller conversation at an episode boundary when the last turn reaches this input-token threshold. |
| `shell_stage` | `{"enabled":true,"record":null,"model":"gpt-6.3-astra","reasoning_effort":"high","review_reasoning_effort":"medium"}` | Object or `null` to skip. In shared agent mode the default shell model is the geometry model. |
| `shell_stage.enabled` | `true` in the default block | Boolean, required when supplying a shell object. Enables structural shell fitting. |
| `shell_stage.record` | `null` | Reviewed shell record file or `null`. Requires an enabled shell and matching source/reference bindings. |
| `shell_stage.model` | `"gpt-6.3-astra"` in separate mode | Nonempty model ID or `null` for the default. Covers source-object inventory and shell preparation. Shared mode requires the geometry model. |
| `shell_stage.reasoning_effort` | Inherit `geometry.reasoning_effort` (`"high"`) | `low`, `medium`, `high`, `xhigh`, or `null` to inherit. Applies to shell inventory and layout decisions. |
| `shell_stage.review_reasoning_effort` | `"medium"` (`"low"` if `shell_stage.reasoning_effort` is `"low"`) | `low`, `medium`, `high`, `xhigh`, or `null` for default. Applies to shell patch, layout and repair reviews. |
| `shell_stage.save_raw_candidates` | `false` | Set to `true` to save full SAM3 candidate masks for offline reselection. Selected masks and review evidence are always retained. |
| `shell_stage.repair_seed` | `null` | Prepared shell directory for a fresh review using its saved patches and planes. |
| `shell_stage.recovery_attempts` | `0` | Integer `0`, `1` or `2`. Extra attempts after a blocked shell validation. |
| `workbench_device` | `"gpu"` on GPU runs, otherwise `"cpu"` | `"cpu"` for software previews or `"gpu"` for Vulkan. GPU previews require a GPU in the resolved runtime. |
| `geometry_agent_mode` | `"separate"` | `separate` uses a preparation conversation. `shared` runs preparation in the modeling conversation. |
| `task_instructions` | `null` | Scene-specific instruction string for the geometry agent. |
| `model_budget` | `null` | USD admission budget for native Codex across all geometry roles, or `null`. |
| `geometry_deadline_unix` | `null` | Positive Unix timestamp in seconds, or `null` for no configured deadline. |
| `initial_candidate` | `null` | Saved candidate JSON path or `null`. Seeds geometry from a candidate with matching source and scene bindings. |

To request five automatic views per object, set `diagnostic_views_per_object` to `5` and `view_candidates_per_object` to at least `5`. Availability depends on visibility. The image limit affects delivery independently of measurement.

A `model_budget` object requires a `ledger` file path, positive finite `limit_usd`, `reserve_usd` and `request_timeout_seconds`, positive integer `max_answer_chars` and `max_requests`, and `rates_per_million` mapping each model ID to three nonnegative prices for uncached input, cached input and output tokens. Optional `stage_allowances` entries override the per-stage reservation floor (default `reserve_usd`) and `output_tokens` (default `8000`). Optional `long_context` applies `input_multiplier` and `output_multiplier` above `threshold_input_tokens` (default no threshold). An optional non-null `service_tier` overrides the runtime tier for the geometry controller. Only `"fast"` requests an explicit tier. Use absolute paths for `initial_candidate`, `repair_seed` and the budget ledger when launching outside the project root.

</details>

### Appearance

By default, one `agent_direct` session authors materials and lighting, reviews six views and keeps the authored scene (`joint_fit: "off"`). The host checks packing, geometry and cameras. The [Astra preset](https://github.com/KevinXu02/aha-3d/blob/1.1/configs/run.gpt-6.3-astra.example.json) sets `appearance.joint_fit` to `"selective"`. This needs at least three views to test edits on held-out photos. See [Direct appearance](PIPELINE.md#stage-3-direct-appearance) for selection and output files.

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

For selective fitting, set the same `appearance_light_group` custom property on Blender lamp objects that should share a power adjustment.

</details>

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

Use `--root` before the subcommand to change the project root. By default the CLI uses `$AHA3D_ROOT`, then `$INDOOR_PROJECT_ROOT`, then the repository root.

### `aha3d init`

Create a **missing** machine profile with `--out` (default `configs/runtime.local.json`). Add `--scaffold-run` with a new scene path to create both files. For an existing profile, [fill in missing fields](SETUP.md#machine-profile) to preserve `gpus`, `service_tier`, `appearance_metrics`, plugins and custom settings. **`--force` overwrites existing files**, including the requested scaffold.

The wizard also accepts `--non-interactive`, `--python`, `--blender`, `--gpu`, `--threads`, `--pi3x-python`, `--pi3x-repo`, `--pi3x-checkpoint`, `--sam3-python` and `--sam3-checkpoint`.

### `aha3d check-config`

Supply `--config` for a scene, `--runtime` for a machine profile or both. The check validates the schema, resolves environment placeholders and checks paths and executables. Use `--stage` as described under [Run modes](#run-modes). Add `--probe-agents` to open disposable ACP sessions and check configured model IDs and image support. Probing sends no model prompts. Native Codex only gets an executable check.

### `aha3d prep`

Pass a video, single photo or image directory to `--source` and a new bundle directory to `--out`. The CLI also accepts `--video` or `--image` in place of `--source`. For [multi-room preparation](PIPELINE.md#multi-room-preparation), use `--multi-room` with a fresh house directory and check `failed_rooms` before using the room files.

**Single-room `aha3d prep --emit-run-json` replaces any sibling `run.json`** in the parent of `--out`. For example, `--out data/my_room/pi3x` places the file at `data/my_room/run.json`. Omit this flag when using an existing or scaffolded scene file.

| Option | Behavior |
| --- | --- |
| `--num-frames auto` (default) | Adaptive 32×32 patch-SSIM selection. The default ceiling is 64 frames at up to 32 GiB of GPU memory, 128 above 32 through 70 GiB or when VRAM is unknown, and 192 above 70 GiB. |
| `--max-frames` | Set the automatic selection ceiling explicitly (integer ≥ 2). |
| `--num-frames N` | Request any integer ≥ 2, subject to available frames. The automatic VRAM ceilings apply only to automatic selection. |
| `--frame-indices` | JSON list of native video indices or image filenames. Incompatible with `--multi-room` and single photographs. |
| `--runtime`, `--upstream`, `--checkpoint` | Select the runtime profile or override the Pi3X repository and weights. |
| `--pixel-limit`, `--confidence` | Processed pixel budget (default `255000`) and point confidence threshold (default `0.5`). |
| `--harness NAME` or `--native` | Select the preparation agent and record the harness in generated run files. |
| `--model` | Model for anomaly repair and multi-room partitioning (Codex default `gpt-6.3-astra`). |
| `--dry-run` | Print the prep plan without running it. |

Inspect `prep_result.json` in each new bundle. A missing `diagnostics_bev.png` can leave a `diagnostics.bev_plot_warning`. When `needs_review` is true, prep attempts one automatic repair. If the selected executable is missing, it warns, keeps the initial bundle and records `repair.status` as `skipped`. Check the [diagnostics and repair result](PIPELINE.md#diagnostics-and-repair) before relying on the bundle.

### `aha3d run`

Supply `--config` and preview the compiled plan with `--dry-run` before execution. Use the same overrides on both invocations. These include `--out`, `--runtime`, `--stage`, `--model`, `--rounds`, `--coverage-mode` (`parallel` or `agent`), `--parallel-workers`, `--object-coverage` (`all` or `main`) and `--export-browser`.

Use `--gpus` with a single index, a comma-separated list or `cpu`. An unavailable GPU is an error. Without this flag the run uses the profile’s `gpus`, then `gpu`, falling back to CPU if no GPU is usable. For concurrent rooms, give each the same list of available devices (for example, `--gpus 0,1,2,3`) to share GPU locks.

### `aha3d export-browser`

Supply a saved `.blend` with `--scene` and a new directory with `--out`. HTML packaging is automatic. See [Browser Export](BROWSER_EXPORT.md#usage) for dependencies, examples and the `--runtime`, `--bake-lighting`, `--bake-indirect`, `--no-albedo-bake`, `--static`, `--serve` and `--dry-run` options.
