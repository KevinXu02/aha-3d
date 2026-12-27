# Setup & Installation

> **Execution access.** Agents can run local commands during preparation and reconstruction. Native Codex uses `--sandbox danger-full-access`. ACP permissions depend on the agent and task. The working directory does not confine filesystem access. Use only trusted agents, inputs and repositories.

For a new installation and one raw video, follow the [single-room Quickstart](https://github.com/KevinXu02/aha-3d/blob/1.1/README.md#manual-quickstart-cli). Use this guide to prepare dependencies or complete an existing installation.

## Prerequisites

| Component | Requirement | Needed for |
| --- | --- | --- |
| **OS** | Linux (Ubuntu 22.04+ or WSL2) | All stages |
| **Python** | 3.11+ | CLI, orchestration, tests |
| **Blender** | 5.x (validated with Blender 5.2) with bundled NumPy | Geometry, Appearance, Browser Export |
| **GPU** | NVIDIA GPU with CUDA driver (OptiX/CUDA Cycles & Vulkan/EGL Workbench) | Fast Cycles renders, GPU denoising, Pi3X, SAM3 |
| **Headless display** | `Xvfb` with `-displayfd` support (Ubuntu package `xvfb`) | Linux Workbench previews |
| **Agent CLI** | One authenticated [agent harness](HARNESSES.md) on `PATH` | Reconstruction, multi-room partitioning and automatic prep repair |
| **Node.js** | 20+ with Playwright Chromium | Interactive browser export (`aha3d export-browser`) |
| **SAM3** | Separate Python env + SAM3 checkpoint | Geometry measurements, shell patches and optional Minimum Mode masks |
| **Pi3X** *(optional)* | Separate Python env + Pi3X repo & checkpoint | `aha3d prep` from a video, photo or image directory |

## Install the Python package

From the repository root, use `pip install -e ".[pipeline]"` for geometry, Direct Appearance and Minimum Mode. Alternatively, `pip install -r requirements-core.txt` installs the same extra with the core constraints. Install `.[reference]` for additional Open3D processing.

Install the [Codex CLI](https://github.com/openai/codex) and sign in for the default native workflow. For [optional ACP agents](HARNESSES.md), run `pip install -e ".[pipeline,acp]"` and install the selected agent separately. Codex over ACP uses `npm install -g @agentclientprotocol/codex-acp` and `--harness codex`.

The CLI inherits the launch environment. To use the optional Bash environment helper, run `source tools/env.sh` in the launching shell. Verify the installation with `aha3d --help`.

### Optional scoring

For CLIP and LPIPS in [`score_views`](minimum_tools/appearance_and_scoring.md), run `pip install -e ".[pipeline,metrics]"` and set a **nonempty** `runtime.appearance_metrics` profile, even when using the main Python. For example, add `"appearance_metrics": {"python": "python"}` to the runtime file if `python` on `PATH` runs that environment. For a separate environment, run `pip install -e ".[metrics]"` there and specify its interpreter.

The first score needs access to download OpenCLIP ViT-B-32 (OpenAI weights) and AlexNet LPIPS weights or populated caches. Optional `HF_HOME` and `TORCH_HOME` fields select cache directories. RGB errors alone need no metrics profile.

## Install Blender

Download Blender 5.x for Linux from [blender.org](https://www.blender.org/download/) and put the extracted executable on `PATH`. Check the version with the following command.

```bash
blender --version
```

## Model environments

### Pi3X for raw media

If you want to prepare reference geometry and cameras directly from raw videos or photographs, install the upstream Pi3X repository and weights into a dedicated Python environment (see `THIRD_PARTY.md` in the repository root). Record these paths for your runtime config.

- `pi3x.python`: Python executable inside the Pi3X environment
- `pi3x.repo`: local checkout directory of Pi3X
- `pi3x.checkpoint`: path to the Pi3X model checkpoint (required for `aha3d prep`)

### SAM3 for geometry and Minimum Mode

Shell fitting requires SAM3. Geometry also uses it for object measurements, and Minimum Mode can request object and window masks. Appearance-only runs can omit SAM3. For SAM3, install it in a dedicated environment and record both paths.

- `sam3.python`: Python executable inside the SAM3 environment
- `sam3.checkpoint`: path to the SAM3 weights file

### Browser viewer dependencies

For standalone HTML export, follow [Browser Export prerequisites](BROWSER_EXPORT.md#prerequisites).

## Machine profile

**Existing profile.** Edit only missing fields in `configs/runtime.local.json` (git-ignored). Preserve `gpus`, `service_tier`, `appearance_metrics`, `plugins` and other local settings. Decline overwrite prompts. The `--force` flag replaces the profile and any requested scaffold.

To add a scene without running `init` again, copy `configs/run.example.json` to a new `runs/my_room/run.json`. Set `name` to `my_room`, `out` to `runs/my_room` and `input.pi3x` to `data/my_room/pi3x` for the Quickstart. Keep the runtime path pointed at your profile.

**Missing profile.** Use the Quickstart’s `--scaffold-run` option for a new profile and scene together. For the profile alone, run the interactive wizard.

```bash
aha3d init
```

For non-interactive setup, set the environment variables below to the paths you collected and adjust the Blender executable and GPU index. Omit the Pi3X or SAM3 flags only when those environments are unnecessary.

```bash
aha3d init --non-interactive \
  --out configs/runtime.local.json \
  --blender blender \
  --gpu 0 \
  --pi3x-python "${PI3X_PYTHON}" \
  --pi3x-repo "${PI3X_REPO}" \
  --pi3x-checkpoint "${PI3X_CHECKPOINT}" \
  --sam3-python "${SAM3_PYTHON}" \
  --sam3-checkpoint "${SAM3_CHECKPOINT}"
```

Check the machine profile before preparing inputs.

```bash
aha3d check-config --runtime configs/runtime.local.json
```

Use a fresh directory for each bundle and run. **`aha3d prep --emit-run-json` replaces any sibling `run.json`** in the bundle’s parent directory. For example, `--out data/my_room/pi3x` with that option writes `data/my_room/run.json`. Omit it when using your own scene file.

### GPU and Blender notes

- On a GPU in `Exclusive_Process` compute mode (`nvidia-smi --query-gpu=index,compute_mode --format=csv`) only one process may hold a CUDA context. A competing CUDA process can cause renders to fail with "Failed to retain CUDA context".
- Blender's audio client needs a private local `XDG_RUNTIME_DIR`. `import aha3d` and `tools/env.sh` use a private directory under the system temporary directory for child processes. Without it, every Blender start on a network file system can take minutes.
