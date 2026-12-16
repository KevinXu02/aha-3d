# Setup & Installation

## Prerequisites

| Component | Requirement | Needed for |
| --- | --- | --- |
| **OS** | Linux (Ubuntu 22.04+ or WSL2) | All stages |
| **Python** | 3.11+ | CLI, orchestration, tests |
| **Blender** | 5.x (validated with Blender 5.2) with bundled NumPy | Geometry, Appearance, Browser Export |
| **GPU** | NVIDIA GPU with CUDA driver (OptiX/CUDA Cycles & Vulkan/EGL Workbench) | Fast Cycles renders, GPU denoising, Pi3X, SAM3 |
| **Headless display** | `Xvfb` with `-displayfd` support (Ubuntu package `xvfb`) | Linux Workbench previews |
| **Agent CLI** | `codex` on `PATH` (authenticated) | Autonomous geometry and appearance stages |
| **Node.js** | 20+ with Playwright Chromium | Interactive browser export (`aha3d export-browser`) |
| **SAM3** | Separate Python env + SAM3 checkpoint | Geometry measurements, shell patches and optional Minimum Mode masks |
| **Pi3X** *(optional)* | Separate Python env + Pi3X repo & checkpoint | `aha3d prep` from raw video or photograph |

Geometry runs Codex with full local command access. Direct appearance launches one Codex session with write access to the author workspace.

## 1. Install AHA-3D Python Package

From the release source directory, install in editable mode:

```bash
# Geometry, direct appearance and Minimum Mode
pip install -e ".[pipeline]"
```

From the repository root, `pip install -r requirements-core.txt` installs the same extra with the core constraints. Install `.[reference]` for additional Open3D processing.

Optional `score_views` scoring uses OpenCLIP ViT-B-32 with OpenAI weights and AlexNet LPIPS. Install `pip install -e ".[pipeline,metrics]"` for these scores. The first score needs access to download the pretrained weights or populated model caches. To score in a separate environment, install `pip install -e ".[metrics]"` there and set `runtime.appearance_metrics.python` to its interpreter. Optional `HF_HOME` and `TORCH_HOME` fields select cache directories.

The CLI inherits the launch environment. To use the repository's optional Bash environment helper, run `source tools/env.sh` in the launching shell before invoking the CLI.

Verify the CLI is installed:

```bash
aha3d --help
```

## 2. Install Blender

Download Blender 5.x for Linux from [blender.org](https://www.blender.org/download/) and extract it and put its executable on `PATH`. Verify headless execution:

```bash
blender --version
```

## 3. Optional Model Environments

### Pi3X (for `aha3d prep`)

If you want to prepare reference geometry and cameras directly from raw videos or photographs, install the upstream Pi3X repository and weights into a dedicated Python environment (see `THIRD_PARTY.md` in the repository root). Note three paths for your runtime config:

- `pi3x.python`: Python executable inside the Pi3X environment
- `pi3x.repo`: local checkout directory of Pi3X
- `pi3x.checkpoint`: path to the Pi3X model checkpoint (required for `aha3d prep`)

### SAM3 for geometry and Minimum Mode

Shell fitting requires SAM3. Geometry also uses it for object measurements, and Minimum Mode can request object and window masks. Appearance-only runs can omit SAM3. For SAM3, install it in a dedicated environment and record both paths.

- `sam3.python`: Python executable inside the SAM3 environment
- `sam3.checkpoint`: path to the SAM3 weights file

### Browser Viewer Dependencies (for `aha3d export-browser`)

To bundle and validate interactive browser demos:

```bash
npm ci --prefix tools/roomkit_browser
(cd tools/roomkit_browser && npx playwright install chromium)
```

## 4. Create Your Local Runtime Profile

Generate `configs/runtime.local.json` (git-ignored) using the interactive wizard:

```bash
aha3d init
```

Or non-interactively with explicit flags:

```bash
aha3d init --non-interactive \
  --out configs/runtime.local.json \
  --blender blender \
  --gpu 0 \
  --pi3x-python "${PI3X_PYTHON}" \
  --pi3x-repo "${PI3X_REPO}" \
  --pi3x-checkpoint "${PI3X_CHECKPOINT}" \
  --sam3-python "${SAM3_PYTHON}" \
  --sam3-checkpoint "${SAM3_CHECKPOINT}" \
  --force
```

Verify your runtime configuration:

```bash
aha3d check-config --runtime configs/runtime.local.json
```

### GPU and Blender notes

- On a GPU in `Exclusive_Process` compute mode (`nvidia-smi --query-gpu=index,compute_mode --format=csv`) only one process may hold a CUDA context. Do not keep another CUDA process on a GPU that a run uses; its renders fail with "Failed to retain CUDA context".
- Blender's audio client needs a private local `XDG_RUNTIME_DIR`. `import aha3d` and `tools/env.sh` use a private directory under the system temporary directory for child processes; on network file systems without it, every Blender start can take minutes.
