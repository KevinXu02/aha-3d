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
| **SAM3** | Separate Python env + local `sam3.pt` checkpoint | Object measurement & masks in geometry, room shell surface patches, and window glazing (*required by default* whenever shell fitting or appearance is enabled) |
| **Pi3X** *(optional)* | Separate Python env + Pi3X repo & `model.safetensors` checkpoint | `aha3d prep` from raw video or photograph |

Autonomous geometry and appearance stages launch Codex with local tools enabled, full workspace and command access, and no interactive approval prompts. On Ubuntu/WSL2, install `xvfb` for headless Workbench previews and make sure `codex` is authenticated:

```bash
sudo apt-get update && sudo apt-get install -y xvfb
codex login
```

## 1. Install AHA-3D Python Package

From the release source directory, upgrade `pip` (`pyproject.toml` uses PEP 639 license metadata requiring `setuptools>=77.0.3`) and install in editable mode:

```bash
# Pipeline and built-in appearance scorer
python -m pip install -U pip
pip install -e ".[pipeline,metrics]"
```

For geometry alone, install `pip install -e ".[pipeline]"`. From the repository root, `pip install -r requirements-core.txt` installs the same extra with the core constraints. Install `.[reference]` for additional Open3D processing.

Appearance scoring uses OpenCLIP ViT-B-32 with OpenAI weights and AlexNet LPIPS. The first score needs access to download the pretrained weights or populated model caches. To score in a separate environment, install `pip install -e ".[metrics]"` there and set `runtime.appearance_metrics.python` to its interpreter. Optional `HF_HOME` and `TORCH_HOME` fields select cache directories.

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

## 3. Model Environments (SAM3 & Optional Pi3X)

AHA-3D keeps heavy third-party vision models in their own Python environments and loads local checkpoint files from disk (never auto-downloading them mid-run). `.runtime/` and `/third_party/` are git-ignored if you keep environments and weights inside the checkout.

### SAM3 (required by default for shell patches & window glazing)

SAM3 is used across geometry (object masks/measurement and room-shell surface patches) and appearance (window pane cutting). `aha3d check-config` requires `runtime.sam3` whenever `appearance.enabled` or `geometry.shell_stage.enabled` is `true` (both `true` by default).

1. Create a dedicated Python 3.11+ environment with CUDA-enabled PyTorch and install upstream [SAM 3](https://github.com/facebookresearch/sam3):
   ```bash
   git clone https://github.com/facebookresearch/sam3.git third_party/sam3
   # Activate your dedicated SAM3 env (with CUDA PyTorch installed), then:
   pip install -e third_party/sam3 huggingface_hub Pillow numpy
   ```
2. Accept the model terms on [`facebook/sam3`](https://huggingface.co/facebook/sam3), authenticate (`hf auth login` or `huggingface-cli login`), and download the local `sam3.pt` checkpoint:
   ```bash
   python -c 'from huggingface_hub import hf_hub_download; hf_hub_download(repo_id="facebook/sam3", filename="sam3.pt", local_dir=".runtime/sam3")'
   ```
3. Record these two paths for `configs/runtime.local.json`:
   - `sam3.python`: Python executable inside the SAM3 environment
   - `sam3.checkpoint`: path to `.runtime/sam3/sam3.pt`

### Pi3X *(optional — needed for `aha3d prep` from raw video/photos)*

If you want to prepare reference geometry and calibrated cameras directly from raw videos or photographs (`aha3d prep`), set up a dedicated Python environment for upstream [Pi3 / Pi3X](https://github.com/yyfz/Pi3) (skip this if you already have a prepared Pi3X bundle or calibrated `frames` + `cameras`):

1. Clone upstream Pi3 and install the minimal inference dependencies in a dedicated CUDA PyTorch environment (Gradio and training extras are not required):
   ```bash
   git clone https://github.com/yyfz/Pi3.git third_party/Pi3
   # Activate your dedicated Pi3X env (with CUDA PyTorch + torchvision installed), then:
   pip install numpy Pillow opencv-python-headless safetensors huggingface_hub
   ```
2. Review the model card on [`yyfz233/Pi3X`](https://huggingface.co/yyfz233/Pi3X) and download `model.safetensors`:
   ```bash
   python -c 'from huggingface_hub import hf_hub_download; hf_hub_download(repo_id="yyfz233/Pi3X", filename="model.safetensors", local_dir=".runtime/pi3x")'
   ```
3. Record three paths for `configs/runtime.local.json`:
   - `pi3x.python`: Python executable inside the Pi3X environment
   - `pi3x.repo`: local checkout directory (`third_party/Pi3`)
   - `pi3x.checkpoint`: path to `.runtime/pi3x/model.safetensors` (required for `aha3d prep`)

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

!!! note "Avoid copying `configs/runtime.example.json` without editing placeholders"
    `configs/runtime.example.json` contains `${ENV_VAR}` placeholders for every optional block (`pi3x`, `appearance_metrics`). Leaving any `${VAR}` unset in `configs/runtime.local.json` causes `aha3d check-config` to fail. Prefer `aha3d init`, or replace placeholders with real paths and set unused optional blocks to `null`.

### GPU and Blender notes

- On a GPU in `Exclusive_Process` compute mode (`nvidia-smi --query-gpu=index,compute_mode --format=csv`) only one process may hold a CUDA context. Do not keep another CUDA process on a GPU that a run uses; its renders fail with "Failed to retain CUDA context".
- Blender's audio client needs a private local `XDG_RUNTIME_DIR`. `import aha3d` and `tools/env.sh` use a private directory under the system temporary directory for child processes; on network file systems without it, every Blender start can take minutes.
