# External dependencies

This source bundle excludes third-party checkouts, installed packages,
model checkpoints and authentication state. Integration
adapters remain project code; they require the dependencies below separately.
Consult each upstream's current terms before acquiring or redistributing it.

Concrete installation steps and verification boundaries are in
[component installation](docs/SETUP.md).

| Component | Source | Role |
| --- | --- | --- |
| Agent Client Protocol | [Python SDK](https://github.com/agentclientprotocol/python-sdk) | Communication with [separately installed agents](docs/HARNESSES.md) |
| Blender | [project](https://www.blender.org/) | Asset authoring, assembly and rendering |
| Pi3/Pi3X | [upstream](https://github.com/yyfz/Pi3) | Image-only reference geometry/cameras |
| SAM 3 | [upstream](https://github.com/facebookresearch/sam3) | Optional object segmentation |
| OpenCLIP and LPIPS | [OpenCLIP](https://github.com/mlfoundations/open_clip), [LPIPS](https://github.com/richzhang/PerceptualSimilarity) | Appearance scoring and pretrained metric weights |
| Three.js and cannon-es | [Three.js](https://github.com/mrdoob/three.js), [cannon-es](https://github.com/pmndrs/cannon-es) | Bundled into the generated browser viewer |
| esbuild and Playwright | [esbuild](https://github.com/evanw/esbuild), [Playwright](https://github.com/microsoft/playwright) | Build the viewer and check the export in Chromium |
| Poly Haven | [asset library](https://polyhaven.com/) | Source of optional scanned materials |

PyTorch, NumPy, SciPy, Pillow, FFmpeg, trimesh, Embree (embreex), CUDA and other installed dependencies keep
their own licenses. Reusable asset manifests preserve source
provenance. The [Apache License 2.0](LICENSE) covers project-authored code
and assets. Third-party code and assets retain their own licenses.
