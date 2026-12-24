---
name: aha3d-isaacsim
description: Author metric USD scenes directly in Isaac Sim, render calibrated views and test collisions, support and joint travel with PhysX.
---

# Native Isaac Sim reconstruction

Use this stage for a small assembly or a room built from boxes and cylinders. It requires a working local Isaac Sim installation with NVIDIA RTX and PhysX. Tested with the Linux standalone 6.2.0-rc.14 distribution. The stage never calls Blender. Stop when the Isaac Sim probe fails. Never substitute standalone USD tooling.

## Setup

Use the AHA-3D checkout with Python 3.11+ and the editable package installed. Photo and calibrated input require Pillow and NumPy in the host environment. Use the bundled directory directly as in `configs/run.isaacsim.example.json`, or install it with `aha3d plugin install ./tools/aha3d-isaacsim` and change the scene's plugin path to `plugins/aha3d-isaacsim`.

Resolve the launcher from `plugins.isaacsim.python` in a local runtime profile, then `ISAACSIM_PYTHON_EXE`, then `ISAACSIM_PATH/python.sh`. Set just one to the standalone Isaac Sim launcher. Respect explicit runtime paths. No Blender configuration is needed for this stage. Machine paths belong in environment variables or a git-ignored local profile. The host reserves one GPU from the configured indices for each Kit process.

## Run

From the repository root, exercise the included fixture without a model call.

```bash
aha3d check-config --config configs/run.isaacsim.example.json
aha3d run --config configs/run.isaacsim.example.json --stage isaacsim --dry-run
aha3d run --config configs/run.isaacsim.example.json --stage isaacsim
```

Use a new `--out` for every retry. The check imports SimulationApp. The dry run prints the plan without starting Kit. An actual run also requires a successful headless RTX frame and a PhysX hit in a scratch stage before authoring. If it fails, inspect the indicated log. Keep all originals read-only.

- Use `input.spec` for an existing assembly JSON. See [the sample](examples/table.json) and [authoring instructions](USAGE.md).
- For photo reconstruction replace the input with `{"photos":["data/front.jpg","data/side.jpg"]}`. Set `isaacsim.task_instructions` to the subject, dimensions and required clearances. Use `isaacsim.rounds` 1 or 2. Without a spec, each round invokes the authenticated Codex CLI with the source photos and may incur model charges. Round two also receives the prior preview, specification and physics results. The agent returns data only. Review estimates before using them in a physical task.
- For AHA-3D observation bundles use `{"frames":"data/observations.json","cameras":"data/cameras.json"}`. Use metric Z-up poses and undistorted views. The first calibrated camera is locked. The stage uses all supplied photos for authoring. Select a small representative set.
- Adding `spec` to either image input avoids model calls and compares the existing scene to the first image. Use the original raster for the spec camera. Keep comparison images private if the source is private.

## Review

Open the last round's `simulation/scene.usda` with its relative `assets/` directory intact. Check `preview.png`, optional `comparison.png` (original on left), and `validation.json`. The static checks cover composition, part counts, materials and visibility. Ray heights must match within 2 mm. The 100 g probe must contact the declared support, remain within 5 mm during the last quarter second and stay below 5 mm of sampled penetration. Temporary session drives check requested joint targets within 5 mm or 1 degree. Missing targets are untested. The probe and drives are absent from the saved scene.

A failed final physics check returns nonzero and retains diagnostics. RGB error is descriptive. Inspect visual fidelity separately. The example uses assumed material and mass values. This stage does not infer arbitrary meshes, image textures, calibrated dynamics or robot grasp success.

To disable the stage, use a separate standard AHA-3D scene configuration. Remove an installed copy with `aha3d plugin remove aha3d-isaacsim` only if installed. Preserve outputs.
