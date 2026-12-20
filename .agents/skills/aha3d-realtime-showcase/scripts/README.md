# Build a local WebGL2 walkthrough

## Run setup

Set `RUN` to a fresh absolute directory. From the repository root, keep the five sibling skills together and install dependencies in the run. Use Node 24 and Python 3.10+ in a virtual environment. The Three.js pin matches the lightmap shader chunks.

```sh
mkdir -p "$RUN/skills"
cp -R .agents/skills/aha3d-realtime-showcase .agents/skills/aha3d-showcase-* "$RUN/skills/"
cd "$RUN"
runtime=skills/aha3d-realtime-showcase/scripts/runtime
bake=skills/aha3d-showcase-visual/scripts/bake
cp "$runtime/../manifest.example.json" showcase_manifest.json
python3 -m pip install numpy scipy opencv-python-headless Pillow
npm install --no-save three@0.180.0 esbuild@0.28.2 three-mesh-bvh@0.9.2
```

Omit `three-mesh-bvh` for the built-in spatial grid. Replace the [sample records](manifest.example.json) before [dispatch](../SKILL.md#parallel-contract).

## Manifest

The site publishes `showcase_manifest.json`. Use public relative URLs and unique IDs made from ASCII letters, numbers, underscores and hyphens. Reserve `base`, `normal`, `day` and `ao` for passes. Use empty arrays for absent collections of records.

Convert Blender Z-up `(X,Y,Z)` to Three Y-up `(X,Z,-Y)` in metres. Rotate by room `yaw` around the origin, then translate by `offset`. Record final world measurements. Rotate directions only. Use radians except where specified and XZ pairs for floor polygons.

| Records | Binding |
| --- | --- |
| `rooms` | Start room first, then nearest neighbors. Each `id` owns one Blender `collection`. The exporter applies the room transform to source geometry. |
| `props`, `seats` | Assign each mesh to one collection and at most one target. Use the [control bindings](../../aha3d-showcase-interaction/references/controls_and_hud.md) for routes, pivots, inspection and scene selection. |
| Connections | The earlier room owns the closed door. Supply both IDs in `rooms`. Receiving room `spill` maps each incoming fixture ID to its door ID. |
| `day`, `time` | List non-sun daylight lights and emissive materials. Set solar `azimuth` from −Z toward +X and total `sweep`. Time spans day (0), sunset (0.5) and night (1). Optional `day.elevation` (degrees) and `day.exposure` each take three values in that order. |
| `fixtures` | Each switched group needs an `id`, `room`, source `lights`, unique material `emitters` and highlight `position`, `color` and `intensity`. For bulbs, windows and bake settings use [Visual](../../aha3d-showcase-visual/references/lighting_and_baking.md). |
| `audio` | Use [Sound](../../aha3d-showcase-sound/references/sound_and_acoustics.md) for clip keys, sampled instruments, playlists and reverb. |
| `budgets`, `quality` | Use [Performance](../../aha3d-showcase-perf/references/perf_audit_and_budgets.md) for limits and visibility. |

## Visual build

Use Blender 4.x or 5.x with Cycles and the glTF exporter. Export `BLENDER` as the executable path and `OIDN_LIB` as the OIDN 2 shared library path. Optional `PYTHON` selects the encoder interpreter. Omit `device` for OptiX then CUDA or set it to `CPU` for diagnostics.

```sh
node "$runtime/build.mjs" bake source.blend run
```

For compressed geometry set `compression` to `draco` or `meshopt` (requires `gltfpack` on PATH). For [two geometry tiers](../../aha3d-showcase-visual/references/lighting_and_baking.md#geometry) add `meshoptimizer@1.0.1` to the npm install command and put `gltfpack` on PATH. Both LOD exports use Meshopt with `-kv -noq` to retain LightUV. The viewer also accepts embedded KTX2 textures.

The [builder](runtime/build.mjs) reuses `packed.blend` and completed float checkpoints. Resume an interrupted run with the same command. Choose a new output directory after changing geometry, UVs, lighting or bake settings. To resume selected [passes](../../aha3d-showcase-visual/scripts/bake/bake_lightmaps.py) only, run

```sh
"$BLENDER" -b run/packed.blend --python-exit-code 1 -P "$bake/bake_lightmaps.py" -- --manifest showcase_manifest.json --out run --passes day,fixtures,spill
```

## Assembly

Stage `media/` for `assets/audio/` and optional `ui/` for `assets/ui/`. Include media credits and the notices for the bundled Meshopt, Draco and Basis decoders in `licenses.txt`. Add visual or UI credits as needed. Reuse the baked assets for code or mix changes.

```sh
node "$runtime/build.mjs" assemble run
```

Assembly bundles [main.js](runtime/main.js), stages decoders and runs the [budget audit](../../aha3d-showcase-perf/scripts/audit_budgets.mjs) on `run/site/`. Follow [verification and delivery](../references/integration_and_qa.md#verification) for the handoff.

## Hardware and build time (demo pipeline only)

Covers converting saved `.blend` room(s) into a deployable WebGL2 showcase (excluding upstream 3D reconstruction).

| Machine tier | GPU / VRAM | RAM / CPU | Bake budget & typical end-to-end time |
| --- | --- | --- | --- |
| Recommended | RTX 3090/4090 (24 GB) or A100 (40 GB) | 32 GB, 8+ cores | 4096²–4608² at 256–512 spp + OIDN · ~15–25 min (1 room), ~35–60 min (3 rooms) |
| Compact GPU | RTX 3060/4070 (12–16 GB) | 16 GB, 6+ cores | 2048²–3072² at 128–256 spp + OIDN · ~30–45 min (1 room), ~60–95 min (3 rooms) |
| CPU fallback | None (software Cycles) | 16–32 GB, 8+ cores | 1024²–2048² at 64–128 spp diagnostics · 5–10× GPU time |

- **Viewer minimum:** Desktop/laptop with WebGL2 and ≥ 4 GB GPU/unified memory (High/Ultra); mobile/tablet with WebGL2 and ≥ 4 GB RAM (Auto/Low).
