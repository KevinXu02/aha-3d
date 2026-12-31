# Performance budgets

## Budget audit

From the [run directory](../../aha3d-realtime-showcase/scripts/README.md#run-setup) invoke [audit_budgets.mjs](../scripts/audit_budgets.mjs) independently for a baseline. With `--site run/site` the audit scans the site and any explicitly added paths. Omit it for a source scan. Budget overruns warn unless you pass `--strict-budgets`.

```sh
node --experimental-vm-modules skills/aha3d-showcase-perf/scripts/audit_budgets.mjs showcase_manifest.json --site run/site
```

| Limit | Manifest override |
| --- | --- |
| Each file strictly below 45,000,000 bytes | Fixed |
| Longest texture side, 8192 px | `budgets.textureSide` |
| Prop pack, 15 draws | `budgets.propDraws` |
| Per-GLB ceilings for a specific device | `budgets.draws`, `budgets.triangles` |

Primitive counts estimate geometry cost. Shadow, AO and reflection passes can submit the same geometry again. Measure first-frame transfer separately from total resident bytes. Aim for 15–20 MB through first use including probes.

## Runtime diagnostics

- **Visibility.** In [culling.js](../scripts/runtime/culling.js), use door `portal.min` and `portal.max` world bounds for thick reveals and room `shared` source object names for trim visible from either side. Use the same [enclosures](../../aha3d-showcase-visual/references/lighting_and_baking.md#enclosures) as the baker. Check all leaves at or below `threshold` (default 0.005), then one just above. Test both portal directions, including looking back toward the starting room. Compare door and window edge views with culling disabled. Shadow and mirror captures retain off-camera geometry.
- **Picking.** Compare [cpu_perf.js](../scripts/runtime/cpu_perf.js) hits with a direct raycast for a clear target, a nearer blocker and a miss. Time warmed hover queries on the same rays, targeting under 0.2 ms per query. Record whether BVH or the grid was active.
- **Streaming.** Trace [LOD selection](../scripts/runtime/lod.js) and [worker requests](../scripts/runtime/lod-worker.js) at room arrival and during a door reversal. Desktop requests detail for the current room and visible neighbors within 1.35 m of an open portal. Check proxy geometry on touch, Low, distant rooms, shadows, mirrors and GTAO.
- **Passes.** Count all draws, including [warmup and shadow refresh](../scripts/runtime/render_perf.js). All base rooms warm behind the loader. Check for zero first-turn texture uploads, two draws when bloom is enabled and no default GTAO with baked GI (`bakedAO: true`). Toggle Contact AO and change tiers to confirm the choice sticks. Inspect linked fragment samplers up to 16 on High and 13 on Medium.
- **Quality & upscaling.** Set `quality` to `Auto` or a manual tier and use `pixelBudget` for a stricter cap. Separate composer internal size (`ratio`) from output canvas size (`outputRatio`) and use `upscaleGLSL` + `upscaleSharpness` from [render_perf.js](../scripts/runtime/render_perf.js) in the final screen pass for single-pass Catmull-Rom + CAS spatial upscaling whenever `canvas.width > renderWidth`. Compare [adaptive_quality.js](../scripts/runtime/adaptive_quality.js) under sustained overload, recovery and tab suspension. Record viewport, resolved tier, internal vs output drawing-buffer dimensions and P95 frame time. Set `textureBudget` in bytes for probes and surfaces. Measure render targets, geometry and shadows separately.
- **Room atlases.** On desktop High, verify the [renderer](../../aha3d-showcase-visual/scripts/runtime/renderer.js) caps uncompressed `day` at 3072 px and `base` at 2048 px per side. Count RGBA mip chains against the room share of `textureBudget`.
