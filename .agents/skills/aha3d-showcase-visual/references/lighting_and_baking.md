# Lighting and baking

## Geometry

Inventory every light and fixture in the source `appearance` scene first, including ceiling-fan light kits, wall sconces, table, desk and floor lamps, and recessed downlights. For each switched group in `fixtures[]`, list the authored `lights`, preserve their exact positions and visible emitter meshes, and bind the meshes’ unique material names in `emitters`.

Add a fixture only in one of these cases. Record the fixture ID, room and reason for each addition.

1. The reconstructed room has no usable authored fixture. Identify what is missing or why the source lighting is unworkable.
2. The space is a newly synthesized connecting hall or corridor absent from the source reconstruction.

Remove duplicate or obsolete overhead fittings, lights and shadow casters. Repair residual AO footprints at their former positions before baking.

Realize instances and localize materials. The [exporter](../scripts/bake/extract_and_pack_uv2.py) uses the active render UV for TEXCOORD_0. Keep patterned fabrics on their native UV0 base-color texture. Compare generated coordinates and nested shader groups against the source.

For separate [prop batches](../scripts/bake/batch_and_decimate_props.py) set room `propPacks[]` with a unique atlas `id`, source `objects` and a decimation `ratio` chosen for the closest inspection distance. Keep pivot groups distinct. Check UV coverage on narrow or angled props. Separate packs use bounding boxes to avoid long convex packing times on small sets of charts. Set room `preserveAtlas: true` only when **every** remaining room mesh has an existing second UV layer named `LightUV`. This preserves chart coordinates. Recompute lighting on altered supports and props together.

For a fresh atlas, use room `trim` to map dense flat surfaces, cloth and wires by object name to retained triangle ratios. Leave curved hero props intact. Set room `lod` to a proxy ratio such as 0.18. The [tier exporter](../scripts/bake/export_lod.mjs) retains vertex UVs from the same pack for both levels. Compare silhouettes and chart edges at the swap.

For [wall art](../scripts/bake/audit_zfight.py) supply `artwork[]` with `id`, `room`, planar `walls`, front `prints` and optional `mount` and `glazing` object lists. Review `zfight_audit.json`. Remove opposing print backs and move each assembly together for at least 8 mm wall clearance.

For [recessed lights](../scripts/bake/downlights.py) cut 128 mm ceiling openings before packing. Set room `downlights[]` with world `centers` and source material names `bezel`, `baffle` and satin `lens`. Include the lens in fixture `emitters`. Use a fresh atlas.

For fixture `bulbs[]`, supply evaluated source `bulb` and `shade` names plus world `socket` and `rim` centers. In [the bulb audit](../scripts/bake/audit_bulbs.py) look for positive clearance, recess and axial depth with all four radial rays enclosed. Use an empty list for bare lights.

## Enclosures

Bake cavity GI/AO in Cycles for newly modeled openable cabinet and appliance interiors and all items stocked inside. Never leave either as flat, unbaked `nativePBR`. For metallic hero props (`metalness > 0.7`), combine cavity AO with balanced HDR PMREM reflections to avoid diffuse washout.

For [six-face clearance](../scripts/bake/measure_cavity_clearance.py) set top-level `cavities[]` with `id`, `room`, source `walls` including the closed door, `insert` object names, a world `center` inside the cavity and `clearance` in metres. Use optional world directions `front` and `up` to seed the fit on rotated inserts. Allow 6 mm for fitted parts. Check lined returns and hinge blocks for daylight leaks.

Room `enclosures[]` use `open` to map each prop ID to its normalized bake pose and `interior` to identify the source meshes lit in that pose. Start with full hinge travel and 0.8 drawer travel. Keep the visible fronts out of the interior list. For runtime visibility see the [threshold diagnostic](../../aha3d-showcase-perf/references/perf_audit_and_budgets.md#runtime-diagnostics).

## Lightmaps

- **UV2.** Set square `size` and `gutter` in pixels. Override `size` per room as needed. Allow at least four pixels between charts. Aim for 150–180 px/m on prominent walls. Room `plaster` lists source materials for smoothing.
- **Cycles.** The [defaults](../scripts/bake/common.py) use 10 diffuse and 12 total bounces, indirect clamp 8, 512 day samples and 256 for AO, fixtures and spill. Set `aoDistance` in metres. Use a diffuse sky without a solar disk. For windowless passages set room `dayOpen` to door IDs and opening fractions for natural daylight falloff.
- **Encoding.** Check [the encoder](../scripts/bake/denoise_and_encode.py) coverage against actual chart occupancy and inspect clipped fractions per map. Raise the shared linear `range` and re-encode if hot spots clip. Check dark interior charts for black patches and seams. The guides and AO are intermediate passes. Upload the lossless `day` WebP and the `base` WebP as uncompressed GPU textures to avoid BC7 4×4 chroma banding on smooth ceilings, white cabinets and doors. GI includes contact AO. Set `bakePreset: "cavity"` for a lossless base map and minimum sample counts.

## Display

- **Afternoon (0%).** Match available daytime photos (display luma `|Δp50| ≤ 8`). Clip ≤0.15% white (`Y > 254.9`). Keep windowless corridors unlit (`auto = 0`) with natural doorway falloff.
- **Golden hour (50%).** Keep sunset shadow GI gently warm-neutral (default `[0.477, 0.424, 0.364]`, preventing blue ceilings in rooms facing away from the sun as well as muddy brown casts). On shaded neutral walls and ceilings keep `|R − B| ≤ 32` in 8-bit sRGB. Reserve strong amber gold (`[1, 0.74, 0.40]`, 12°–16°) for sun shafts and the exterior horizon. Cap automatic lamps at 0.28 and white clipping at 0.15%.
- **Evening (100%).** Tune fixture `gain` for warm [room medians](../../aha3d-realtime-showcase/references/integration_and_qa.md#verification) with ≤12 points of spread across all rooms, 0% white clipping and clear night views. Compare automatic power before OFF with manual power after ON, then spill across the door swing.
- **Manual switches.** Scale GI and point lights by `0.24 + 0.76 * smoothstep(0, 1, t)` of Evening power (`0.88 × gain`, default gain 1). Keep emitter glow independent of that scale and check visible OFF/ON changes at all three times.
- **Moving props.** Set prop `dynamicLift: true` for [lighting](../scripts/runtime/lighting.js) to drive `uDynamicLift = smoothstep(0, 0.25, displacement)` in metres.
  Blend exact baked `LightUV` at rest into room HDR PMREM irradiance and active fixtures under the live [sun](../scripts/runtime/time.js). Reuse the same pass and probe.
- **Windows.** Set `center`, horizontal outward unit `normal` and `size` as width and height. List clear glass and artwork glazing in `transmissive` for single-pass Fresnel transparency. Remove opaque backing panels and confirm exterior visibility by day and night. Set `exterior` to a GLB under `assets/ui/` for an optional outlook toggled by X. Check parallax from both edges of the opening.
- **Reflections.** Place each room `probe` at an unobstructed eye-level point. Use a common `probeWidth` for [HDR capture](../scripts/bake/capture_hdr_probe.py). For [planar mirrors](../scripts/runtime/reflection.js) use room `mirrors[]` with the window fields, an inward normal, optional `color`, `reflectance` from 0 to 1 and a `blur` radius in pixels. Check grazing angles for clipping and verify that turning in place reuses the capture.
- **Renderer choice.** The [renderer](../scripts/runtime/renderer.js) uses WebGL2. Three r180's GTAOPass depends on GLSL ShaderMaterial and WebGL render targets. WebGPURenderer's WebGL2 backend still requires a port of that pass and the room lighting hooks to nodes.
