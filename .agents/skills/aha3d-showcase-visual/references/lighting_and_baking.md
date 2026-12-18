# Lighting and baking

## Geometry and bulbs

Split doors, drawer boxes, cabinet leaves, switches and swivels before joining
static meshes. Give openable bays lined backs, returns and solid hinge blocks.
Overlap hidden joints by 8–12 mm. Inspect each exposed cavity from below and
at eye level with daylight behind it. Keep detailed cloth folds intact.

Match each lit pool to a visible, mounted fixture. Align the bulb to its measured
socket-to-rim axis. The [bulb audit](../scripts/bake/audit_bulbs.py) reports
nearest evaluated shade triangle minus bounding radius, recess from the rim,
axial depth and four radial enclosure rays in `bulb_audit.json`. Keep all three
distances positive with room for export quantization and all four rays enclosed.
Inspect irregular shades directly. Place the specular fill near the opening.

## Props in baked rooms

When adding or upgrading desk hardware, cabinet contents or wardrobe items:

1. In the working room `.blend`, delete every replaced object, instance and
   joined mesh fragment before export. Remove obsolete shadow casters too.
2. Batch and optimize prop GLBs **before** baking: decimate over-subdivided
   cloth or foliage sensibly and merge static sub-meshes by material or vertex
   color (aim for ≤15 draw calls per prop pack, keeping interactive pivots and
   per-container culling groups separate).
3. Pack non-overlapping UV2 (`TEXCOORD_1`) for the new props with the room.
   Discard stale passes on affected atlases, including former shadow receivers.
4. **Open enclosures before baking interior props**: for items inside cabinets,
   drawers or wardrobes, open hinged doors ~90° and pull drawers out ~80%
   (moving drawer props with the drawer) in the bake copy before running Cycles
   GPU + OIDN. Baking behind closed doors blocks room light and turns interior
   props pitch black. Check UV-island mean luminance in Python right after baking.
5. Re-bake irradiance for **both** the props and supporting surfaces (tabletop,
   shelves, cabinet interior) under the room's actual daylight and fixture passes.
6. Bind both sets of fresh maps to the same [linear lightmap shader](#linear-composition)
   with a shared `customProgramCacheKey()`, cull enclosed prop groups whenever
   their door/drawer `value <= 0.005`, and exclude interior props from planar
   reflections. Export only the updated geometry with its matching maps.

## Bake stages

Use the [visual build command](../../aha3d-realtime-showcase/scripts/README.md#visual-build)
for an isolated run. The following notes explain its outputs.

The [exporter](../scripts/bake/extract_and_pack_uv2.py) keeps active render UVs
in TEXCOORD_0 and packs LightUV into TEXCOORD_1 across the full room, including
articulated props. Confirm non-overlapping islands with 3–5 texels of gutter
and aim for 150–180 px/m on prominent walls. Check small props for missing
texels and dark seams after mipmapping. A changed chart invalidates every pass
on its atlas. For complex node groups compare the unlit export to source views.

The [Cycles baker](../scripts/bake/bake_lightmaps.py) uses temporary material
copies and the [shared pass list](../scripts/bake/common.py). Start with a
4096-square atlas for detailed rooms. Scale samples by noise in shadowed areas.

| Pass | Starting samples | Isolation |
| --- | ---: | --- |
| Base | 1 | Unlit reflectance through emission |
| Day | 256–512 | Diffuse sky and window illumination, four diffuse bounces, moving sun excluded |
| AO | 96–160 | Short-range contact, measured in metres |
| Fixture | 144–256 | One group at its visible position, dark world |
| Spill | 144–256 | Same isolated group on the receiving atlas with only the designated leaf hidden |

Use GPU Cycles for production. Set `OIDN_LIB` for the
[encoder](../scripts/bake/denoise_and_encode.py). It dilates valid borders,
denoises linear irradiance with OIDN, blends raw detail back on plaster and
smooths variance within connected plaster regions. Contact AO enters once
during encoding. Inspect hot spots in the reported clipped fraction and raise
the shared range before re-encoding if necessary. Keep base WebP in sRGB and
irradiance WebP in non-color space. Re-bake changed fixtures and all their
receivers together, including spill through adjoining portals.

## Linear composition

[Lighting](../scripts/runtime/lighting.js) decodes each map as
`range × sample²`. Sum daylight tinted by the sky and isolated fixture maps
weighted by damped power, then multiply the result by diffuse albedo once.
The same power drives emissive glass and a specular-only point contribution.
For spill, multiply by live door openness. Verify that a closed leaf removes
the adjacent bounce and an unrelated switch retains its previous setting.

[Time](../scripts/runtime/time.js) interpolates in linear color. At sunset a
low honey-colored sun contrasts with cool shadow GI and a gentle practical
ramp. At night leave enough sky fill to recognize a doorway with lamps off.
Use the Evening automatic level as rated manual ON (default 0.88). Toggle
from the target, independent of fade progress. OFF holds zero. On reactivation
restore Auto (null override) when current auto ≥ 0.1, otherwise use rated ON.
At fixed time and pose, compare settled luminance before OFF and after ON.
Expect zero difference for an auto-lit lamp, including mid-ramp. Check a dim
daytime fixture against rated ON. Auto clears all manual overrides.
Project direct sun through outward-facing measured apertures. Invalidate shadow
maps on solar, caster or residency changes. Fit the shadow volume to the walk.

## Exterior and reflections

Check each outward normal against an interior point. Preserve glazing and
trim around a clear aperture. The template projects a sky gradient and distant
facade at each window. For a measured outlook replace the procedural backdrop
with batched roofs, facades and foliage at varied depths outside all room
footprints. Check parallax from both edges of each opening and couple sky,
haze and illuminated windows to the same time curve.

[Probe capture](../scripts/bake/capture_hdr_probe.py) writes an equirectangular
HDR and room box per receiver. Choose an unobstructed probe near eye level.
Inspect reflections near walls and thresholds. The shader intersects reflected
rays with the room box and blends the adjacent PMREM near an opening according
to leaf angle. Use one panorama resolution across the connected set.

### Flat glossy screens and mirrors

Reflect the eye, forward and up vectors across the measured plane. Submit
the pass only for a front-side eye inside the room bounds and a reflector
box intersecting the main view frustum. Hide the surface during the pass.
Transform the plane into mirror-camera space and apply Lengyel oblique
near-plane clipping with a small bias toward the room. Keep GPU clipping
and frustum culling enabled. Check for wall leaks at grazing angles.

Render to a WebGLRenderTarget (768×432 at 4× MSAA on desktop, 384×216 at
2× on touch, capped by device support). Project the resolved texture onto
the surface. For anti-glare glass, first run a separable 13-tap Gaussian
horizontally then vertically through half-resolution ping-pong targets.
Use a dark, subtle Fresnel response and reduce reflection as emission rises.
Inspect diagonal edges in motion and both screen power states.

## Render pipeline

[Renderer](../scripts/runtime/renderer.js) resolves WebGL2 hardware MSAA on
linear half-float color, applies optional GTAO then restrained bloom and
finishes with AgX, sRGB output and adjustable grain and vignette. This keeps
fine texture detail free of post-process antialiasing blur.

Contact AO targets small seams and moving props. The depth/normal pass hides
transparent and transmissive meshes, exterior panels, particles and lines,
then restores only previously visible objects. Compare matched AO-off/on
crops. Aim for under 1% luminance change on flat plaster and 4–11% darkening
at contacts. Tune the short world radius and Poisson denoiser together.

| Setting | Desktop | Touch including landscape tablets |
| --- | --- | --- |
| Hardware samples | 4× where supported | Exact RGBA16F 2× support or off |
| Pixel budget | Manifest budget, DPR up to 2 | ≤960,000 px, DPR up to 1.5 |
| GTAO | On, 16 samples | Off by default, half resolution and 8 samples on demand |
| Sun shadow side | 2048 | 1024 |
| Anisotropy | Up to 16 | Up to 4 |

Detect iPadOS via `MacIntel` with `maxTouchPoints > 1` as well as mobile
user agents and coarse pointers. Debounce touch resize by 160 ms and let
animation frames pace rendering without per-frame `gl.flush()` or manual GPU
fence frame-skipping. Stagger `initTexture()` uploads across frames for streamed
lightmaps and embedded PBR textures, and warm up newly loaded rooms with
`compileAsync` before revealing them to prevent 1% low shader-compile spikes.

Default the Quality selector to **`Auto`**: classify hardware on startup (GPU
renderer, DPR, viewport pixels, cores, memory, touch) into pixel-budget-capped
tiers (`Low` ~0.85M px, `Medium` ~1.45M px, `High` ~2.2M px, `Ultra` ~3.3M px)
so 4K/Retina displays never overload MSAA/GTAO. Run a rolling 2 s EMA + P95
hysteresis guard (≥2.5 s downgrade cooldown, ≥6 s upgrade cooldown) that steps
render resolution scale down first (`100% → 85% → 72% → 62%`) before dropping
heavy passes (planar reflection, GTAO, MSAA/bloom), while displaying active
tier/resolution in Settings and letting users lock any manual tier.

For touch, reserve resident half-float PMREMs first, then distribute the
remaining 136 MB texture budget across rooms. The fitter caps base, daylight
and secondary/detail maps before upload and scales them together if needed.
Read `view.textureBytes()` after streaming. This estimates surface mip chains
and probes only. Account separately for framebuffers, shadows and geometry.
Reduce probe width for large room sets and regroup synchronized fixtures
if shader sampler limits are tight. Inspect real tablet playback for memory
pressure and orientation changes.
