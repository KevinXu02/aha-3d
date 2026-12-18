---
name: aha3d-showcase-visual
description: Lightmaps and Cycles baking drive WebGL2 rendering. Use when a walkthrough needs GTAO contact shadows, MSAA, day/night relighting, exterior views or mobile GPU budgeting.
---

# Showcase visuals

## 1. Select the visual work

Read the [parallel contract](../aha3d-realtime-showcase/SKILL.md#parallel-contract)
and the locked manifest. For shader or display work reuse the existing room
assets and jump to step 4. For geometry or lighting changes identify every
affected receiver, including rooms that receive spill.

**Done when:** the change list identifies the affected rooms and whether their
existing UV layouts, light passes and probes remain valid.

## 2. Prepare the working geometry

Preserve source materials and UVs. Re-author finishes only on explicit request.
For additions or upgrades in baked rooms, [remove replaced geometry](references/lighting_and_baking.md#props-in-baked-rooms)
and Cycles-bake UV2 lightmaps for both props and supporting surfaces.
For storage, moving props and fixtures use the
[geometry and bulb tests](references/lighting_and_baking.md#geometry-and-bulbs).
Return measurement changes to the coordinator before baking.

**Done when:** every moving group has a distinct mesh binding, open interiors
have solid seams and all fixture envelopes fit their measured cavities.

## 3. Produce room assets

Use the [bake stages](references/lighting_and_baking.md#bake-stages) to prepare
the packed copy, isolate lights, denoise and capture reflections. For a partial
rerun follow the [checkpoint instructions](../aha3d-realtime-showcase/scripts/README.md).
Record the origins and rights of any new visual assets.

**Done when:** each changed room has a GLB with both UV sets, a complete set
of encoded passes and an HDR panorama with matching projection bounds.
Inspect the coverage and clipping reports against the actual charts.

## 4. Compose the scene

For relighting follow [linear composition](references/lighting_and_baking.md#linear-composition).
For windows, connected rooms and planar screens or mirrors use
[exterior and reflection placement](references/lighting_and_baking.md#exterior-and-reflections).
For display or performance work use the
[render pipeline](references/lighting_and_baking.md#render-pipeline).

**Done when:** the affected shader inputs resolve to current asset names,
each incoming spill has a controlling leaf and the renderer exposes the
requested desktop and touch settings to the HUD.

## 5. Inspect changed views

Follow the [routine checks](../aha3d-realtime-showcase/references/integration_and_qa.md#verification).
Inspect the changed area in the live viewer or use at most two quick renders
when needed. Reserve Playwright for explicitly requested automated regression testing.

**Done when:** the changed area retains source detail, contact shadows align
with current geometry and lighting responds continuously. Return changed paths.
