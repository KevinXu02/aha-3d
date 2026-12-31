---
name: aha3d-realtime-showcase
description: WebGL2 showcase coordination for turning saved Blender rooms into a walkable site, connecting rooms, verifying a release or packaging an offline archive.
---

# Real-time showcase

For furniture layout editing use the [browser export guide](../../../docs/BROWSER_EXPORT.md).

1. **Isolate the run.** Follow [setup](scripts/README.md#run-setup). For connected rooms [fit thresholds](references/integration_and_qa.md#thresholds) in an assembly copy.
   **Done when:** all source collections and materials resolve and each output has a destination outside the inputs.
2. **Lock measurements.** Replace the [example](scripts/manifest.example.json) using the [field guide](scripts/README.md#manifest). For a focused edit revise only affected records. Omit unused dead-end doors. Reserve room `joinery[]` for visible fixed doors that belong in the source scene. Resolve joint audit errors and inspect warnings before baking.
   **Done when:** every moving mesh has one owner, every connecting door spans two aligned openings and all receivers, controls and sound anchors use the same world frame.
3. **Dispatch specialists** in parallel after measurement. Use only the relevant rows below for a focused edit. Return measurement corrections to the manifest owner before dependent work resumes.
   **Done when:** every writer has stopped and returned changed paths, evidence and unresolved dependencies.
4. **Integrate** with [assembly](scripts/README.md#assembly) and [verification](references/integration_and_qa.md#verification). Keep the [Berlin controls](../aha3d-showcase-interaction/references/controls_and_hud.md#interface) across scenes. Give each scene its own viewpoints and [piano program](../aha3d-showcase-sound/references/sound_and_acoustics.md#playback).
   **Done when:** the site passes the asset audit and the report distinguishes observed behavior from untested paths.
5. **Package** for a site handoff using [delivery](references/integration_and_qa.md#delivery).
   **Done when:** the root-entry archive matches the site and the handoff includes paths, sizes and credits.

## Parallel contract

Each writer owns its copied skill directory and the outputs below. The coordinator owns the assembly input, manifest, dependencies, [runtime integration](scripts/runtime/main.js), site assembly and archive.

| When the request involves | Writer | Exclusive outputs before assembly |
| --- | --- | --- |
| Geometry, baking, lighting or display | [Visual](../aha3d-showcase-visual/SKILL.md) | Packed scene, bake intermediates, room and prop assets in `run/site/assets/`, `visual-licenses.txt` |
| Navigation, props or interface | [Interaction](../aha3d-showcase-interaction/SKILL.md) | `ui/`, `ui-licenses.txt` |
| Recordings or mix | [Sound](../aha3d-showcase-sound/SKILL.md) | `media/`, `licenses.txt` |
| Performance, merged rooms or major prop additions | [Performance](../aha3d-showcase-perf/SKILL.md) | `checks/perf/` |
