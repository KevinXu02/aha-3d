---
name: aha3d-showcase-visual
description: Cycles lightmaps for WebGL2 walkthroughs involving prop export, cavity fitting, day/night relighting, reflections or postprocessing.
---

# Showcase visuals

1. **Trace receivers** in the [manifest](../aha3d-realtime-showcase/scripts/README.md#manifest). Inventory source `appearance` fixtures, light locations and actual mirrors. Measure each mirror plane for `rooms[].mirrors[]`. Separate glazing and brushed metal from mirrors. Reuse fixture meshes and light positions in `fixtures[]` and bind visible emitters. Add fixtures only in rooms without usable authored lights or newly synthesized connecting halls or corridors. Record why for each addition. Include spill receivers and reuse exports for display-only changes.
   **Done when:** every `fixtures[]` entry traces to an authored light or a [documented exception](references/lighting_and_baking.md#geometry), and each affected atlas, probe and fixture has a reuse or regeneration decision.
2. **Fit geometry** in the assembly copy using the [export rules](references/lighting_and_baking.md#geometry). Preserve smooth silhouettes and outward-facing normals on chairs, figurines, toys, playsets and curved props; remove overlapping source seams; never invent procedural vector posters or signs on walls or doors (keep only genuine source-room artwork). Fit [recessed inserts](references/lighting_and_baking.md#enclosures).
   **Done when:** every moving mesh belongs to one part, clearances meet their targets and each shaded bulb fits behind its rim.
3. **Bake** using the [build command](../aha3d-realtime-showcase/scripts/README.md#visual-build) and evaluate [atlas coverage and clipping](references/lighting_and_baking.md#lightmaps).
   **Done when:** every changed atlas has two exported UV sets and matching maps, all spill receivers are current and each room has projection bounds and its required [HDR captures](references/lighting_and_baking.md#display).
4. **Compose** the changed [lighting and display](references/lighting_and_baking.md#display) and follow [verification](../aha3d-realtime-showcase/references/integration_and_qa.md#verification).
   **Done when:** contacts align with the changed geometry, every switch visibly toggles its bound emitter meshes and lights its own receivers at 0%, 50% and 100%, and night views preserve fixture color and contacts across opening, reversal and closure. Report inspected views and remaining display limitations.
