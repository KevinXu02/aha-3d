---
name: aha3d-showcase-perf
description: Performance audit for WebGL2 walkthroughs when checking asset budgets, accelerating picking, tuning culling, reducing streaming stalls or configuring Auto quality.
---

# Showcase performance

1. **Baseline** the locked manifest and any available site with the [budget audit](references/perf_audit_and_budgets.md#budget-audit).
   **Done when:** every available room and prop pack has counts and each missing asset is identified.
2. **Isolate the cost.** For excess primitives send the offending files and targets to [Visual](../aha3d-showcase-visual/SKILL.md). For runtime changes use the [matching diagnostic](references/perf_audit_and_budgets.md#runtime-diagnostics).
   **Done when:** each overrun has a measured scope and an owner, including costs outside the static audit.
3. **Compare** identical camera poses and assets for runtime changes. Measure loader time and the first full turn separately from steady playback. For asset changes vary only the export setting under test.
   **Done when:** the report lists each changed metric, its target, any remaining overrun and which timings require a device.
