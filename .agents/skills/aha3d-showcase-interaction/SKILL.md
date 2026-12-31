---
name: aha3d-showcase-interaction
description: First-person walkthrough controls for navigation, seating, articulated props, 3D inspection, touch input, in-world screens, mini-games, the Berlin HUD or scene selection.
---

# Walkthrough controls

1. **Map** requested controls to the [run manifest](../aha3d-realtime-showcase/scripts/README.md#manifest). For a new target obtain its measures and mesh names before binding it.
   **Done when:** every target resolves to one owner and has a reachable approach.
2. **Calibrate** affected [routes and seats](references/controls_and_hud.md#navigation) with [walk.js](scripts/runtime/walk.js) and [seats.js](scripts/runtime/seats.js).
   **Done when:** each changed threshold passes both ways when open, blocks when shut and leaves a safe route out of each affected seat.
3. **Bind** [motion and inspection](references/controls_and_hud.md#props) in [interact.js](scripts/runtime/interact.js) and [inspect.js](scripts/runtime/inspect.js).
   **Done when:** only the nearest visible target activates, each moving part reverses mid-travel and each inspected object leaves its original transform and lighting intact.
4. **Keep the Berlin HUD** and [control bindings](references/controls_and_hud.md#interface). Use the [minimal macOS window](references/controls_and_hud.md#screens) for computers and mini-games. Report the routes, gestures and viewports exercised under [verification](../aha3d-realtime-showcase/references/integration_and_qa.md#verification).
   **Done when:** each affected gesture fires once, overlays return focus on dismissal and slider drags leave camera and movement unchanged.
