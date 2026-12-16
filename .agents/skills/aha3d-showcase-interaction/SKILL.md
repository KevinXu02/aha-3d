---
name: aha3d-showcase-interaction
description: >-
  First-person Walk controls for a WebGL2 showcase. Handles requests for pointer lock, articulated furniture, seating, a frosted-glass HUD or a touch joystick.
---

# Walk, interactions and HUD

## 1. Select the interaction scope

For a standalone iteration, reuse the run's locked manifest and existing
room exports. During a parallel build, take the Interaction row of the
[parallel contract](../aha3d-realtime-showcase/SKILL.md#parallel-contract).
Route missing measurements or new part IDs to the coordinator before binding
affected controls. Continue independent work on the other controls.

**Done when:** each requested change maps to a control or manifest ID and
each affected room has an entry route or an explicit measurement request.

## 2. Calibrate the player and seats

For movement or seating changes, use the [floor and sight-line rules](references/controls_and_hud.md#floor-and-sight-lines)
with [walk.js](scripts/runtime/walk.js). Trace movement from the entry through
each affected threshold. Check both approaches while its leaf is moving.
For lock or cursor changes, follow the [mouse trace](references/controls_and_hud.md#mouse-trace).

**Done when:** open routes work both ways, shut leaves block crossing,
stationary input gives zero yaw drift, and every affected seat returns
the player to its recorded clear exit.

## 3. Bind moving parts

For picking or motion changes, match each exported group to its measured
pivot or slide vector in [interact.js](scripts/runtime/interact.js).
Use the [motion rules](references/controls_and_hud.md#motion-and-picking)
to separate rotating and static meshes. Exercise each reversal before
the part reaches its stop.

**Done when:** each affected target responds once per activation, settles
at both measured stops or coasts to rest, and emits the corresponding
state and foley events.

## 4. Connect the controls

For overlay changes, edit [markup and styles](scripts/runtime/index.html)
and [HUD bindings](scripts/runtime/hud.js) together. For mobile input, use
[touch.js](scripts/runtime/touch.js). Apply the
[gesture and HUD rules](references/controls_and_hud.md#hud-and-touch)
to slider drags, orientation changes and simultaneous touches.

**Done when:** each changed control works in its intended viewport, both
music sliders reflect the same value, and dragging either slider leaves
camera yaw and joystick input unchanged.

## 5. Hand off interaction evidence

Run only the affected traces for a targeted iteration. For parallel work,
send the coordinator the remaining integrated checks for the
[release run](../aha3d-realtime-showcase/references/integration_and_qa.md).
Include observed route endpoints, part IDs, device dimensions and any
checks that require pending exports.

**Done when:** the handoff distinguishes observed results from outstanding
checks for each requested behavior.
