# Controls and HUD

## Navigation

Set `start` inside the first room, `eye` near 1.62 m above `floor` and `yaw` from −Z. Check counter height and lintel clearance. Inset each [walk polygon](../scripts/runtime/polygons.js) once for shoulder clearance. Overlap the door's `corridor` with both walk areas. Tune `speed`, `radius` and `reach` in metres per second or metres.

Use seat `objects` for unoccupied cushions. Set seated `eye` 0.55–0.65 m above the cushion and `yaw` toward the view. Place `exitPos` at standing eye height on clear floor. Keep the entire transfer segment outside each door sweep disk expanded by player radius.

## Props

Ground room interactions in the scene's own fixtures, appliances and playable instruments, baking openable interiors in Cycles and keeping playful Easter eggs discovered in-world rather than exposed in the HUD. Pair hero collectibles with [inspect.js](../scripts/runtime/inspect.js) and blend detached [prop lighting](../../aha3d-showcase-visual/references/lighting_and_baking.md#display) by displacement without extra passes.

Assign `objects` only to the moving part. Give it a world `pivot` and either a signed `angle` about a unit `axis` or a world `displacement`. For a door, `leaf` points from hinge to free edge in the closed pose. A switch names a `fixture` and binds an existing reconstructed wall switch directly; add a slim flush drywall plate only in synthesized halls or rooms without one. A motor uses `speed` in radians per second.

For `kind: "inspect"` supply `title`, `caption` and optionally an `aoMap` URL matching TEXCOORD_1. For playable media set `playlist` to the [set ID](../../aha3d-showcase-sound/references/sound_and_acoustics.md#playback). Compare the same orbit in daylight and at night. Check shadow coverage at both zoom limits.

For `kind: "key"` bind each playable mesh to an [`instrument`](../../aha3d-showcase-sound/references/sound_and_acoustics.md#instruments) ID, `midi` note number and optional `velocity` (0–1). Place the pivot at the key. Check low and high notes from both ends.

## Interface

- **HUD.** Keep [markup](../scripts/runtime/index.html), [dark-glass styles](../scripts/runtime/style.css) and [bindings](../scripts/runtime/hud.js) together. Check J for previous and K or N for next against drawer selection. Drag each trim with the drawer open and compare music volume in Settings.
- **Pointer lock.** Acquire on blank canvas, release with Escape and reacquire. Check for a stationary view across lock changes and zero drift after a single relative movement.
- **Touch.** In [touch.js](../scripts/runtime/touch.js) check simultaneous move and look, joystick reversal, orientation changes and canceled touches. Test the action button while holding the stick.
- **Selector.** For [switcher.js](../scripts/runtime/switcher.js) and [switcher.css](../scripts/runtime/switcher.css), set `scenes[]` with `title`, document-relative `path` to a built site, `preview` under `assets/ui/` and `highlights`. Use `?enter` for direct entry. Optional `guide` supplies four strings for movement, time, interactions and music.
