# Controls and HUD

## Navigation

Set adult standing `eye` about 1.45–1.60 m above `floor`. Match the reconstructed scale against desks, counters and door lintels. Place `start` inside the first room at `floor + eye` and measure `yaw` from −Z. Inset each [walk polygon](../scripts/runtime/polygons.js) once for shoulder clearance. Overlap the door's `corridor` with both walk areas. Tune `speed`, `radius` and `reach` in metres per second or metres.

Use seat `objects` for unoccupied cushions. Set seated `eye` 0.55–0.65 m above the cushion and `yaw` toward the view. Place `exitPos` on clear floor at the same standing height above the local floor. Keep the entire transfer segment outside each door sweep disk expanded by player radius.

## Props

Ground room interactions in the scene's own fixtures, appliances and playable instruments, baking openable interiors in Cycles and keeping playful Easter eggs discovered in-world rather than exposed in the HUD. Pair hero collectibles with [inspect.js](../scripts/runtime/inspect.js) and blend detached [prop lighting](../../aha3d-showcase-visual/references/lighting_and_baking.md#display) by displacement without extra passes.

Assign `objects` only to the moving part. Give it a world `pivot` and either a signed `angle` about a unit `axis` or a world `displacement`. Derive slider travel from the native full-open `displacement_world_m` by applying the room’s rotation and scale once before converting to Three.js axes, and use a side hinge or a pullout with a real tray and clear cavity for ordinary base cupboards. For a door, `leaf` points from hinge to free edge in the closed pose. A motor uses `speed` in radians per second. Use the reported opening fractions to inspect clearance warnings, allowing intentional contact, constrained travel and mutually exclusive openings where physically appropriate.

Before atlas packing, bind a reachable wall switch or lamp mesh as a `kind: "switch"` prop. Set `objects`, `pivot`, the owning `fixture` ID and a short `label` such as “Desk lamp”. Omit motion for a fixed lamp. Keep the target separate from the static wall or furniture batch. Add a flush plate only in synthesized halls or rooms without an existing switch. For QA, center the target within `reach` from a walkable `qa.controls` pose keyed by prop ID (`position`, `yaw`, `pitch`). A fixture's `qa.views` pose can serve both checks if it also targets the control.

For `kind: "inspect"` supply `title`, `caption` and optionally an `aoMap` URL matching TEXCOORD_1. For playable media set `playlist` to the [set ID](../../aha3d-showcase-sound/references/sound_and_acoustics.md#playback). Compare the same orbit in daylight and at night. Check shadow coverage at both zoom limits.

For `kind: "key"` bind each playable mesh to an [`instrument`](../../aha3d-showcase-sound/references/sound_and_acoustics.md#instruments) ID, `midi` note number and optional `velocity` (0–1). Place the pivot at the key. Check low and high notes from both ends.

## Screens

Bind a computer or game as `kind: "screen"` with one short `title` and a `screen` ID matching `<dialog class="screen" id="…"><main>…</main></dialog>` in the scene markup. [screenFocus](../scripts/runtime/interact.js) adds the thin title bar, red/yellow/green dots and a fresh-press guard. The opening tap must leave the content untouched.

Use the calm light or dark [system window](../scripts/runtime/style.css) with generous whitespace. Use the same fonts for in-world textures, `-apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Helvetica, Arial, sans-serif` and `"SF Mono", Menlo, Monaco, Consolas, monospace`. Show the document or playable surface directly. Exclude GPT-style clutter such as H2/H3 headings, subtitles, descriptive blurbs, badges, pills, stat-card dashboards and neon gradients.

## Interface

Keep the Berlin Apartment [markup](../scripts/runtime/index.html) and [bindings](../scripts/runtime/hud.js). The top-right SVG bar `#quick` holds the moods, mute, `#scenesBtn` for linked scenes, Settings and the ? Guide. Keep the `#nowPlaying` music pill and `#playlist` dropdown separate from in-world screens.

Use two columns in `#settings`, stacking on narrow screens. Group First-Person Walk, Free Look, Auto Tour, Viewpoints, Lighting Mood and Flashlight (R) beside Music Track, Atmosphere & Controls and Quality. Curate up to seven `viewpoints[]` with `title`, walkable `position`, `yaw` and `pitch` in tour order. Frame each slow pan clear of walls and door swings.

- **Shortcuts.** Q/E step smoothly through Afternoon (0), Golden Hour (0.5) and Evening (1). H hides the HUD, J goes back, K/N skip ahead, M mutes, T toggles Auto Tour and 1–7 select viewpoints. F or click interacts, Space stands and Esc exits the active mode. Check Space after a pointer click on the music pill.
- **Room lights.** Aim at a bound switch or lamp and press F, click or tap to toggle its fixture group. Manual On and Off persist across time changes (On scales with time of day) until **Automatic lights** in Settings restores the daily cycle. Check the contextual `Turn on / Turn off` prompt and confirm **R** and **Flashlight** control only the flashlight.
- **Pointer lock.** Hold W while clicking blank canvas. Check that walking continues on acquisition and stops on Escape or blur. Reacquire and check for zero view drift after a single relative movement.
- **Touch.** In [touch.js](../scripts/runtime/touch.js) check simultaneous move and look, joystick reversal, orientation changes and canceled touches. Test the action button while holding the stick.
- **Selector.** For [switcher.js](../scripts/runtime/switcher.js) and [switcher.css](../scripts/runtime/switcher.css), set `scenes[]` with `title`, document-relative `path` to a built site, `preview` under `assets/ui/` and `highlights`. Use `?enter` for direct entry. Optional `guide` supplies four strings for movement, time, interactions and music.
