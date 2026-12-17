# Controls and HUD

## Floor and sight lines

Use one standing offset across connected floors. Start at 1.62 m above the
local walk surface, or 69% of the floor-to-lintel distance when scale is
uncertain. Cross-check against counters and headroom. Include shoulder
clearance once in walk polygons. Overlap each corridor with both floors and
flare its ends within the jambs. Keep the threshold blocked until both rooms
are resident.

Test a full displacement in substeps, sliding along either axis and then
the live leaf tangent. Exempt only the moving leaf that swept over the
player until clear. Couple gentle camera bob and footfall phase to actual
horizontal displacement. Walking into a wall should yield silence and a
settled view.

Select unoccupied cushions. Position the seated eye 0.55–0.65 m above
the cushion, facing a natural view. Place the standing exit on clear floor
outside all swept disks. Ease position and shortest-arc yaw on entry,
suppress bob during transfer and clamp seated yaw around the recorded
heading. Test standing by movement, Space, F and the Stand button.
Use the optional seat standClip for exit foley.

## Mouse trace

A blank canvas click acquires pointer lock. Reset held keys at each
lock change, skip the first two mousemoves and apply subsequent relative
deltas immediately. Reject discontinuities and bound accepted deltas before
converting pixels to radians. A +20 px mousemove should produce −0.036 rad
of yaw followed by zero drift. Reserve angular easing for seat transitions.
Esc releases the cursor with settings closed. Check slider access, then
relock without a jump.

## Motion and picking

Pick the nearest visible mesh within reach, tracing its parents to the
action. Use the reticle under lock and pointer coordinates otherwise.
Latch a drag once past the click threshold, even if the cursor returns.

Bind hinges and swivel chairs to a unit axis and signed angle, drawers to a
displacement vector and switch rockers to fixture power. Keep frames and bases
static. The [analytic critically damped spring](../scripts/runtime/interact.js)
retains velocity on reversal, clamps normalized displacement and snaps residuals
to rest. Compare the live leaf angle against the opening used for collision,
light spill and acoustic transmission. Use closeClip for distinct closing
foley and stopClip for mechanical stops.

For motors, damp angular speed separately from orientation and drive loop
pitch from the speed fraction. A player prop toggles the playlist. Give
only a rotating platter a speed in radians per second.

## HUD and touch

Keep both top controls on frosted glass inside safe areas. Stack them on
narrow screens. On the right, scrub Day ↔ Sunset ↔ Night continuously
(Q/E on desktop), mute with M and expand settings from Menu. On the left,
use the Now Playing title and chevron to toggle a frosted drawer directly
below the pill. Cap height at `min(52vh, 380px)`. Highlight and reveal the
current row on open or track change. Keep the Room picker, physical player
and previous/play/next (N) in sync. Transport and volume drags leave the
drawer state alone. Close on selection, outside press, Escape or Walk lock.

In Room settings, bind Sound Volume, Media Volume and Ambience to independent
0–100% trims. Mirror media trim in the pill. Contain wheel and pointer events
within the HUD and allow native vertical touch scrolling on playlist rows.

Use the renderer's touch classification, including wide tablets. Reserve
the canvas for gestures and suppress Safari callouts, overscroll and zoom
during play. Capture one pointer per half. Clear movement on blur, resize
or visibility changes and release canceled pointers without activating a part.

- Left thumb anchors a floating stick at contact. Use radius
  `clamp(short × 0.14, 40, 78)` CSS px and a 0.085 deadzone. Move the origin
  behind the thumb beyond the radius so reversing responds immediately.
- Right thumb turns by `2.7 / max(320, short)` radians per CSS pixel, where
  `short` is the shorter canvas dimension. Pass radians directly to Walk.
- A tap under 12 px and 300 ms on either half activates the hit object.
  Hold the stick while tapping the action pill and verify exactly one action.
