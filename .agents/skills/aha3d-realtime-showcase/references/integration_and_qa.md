# Integration and QA

## Thresholds

Retain one circulation spine. In the assembly copy trim duplicate stubs,
door sets and proxy ends. Measure clear width at several heights, floor levels,
lintels, wall depth and hinge side. Align entry centerlines with reveal depth
and split concave footprints into convex pieces to check overlap, including
projecting windows. Clear trim and furnishings from each swept arc.

Give every opening a full-depth jamb, stops, casings and a closed opaque
leaf owned by the earlier room. Match floors across the threshold. For a
height change, fit a ramp and extend Walk to interpolate elevation over the
same endpoints. Re-bake shadows and spill after altering an opening.

## Streaming

The viewer prepares box probes up front, then renders the first room while
streaming subsequent GLBs and lightmaps in manifest order. Put visible
neighbors first. Aim for 15–20 MB through first usable frame, counting probes.
Measure transferred bytes before and after the last room registers.

Interaction keeps the leaf closed and limits movement to resident areas.
For glazed or open passages add temporary opaque panels at the far reveals
until both sides are registered. Delay a neighbor response in Playwright and
inspect the approach and retreat. Keep already loaded rooms resident to retain
hinge, fixture and seat state. Budget for the entire connected set.

## Verification

| Delivery | Evidence |
| --- | --- |
| Mix or recording change | Run the [sound checks](../../aha3d-showcase-sound/SKILL.md) against the audio graph and mastered files. Skip scene rendering. |
| Navigation or HUD iteration | Replay the changed gesture or route on the affected input class using the existing site assets. |
| Lighting iteration | Compare matched poses at the affected times, toggles and device tier. Reuse unaffected passes. |
| Release or cross-module change | Assemble and run the [Playwright harness](../scripts/runtime/qa_template.mjs) from the [build guide](../scripts/README.md#assembly), then inspect the cases below. |

The harness serves only a nested local prefix. Require zero console or page
errors, failed requests, HTTP errors and off-prefix dependencies through
streaming, playback and capture on desktop and emulated touch. Bundle all
libraries, fonts, shaders, decoders and media locally using relative URLs.
A CDN request is a release failure.

### Review beyond the automated assertions

- Inspect loader, entry and every room at Day, Sunset and Night. Compare
  switch pairs on receiving walls, inspect bulbs close up and check spill,
  shadows and reflections from both sides of each threshold.
- Walk each route continuously in both directions, including oblique approaches,
  a closing leaf and sliding past furniture. Exercise actual picks, seated
  exits, open storage, motor stops and exterior sight lines.
- Inspect HUD safe areas in both orientations. Check idle look after lock and
  Escape, simultaneous thumb controls and slider isolation. Test an actual
  touch device for thermal behavior, interruptions and graphics recovery.
- Listen to the whole playlist, room tone and each action. Compare surface
  changes, near and distant playback, shut and open doors, quiet windows
  and mute recovery. Test first gesture and foreground resume on Safari.
  Record unavailable device coverage explicitly.

## Delivery

Inspect the staged credits, remove unused assets and run the archive command
in the [build guide](../scripts/README.md#assembly). The packager checks a
root-level index.html, .nojekyll, assets/ and licenses.txt, strictly less than
45,000,000 bytes per file and exact member names and bytes against the site.
Report site and ZIP paths, initial transfer, total and largest file sizes,
captures, QA results and device limitations. For a requested video verify
full decode, duration, frame cadence and audio synchronization separately.
