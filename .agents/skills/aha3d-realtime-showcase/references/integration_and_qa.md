# Integration and QA

## Thresholds

Remove duplicate walls, door sets and proxy ends in the working copy. Measure clear width at several heights, floor levels, lintels, wall depth and hinge side. Align entry centerlines with the reveals. Include projecting windows when checking floor-plan overlap.

Give each opening a full-depth jamb, stops, casings and a closed opaque leaf. Clear the swept arc of trim and furnishings. Match floor elevations across the threshold. A ramp requires corresponding height interpolation in [Walk](../../aha3d-showcase-interaction/scripts/runtime/walk.js). For glazed passages, mask the far reveal until its room loads.

## Verification

Use the [assembly audit](../scripts/README.md#assembly) for routine builds. Check edited Python with `python3 -m py_compile`. For changed behavior, inspect the affected view, gesture or cue in the served site when available. Limit render previews to one or two views of the affected area.

Only for an explicit automated regression request, install `playwright-core` alongside the build dependencies, set `CHROME` to Chromium and run [the regression template](../scripts/runtime/qa_template.mjs) with `node "$runtime/qa_template.mjs" run/site run`. Supply `qa.routes` across each door, `qa.views` of each lit fixture and `qa.audio` with a source and listener across the tested door.

For [lighting QA](../../aha3d-showcase-visual/references/lighting_and_baking.md#display) give every `qa.rooms` ID a fixed `{position, yaw, pitch}` with doors open. Add `photoP50` for matched daytime photos and a shaded neutral wall rectangle `shadow: [x,y,w,h]` normalized from top left (optional `mobileShadow`). Review sunset p90−p10 contrast and night views through each pane.

## Delivery

Stage local URLs, remove obsolete assets and review credits before running the [packager](../../aha3d-showcase-visual/scripts/bake/package_zip.py).

```sh
python3 "$bake/package_zip.py" run/site run/showcase.zip
```

Serve the extracted root over HTTP. For shared [concert tracks](../../aha3d-showcase-sound/references/sound_and_acoustics.md#playback) package the common site root with its audio directory and scene subdirectories. Include separately hosted sibling sites in the handoff.
