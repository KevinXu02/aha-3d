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
until both sides are registered. Keep loaded rooms resident to retain
hinge, fixture and seat state. Budget for the entire connected set.

## Verification

For routine builds, iterations and releases:

1. Check edited scripts with `node --check` or `python3 -m py_compile`.
2. Build a clean bundle and ZIP with local relative URLs and each file under
   45 MB. Include libraries, fonts, shaders, decoders and media locally.
3. Inspect the change directly in the live viewer. If visual confirmation
   genuinely requires renders, limit them to one or two quick views of the
   changed area. Listen to audio changes in place.

Never run heavyweight multi-viewport Playwright suites unless the user
explicitly requests automated regression testing. Even then,
[`qa_template.mjs`](../scripts/runtime/qa_template.mjs) is optional and never
a release gate.

## Delivery

Inspect the staged credits, remove unused assets and run the archive command
in the [build guide](../scripts/README.md#assembly). The packager checks a
root-level index.html, .nojekyll, assets/ and licenses.txt, strictly less than
45,000,000 bytes per file and exact member names and bytes against the site.
Report site and ZIP paths, sizes and what you inspected.
For a requested video verify
full decode, duration, frame cadence and audio synchronization separately.
