# Sound and acoustics

## Mastering and rights

Use real CC0 or public-domain recordings for every audible source, including a
measured stereo room or salon impulse response (IR). Verify both the performance
recording and the composition. Record filename, creator, source URL, rights
evidence and edits in the run's `licenses.txt`. Keep masters outside `media/`.
Stage compact mono point sources and a stereo WAV IR. Trim foley onset silence
and preserve transients. Measure integrated LUFS and true peak with FFmpeg,
choose a common loudness per family, then run a second `loudnorm` pass with
the measured I, TP, LRA, threshold and offset from the first pass. Use RMS and
peak for contacts too short for LUFS gating. Keep the IR's natural envelope.

For continuous recordings, split at a stable interior point, put the tail first,
and join the original end to the original start using `acrossfade=d=0.25`.
The new wrap rejoins adjacent samples. Listen through at least two decoded wraps.

## Transmission

[The engine](../scripts/runtime/audio.js) updates listener position, forward and
up from the camera. Moving anchors follow local group coordinates. Use an explicit
`room` on sources outside the navigable area. A mono voice passes through HPF,
LPF and gain into an inverse-distance HRTF panner. Split the reverb send after
the panner so wet energy also falls with distance.

Trace `paths` for the strongest route through loaded doors. Each door's actual
opening drives gain and cutoff together, even during mid-swing reversal. An
adjacent closed door passes about 30% at 900 Hz LPF, rising to 68% at 4.2 kHz.
Two thresholds weight both openings and their product. HPF starts near 32 Hz
and rises toward 80–130 Hz through partitions. Compare the settled filters on
either side of a door, then listen for a smooth transition during motion.

## Contacts

Use actual horizontal stride displacement. Place the contact just above the
room floor and sample the foot position against measured surface zones. Keep
four to five takes per surface. The felt-slipper targets are 220 Hz low-pass on
`hard` wood and 170 Hz on `soft` rugs, with quieter rug gain, small rate variation
and no consecutive repeat when multiple takes exist. Compare walking with
pushing against a wall and sitting still.

Assign latch and hinge recordings to doors, panel sounds to cabinets, slide and
end-stop recordings to drawers, clicks to switches, bearing sounds to chair
swivels and upholstery compression/release to seating. Use local `anchor`
offsets at the audible contact. Check one impulse per action and silence at rest.

Choose close-miked real CC0 recordings with little room tail. At matched distance,
use soft indoor footsteps as the listening reference. Aim for a seating settle
around −3 dB, a quiet wooden latch at or below step level with a softer swing,
muted cabinet and drawer slides around −5 dB, and tiny, crisp switch clicks.

Set each room's `irSends` to [footsteps, foley] by furnishing and absorption.
Start with [0.08, 0.11] for soft, furnished spaces, [0.10, 0.12] for furnished
hard floors and [0.14, 0.15] for bare hard corridors. Walk across thresholds
during a sustained slide. Check that both sends ease toward the listener room's
values with an 80 ms time constant through the low-passed domestic IR.

## Object presence

Listen for plausible idle and running sounds from playback drives, fans, clocks,
refrigerators, radiators, aquarium pumps and electrical ballasts. Give each
audible source a quiet, seamless real CC0 loop at its physical anchor. Use
`detail: true` for smooth falloff from 0.6 m to silence around 2.5 m.
Follow the active state, fading on shutdown and tracking speed in gain and
pitch as rotating parts coast down. Mute media alone, approach and retreat,
then switch off the object. Only distance and object state should change its
level at a fixed master setting and door opening.

## Music and reverb

Keep long-form media (multi-track players, radio programs and background
shows) in `audio.playlist`, separate from preloaded clips. Verify zero long-media
requests at startup and unlock. Fetch and decode only on play, resume at the
paused offset and advance on end. On rapid navigation cancel obsolete queued
decodes and discard stale results so only the latest selection starts.

Use a dedicated media GainNode before the dry/wet split (reference 0.8).
Sweep it while checking ambience, footsteps and physical object levels stay
constant. Master mute preserves the selected level (default 0.72). Keep mechanical detail
tight (send 0.04). Feed media through 18 ms pre-delay and a warm high shelf
into the shared stereo convolver. Expect about 0.34–0.36 send close up,
rising toward 0.50–0.56 with distance and door occlusion.

## Window perspective

After unlock, route quiet nonspatial `room_tone` and staggered HRTF window
loops through `ambienceGain` into master. Crossfade restrained, chirp-free
`exterior_day` and `exterior_night` beds. For closed double glazing, roll the
low-pass cutoff from 1050 to 750 Hz with distance in-room and from 420 to
660 Hz as intervening doors open.

For sparse detail, point `audio.ambience.accents.clip` at short real CC0
takes. Schedule one distant call every 9–18 s at a randomly chosen pane,
upstream of glass, door transmission and ambience trim. Use normalized
`fadeStart` and `fadeEnd` to fade even an active call to zero by afternoon.
Omit accents for beds alone.

Sweep Ambience from silence to full. Confirm media, footsteps and foley stay
constant and master mute preserves the chosen trim.

## Safari playback

Set `navigator.audioSession.type = 'playback'` where available. Fall back to a
silent inline `<audio playsinline>` gesture on older touch browsers. Capture
`touchstart`, `touchend`, `click`, `pointerdown`, `pointerup` and `keydown`
synchronously. Resume and prime one silent sample before asynchronous work.
Recover visible suspended or interrupted contexts on statechange and
visibilitychange. Bound the priority decode queue to two jobs on touch and
four on desktop. Pass `buf.slice(0)` to decodeAudioData to isolate ownership.
On hardware, try first touch, background return and a second gesture after
interruption. Confirm the context runs and audible playback resumes.

## Lightweight audio check

For mix or asset changes, run on each changed recording from the run directory.

```sh
ffmpeg -hide_banner -i "$file" -af ebur128=peak=true -f null -
ffmpeg -hide_banner -i "$file" -af aspectralstats,ametadata=print:key=lavfi.aspectralstats.1.centroid -f null -
```

Compare family loudness, peaks and contact spectra with the previous pass.
For the graph, bundle a temporary browser entry with the run's esbuild
(`--bundle --format=esm`). Import `audio` from the staged
[module](../scripts/runtime/audio.js) and `PerspectiveCamera` from Three.js.
Serve a blank page with run-relative media URLs. Instantiate the engine using
the measured configuration and a Map of door IDs to `{p, open}` records.
Click the page through Playwright, move the camera and call `update(camera)`.
Exercise changed [callbacks](../../aha3d-realtime-showcase/SKILL.md#parallel-contract)
with the same records updated before each door event. Inspect `state()` after
ramps settle. Check zero decode errors, loaded IR, nonzero unmuted RMS, expected
voice positions, sends, cutoffs and independent gains. Count track requests
before and after play. Listen to the changed path. This check needs neither a
WebGL renderer nor a multi-viewport capture.
