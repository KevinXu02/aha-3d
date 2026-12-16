---
name: aha3d-showcase-sound
description: >-
  Spatial audio for walkthroughs. Applies when a task involves HRTF, ConvolverNode
  reverb, footsteps, articulated foley, natural ambience, long-form media or iPad Safari audio.
---

# Sound design for a measured interior

## 1. Map audible events to physical sources

Use the [parallel contract](../aha3d-realtime-showcase/SKILL.md#parallel-contract)
for a new build or an isolated mix change. Read the locked run manifest.
Trace each requested sound from a motion, gesture or time value to its source.
Audit idle and running objects for subtle continuous or close-range sounds.
Map each audible mechanism to its power or motion state.
Associate windows and players with explicit room IDs, including sources
outside walk polygons. Check the listener route at each acoustic threshold.

**Done when:** each changed cue has a trigger, clip key and anchor or a defined
nonspatial path. Send missing measurements to the coordinator before using them.

## 2. Prepare the recordings

For new assets follow [mastering and rights](references/sound_and_acoustics.md#mastering-and-rights).
For a mix change reuse the staged media. Compare levels at matched distance
before adjusting runtime gains. Keep long media URLs separate from short clips.

**Done when:** each changed URL maps to a mastered recording with a rights entry,
and every edited loop plays across its join without a click or level jump.

## 3. Tune the affected signal paths

Start at the source in [audio.js](scripts/runtime/audio.js). Load only the
relevant acoustic notes.

- For a moving source or a doorway, use [transmission](references/sound_and_acoustics.md#transmission).
- For locomotion or object motion, use [contacts](references/sound_and_acoustics.md#contacts).
- Anchor [real CC0 loops](references/sound_and_acoustics.md#object-presence) at the object.
  Fade to silence by 2–3 m and coast down on power-off independently of media trim.
- Load long media only on demand. Check pause, rapid navigation and isolated
  volume control under [music and reverb](references/sound_and_acoustics.md#music-and-reverb).
- For outdoor perspective, use [window perspective](references/sound_and_acoustics.md#window-perspective).

**Done when:** the changed path responds to its driving event and the adjacent
bus stays at its baseline. Check both endpoints and a moving transition.

## 4. Exercise the affected playback path

For unlock, recovery or decode changes, follow
[Safari playback](references/sound_and_acoustics.md#safari-playback).
For mix and media iterations use the
[lightweight audio check](references/sound_and_acoustics.md#lightweight-audio-check).
Compare the same listener pose and time before and after a change.

**Done when:** every affected source produces measurable output and passes
its applicable listening and graph checks. Identify physical devices tested
separately from emulated touch input.

## 5. Return the sound pass

Report changed recording paths, listening positions, controls exercised,
measured deltas and remaining device limitations. Hand integration evidence to
the [coordinator](../aha3d-realtime-showcase/SKILL.md) for release QA.

**Done when:** the caller can reproduce the comparison using the staged media,
source module and the unchanged shared measurements.
