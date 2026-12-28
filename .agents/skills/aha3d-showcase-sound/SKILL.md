---
name: aha3d-showcase-sound
description: Spatial audio for walkthroughs needing recording preparation, foley, ambience, sampled instruments, playlists, room acoustics or mobile playback recovery.
---

# Spatial audio

Use real, licensed recordings for footsteps, contacts, mechanisms, ambience and room responses. Prefer the supplied recording library, then verified CC0 sources such as Freesound. Never substitute procedural oscillators or generated noise for these cues.

1. **Map** each changed source to a [physical anchor or bus](references/sound_and_acoustics.md#sources) in the locked manifest.
   **Done when:** every cue has a trigger and a clip key, [instrument](references/sound_and_acoustics.md#instruments) or track URL, and each spatial source has an owning room.
2. **Master** new recordings with [normalize_audio.py](scripts/normalize_audio.py) using the [media guide](references/sound_and_acoustics.md#mastering).
   **Done when:** each staged file has a source URL, recordist, license evidence and editing notes in `licenses.txt`, and each decoded loop crosses two joins without a click or level jump.
3. **Mix** the affected paths in [audio.js](scripts/runtime/audio.js). Use the [playback checks](references/sound_and_acoustics.md#playback) for transport and device changes.
   **Done when:** the affected cue follows its trigger throughout onset, motion and release, unrelated buses retain their levels and the report identifies listener positions and untested devices.
