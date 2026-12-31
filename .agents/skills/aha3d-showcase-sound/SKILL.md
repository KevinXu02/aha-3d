---
name: aha3d-showcase-sound
description: Spatial audio for walkthroughs needing recording preparation, foley, ambience, sampled instruments, playlists, room acoustics or mobile playback recovery.
---

# Spatial audio

Use only CC0 or public-domain recordings for spatial foley WAVs, ambience and measured stereo impulse responses. No synthetic foley. Classical piano recordings and sampled instrument banks may be public domain, CC0 or [licensed under compatible Creative Commons terms](references/sound_and_acoustics.md#mastering) such as CC BY. Curate a [distinct piano playlist and opener per scene](references/sound_and_acoustics.md#playback).

1. **Map** each changed source to a [physical anchor or bus](references/sound_and_acoustics.md#sources) in the locked manifest.
   **Done when:** every cue has a trigger and a clip key, [instrument](references/sound_and_acoustics.md#instruments) or track URL, and each spatial source has an owning room.
2. **Master** new recordings with [normalize_audio.py](scripts/normalize_audio.py) using the [media guide](references/sound_and_acoustics.md#mastering).
   **Done when:** each staged file has a source URL, recordist, license evidence and editing notes in `licenses.txt`, and each decoded loop crosses two joins without a click or level jump.
3. **Mix** the affected paths in [audio.js](scripts/runtime/audio.js). Use the [playback checks](references/sound_and_acoustics.md#playback) for transport and device changes.
   **Done when:** the affected cue follows its trigger throughout onset, motion and release, unrelated buses retain their levels and the report identifies listener positions and untested devices.
