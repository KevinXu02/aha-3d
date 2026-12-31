# Sound and acoustics

## Mastering

Use only CC0 or public-domain recordings for spatial foley, ambience and measured stereo impulse responses. Classical piano recordings and sampled instrument banks may also use CC BY or other Creative Commons licenses that permit the intended edits and distribution. Follow the license terms for each recording and bank. Verify the composition and recording separately and credit the work, composer and performer.

Keep masters outside `media/`. For every recording, including impulse responses, document the filename, source URL, recordist, license evidence and edits in `licenses.txt`.

Use FFmpeg on PATH. Trim leading silence on contacts and retain their transients. Match tracks at the default −17.5 LUFS. Choose mono for point sources and stereo for music and impulse responses.

```sh
audio=skills/aha3d-showcase-sound/scripts/normalize_audio.py
python3 "$audio" master track.wav media/track.mp3
python3 "$audio" master motor.wav media/motor.wav --mono --loop
```

For reverb, use a measured stereo impulse response from a suitable room. Check both channels before export. Preserve their relative timing, level and decay. Trim any excess silence without cutting the onset or tail.

## Sources

| Source | Manifest binding and listening position |
| --- | --- |
| Footsteps | Room `surface` and first matching `zones[].polygon` select `audio.clips` keys. Provide multiple takes and set `audio.stride` in metres (default 0.64). Compare a surface crossing with pushing against a wall. |
| Contacts | Assign `clip`, `closeClip`, `stopClip` or seat `standClip` at the corresponding event. Use a local `anchor` relative to pivot or seated eye. Compare a latch against a footstep at equal distance. |
| Mechanisms | A motor uses `loop`. For continuous sources set `audio.hums[]` with `room`, `position`, `clip` and `volume`. Approach and retreat with music muted. |
| Ambience | Supply `room_tone`, `exterior_day` and `exterior_night` clip sets. For intermittent calls set `audio.ambience.accents` with `clip`, `fadeStart` and `fadeEnd`. Compare the window, room center and adjacent room during a door reversal. |
| Reverb | Bind a short recorded response to `audio.ir` for contacts and keys and a concert space response to `audio.musicIr` for music. Omit either URL for dry playback on that bus. Set room `irSends` as [footsteps, other contacts], from [0.08, 0.11] in furnished spaces to [0.14, 0.15] in bare corridors. These sends apply only with `audio.ir`. |

## Instruments

Map each `audio.instruments` ID to recordings `{midi, url, preload}`. Space roots a minor third apart for at most one semitone of shift. For Salamander Grand Piano (Alexander Holm, CC BY 3.0) use MIDI 21–108, A0–C8. Mark central roots `preload: true` for first unlocked room entry.

[Key props](../../aha3d-showcase-interaction/references/controls_and_hud.md#props) sustain for 1.15 s. For held input call `sound.note(prop, velocity, true)` and pass the resolved voice to `sound.release` on release. Compare soft and firm attacks and listen for a smooth fade on the seventeenth note.

## Playback

Set top-level `sceneId` to a stable key in `media/scene_playlists.json`. Map each key to an ordered array of `{filename, title, label}` records. The optional short `label` appears in the HUD. Curate a different classical piano selection and first recording for every scene. Compare opening filenames across the release.

[audio.js](../scripts/runtime/audio.js) loads that list as `classical`, falling back to the flat array in `playlist.json` when the index is absent or the scene entry is missing or empty. Additional tapes use `audio.playlists[]` with `id`, `title` and `tracks[]` of `{title,url}`. Position `audio.player` by `room`, `position` and `motor` clip. Use a `player` prop for transport and a `tape` prop with `playlist` ID for selection.

For a combined site set `audio.library` to `../assets/audio/` to serve both indexes and shared tracks once and include their credits in each scene. Check the 18 kHz cutoff in the player room, motor gain below 0.03 and the change through an adjoining door.

Only playlist metadata loads before the first gesture. Tracks load on demand after unlock. Pause, resume and switch rapidly between sets. Listen for only the last selection, with localized direct sound and, when `audio.musicIr` is supplied, a diffuse stereo tail when turning away. On mobile Safari check first touch, background return and the next gesture after interruption.
