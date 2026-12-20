# Sound and acoustics

## Mastering

Keep masters outside `media/`. Choose public-domain or licensed CC concert recordings. Verify the recording and composition separately. Credit each file, work, composer, performer or recordist, source URL, license with evidence and edits in `licenses.txt`.

Use FFmpeg on PATH. Trim leading silence on contacts and retain their transients. Match tracks at the default −17.5 LUFS. Choose mono for point sources and stereo for music and impulse responses.

```sh
audio=skills/aha3d-showcase-sound/scripts/normalize_audio.py
python3 "$audio" master track.wav media/track.mp3
python3 "$audio" master motor.wav media/motor.opus --mono --loop
python3 "$audio" ir media/room.wav --rt60 0.3
```

## Sources

| Source | Manifest binding and listening position |
| --- | --- |
| Footsteps | Room `surface` and first matching `zones[].polygon` select `audio.clips` keys. Provide multiple takes and set `audio.stride` in metres (default 0.64). Compare a surface crossing with pushing against a wall. |
| Contacts | Assign `clip`, `closeClip`, `stopClip` or seat `standClip` at the corresponding event. Use a local `anchor` relative to pivot or seated eye. Compare a latch against a footstep at equal distance. |
| Mechanisms | A motor uses `loop`. For continuous sources set `audio.hums[]` with `room`, `position`, `clip` and `volume`. Approach and retreat with music muted. |
| Ambience | Supply `room_tone`, `exterior_day` and `exterior_night` clip sets. For intermittent calls set `audio.ambience.accents` with `clip`, `fadeStart` and `fadeEnd`. Compare the window, room center and adjacent room during a door reversal. |
| Reverb | Use short stereo `audio.ir` for contacts and keys and an orchestra room `audio.musicIr` for music, or omit for procedural responses. Set room `irSends` as [footsteps, other contacts], from [0.08, 0.11] in furnished spaces to [0.14, 0.15] in bare corridors. |

## Instruments

Map each `audio.instruments` ID to recordings `{midi, url, preload}`. Space roots a minor third apart for at most one semitone of shift. For Salamander Grand Piano (Alexander Holm, CC BY 3.0) use MIDI 21–108, A0–C8. Mark central roots `preload: true` for first unlocked room entry.

[Key props](../../aha3d-showcase-interaction/references/controls_and_hud.md#props) sustain for 1.15 s. For held input call `sound.note(prop, velocity, true)` and pass the resolved voice to `sound.release` on release. Compare soft and firm attacks and listen for a smooth fade on the seventeenth note.

## Playback

Set `audio.playlists[]` with `id`, `title` and `tracks[]` of `{title,url}`. Position `audio.player` by `room`, `position` and `motor` clip. Use a `player` prop for transport and a `tape` prop with `playlist` ID for selection.

For a combined site serve shared tracks once from `../assets/audio/*.mp3` and include their credits in each scene. Check the 18 kHz cutoff in the player room, motor gain below 0.03 and the change through an adjoining door.

Expect zero audio requests before the first gesture and tracks only on demand after unlock. Pause, resume and switch rapidly between sets. Listen for only the last selection, with localized direct sound and a diffuse stereo tail when turning away. On mobile Safari check first touch, background return and the next gesture after interruption.
