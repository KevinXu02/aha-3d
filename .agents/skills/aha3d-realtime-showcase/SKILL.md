---
name: aha3d-realtime-showcase
description: WebGL2 showcase coordination turns saved Blender rooms into a walkable site. Use when the user requests a complete walkthrough, multi-room integration, release QA or offline packaging.
---

# Real-time showcase

For furniture dragging and layout editing, use the
[browser export guide](../../../docs/BROWSER_EXPORT.md).

## Phase 0 · Shared contract and measurements

### 1. Isolate the build

Follow [run setup](scripts/README.md#run-setup) to copy the four sibling skills.
Keep every source scene, texture and reference read-only. Assemble separate
rooms in a new Blender file with a distinct collection per room.
For connected rooms, [fit the thresholds](references/integration_and_qa.md#thresholds)
before measuring evaluated meshes.

**Done when:** each collection resolves its materials and objects in the working
assembly and all writers have distinct destinations outside the inputs.

### 2. Lock the manifest

Replace [example records](scripts/manifest.example.json) using the
[manifest schema](scripts/README.md#manifest-field-guide). Convert Blender Z-up
`(X,Y,Z)` to Three.js Y-up `(X,Z,-Y)` once, then apply room yaw and translation.
Record final world measurements for cameras, walk polygons, hinges, exits,
window normals, bulbs, probes and sound anchors. Rotate directions only.
Order rooms from the start outward. Assign each connecting leaf to the earlier room.

**Done when:** `showcase_manifest.json` binds every moving mesh to one owner,
each portal to two aligned openings and each test route to measured endpoints.
Freeze it for all parallel readers. Route corrections back here before redispatch.

## Parallel contract

Paths below refer to the isolated copy. Each specialist owns its entire skill
directory and only the listed run outputs. The coordinator owns this skill,
the assembly input, manifest, dependencies, final site integration, QA and ZIP.

| Writer | Exclusive run outputs | Runtime modules |
| --- | --- | --- |
| Visual | Packed scene, bake intermediates and room files directly in `run/site/assets/`, `visual-licenses.txt` | renderer, lighting, time |
| Interaction | `ui/`, `ui-licenses.txt` | walk, interact, hud, touch, index.html |
| Sound | `media/`, `licenses.txt` | audio |
| Coordinator | Site root, `assets/audio/` and `assets/ui/` copies, release captures and archive | build, main, qa_template |

Use separate `checks/<discipline>/` for specialist evidence.
[main.js](scripts/runtime/main.js) owns the render clock and resident room IDs.
Interaction registers groups by ID in `parts`, writes spring state and normalized
`open`, and calls Visual’s `toggle(id)`. Visual owns fixture power, shadows and
device flags. Sound owns playback and exposes callbacks directly to Interaction.

| Signal | Producer and consumer |
| --- | --- |
| `onStep(position, room, metres)` | Walk sends actual ground displacement to Sound. |
| `onInteract(clip, group, record)`, `motor(record, group, speed)` | Interaction supplies a moving transform and clip or normalized speed. |
| `onDoorAngle(id, radians)` | Interaction sends signed rotation to Sound. Visual reads the same leaf's openness for spill. |
| `onMusicControl(command)` | HUD or player sends `prev`, `toggle`, `next` or a zero-based track index to Sound. |
| `setVolume(v)`, `onMusicVolume(v)`, `setAmbienceVolume(v)`, `onMute()` | HUD sets master, media or ambience independently (0…1). Mute toggles master. |
| `onTimeChange(t)` | Main forwards the HUD clock to Sound on change and drives Visual every frame. Day, Sunset and Night correspond to 0, 0.5 and 1. |
| `musicState()` | Sound returns track, playing, volume, musicVolume, ambienceVolume and muted for HUD sync. |

## Phase 1 · Parallel execution

### 3. Dispatch the requested disciplines

After lock, launch three agents **in parallel** for a full build. For a standalone
iteration reuse the locked run and invoke only the matching specialist.

- For geometry, baking or display budgets invoke [Visual](../aha3d-showcase-visual/SKILL.md).
- For navigation, furniture or controls invoke [Interaction](../aha3d-showcase-interaction/SKILL.md).
- For recordings, mixing or playback invoke [Sound Design](../aha3d-showcase-sound/SKILL.md).

**Done when:** each dispatched writer has returned its changed paths and targeted
evidence and stopped writing before assembly.

## Phase 2 · Assembly and release

### 4. Integrate and verify

Use the [assembly command](scripts/README.md#assembly) for a browser build.
Choose [targeted or release QA](references/integration_and_qa.md#verification)
according to the requested delivery.

**Done when:** the changed behavior passes its scoped checks, or for a release,
both viewports pass and the actual captures and sound have been reviewed.

### 5. Package a release

Follow [archive delivery](references/integration_and_qa.md#delivery) for a site
handoff. A single-discipline review ends at step 4.

**Done when:** the verified root-entry archive matches the tested site and the
handoff identifies evidence, sizes and untested devices.

## Estimated time and hardware requirements (demo pipeline only)

These estimates cover **only** converting already-saved `.blend` room(s) into a
deployable WebGL2 showcase (excluding upstream 3D scene reconstruction).

### Build & bake machine (Cycles GPU baking + bundling + Playwright QA)

| Tier | GPU / VRAM | System RAM & CPU | Typical bake budget |
| --- | --- | --- | --- |
| **Recommended** | NVIDIA RTX 3090 / 4090 (**24 GB VRAM**) or A100 (40 GB) | 32 GB RAM, 8+ cores, ~10 GB scratch disk | Full `4096²–4608²` room atlases at `256–512 spp` + OIDN |
| **Compact GPU** | NVIDIA RTX 3060 / 4070 / 4060 Ti (**12–16 GB VRAM**) | 16 GB RAM, 6+ cores, ~6 GB scratch disk | Cap room atlases to `2048²–3072²` at `128–256 spp` + OIDN |
| **CPU-only fallback** | None (software Cycles + SwiftShader QA) | 16–32 GB RAM, 8+ cores | Small/debug single-room only (`1024²–2048²`, `64–128 spp`). Allow **5–10× longer** |

### End-to-end showcase build time (from saved `.blend` to verified `site/` + ZIP)

| Scope | RTX 4090 / A100 (24–40 GB) | RTX 3060 / 4070 (12–16 GB) | Breakdown |
| --- | ---: | ---: | --- |
| **Single room** (2–4 lights, 1 HDR probe) | **~15–25 min** | **~30–45 min** | Extract/UV2 1–2 m · Cycles+OIDN 5–10 m · Bundle/audio 3–5 m · Playwright QA 3–5 m |
| **Connected 3-room apartment** (8–12 lights, doorway spill, exterior) | **~35–60 min** | **~60–95 min** | Multi-room fitting/UV2 5–10 m · Multi-pass Cycles+OIDN 18–35 m · Runtime/audio/QA 10–15 m |
| **Optional 40 s 1080p30 motion-blur one-shot video** | **~15–35 min** | **~30–50 min** | Hardware EGL Chromium 180° shutter oversampling + `OfflineAudioContext` 3D audio |

### End-user viewer device (playback in browser)

- **Desktop / Laptop (High/Ultra — 4× MSAA + GTAO + 4K maps):** Modern
  Chromium/Firefox/Safari with **WebGL2** and **≥ 4 GB GPU/unified memory**
  (Apple Silicon M1+, GTX 1060 / RTX 2060+, or modern integrated GPU on Eco/High).
- **Mobile / Tablet (Eco — downsampled 2048²/1024² maps, GTAO off/light):**
  Modern iOS Safari or Android Chrome with **WebGL2** and **≥ 4 GB RAM**
  with enough headroom for streamed room textures and probes.
