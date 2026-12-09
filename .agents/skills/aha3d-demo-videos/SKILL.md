---
name: aha3d-demo-videos
description: Design, render and review walkthroughs, highlights, relighting, object interactions with 3D traces and aligned source comparisons from editable AHA-3D Blender rooms.
---

# AHA-3D demo videos

Start with the appearance scene, its textures and its calibrated camera. Use the scene's metre-scale world coordinates and the roots' `instance_id` values. Work in a fresh output directory for each clip. The [office specs](../../../tools/demo_videos/specs/) share a room, but camera positions, light names and moving parts must be chosen for the actual reconstruction.

## Set up the run

Run from the repository root in Bash with the project's Python environment active (`pip install -e ".[pipeline]"`). Use `aha3d init` if the machine has no runtime profile. The following example stages an office relight. Set `SCENE` to the user's input and edit the run's copy of the spec, including its `scene` field. The Blender command opens `SCENE` explicitly.

```bash
source tools/env.sh
runtime() {
  python -c 'import sys; from pathlib import Path; from aha3d.oss_config import load_runtime; print(load_runtime(None, Path.cwd())[sys.argv[1]])' "$1"
}
B=$(runtime blender)
P=$(runtime python)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-$(runtime gpu)}
T="$PWD/tools/demo_videos"
SCENE="$PWD/data/office/appearance_scene.blend"
RUN="$PWD/runs/office-relight-01"
mkdir -p "$RUN"
SPEC="$RUN/spec.json"
cp "$T/specs/office_relight.json" "$SPEC"
bg() { local scene=$1; shift; "$B" -b "$scene" --python-exit-code 1 "$@"; }
AGX="import bpy; bpy.context.scene.view_settings.view_transform = 'AgX'"
FF=$("$P" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
```

## Design the shot

- **Walkthrough.** Enter from the doorway or capture edge and reveal key furniture along one gently bending, mostly forward path. Aim for about 10 s at 24 fps, 3 m where space permits, 1.5 m eye height, pitch 8–15° down, peak speed 0.6 m/s and yaw under 20°/s (about 150° total at most). Ease in and out. Report which major objects are seen. A shorter dolly can fit a tight aisle. The [planner](../../../tools/demo_videos/walkthrough_spec.py) searches a captured floor and reports clearance, speed, yaw and coverage. If it finds no route, place `points` and `focus_points` by hand and check the interpolated path.
- **Highlights.** Pick three or four distinct furniture groups the viewer can identify, such as a desk with its chair and monitor. Order them by nearby viewpoints and allow about 10–13 s. Stage a gentle slide, push or arc for each group. Place the subject near a third, retain wall/window context and lower the camera for a low subject. Aim roughly 5–20° down. Inspect transitions for floor-dominated frames, foreground obstructions and spline overshoot. The [shot generator](../../../tools/demo_videos/highlight_spec.py) records sight-line and collision notes. Skip groups whose objects intersect each other (for example a laptop sunk into a desk); reconstruction errors should not be featured in close-ups.
- **Relighting.** Keep the window and the practicals visible along a slow dolly. Inspect Blender LIGHT object names, emissive glazing materials and the meshes under lamp, pendant, sconce and ceiling-fixture roots. Set `window_lights` and `window_materials` to their actual prefixes. For each practical, target the bulb or shade with a root and part glob, place the emitter inside or just below it and aim a visible pool onto the desk, wall or floor. The office reaches warm sunset at 3.5 s and blue dusk at 6.55 s. Three shades ramp on separately from 6.85 to 9.6 s. Night arrives at 10.75 s. Use mild tints and keep screens readable. In a room without modeled lamps, motivate evening light with an existing ceiling fixture, doorway spill or screen. Inspect each switch-on and its receiving surface. [Office lighting timeline](../../../tools/demo_videos/specs/office_relight.json)
- **Interactions.** Choose actions the geometry supports: slide or swivel a chair, open a drawer along its front normal, hinge a door about its hardware, or lift and drop a loose prop. Move carried items with their support. Frame each action and its landing. Read `build.json` for overlap changes, fall-through, capture exits and final speed (settle threshold 0.05 m/s). Inspect support gaps, penetration, jolts and sliding textures. The 3D trace reprojects sampled surface histories through each frame's camera and fades occluded points. [Action and camera fields](../../../tools/demo_videos/build_demo.py)

To generate a walk and a starting highlight spec, use aligned source poses (`frames[].c2w`, OpenCV camera-to-world). Replace the group list with roots found in the scene. For this example, start a fresh highlight run and select its generated spec. For a walkthrough, select `walk.json` instead.

```bash
RUN="$PWD/runs/office-highlight-01"
mkdir -p "$RUN"
CAMS="$PWD/data/office/cameras.json"
bg "$SCENE" --python "$T/walkthrough_spec.py" -- "$CAMS" "$RUN/walk.json" --room office
bg "$SCENE" --python "$T/highlight_spec.py" -- "$RUN/walk.json" "$RUN/highlight.json" \
  'desk_computer+monitor_right+keyboard+chair_office,desk_writing+chair_armchair,bookcase_a+bookcase_b' 2.8 1.3
SPEC="$RUN/highlight.json"
```

## Build, preview and render

First ray-cast the interpolated camera path against the meshes, check eye and forward clearance, and project subject bounds throughout the move. For a drop, review the bake before rendering. Use Workbench for composition every 0.5–0.7 s and EEVEE for lighting changes. Check only a few frames in denoised GPU Cycles at 8 samples (16 for lighting). The frame numbers below sample the 12 s office relight. For another spec, choose frames within its build range around transitions, releases or impacts.

```bash
bg "$SCENE" --python "$T/build_demo.py" -- "$SPEC" "$RUN/build"
DEMO="$RUN/build/demo_scene.blend"
render() { bg "$DEMO" --python-expr "$AGX" --python "$T/render_frames.py" -- "$@"; }
render "$RUN/workbench" --workbench --scale .5 --every 12
render "$RUN/eevee" --eevee --scale .3 --only 1,85,158,176,209,242,264
render "$RUN/look" --scale .3 --samples 16 --only 1,158,264
```

After inspecting the previews, render every frame. Production uses AgX, 256 denoised GPU Cycles samples and 50% resolution. `--depth` writes both depth and object index into each multilayer EXR. The post-processor makes RGB, clip-normalized depth, stable instance colors and optionally the 3D trace. For an interaction clip, omit `--no-trace`. [Renderer](../../../tools/demo_videos/render_frames.py) · [Post-processing](../../../tools/demo_videos/post.py)

```bash
render "$RUN/render" --scale .5 --samples 256 --depth
"$P" "$T/post.py" interaction "$RUN/build/animation.json" "$RUN/render" "$RUN/final" --no-trace
```

## Source / Astra-only / AHa-3D comparison

Use the same room world and source intrinsics for both scenes. For an undistorted COLMAP capture, the [alignment tool](../../../tools/demo_videos/source_cameras.py) matches ordered room thumbnails to original photos and fits a similarity transform to the room poses. Inspect its thumbnail error, centre residuals and rotation error alongside matched views. If you already have a dense aligned manifest, start at `plan`. It needs one shared pinhole `intrinsics` record (width, height, fx, fy, cx, cy) and ordered `frames` with `image` and `c2w`. Select a continuous stretch between cuts using 1-based photo indices.

```bash
RUN="$PWD/runs/office-comparison-01"
mkdir -p "$RUN"
ASTRA="$PWD/data/office/astra_scene.blend"
"$P" "$T/source_cameras.py" data/office/room_ref data/office/capture "$RUN/aligned.json"
"$P" "$T/sbs_smooth.py" plan "$RUN/aligned.json" 1 8 "$RUN/plan" --fps 24
for panel in astra aha; do
  scene="$SCENE"
  if [[ "$panel" == astra ]]; then scene="$ASTRA"; fi
  bg "$scene" --python-expr "$AGX" --python "$T/render_frames.py" -- "$RUN/$panel" \
    --source-cameras "$RUN/plan/cameras.json" --scale .4 --samples 256
done
"$P" "$T/sbs_smooth.py" compose "$RUN/plan" "$RUN/astra/rgb" "$RUN/aha/rgb" "$RUN/final"
```

The production comparison uses 40% of the native photo resolution. Its three synchronized MP4s show crossfaded source photos and two renders from the same smoothed, roll-leveled camera. Check framing at photo poses and alignment through transitions. [Comparison planner and compositor](../../../tools/demo_videos/sbs_smooth.py)

## Web encode and completion

For the selected run, set `KIND` to `walk`, `highlight`, `relight`, `interaction` or `comparison`. The page encode applies saturation 0.85 to rendered RGB, preserving the source photos and diagnostic colors.

```bash
KIND=relight
mkdir -p "$RUN/web"
for clip in "$RUN"/final/*.mp4; do
  name=$(basename "$clip")
  vf='scale=960:-2'
  case "$KIND/$name" in
    */interaction_rgb.mp4|*/astra.mp4|*/aha.mp4) vf+=',eq=saturation=0.85' ;;
  esac
  "$FF" -v error -i "$clip" -vf "$vf" -c:v libx264 -pix_fmt yuv420p \
    -crf 22 -preset slow -movflags +faststart "$RUN/web/$name"
done
for clip in "$RUN"/web/*.mp4; do
  "$FF" -v error -i "$clip" -vf 'fps=2,scale=240:-2,tile=6x5' -frames:v 1 "${clip%.mp4}-sheet.jpg"
done
```

Inspect the contact sheets and play the transitions. For clips over 15 s, make additional sheets covering the remainder. Check depth boundaries, consistent instance colors and whether traces stay attached through camera motion. Fully decode the master and web files and compare their frame counts to the build or comparison timeline. A complete 12 s relight at 24 fps has 288 frames.

```bash
PYTHONPATH="$T:${PYTHONPATH:-}" "$P" - "$RUN" "$KIND" <<'PY'
import json, sys
from pathlib import Path
from post import decode_check

run = Path(sys.argv[1])
if sys.argv[2] == "comparison":
    expected = len(json.loads((run / "plan/timeline.json").read_text())["frames"])
else:
    expected = json.loads((run / "build/animation.json").read_text())["frames"]
for clip in sorted([*run.glob("final/*.mp4"), *run.glob("web/*.mp4")]):
    count, seconds = decode_check(clip)
    print(clip, count, seconds)
    if count != expected:
        raise SystemExit(f"Expected {expected} frames in {clip}, decoded {count}")
PY
```
