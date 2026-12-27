# Capturing a small object for reconstruction

Start with a single rigid object whose dimensions you can measure. A mug with an open handle exposes errors in the interior, wall thickness and collision proxies.

## First capture

1. Keep the object stationary on a matte contrasting surface. Move the camera around it. Use diffuse lighting, one lens and consistent exposure. Keep the entire object in the frame. Avoid digital zoom, portrait blur, reflections of the photographer and personal information.
2. Capture eight views at 45-degree intervals, looking down about 15 degrees. Capture four more views looking down about 50 degrees, then one overhead view. Include the handle opening and interior. Keep the same camera orientation and raster size throughout.
3. Measure the outside rim diameter, overall height and inner depth. If possible, measure wall thickness, handle opening width and height, and empty mass. Record units. Save the original images without rescaling.
4. Keep two widely separated views aside for later evaluation. For a first run choose a few of the remaining views. Put a clear three-quarter view first. The current worker renders and scores the first view only. All supplied authoring views are sent to the configured Codex service unless the run includes a saved specification.

## Optional calibration

Keep original exports when the device provides poses, intrinsics or depth. Include the frame IDs or timestamps, image resolution, lens distortion model, pose convention, axis directions and translation units. If available, keep depth units, invalid value, registration to RGB and whether depth measures optical-axis distance or range along a ray. Depth is for future evaluation. The current stage does not consume depth maps.

For direct AHA-3D input, supply undistorted RGB, metric Z-up world coordinates and OpenCV camera-to-world matrices. Camera axes are right, down and forward. The native raster and intrinsics must correspond after any crop, orientation change or undistortion. Store each path relative to the observations file. Frame IDs must be unique, ascending and matched across files.

Example `observations.json`

```json
{
  "size_wh": [1280, 960],
  "frames": [{"source_frame": 0, "path": "rgb/000.png"}]
}
```

Example `cameras.json` for a camera 0.4 m in front of the origin and 0.1 m above the support plane, looking along world +Y. Replace these illustrative numbers with measured values.

```json
{
  "calibration_mode": "per_frame",
  "frames": [{
    "source_frame": 0,
    "intrinsics_source": [[1100, 0, 640], [0, 1100, 480], [0, 0, 1]],
    "c2w": [[1, 0, 0, 0], [0, 0, 1, -0.4], [0, -1, 0, 0.1], [0, 0, 0, 1]]
  }]
}
```

For calibrated runs set `input.frames` and `input.cameras` to these paths. For ordinary uncalibrated photos set `input.photos` to image paths. See the [run guide](SKILL.md) for optional first-view masks and local replay.
