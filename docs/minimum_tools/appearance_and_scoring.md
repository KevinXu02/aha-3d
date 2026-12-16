# Appearance and scoring

```python
from aha3d.video_input.score_views import score
r = score("../context.json", "scene.blend", [0, 3], "scores", samples=32, page_size=2)
```

Keep slots, samples, raster and resize filter fixed across revisions. Photos use Pillow BOX.
`channel_bias_rgb` gives mean render minus photo per channel in display RGB scaled to [0,1].
Optional `page_size` splits the pairs into numbered sheets. Read `pages` after the worker finishes.

Run from `<out>/minimum/work/` after substituting absolute paths for `<ROOT>`, `<PYTHON>` and `<BLENDER>`.
Use a distinct output directory and spec per call. Python helpers take scene paths inside the spec.

```bash
echo '{"config":"../context.json","scene":"scene.blend","count":6,"samples":32,"device":"auto"}' > score.json
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --python "<PYTHON>" --script "<ROOT>/tools/reconstruction_scripts/score_views.py" --spec score.json --out scores
```

- **score_views** renders calibrated Cycles views with per-frame pixel aspect. Supply `slots` to override
  the evenly spaced count. Default `max_side` is 800. Choose `cpu`, `gpu` or `auto` (GPU when configured).
  Use `sheet` for the first comparison, `pages` for every path. MAE uses display RGB in [0,1]. Pooled PSNR uses pooled MSE.
  `mean_view_psnr_db` averages per-view dB values. Exact matches have infinite PSNR, encoded as null.
  Request `metrics: true` for CLIP cosine and LPIPS. Without `runtime.appearance_metrics` they are unavailable.
- **selective_fit** accepts `{"config":"../context.json","scene":"scene.blend","review_views":6,"joint_fit":"selective"}`.
  Optional `source` supplies an earlier geometry and calibration baseline. Otherwise the authored scene
  serves as its own baseline. The helper checks packing and compares evaluated geometry and camera keys.
  With fewer than three reviewed views, or `joint_fit: "off"`, it skips fitting. Follow the returned
  `scene` path. The authored file wins when no candidate lowers held-out error.
- **window_screens** accepts `{"config":"../context.json","scene":"scene.blend"}`. Check the returned
  scene and review overlays. Window and blind visibility uses Trimesh and Embree. CUDA SAM3 is required
  only for requested masks. Windowless scenes can run without SAM3.
- **delight** takes `{"source":"crop.png","mask":"surface.png","render":"aligned.png"}`. Only a rectified
  source crop is required. A white mask selects the surface and an aligned render checks shading.
  Inspect `texture.png` for preserved grain, pattern and color.

For a rectified RGB floor raster, call `aha3d.procedural.floor_measure.measure_floor_pattern(ortho_rgb, step_m)`
with metres per pixel. In Blender use `measure_floor_in_scene(scene, obj, photo_path, out, cache)` from the same
module with a floor mesh, a fresh directory and an empty dict per view. Build shaders with
`aha3d.procedural.materials_blender.build_inline_material(name, spec)`. Use one lighting setup across cameras.
