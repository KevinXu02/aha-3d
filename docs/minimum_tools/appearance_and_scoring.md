# Appearance and scoring

```python
from aha3d.video_input.score_views import score
r = score("../context.json", "scene.blend", [0, 3], "scores", samples=32, page_size=2)
```

Keep slots, samples, raster and resize filter fixed across revisions. Photos use Pillow BOX.
Cycles writes 8-bit RGBA with `film_transparent=True` and, where supported, `film_transparent_glass=True`.
RGB errors and `channel_bias_rgb` use only pixels with render `alpha >= 250`. Bias is the mean
render minus photo per channel in display RGB scaled to [0,1]. Compare `pixels` across revisions
because the mask can change.

A view with `pixels=0` and `psnr_status='no_valid_pixels'` stays in `views` but is excluded from
pooling and the per-view PSNR average. If no valid views remain, pooled errors and bias are null
and the pool reports the same empty status. Exact matches also have null `psnr_db`, with
`psnr_status='positive_infinity_exact_match'`.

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
  `mean_view_psnr_db` averages retained dB values and is null if any retained view is an exact match.
  Request `metrics: true` with a [nonempty `runtime.appearance_metrics` profile](../SETUP.md#optional-scoring)
  for CLIP cosine and LPIPS. Both use full RGB images without the alpha mask on retained views.
  If no valid views remain, both are skipped and `learned_metrics.status` is `unavailable`.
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
  Optional `radius` is in pixels. Check `result.json` for the decision and `texture.png` for preserved
  grain, pattern and color gradients.

For a rectified RGB floor raster, call `aha3d.procedural.floor_measure.measure_floor_pattern(ortho_rgb, step_m)`
with metres per pixel. In Blender use `measure_floor_in_scene(scene, obj, photo_path, out, cache)` from the same
module with a floor mesh, a fresh directory and an empty dict per view. Build shaders with
`aha3d.procedural.materials_blender.build_inline_material(name, spec)`. Use one lighting setup across cameras.
