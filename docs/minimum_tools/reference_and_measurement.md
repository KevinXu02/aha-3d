# Reference and measurement

```python
from aha3d.video_input.survey import Survey
s = Survey.open("../context.json")
hits = s.best_views(((0.059, -1.598, .494), (.153, -1.508, .498)), k=5)
```

`best_views` searches all cameras to select the best complementary views observing
XYZ bounds or a point (default `radius_m=.05`), especially useful on captures with many views.
Results include zero-based slot, source frame, timeline frame and native integer half-open
`bbox_xyxy` with 10% padding. Use `pad=0` for the projected crop. Matches suggest visibility,
not identity. Unknown depth is a fallback. For preview crops apply `fixed_inputs.scale_box`
with the scale from `diagnostic_scale` and round outward. `representatives()` keeps all views
through 27, otherwise 24 camera clusters with member slots.

```python
pick = s.sample(0, (80, 90), size=(640, 360), origin=(100, 0), radius=1)
floor = s.ray_plane(0, (400, 600), (0, 0, 0), (0, 0, 1))
xy, colors = s.slice_map((0, 1), (.05, 2.4))
```

UV defaults to native pixels. For a crop use full resized raster `size` and its crop offset
`origin` in that raster. Picks return valid count, center, confidence when available, median
and XYZ span. Invalid measurements stay unknown. `s.peaks(2)` ranks 1 cm Z bins.
Aligned measured layers take precedence over source-indexed predictions. The first measured
query streams a cache into the run's `survey/` directory. Set `scratch=` to a fresh directory
for read-only runs. Camera-only data supports search, overviews and ray-plane intersections.

```python
from aha3d.video_input.survey import mirror_quadrant, render_sections
sections = render_sections(s.section_points(), "sections", bands=[("Z", 0.4, 0.6)])
patch = s.rectify(0, quad, (512, 768), world=True)
rug = mirror_quadrant(patch, "TL")
```

Order the four corners TL/TR/BR/BL in native pixels or world XYZ with `world=True`.
Omit `bands` for a plan and four elevations. Sections need measured samples.
`mirror_quadrant` keeps the original patch in the named corner and doubles both dimensions.
Mirror only patterns with observed symmetry. Use the RGB result on local UVs.
The `reference_views` runner accepts `target`, `k`, `radius_m`, `pad`, a list of `picks` with
`slot` and `uv`, and argument objects for `ray_plane`, `peaks` (top 20), `rectify` and
`overview` (e.g. `{"count":24}`). Set `mirror_quadrant` to the chosen corner.
Request `views` explicitly to include cloud plots alongside these operations.

From `<out>/minimum/work/`, substitute absolute session paths for `<ROOT>`, `<PYTHON>` and `<BLENDER>`.
Use the Python runner below with a new output name for each invocation.

```bash
echo '{"config":"../context.json","views":["top","xz","yz"]}' > views.json
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --python "<PYTHON>" --script "<ROOT>/tools/reconstruction_scripts/reference_views.py" --spec views.json --out maps
```

## reference_views

Supply `config` for camera positions even with a standalone NPZ. The NPZ needs world-space `vertices` and optionally `colors`. Override the context with `reference`.
Plots show XY, XZ or YZ with camera positions. The default is top. Use `z_slice: [low,high]` for a band.
Read `maps/result.json` for full and 2nd–98th percentile bounds. Treat Pi3X scale as estimated.

For measurements supply Pi3X inputs and predictions. Use zero-based observation slots and native photo pixels
from the upper left. A nonfinite center gives a null point and null dependent measurements. The tool maps source frame IDs to predictions and reports world points, confidence and
the XYZ span of a local 5×5 patch. Large spans suggest inspecting a nearby pixel away from an edge.

```json
{
  "config": "../context.json",
  "views": [],
  "landmarks": [{"id":"a","slot":0,"pixel_uv":[80,90]}, {"id":"b","slot":0,"pixel_uv":[120,90]}],
  "measurements": [{"kind":"distance_3d","landmarks":["a","b"]}]
}
```

Use two IDs for `distance_3d`, `vertical_distance` or `horizontal_distance`. Use one or more for `median_height`.

## sam3_measure

Use `sam3_measure.py` with a CUDA runtime and configured SAM3 interpreter and checkpoint.

```json
{"config":"../context.json","items":[{"id":"seat","prompt":"chair","slots":[0]}],"confidence":0.3}
```

Item slots override global `slots`, which default to all photos. Inspect overlay PNGs before using the per-item
NPZ, count, min/max and 5th–95th percentile bounds. Center and extents use the percentile bounds.
Masks select visible samples from matching predictions or reference `frame_slot` and `pixel_yx` provenance.
A mask can combine several instances. Hidden surfaces and fitted planes are outside this measurement.

## json_query

Use `json_query.py` with `{"source":"../context.json","paths":["/runtime"],"limit":10}`.
Select keys or IDs with `keys`, `ids` and `id_key`. Increase `offset` for the next page.
