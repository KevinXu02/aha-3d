# Reference and measurement

From `<out>/minimum/work/`, substitute absolute session paths for `<ROOT>`, `<PYTHON>` and `<BLENDER>`.
Use the Python runner below with a new output name for each invocation.

```bash
echo '{"config":"../context.json","views":["top","xz","yz"]}' > views.json
PYTHONPATH="<ROOT>/src" "<PYTHON>" -m aha3d.video_input.reconstruction_scripts run --python "<PYTHON>" --script "<ROOT>/tools/reconstruction_scripts/reference_views.py" --spec views.json --out maps
```

## reference_views

A standalone NPZ needs world-space `vertices` and optionally `colors`. Override the context with `reference`.
Plots show XY, XZ or YZ with camera positions. The default is top. Use `z_slice: [low,high]` for a band.
Read `maps/result.json` for full and 2nd–98th percentile bounds. Treat Pi3X scale as estimated.

For measurements supply Pi3X inputs and predictions. Use zero-based observation slots and native photo pixels
from the upper left. The tool maps source frame IDs to predictions and reports world points, confidence and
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
