"""Create or replace a sewn pillow, boxed cushion or bolster in Blender.

In build(ctx), create the support first, then call the helper once per pillow.

    from aha3d.blender.soft_furnishings import pillow_craft

    pillow_craft(ctx, {
        "id": "sofa_pillow_left",
        "kind": "throw_pillow",
        "size_m": [0.48, 0.48, 0.16],
        "pose": {"origin_m": [1.20, 0.78, 0.64], "yaw_deg": 0, "lean_deg": 22},
        "support": {"root_id": "sofa_1", "mesh": "Seat"},
        "back": {"root_id": "sofa_1", "mesh": "Back"},
        "material": my_fabric_mat,
        "seed": 0,
    })

Use mode="replace" to rebuild an existing ID. The default is "create".
Use frame="room" with a room transform or omit frame for world metres.
Pose accepts roll_deg and explicit x_axis, y_axis in place of angles.
For a stack, set support to the lower pillow ID and back to the backrest ID.
Give each pillow an approximate centre near the intended contact surfaces.

Choose throw_pillow (default), bed_pillow, lumbar, seat_pad or bolster.
size_m gives width, height and thickness, including any flange. For bolsters
it gives length and the local Y and Z diameters. Use TextileUV for patterns.
material and trim_material accept a Blender material, its name or a material
dict. Trim colours the welt, including both edges of a boxed seat_pad.

Set flange_m to add a flat border on throw, bed or lumbar pillows (default 0,
below 20% of the shorter panel edge). Use tufts=[columns, rows] for a grid
of dimples on any panel pillow (1 to 8 per axis, omitted by default).
Bolsters have gathered end caps. All kinds settle analytically by default.
Set relax=True to request an additional Blender Cloth pass.

The CLI takes a saved scene and a spec with an items list. It resolves support
and back dependencies within the list. Optional keys include layout_path,
frame (timeline) and verify_bullet (default false). Use a fresh output folder.
"""
from aha3d.blender.soft_furnishings import pillow_craft, run_pillows


def run(spec, out):
    return run_pillows(spec, out)
