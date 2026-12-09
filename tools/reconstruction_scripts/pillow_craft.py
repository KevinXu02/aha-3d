"""Artist-manner closed-manifold pillows, cushions and bolsters with BVH seat+backrest cradle settling.

Callable both as a shared Blender reconstruction_scripts helper on a saved scene AND directly inside build(ctx):

1. Inside build(ctx) (create_scene or edit_scene) — author supporting sofa/bed/chair first:
    from aha3d.blender.soft_furnishings import pillow_craft
    pillow_craft(ctx, {
        "id": "sofa_pillow_left",
        "mode": "create",              # "create" (default) or "replace" (in edit_scene)
        "kind": "throw_pillow",        # "throw_pillow" | "bed_pillow" | "lumbar" | "seat_pad" | "bolster"
        "semantic_class": "pillow",    # optional override; defaults by kind
        "size_m": [0.48, 0.48, 0.16],  # [width_m, height_m, thickness_m] (or [len, diam_y, diam_z] for bolster)
        "frame": "world",              # "world" (default) or "room" (uses ctx.world_from_room)
        "pose": {
            "origin_m": [1.20, 0.78, 0.64],
            "yaw_deg": 0.0,            # or supply explicit "x_axis": [...], "y_axis": [...]
            "lean_deg": 22.0           # backward tilt from vertical when resting against a backrest
        },
        "support": "sofa_1",           # root_id or {"root_id": "sofa_1", "mesh": "Seat"}
        "back": "sofa_1",              # optional backrest/armrest/neighbor root_id or {"root_id": ..., "mesh": ...}
        "obstacles": [],               # optional extra collider selectors
        "material": my_fabric_mat,     # optional Material, material name, or {"color": [r,g,b], "roughness": 0.85}
        "seed": 0,
        "relax": True                  # default True for throw_pillow/bed_pillow/lumbar (3D Cloth settle + fiberfill core loft)
    })

2. Standalone CLI against a saved .blend or candidate.json (writes out/room.blend + out/result.json for adopt_scene):
    spec = {
        "verify_bullet": True,
        "layout_path": null,           # optional shell_layout.json when frame="room"
        "items": [ { ...item dict as above, e.g. with "mode": "replace"... } ]
    }
"""
from aha3d.blender.soft_furnishings import pillow_craft, run_pillows


def run(spec, out):
    return run_pillows(spec, out)
