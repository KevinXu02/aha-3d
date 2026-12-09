"""Artist-manner closed-manifold fabrics (curtains, sheers, duvets, bedspreads, sofa throws, tablecloths, runners).

Callable both as a shared Blender reconstruction_scripts helper on a saved scene AND directly inside build(ctx):

1. Inside build(ctx) (create_scene or edit_scene) — author supporting bed/sofa/table/rail first:
    from aha3d.blender.soft_furnishings import cloth_drape
    # Hanging pleated curtain / sheer:
    cloth_drape(ctx, {
        "id": "window_curtain_left",
        "kind": "curtain",
        "semantic_class": "curtain",   # or "sheer_curtain" / "drape"
        "size_m": [1.65, 2.25],        # [cut_width_m, drop_length_m]
        "header_span_m": 0.95,         # installed width on track/rod (or guide_m: [start_m, end_m])
        "thickness_m": 0.002,
        "pose": {"origin_m": [1.20, 0.12, 2.35], "x_axis": [1, 0, 0], "y_axis": [0, 0, -1]},
        "support": "window_1",
        "material": curtain_mat
    })
    # Draped bed duvet / bedspread / tablecloth / runner:
    cloth_drape(ctx, {
        "id": "bed_duvet",
        "kind": "duvet",               # "duvet" | "bedspread" | "tablecloth" | "runner"
        "size_m": [2.10, 2.05],        # [cut_width_m, cut_length_m] including side/foot overhang drops
        "cut": "rectangle",            # "rectangle" (default) or "ellipse" (round/oval tablecloth)
        "pose": {"origin_m": [0.0, 0.2, 0.58], "yaw_deg": 0.0},
        "support": "bed_1",
        "material": duvet_mat
    })
    # Multi-surface sofa / bed throw blanket:
    cloth_drape(ctx, {
        "id": "sofa_throw",
        "kind": "throw",
        "size_m": [0.65, 1.45],        # [width_m, length_m]
        "pose": {"origin_m": [0.45, 0.55, 0.65]},
        "guide_m": [[0.45, 0.82, 0.84], [0.45, 0.66, 0.45], [0.45, 0.22, 0.44], [0.45, 0.16, 0.18]],
        "support": "sofa_1",
        "material": throw_mat
    })

2. Standalone CLI against a saved .blend or candidate.json (writes out/room.blend + out/result.json for adopt_scene):
    spec = {"items": [ { ...item dict, e.g. with "mode": "replace"... } ], "layout_path": null}
"""
from aha3d.blender.soft_furnishings import cloth_drape, run_cloths


def run(spec, out):
    return run_cloths(spec, out)
