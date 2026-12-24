"""Headless Isaac Sim worker. Import Kit extensions only after SimulationApp starts."""
import argparse
import json
from pathlib import Path
import sys
import traceback


def capture(camera, resolution):
    import numpy as np
    import omni.replicator.core as rep

    product = rep.create.render_product(camera, resolution)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    try:
        rep.orchestrator.step(rt_subframes=8, pause_timeline=True, delta_time=0.0)
        frame = np.asarray(rgb.get_data())
        if frame.ndim != 3 or frame.shape[:2] != resolution[::-1] or frame.shape[2] < 3:
            raise RuntimeError(f"RTX returned an invalid frame: {frame.shape}")
        return frame[:, :, :3].copy()
    finally:
        rgb.detach([product])
        product.destroy()


def preflight(app):
    import omni.usd
    import omni.timeline
    from omni.physx import get_physx_scene_query_interface
    from pxr import UsdGeom, UsdLux, UsdPhysics
    from isaacsim.core.simulation_manager import SimulationManager

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/Physics")
    cube = UsdGeom.Cube.Define(stage, "/Test")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdLux.DomeLight.Define(stage, "/Light").CreateIntensityAttr(500)
    UsdGeom.Camera.Define(stage, "/Camera").AddTranslateOp().Set((0, 0, 8))
    app.update()
    if capture("/Camera", (640, 640)).max() == 0:
        raise RuntimeError("RTX preflight returned an empty image")
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    app.update()
    SimulationManager.step()
    hit = get_physx_scene_query_interface().raycast_closest((0, 0, 3), (0, 0, -1), 5)
    timeline.stop()
    app.update()
    if not hit["hit"] or hit["collision"] != "/Test":
        raise RuntimeError(f"PhysX preflight failed: {hit}")
    print("Isaac Sim preflight passed (USD, RTX, PhysX)", flush=True)


def generate(app, args):
    import numpy as np
    from PIL import Image
    from author import build
    from verify import reopen, simulate

    spec = json.loads(args.spec.read_text())
    out = args.out.resolve()
    out.mkdir(parents=True)
    build(out, spec)
    stage, counts = reopen(app, out / "scene.usda", spec)
    frame = capture("/World/Camera", tuple(spec["camera"]["resolution"]))
    if frame.max() == frame.min():
        raise RuntimeError("Empty scene render")
    preview = Image.fromarray(frame)
    preview.save(out / "preview.png")
    result = simulate(app, stage, spec)
    result.update(objects=counts, evidence=spec["evidence"], visual_fidelity="unverified")
    if args.reference:
        with Image.open(args.reference) as image:
            photo = image.convert("RGB")
        if photo.size != preview.size:
            raise ValueError(f"Camera raster {preview.size} must match first photo {photo.size}")
        pair = Image.new("RGB", (preview.width * 2, preview.height))
        pair.paste(photo)
        pair.paste(preview, (preview.width, 0))
        pair.save(out / "comparison.png")
        result["comparison"] = dict(camera="calibrated" if "c2w" in spec["camera"] else "estimated",
                                    rgb_mae_255=float(np.abs(frame.astype(float) - np.asarray(photo)).mean()))
    (out / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.probe and not (args.spec and args.out):
        parser.error("Supply --probe or --spec and --out")
    sys.argv = sys.argv[:1]  # Keep worker arguments out of Kit's own option parser.
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": args.gpu,
                         "physics_gpu": 0, "renderer": "RaytracedLighting"})
    code = 1
    try:
        preflight(app)
        if not args.probe:
            generate(app, args)
        code = 0
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
