"""Shared CLI, coordinate conventions and pass names."""

import argparse
import json
import sys
from pathlib import Path


def arguments(bake=False):
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    if bake:
        p.add_argument("--passes", default="base,normal,day,ao,fixtures,spill")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None)
    a.out = a.out.resolve()
    a.assets = a.out / "site/assets"
    a.assets.mkdir(parents=True, exist_ok=True)
    a.cfg = json.loads(a.manifest.read_text())
    cfg = a.cfg
    samples = dict(base=1, day=512, ao=256, fixtures=256, spill=256, probe=128)
    cfg["samples"] = samples | cfg.get("samples", {})
    cavity = cfg.get("bakePreset") == "cavity"
    for room in cfg["rooms"]:
        size = room.get("size", cfg["size"])
        room["size"] = max(2048, size) if cavity else size
    if cavity:
        cfg["gutter"] = max(5, cfg["gutter"])
        for key in ("day", "ao", "fixtures", "spill"):
            cfg["samples"][key] = max(cfg["samples"][key], samples[key])
    return a


def atlases(room):
    yield room["id"]
    for pack in room.get("propPacks", []):
        yield pack["id"]


def xyz(v):
    return v[0], -v[2], v[1]


def transform(room):
    from mathutils import Matrix

    return Matrix.Translation(xyz(room.get("offset", [0] * 3))) @ Matrix.Rotation(
        room.get("yaw", 0), 4, "Z"
    )


def pose_prefix(key, opened):
    return key + ("-open." if opened else "-")


def passes(cfg, room, opened):
    if not opened:
        yield "base", "base", None
    for name in ("normal", "day", "ao"):
        yield name, name, None
    for f in cfg["fixtures"]:
        if f["room"] == room["id"]:
            yield "fixtures", f["id"], f
        elif f["id"] in room.get("spill", {}):
            yield "spill", f["id"], f


def cycles(cfg):
    import bpy

    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.view_settings.view_transform = "AgX"
    s.cycles.diffuse_bounces = 10
    s.cycles.max_bounces = 12
    s.cycles.sample_clamp_indirect = 8.0
    s.cycles.use_adaptive_sampling = False
    s.cycles.use_denoising = False
    if cfg.get("device") == "CPU":
        s.cycles.device = "CPU"
        return s
    pref = bpy.context.preferences.addons["cycles"].preferences
    for kind in [cfg["device"]] if cfg.get("device") else ["OPTIX", "CUDA"]:
        try:
            pref.compute_device_type = kind
        except TypeError:
            continue
        pref.refresh_devices()
        for d in pref.devices:
            d.use = d.type == kind
        if any(d.use for d in pref.devices):
            s.cycles.device = "GPU"
            return s
    raise RuntimeError("No requested Cycles GPU available")
