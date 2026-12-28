"""Encode top-down linear checkpoints, extending only the nearest chart's border."""

import ctypes as C
import os
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, atlases, passes, pose_prefix


def denoise(im, albedo, normal):
    im = np.ascontiguousarray(im, dtype="f")
    lib = C.CDLL(os.environ["OIDN_LIB"])
    void = C.c_void_p
    size = C.c_size_t
    char = C.c_char_p
    num = C.c_int

    def call(func, res, types, *args):
        fn = getattr(lib, "oidn" + func)
        fn.restype = res
        fn.argtypes = types
        return fn(*args)

    device = call("NewDevice", void, [num], 1)
    call("SetDeviceInt", None, [void, char, num], device, b"numThreads", 6)
    call("CommitDevice", None, [void], device)
    f = call("NewFilter", void, [void, char], device, b"RT")
    out = np.empty_like(im)
    for k, a in [(b"color", im), (b"albedo", albedo), (b"normal", normal), (b"output", out)]:
        call(
            "SetSharedFilterImage",
            None,
            [void, char, void, num, size, size, size, size, size],
            f,
            k,
            a.ctypes.data,
            3,
            a.shape[1],
            a.shape[0],
            0,
            0,
            0,
        )
    call("SetFilterBool", None, [void, char, C.c_bool], f, b"hdr", True)
    call("SetFilterBool", None, [void, char, C.c_bool], f, b"cleanAux", True)
    call("CommitFilter", None, [void], f)
    call("ExecuteFilter", None, [void], f)
    msg = char()
    if call("GetDeviceError", num, [void, C.POINTER(char)], device, C.byref(msg)):
        raise RuntimeError(msg.value)
    call("ReleaseFilter", None, [void], f)
    call("ReleaseDevice", None, [void], device)
    return out


def smooth(image, mask):
    # Normalize both moments within each connected plaster component.
    labels, _n = ndi.label(mask)
    for i, region in enumerate(ndi.find_objects(labels), 1):
        keep = labels[region] == i
        data = image[region]

        def blur(x):
            return cv2.GaussianBlur(x, (0, 0), 3)

        w = keep[:, :, None].astype("f")
        mass = np.maximum(blur(w)[:, :, None], 1e-8)
        mean = blur(data * w) / mass
        var = np.maximum(blur(data * data * w) / mass - mean * mean, 0)
        gain = var / (var + 0.006 * mean * mean + 0.000025)
        data[keep] = (mean + gain * (data - mean))[keep]


def encode(a, room, key, opened):
    prefix = pose_prefix(key, opened)
    meta = np.load(a.out / (key + ".npz"))
    size = int(meta["size"])

    def read(name):
        stem = key + "-" if name == "base" else prefix
        im = np.load(a.out / (stem + name + ".npy"), mmap_mode="r")
        if im.shape != (size, size, 4) or not np.isfinite(im).all():
            raise ValueError(prefix + name)
        return im

    valid = read("day")[:, :, 3] > 0.5
    if not valid.any() or valid.all():
        raise ValueError("Invalid atlas coverage: " + prefix)
    print(json.dumps({"atlas": key, "open": opened, "coverage": float(valid.mean())}))
    distance, nearest = ndi.distance_transform_edt(~valid, return_indices=True)
    padding = (distance <= 12) & ~valid
    source = tuple(nearest[:, padding])
    border = (distance <= 8) & ~valid
    edge = tuple(nearest[:, border])
    del distance, nearest
    plaster = np.zeros(valid.shape, "uint8")
    for tri in meta["uv"][meta["plaster"]]:
        cv2.fillConvexPoly(plaster, np.rint(tri * size - 0.5).astype("i"), 1)
    mask = valid & (plaster > 0)
    ao = np.clip(read("ao")[:, :, :1], 0, 1)
    albedo = np.ascontiguousarray(read("base")[:, :, :3]).clip(0, 1)
    normal = np.ascontiguousarray(read("normal")[:, :, :3]) * 2 - 1
    for guide in (albedo, normal):
        guide[~valid] = 0
        guide[padding] = guide[source]
    for kind, name, _ in passes(a.cfg, room, opened):
        if kind in ("ao", "normal"):
            continue
        raw = np.maximum(read(name)[:, :, :3], 0)
        if kind == "base":
            color = np.where(
                raw < 0.0031308, 12.92 * raw, 1.055 * raw ** (1 / 2.4) - 0.055
            )
        else:
            raw[padding] = raw[source]
            color = denoise(raw, albedo, normal)
            color[mask] = 0.65 * color[mask] + 0.35 * raw[mask]
            smooth(color, mask)
            color *= 0.76 + 0.24 * ao
            color = np.sqrt(np.maximum(color, 0) / a.cfg.get("range", 4))
        if not np.isfinite(color).all():
            raise ValueError(name)
        print(json.dumps({"map": prefix + name, "clipped": float(np.mean(color[valid] > 1))}))
        color[~valid] = 0
        color[border] = color[edge]
        Image.fromarray((np.clip(color, 0, 1) * 255 + 0.5).astype("uint8")).save(
            a.assets / (prefix + name + ".webp"), lossless=kind != "base" or a.cfg.get("bakePreset") == "cavity",
            quality=95, method=5,
        )


if __name__ == "__main__":
    args = arguments()
    for room in args.cfg["rooms"]:
        for key in atlases(room):
            encode(args, room, key, False)
            if (args.out / (pose_prefix(key, True) + "day.npy")).exists():
                encode(args, room, key, True)
