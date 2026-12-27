#!/usr/bin/env python3
"""Export Pi3X references from a video, image directory, or single photograph."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parents[1] / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from aha3d.io import file_record
from selection import IMAGE_SUFFIXES, list_image_files, parse_num_frames


def compute_processed_size(ow: int, oh: int, pixel_limit: int) -> tuple[int, int]:
    ratio = math.sqrt(pixel_limit / (ow * oh))
    tw, th = ow * ratio, oh * ratio
    kw, kh = max(1, round(tw / 14)), max(1, round(th / 14))
    while kw * kh * 196 > pixel_limit:
        if kw / kh > tw / th and kw > 1:
            kw -= 1
        elif kh > 1:
            kh -= 1
        else:
            kw -= 1
    return kw * 14, kh * 14


def write_reference_samples(path, points, rgb, valid, frame_ids, transform, max_samples=350000):
    import numpy as np

    selected = np.flatnonzero(valid)
    if max_samples > 0 and len(selected) > max_samples:
        selected = np.random.default_rng(42).choice(selected, max_samples, replace=False)
    slots, y, x = np.unravel_index(selected, valid.shape)
    vertices = points[slots, y, x] @ transform[:3, :3].T + transform[:3, 3]
    np.savez(
        path,
        vertices=vertices,
        colors=rgb[slots, y, x],
        frame_slot=slots,
        pixel_yx=np.column_stack((y, x)),
        frame_indices=np.asarray(frame_ids),
        world_transform=transform,
        source_flat_indices=selected,
    )


def resolve_input_source(args) -> tuple[str, Path]:
    """Resolve input kind ('video', 'image', 'image_dir') and path."""
    if args.source is not None:
        src = args.source
        if src.is_dir():
            return "image_dir", src
        if src.is_file():
            return ("image" if src.suffix.lower() in IMAGE_SUFFIXES else "video"), src
        raise FileNotFoundError(f"Missing input: {src}")
    if args.image is not None:
        if not args.image.is_file():
            raise FileNotFoundError(f"Missing input: {args.image}")
        return "image", args.image
    if not args.video.is_file():
        raise FileNotFoundError(f"Missing input: {args.video}")
    return "video", args.video


def load_video_frame_indices(path: Path, total: int | None) -> list[int]:
    raw = json.loads(path.read_text())
    ids = raw["indices"] if isinstance(raw, dict) and isinstance(raw.get("indices"), list) else raw
    out_of_range = (
        any(type(i) is not int or i < 0 or (total is not None and i >= total) for i in ids)
        if isinstance(ids, list)
        else True
    )
    if not isinstance(ids, list) or len(ids) < 2 or out_of_range or ids != sorted(set(ids)):
        raise ValueError("Video --frame-indices must be >= 2 unique, ascending, in-range integers")
    return ids


def load_image_dir_selection(path: Path, images_dir: Path) -> tuple[list[str], dict]:
    raw = json.loads(path.read_text())
    meta: dict = {}
    if isinstance(raw, dict):
        meta = {k: v for k, v in raw.items() if k not in ("frames", "indices")}
        if isinstance(raw.get("frames"), list):
            items = raw["frames"]
        elif isinstance(raw.get("indices"), list):
            items = raw["indices"]
        else:
            raise ValueError(f"Selection dict must contain 'frames' or 'indices': {path}")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Selection JSON must be a list or dict: {path}")

    if len(items) < 2:
        raise ValueError(f"At least 2 frames are required (got {len(items)})")

    if all(type(x) is int for x in items):
        all_files = list_image_files(images_dir)
        total = len(all_files)
        if any(i < 0 or i >= total for i in items) or items != sorted(set(items)):
            raise ValueError("Integer --frame-indices must be unique, ascending, in-range")
        return [all_files[i] for i in items], meta

    if all(isinstance(x, str) and x.strip() for x in items):
        if len(set(items)) != len(items):
            raise ValueError("Duplicate filenames in --frame-indices")
        return list(items), meta

    raise ValueError("--frame-indices entries must be all integers or all non-empty filename strings")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Unified input: video file, image directory, or single image")
    source.add_argument("--video", type=Path, help="Input video file")
    source.add_argument("--image", type=Path, help="One static photograph; no synthetic frames or timing")
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-frames", type=parse_num_frames, default="auto", help="'auto' (default) or integer >= 2")
    parser.add_argument("--max-frames", type=int, default=None, help="Override VRAM-aware frame cap when --num-frames=auto")
    parser.add_argument(
        "--frame-indices",
        type=Path,
        default=None,
        help="Optional JSON list of integer native frame IDs, or filename list / {'frames': [...]} for an image directory",
    )
    parser.add_argument("--pixel-limit", type=int, default=255000)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=350000)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pixel_limit < 196 or not 0 < args.confidence < 1 or args.max_samples < 0:
        parser.error("Invalid resolution, confidence, or max-samples")
    if args.max_frames is not None and args.max_frames < 2:
        parser.error("--max-frames must be >= 2")

    try:
        input_kind, source_path = resolve_input_source(args)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    if input_kind == "image" and args.frame_indices:
        parser.error("--frame-indices applies only to video or image directory")
    for req_path in (args.checkpoint, args.upstream / "pi3/models/pi3x.py"):
        if not req_path.is_file():
            parser.error(f"Missing input: {req_path}")
    if args.frame_indices and not args.frame_indices.is_file():
        parser.error(f"Missing --frame-indices file: {args.frame_indices}")

    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from safetensors.torch import load_file
    from diagnostics import diagnose_bundle
    from geometry import world_alignment
    from selection import resolve_max_frames, select_from_image_dir, select_from_video

    if not torch.cuda.is_available():
        parser.error("Reconstruction requires a visible CUDA GPU")
    sys.path.insert(0, str(args.upstream.resolve()))
    from pi3.models.pi3x import Pi3X
    from pi3.utils.geometry import depth_normal_edge, recover_intrinsic_from_rays_d

    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    dump = lambda name, value: (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    started = time.perf_counter()

    selection_payload = None
    selected_names = None
    sel_meta = {}

    if input_kind == "image":
        original = Image.open(source_path).convert("RGB")
        ow, oh = original.size
        width, height = compute_processed_size(ow, oh, args.pixel_limit)
        im = original.resize((width, height), Image.Resampling.LANCZOS)
        frames = [np.asarray(im)]
        ids = [0]
        timestamps = [0.0]
        out.mkdir(parents=True, exist_ok=False)
        (out / "frames").mkdir()
        im.save(out / "frames/000000.png")
        manifest = {
            "schema_version": 1,
            "source": str(source_path.resolve()),
            "source_file": file_record(source_path),
            "source_kind": "image",
            "source_frame_count": 1,
            "source_fps": None,
            "frame_indices": ids,
            "timestamps_seconds": timestamps,
            "timestamp_source": "Static observation at t=0; no playback rate",
            "original_size_wh": [ow, oh],
            "processed_size_wh": [width, height],
            "resize": "Whole frame PIL LANCZOS; no crop",
            "conditions_used": [],
            "shot_policy": "One photograph",
            "pixel_coordinate_convention": "Recovered K uses integer-index centers and ((W-1)/2,(H-1)/2).",
            "job_id": os.environ.get("INDOOR_RUN_ID") or os.environ.get("SLURM_JOB_ID"),
        }

    elif input_kind == "image_dir":
        rgb_dir = source_path.resolve()
        if args.frame_indices:
            selected_names, sel_meta = load_image_dir_selection(args.frame_indices, rgb_dir)
            if isinstance(args.num_frames, int) and len(selected_names) > args.num_frames:
                selection_payload = select_from_image_dir(
                    rgb_dir,
                    num_frames=args.num_frames,
                    max_frames=args.max_frames,
                    candidate_files=selected_names,
                )
                selected_names = selection_payload["frames"]
                sel_meta = selection_payload["diagnostics"]
            elif args.max_frames is not None:
                if len(selected_names) > args.max_frames:
                    selection_payload = select_from_image_dir(
                        rgb_dir,
                        num_frames=args.max_frames,
                        max_frames=args.max_frames,
                        candidate_files=selected_names,
                    )
                    selected_names = selection_payload["frames"]
                    sel_meta = selection_payload["diagnostics"]
            elif args.num_frames == "auto":
                vram_cap, _ = resolve_max_frames(None)
                if len(selected_names) > vram_cap:
                    selection_payload = select_from_image_dir(
                        rgb_dir,
                        num_frames=vram_cap,
                        max_frames=vram_cap,
                        candidate_files=selected_names,
                    )
                    selected_names = selection_payload["frames"]
                    sel_meta = selection_payload["diagnostics"]
        else:
            selection_payload = select_from_image_dir(
                rgb_dir, num_frames=args.num_frames, max_frames=args.max_frames
            )
            selected_names = selection_payload["frames"]
            sel_meta = selection_payload["diagnostics"]

        frame_paths = [(rgb_dir / fname).resolve() for fname in selected_names]
        missing = [str(p) for p in frame_paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} selected frames in {rgb_dir}; first: {missing[0]}")

        with Image.open(frame_paths[0]) as first_im:
            ow, oh = first_im.size
        if min(ow, oh) <= 0:
            raise ValueError(f"Invalid image dimensions: {(ow, oh)}")
        width, height = compute_processed_size(ow, oh, args.pixel_limit)

        out.mkdir(parents=True, exist_ok=False)
        (out / "frames").mkdir()
        if selection_payload is not None:
            dump("selection.json", selection_payload)

        n_frames = len(frame_paths)
        ids = list(range(n_frames))
        timestamps = [round(i * 0.1, 6) for i in ids]
        native_dir = out / "native_rgb"
        native_dir.mkdir()
        frames = []
        obs_frames = []
        for slot, src_img in enumerate(frame_paths):
            suffix = src_img.suffix.lower()
            ext = ".jpg" if suffix in (".jpg", ".jpeg", "") else suffix
            (native_dir / f"{slot:06d}{ext}").symlink_to(src_img)
            with Image.open(src_img) as im_raw:
                im_rgb = im_raw.convert("RGB")
                if im_rgb.size != (ow, oh):
                    raise ValueError(f"Resolution mismatch on {src_img}: {im_rgb.size} != {(ow, oh)}")
                im_proc = im_rgb.resize((width, height), Image.Resampling.LANCZOS)
                frames.append(np.asarray(im_proc))
                im_proc.save(out / "frames" / f"{slot:06d}.jpg", quality=90)
            obs_frames.append(
                {
                    "slot": slot,
                    "source_frame": slot,
                    "timeline_frame": slot + 1,
                    "timestamp_seconds": timestamps[slot],
                    "path": str(src_img),
                    "file": file_record(src_img),
                }
            )

        obs_path = out / "observations.json"
        dump(
            "observations.json",
            {
                "schema_version": 1,
                "source_kind": "unposed_rgb_sequence",
                "time_basis": "ordinal_not_capture_time",
                "source_fps": None,
                "source_frame_count": n_frames,
                "size_wh": [ow, oh],
                "frames": obs_frames,
                "policy": "Selected native full-resolution RGB images; slot order equals Pi3X camera order",
            },
        )
        dump(
            "selected_frames.json",
            {
                "schema_version": 1,
                "rgb_dir": str(rgb_dir),
                "selection_file": str(args.frame_indices.resolve()) if args.frame_indices else str(out / "selection.json"),
                "num_frames": n_frames,
                "original_size_wh": [ow, oh],
                "processed_size_wh": [width, height],
                "frames": selected_names,
                "slot_to_filename": {str(i): fname for i, fname in enumerate(selected_names)},
                "selection_metadata": sel_meta,
            },
        )
        manifest = {
            "schema_version": 1,
            "source": str(obs_path),
            "source_file": file_record(obs_path),
            "source_kind": "unposed_rgb_sequence",
            "source_frame_count": n_frames,
            "source_fps": None,
            "frame_indices": ids,
            "timestamps_seconds": timestamps,
            "timestamp_source": "Ordinal sequence step (0.1s); no capture time or FPS supplied",
            "original_size_wh": [ow, oh],
            "processed_size_wh": [width, height],
            "resize": "Whole frame PIL LANCZOS; no crop",
            "conditions_used": [],
            "shot_policy": "SSIM-selected or caller-selected RGB sequence from one scene",
            "pixel_coordinate_convention": "Recovered K uses integer-index centers and ((W-1)/2,(H-1)/2).",
            "job_id": os.environ.get("INDOOR_RUN_ID") or os.environ.get("SLURM_JOB_ID"),
        }

    else:  # video
        video_path = source_path.resolve()
        if args.frame_indices:
            cap_probe = cv2.VideoCapture(str(video_path))
            if not cap_probe.isOpened():
                raise ValueError("Cannot open input video")
            total_probe = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
            cap_probe.release()
            ids = load_video_frame_indices(args.frame_indices, total_probe if total_probe > 0 else None)
            cap_limit = args.num_frames if isinstance(args.num_frames, int) else args.max_frames
            if cap_limit is not None and len(ids) > cap_limit:
                if cap_limit <= 1:
                    ids = ids[:cap_limit]
                else:
                    ids = [ids[round(i * (len(ids) - 1) / (cap_limit - 1))] for i in range(cap_limit)]
        else:
            selection_payload = select_from_video(
                video_path, num_frames=args.num_frames, max_frames=args.max_frames
            )
            ids = selection_payload["indices"]

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Cannot open input video")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(ow, oh) <= 0 or not math.isfinite(fps) or fps <= 0:
            cap.release()
            raise ValueError("Invalid video metadata")

        width, height = compute_processed_size(ow, oh, args.pixel_limit)
        out.mkdir(parents=True, exist_ok=False)
        (out / "frames").mkdir()
        if selection_payload is not None:
            dump("selection.json", selection_payload)
        wanted = set(ids)
        frames = []
        timestamps = []
        decoded = 0
        try:
            while True:
                if not cap.grab():
                    break
                if decoded in wanted:
                    ok, bgr = cap.retrieve()
                    if not ok:
                        break
                    timestamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0))
                    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize(
                        (width, height), Image.Resampling.LANCZOS
                    )
                    frames.append(np.asarray(im))
                    im.save(out / "frames" / f"{decoded:06d}.jpg", quality=90)
                decoded += 1
        finally:
            cap.release()

        if len(frames) != len(ids):
            raise ValueError(f"Selected video frames missing: decoded {len(frames)} of {len(ids)}")
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
            raise ValueError("Decoder did not provide valid strictly increasing presentation timestamps")

        manifest = {
            "schema_version": 1,
            "source": str(video_path),
            "source_file": file_record(video_path),
            "source_kind": "video",
            "source_frame_count": decoded,
            "source_fps": fps,
            "frame_indices": ids,
            "timestamps_seconds": timestamps,
            "timestamp_source": "OpenCV decoder presentation timestamp, seconds; not inferred from selected-frame cadence",
            "original_size_wh": [ow, oh],
            "processed_size_wh": [width, height],
            "resize": "Whole frame PIL LANCZOS; no crop",
            "conditions_used": [],
            "shot_policy": "SSIM-selected or caller-selected frames from one scene video",
            "pixel_coordinate_convention": "Recovered K uses integer-index centers and ((W-1)/2,(H-1)/2).",
            "job_id": os.environ.get("INDOOR_RUN_ID") or os.environ.get("SLURM_JOB_ID"),
        }

    rgb = np.stack(frames)
    dump("inputs.json", manifest)
    np.savez(
        out / "inputs.npz",
        rgb=rgb,
        frame_indices=np.asarray(ids, dtype=np.int64),
        timestamps_seconds=np.asarray(timestamps, dtype=np.float64),
    )

    t = time.perf_counter()
    model = Pi3X(use_multimodal=False).eval()
    weights = load_file(str(args.checkpoint))
    mismatch = model.load_state_dict(weights, strict=False)
    del weights
    allowed = ("depth_encoder.", "depth_emb", "ray_embed.", "pose_inject_blk.")
    if mismatch.missing_keys or any(not key.startswith(allowed) for key in mismatch.unexpected_keys):
        raise ValueError("Checkpoint does not match the image-only Pi3X model")
    model = model.cuda()
    imgs = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float().div_(255)[None].cuda()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t

    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        res = model(imgs)
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - t

    with torch.inference_mode():
        k = recover_intrinsic_from_rays_d(res["rays"], force_center_principal_point=True)
        conf = torch.sigmoid(res["conf"][..., 0])
        non_edge = ~depth_normal_edge(res["local_points"], rtol=0.03, mask=conf > 0.1)

    pred = {key: value.detach().float().cpu().numpy()[0] for key, value in res.items()}
    pred["intrinsics"] = k.detach().float().cpu().numpy()[0]
    pred["non_edge"] = non_edge.cpu().numpy()[0]
    if not all(np.isfinite(value).all() for value in pred.values()):
        raise ValueError("Nonfinite reconstruction")
    np.savez(out / "predictions.npz", **pred)

    valid = (conf[0] > args.confidence).cpu().numpy() & pred["non_edge"]
    if valid.sum() < 100:
        raise ValueError("Too few reliable points; raw outputs retained")

    transform, floor = world_alignment(pred["points"], valid, pred["camera_poses"])
    cameras = transform @ pred["camera_poses"]
    write_reference_samples(
        out / "reference_samples.npz",
        pred["points"],
        rgb,
        valid,
        ids,
        transform,
        max_samples=args.max_samples,
    )
    dump(
        "cameras.json",
        {
            "schema_version": 1,
            "calibration_mode": "per_frame",
            "convention": "camera-to-world OpenCV camera axes (right,down,forward); aligned world Z up",
            "units": "predicted metres; uncalibrated",
            "world_transform": transform.tolist(),
            "floor_alignment": floor,
            "processed_size_wh": [width, height],
            "frames": [
                {
                    "source_frame": i,
                    "timestamp_seconds": ts,
                    "c2w": pose.tolist(),
                    "intrinsics": ki.tolist(),
                }
                for i, ts, pose, ki in zip(ids, timestamps, cameras, pred["intrinsics"])
            ],
        },
    )

    rotation_error = float(
        np.max(np.abs(cameras[:, :3, :3] @ cameras[:, :3, :3].transpose(0, 2, 1) - np.eye(3)))
    )
    if rotation_error > 1e-4 or np.any(np.linalg.det(cameras[:, :3, :3]) < 0.999):
        raise ValueError("Invalid camera rotations")

    commit = subprocess.run(
        ["git", "-c", "safe.directory=" + str(args.upstream.resolve()), "-C", str(args.upstream), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    dump(
        "run_report.json",
        {
            "status": "raw reference exported; visual/geometric review required",
            "upstream_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "upstream_model_file": file_record(args.upstream / "pi3/models/pi3x.py"),
            "script_file": file_record(__file__),
            "checkpoint_path": str(args.checkpoint.resolve()),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "model_load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
            "total_seconds": time.perf_counter() - started,
            "num_frames": len(ids),
            "max_samples": args.max_samples,
            "confidence_threshold": args.confidence,
            "retained_fraction": float(valid.mean()),
            "floor_alignment": floor,
            "metric_factor_already_applied": True,
            "absolute_scale_validated": False,
            "rotation_orthonormal_error": rotation_error,
            "dynamic_mask_applied": False,
            "independent_correspondence_validation": "not performed by this helper",
        },
    )

    diag = diagnose_bundle(out)
    if diag.get("bev_plot_warning"):
        print(f"Warning: {diag['bev_plot_warning']}", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
