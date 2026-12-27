"""Standalone Isaac Sim stage. No Blender runtime or Blender scene handoff."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from . import oss_config as cfg, owned_process, plugins, runtime
from .io import read, write


def plan(args, root, raw):
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object")
    options = raw.get("isaacsim")
    if not isinstance(options, dict) or options.get("enabled") is not True:
        raise ValueError("This stage requires isaacsim.enabled=true")
    errors = []
    cfg._check_unknown_keys(raw, {"schema_version", "name", "runtime", "out", "input", "plugins", "isaacsim"}, "run", errors)
    always_on = {"headless", "physics", "validation"}
    cfg._check_unknown_keys(options, {"enabled", "model", "rounds", "task_instructions", "review_objects"} | always_on, "isaacsim", errors)
    if any(options.get(k, True) is not True for k in always_on):
        errors.append("Headless mode, physics and validation are required")
    if not isinstance(options.get("task_instructions", ""), str):
        errors.append("isaacsim.task_instructions must be a string")
    if "model" in options and not cfg._is_nonempty_str(options["model"]):
        errors.append("isaacsim.model must be a nonempty string")
    if raw.get("schema_version") != 1 or not cfg._is_nonempty_str(raw.get("name")):
        errors.append("Expected schema_version 1 and a scene name")
    for key in ("coverage_mode", "parallel_workers", "object_coverage", "export_browser"):
        if getattr(args, key, None):
            errors.append(f"{key} is unavailable for the Isaac Sim stage")
    if errors:
        raise ValueError("; ".join(errors))

    def path(value):
        if not cfg._is_nonempty_str(value):
            raise ValueError("Expected a nonempty file or directory path")
        result, missing = cfg.resolve_path(root, value)
        if missing:
            raise ValueError(f"Unresolved path: {value}")
        return result

    runtime_spec = args.runtime or raw.get("runtime")
    profile = cfg.resolve_runtime_path(root, runtime_spec)
    rt = read(profile) if runtime_spec or profile.exists() else {}
    if (not isinstance(rt, dict) or not isinstance(rt.get("plugins", {}), dict)
            or not isinstance(rt.get("plugins", {}).get("isaacsim", {}), dict)):
        raise ValueError("Expected a runtime profile with optional plugins.isaacsim object")
    launcher = rt.get("plugins", {}).get("isaacsim", {}).get("python") or os.getenv("ISAACSIM_PYTHON_EXE")
    if not launcher and os.getenv("ISAACSIM_PATH"):
        launcher = str(Path(os.environ["ISAACSIM_PATH"]) / "python.sh")
    if not launcher:
        raise ValueError("Isaac Sim required. Set ISAACSIM_PYTHON_EXE or runtime.plugins.isaacsim.python")
    launcher = path(launcher)
    rt["plugins"] = {"isaacsim": {"python": launcher}}
    entries, errors, _ = plugins.resolve_plugins(raw.get("plugins"), root, rt)
    if errors:
        raise ValueError("; ".join(errors))
    enabled = [p for p in entries if p["enabled"]]
    if len(enabled) != 1 or enabled[0]["name"] != "aha3d-isaacsim":
        raise ValueError("Enable exactly one aha3d-isaacsim plugin for this stage")
    plugin = enabled[0]
    worker = next((t["script"] for t in plugin.get("tools", []) if t["name"] == "isaacsim_scene"), None)
    if not worker:
        raise ValueError("Missing isaacsim_scene tool")
    inputs = raw.get("input")
    if not isinstance(inputs, dict) or set(inputs) - {"spec", "photos", "frames", "cameras", "mask"}:
        raise ValueError("Use input.spec, photos or calibrated frames and cameras")
    calibrated = "frames" in inputs or "cameras" in inputs
    if calibrated and ("photos" in inputs or not {"frames", "cameras"} <= inputs.keys()):
        raise ValueError("Supply frames and cameras together without photos")
    photos = inputs.get("photos", [])
    if not isinstance(photos, list) or ("photos" in inputs and not photos):
        raise ValueError("input.photos must be a nonempty array")
    photos = [path(p) for p in photos]
    specs = inputs.get("spec", [])
    if not isinstance(specs, list):
        specs = [specs]
    if "spec" in inputs and len(specs) not in (1, 2):
        raise ValueError("input.spec requires one or two specification paths")
    specs = [path(value) for value in specs]
    mask = path(inputs["mask"]) if "mask" in inputs else None
    names = options.get("review_objects", [])
    if not isinstance(names, list) or not all(isinstance(n, str) and n.isascii() and n.isidentifier() for n in names):
        raise ValueError("isaacsim.review_objects must list ASCII object identifiers")
    if bool(mask) != bool(names) or (mask and not (photos or calibrated)):
        raise ValueError("Supply input.mask and isaacsim.review_objects together with a reference image")
    frames = path(inputs["frames"]) if calibrated else None
    cameras = path(inputs["cameras"]) if calibrated else None
    if not (specs or photos or calibrated):
        raise ValueError("Missing Isaac Sim input")
    for source in [*specs, mask, frames, cameras, *photos]:
        if source is None:
            continue
        if not Path(source).is_file():
            raise ValueError(f"Missing input: {source}")
    rounds = getattr(args, "rounds", None)
    rounds = options.get("rounds", len(specs) or 1) if rounds is None else rounds
    if type(rounds) is not int or rounds not in (1, 2) or (specs and rounds != len(specs)):
        raise ValueError("Use one round per supplied spec, one or two for photos")
    if not specs and not shutil.which("codex"):
        raise ValueError("Photo authoring requires the Codex CLI")
    out = getattr(args, "out", None)
    gpus = runtime.gpu_choices(rt)
    if getattr(args, "gpus", None):
        if not all(x.isdecimal() for x in args.gpus.split(",")):
            raise ValueError("Isaac Sim requires NVIDIA GPU indices")
        gpus = runtime.gpu_choices({"gpus": list(map(int, args.gpus.split(",")))})
    return dict(stage="isaacsim", python=launcher, worker=worker, plugin=plugin["path"],
                out=str(out.resolve()) if out else path(raw.get("out")), photos=photos, specs=specs,
                mask=mask, review_objects=names,
                frames=frames, cameras=cameras,
                model=getattr(args, "model", None) or options.get("model"), rounds=rounds,
                instructions=options.get("task_instructions", ""), gpu_lock=path(rt["gpu_lock"]) if rt.get("gpu_lock")
                else runtime.default_gpu_lock(), gpus=gpus)


def run_worker(config, folder, gpus, spec=None):
    log = folder / "isaacsim.log"
    with runtime.gpu_slot(config["gpu_lock"], gpus) as gpu:
        env = dict(os.environ, **runtime.gpu_env(gpu))
        env.pop("PYTHONEXE", None)
        cmd = [config["python"], config["worker"], "--gpu", str(gpu)]
        cmd += ["--spec", spec, "--out", folder / "simulation"] if spec else ["--probe"]
        if spec and config["photos"]:
            cmd += ["--reference", config["photos"][0]]
            if config["mask"]:
                cmd += ["--mask", config["mask"], "--review-objects", *config["review_objects"]]
        receipt = owned_process.run(cmd, log, env=env, timeout=300)
    if receipt["returncode"] or (not spec and "Isaac Sim preflight passed" not in log.read_text(errors="replace")):
        raise RuntimeError(f"Isaac Sim failed. See {log}")


def observations(config):
    from .video_input.fixed_inputs import load_inputs

    data = load_inputs(config["frames"], config["cameras"])
    config["photos"] = [row["path"] for row in data.frames]
    return [dict(resolution=list(data.size), K=data.K(i).tolist(), c2w=data.pose(i).tolist())
            for i in range(len(data.frames))]


def author_from_photos(config, folder, previous, views):
    from PIL import Image

    plugin = Path(config["plugin"])
    prompt = (plugin / "USAGE.md").read_text()
    prompt += "\nExample syntax only, never use the sample as evidence:\n" + (plugin / "examples/table.json").read_text()
    prompt += "\nScene task: " + config["instructions"]
    if config["review_objects"]:
        prompt += "\nUse these exact object IDs for the foreground: " + json.dumps(config["review_objects"])
    images = list(config["photos"])
    with Image.open(images[0]) as photo:
        prompt += f"\nThe first photo has resolution {list(photo.size)}. Match this exact raster."
    if views:
        prompt += "\nFixed OpenCV camera-to-world matrices and intrinsics in photo order. " \
                  "Use their metric Z-up world. View 0 is locked by the host.\n" + json.dumps(views)
    if previous:
        images.append(previous / "simulation/preview.png")
        prompt += "\nThe last image is your prior RTX preview. Correct the model against the original photos."
        prompt += "\nPrevious spec: " + (previous / "spec.json").read_text()
        prompt += "\nPhysX results: " + (previous / "simulation/validation.json").read_text()
    spec = folder / "author.json"
    cmd = ["codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only",
           "-c", "project_doc_max_bytes=0", "--output-last-message", spec]
    if config["model"]:
        cmd += ["--model", config["model"]]
    for image in images:
        cmd += ["--image", image]
    log = folder / "author.log"
    receipt = owned_process.run([*cmd, "-"], log, cwd=folder, timeout=1200, prompt=prompt)
    if receipt["returncode"]:
        raise RuntimeError(f"Photo author failed. See {log}")
    return read(spec)


def select_round(reports):
    """Rank only physics-passing candidates, preferring the latest on ties."""
    entries = []
    for index, report in enumerate(reports):
        comparison = report.get("comparison", {})
        score = None
        if "silhouette_iou" in comparison:
            score = comparison["silhouette_iou"] - comparison["overlap_rgb_mae"] / 510
        elif "rgb_mae_255" in comparison:
            score = -comparison["rgb_mae_255"] / 255
        entries.append(dict(folder=f"round{index}", passed=report["passed"], score=score, comparison=comparison))
    passing = [i for i, entry in enumerate(entries) if entry["passed"]]
    best = max(passing, key=lambda i: (entries[i]["score"] or 0, i), default=None)
    return dict(selected=entries[best]["folder"] if best is not None else None, rounds=entries)


def execute(args, root, raw):
    config = plan(args, root, raw)
    if args.command == "check-config" or not args.dry_run:
        env = os.environ.copy()
        env.pop("PYTHONEXE", None)
        check = subprocess.run([config["python"], "-c", "from isaacsim import SimulationApp; print('isaac-ready')"],
                               capture_output=True, text=True, env=env, timeout=30)
        if check.returncode or "isaac-ready" not in check.stdout.splitlines():
            raise ValueError(f"Cannot import Isaac Sim using {config['python']}: {check.stderr.strip()}")
    if args.command == "check-config" or args.dry_run:
        print(json.dumps(config, indent=2))
        return 0

    rt, _ = cfg.resolve_devices({"gpus": config["gpus"]})
    gpus = runtime.gpu_choices(rt)
    if not gpus:
        raise ValueError("Isaac Sim requires a visible NVIDIA GPU")
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", config)
    if not config["specs"] or config["frames"]:
        run_worker(config, out, gpus)
    views = observations(config) if config["frames"] else []
    if config["mask"]:
        from PIL import Image
        with Image.open(config["mask"]) as mask, Image.open(config["photos"][0]) as photo:
            if mask.size != photo.size or mask.convert("L").getextrema()[1] <= 127:
                raise ValueError("Supply a nonempty white-on-black mask matching the first photo")
    previous = None
    reports = []
    for index in range(config["rounds"]):
        folder = out / f"round{index}"
        folder.mkdir()
        source = config["specs"][index] if config["specs"] else None
        if not source or views:
            spec = read(source) if source else author_from_photos(config, folder, previous, views)
            if not isinstance(spec, dict):
                raise ValueError("Expected a JSON object for the scene specification")
            if views:
                spec["camera"] = views[0]
            source = folder / "spec.json"
            write(source, spec)
        run_worker(config, folder, gpus, source)
        reports.append(read(folder / "simulation" / "validation.json"))
        previous = folder
    review = select_round(reports)
    write(out / "review.json", review)
    selected = review["selected"]
    result = out / (selected or previous.name) / "simulation"
    print(json.dumps(dict(scene=str(result / "scene.usda") if selected else None,
                          validation=str(result / "validation.json"), review=str(out / "review.json"),
                          passed=selected is not None), indent=2))
    return 0 if selected else 1
