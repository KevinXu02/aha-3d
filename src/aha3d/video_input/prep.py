"""Single-room Hybrid Pi3X prep with automatic on-anomaly Codex self-repair."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from aha3d import io, oss_config as cfg, owned_process, runtime as rt_helpers

DEFAULT_PREP_MODEL = cfg.DEFAULT_GEOMETRY_MODEL
_IMAGE_SUFFIXES = frozenset({'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'})


def codex_exec_command(
    *,
    model: str,
    report: Path,
    reasoning_effort: str = 'high',
    service_tier: str | None = None,
) -> list[str]:
    """Build a standard `codex exec` command matching repository conventions."""
    cmd = [
        'codex', 'exec',
        '--skip-git-repo-check',
        '--model', model,
        '-c', 'model_reasoning_effort=' + json.dumps(reasoning_effort),
        '-c', 'project_doc_max_bytes=0',
    ]
    if service_tier == 'fast':
        cmd += ['-c', 'service_tier="fast"']
    cmd += [
        '--sandbox', 'danger-full-access',
        '--json',
        '--output-last-message', str(report),
        '-',
    ]
    return cmd


def resolve_pi3x_runtime(
    runtime_cfg: dict,
    root: Path,
    *,
    upstream: str | Path | None = None,
    checkpoint: str | Path | None = None,
) -> tuple[str, str, str, Path]:
    """Resolve Pi3X python, upstream repo, checkpoint, and reconstruct script."""
    root = Path(root).resolve()
    pi3x = runtime_cfg.get('pi3x') or {}
    python_bin = str(pi3x.get('python') or runtime_cfg['python'])

    raw_upstream = upstream if upstream is not None else pi3x.get('repo')
    raw_checkpoint = checkpoint if checkpoint is not None else pi3x.get('checkpoint')
    if not raw_upstream:
        raise ValueError('Pi3X upstream repo is required (set runtime.pi3x.repo or pass --upstream)')
    if not raw_checkpoint:
        raise ValueError('Pi3X checkpoint is required (set runtime.pi3x.checkpoint or pass --checkpoint)')

    upstream_path, u_unres = cfg.resolve_path(root, str(raw_upstream))
    ckpt_path, c_unres = cfg.resolve_path(root, str(raw_checkpoint))
    if u_unres or c_unres:
        raise ValueError(f'Unresolved environment variable in Pi3X path: {", ".join(u_unres + c_unres)}')

    script = root / 'tools/pi3x/reconstruct.py'
    if not script.is_file():
        raise ValueError(f'Missing Pi3X script: {script}')
    return python_bin, upstream_path, ckpt_path, script


def build_reconstruct_command(
    *,
    python_bin: str,
    script: Path,
    source: Path,
    out: Path,
    upstream_path: str,
    ckpt_path: str,
    num_frames: str | int = 'auto',
    max_frames: int | None = None,
    frame_indices: Path | None = None,
    pixel_limit: int = 255000,
    confidence: float = 0.5,
) -> list[str]:
    cmd = [
        python_bin, str(script),
        '--source', str(Path(source).resolve()),
        '--upstream', upstream_path,
        '--checkpoint', ckpt_path,
        '--output', str(Path(out).resolve()),
        '--num-frames', str(num_frames),
        '--pixel-limit', str(pixel_limit),
        '--confidence', str(confidence),
    ]
    if max_frames is not None:
        cmd += ['--max-frames', str(max_frames)]
    if frame_indices is not None:
        cmd += ['--frame-indices', str(Path(frame_indices).resolve())]
    return cmd


def _resolve_run_json_path(
    pi3x_dir: Path,
    *,
    emit_run_json: bool,
    run_json_path: Path | None,
) -> Path | None:
    if run_json_path is not None:
        return Path(run_json_path).resolve()
    if emit_run_json:
        return (pi3x_dir.parent / 'run.json').resolve()
    return None


def _build_run_config(
    pi3x_dir: Path,
    run_json_path: Path,
    *,
    runtime_ref: str | None = None,
    room_name: str | None = None,
) -> dict:
    room_dir = run_json_path.parent
    name = (room_name or room_dir.name).strip() or 'room'
    return {
        'schema_version': cfg.SCHEMA_VERSION,
        'name': name,
        'out': str(room_dir / 'recon'),
        'runtime': str(runtime_ref) if runtime_ref else cfg.DEFAULT_RUNTIME_REL,
        'input': {
            'pi3x': str(pi3x_dir),
        },
    }


def _read_diagnostics(pi3x_dir: Path) -> dict:
    diag_path = pi3x_dir / 'diagnostics.json'
    if not diag_path.is_file():
        return {}
    try:
        data = io.read(diag_path)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError) as exc:
        print(f'[WARN] Failed to read {diag_path}: {exc}', file=sys.stderr)
        return {}


def _is_valid_bundle(pi3x_dir: Path) -> bool:
    cams = pi3x_dir / 'cameras.json'
    inputs = pi3x_dir / 'inputs.json'
    ref = pi3x_dir / 'reference_samples.npz'
    if not (cams.is_file() and inputs.is_file() and ref.is_file() and ref.stat().st_size > 0):
        return False
    try:
        return isinstance(io.read(cams), dict) and isinstance(io.read(inputs), dict)
    except (OSError, ValueError):
        return False


def _repair_prompt(
    *,
    source: Path,
    pi3x_dir: Path,
    attempt1_dir: Path,
    repair_dir: Path,
    diagnostics: dict,
    python_bin: str,
    reconstruct_script: Path,
    diagnostics_script: Path,
    upstream_path: str,
    ckpt_path: str,
    num_frames: str | int,
    max_frames: int | None,
    frame_indices: Path | None,
    pixel_limit: int,
    confidence: float,
) -> str:
    bev_path = pi3x_dir / 'diagnostics_bev.png'
    diag_json_str = json.dumps(diagnostics, indent=2)
    extra_flags = f' --max-frames {max_frames}' if max_frames is not None else ''
    is_single_image = source.is_file() and source.suffix.lower() in _IMAGE_SUFFIXES
    q = shlex.quote
    replaced_dir = repair_dir / 'replaced_pi3x'
    outlier_branch = ''
    if not is_single_image:
        outlier_branch = (
            f"   - **Outlier / trajectory jump / fragmented cloud / low retention**:\n"
            f"     - Identify the bad, blurry, or jump frames from `{pi3x_dir / 'frames'}` and camera poses.\n"
            f"     - Write a cleaned ordered selection list to `{repair_dir / 'repaired_selection.json'}` (matching `{reconstruct_script}` `--frame-indices` format for `{source}`).\n"
            f"     - Move `{pi3x_dir}` aside to `{replaced_dir}` (the host already backed up attempt 1 at `{attempt1_dir}`), then rebuild directly into `{pi3x_dir}` so manifest paths stay canonical:\n"
            f"       `mv {q(str(pi3x_dir))} {q(str(replaced_dir))} && {q(python_bin)} {q(str(reconstruct_script))} --source {q(str(source))} --upstream {q(upstream_path)} --checkpoint {q(ckpt_path)} --output {q(str(pi3x_dir))} --frame-indices {q(str(repair_dir / 'repaired_selection.json'))} --pixel-limit {pixel_limit} --confidence {confidence}`\n"
        )
    return f"""You are repairing an anomalous single-room Pi3X reconstruction bundle.

## Flagged diagnostics (`{pi3x_dir / 'diagnostics.json'}`)
```json
{diag_json_str}
```

## Paths & Context
- RGB source (read-only, RGB-only): `{source}`
- Current Pi3X bundle (writable): `{pi3x_dir}`
- Bird's-eye diagnostic image: `{bev_path}` (inspect this image visually first!)
- Host-created read-only backup of attempt 1 (do NOT modify or delete): `{attempt1_dir}`
- Repair scratch directory: `{repair_dir}`
- Pi3X Python: `{python_bin}`
- Reconstruct script: `{reconstruct_script}`
- Diagnostics script: `{diagnostics_script}`
- Upstream repo: `{upstream_path}`
- Checkpoint: `{ckpt_path}`
- Original args: `--num-frames {num_frames}{extra_flags} --pixel-limit {pixel_limit} --confidence {confidence}`
- Original frame selection: `{frame_indices or 'auto'}`

## Repair Procedure
1. Visually inspect `{bev_path}` and examine `{pi3x_dir / 'diagnostics.json'}`, `{pi3x_dir / 'cameras.json'}`, and `{pi3x_dir / 'frames'}` to diagnose the root cause.
2. Choose the minimal targeted fix:
   - **Floor-plane / tabletop mis-alignment** (e.g. floor height or camera height anomaly, tilted floor):
     - Refit the floor plane using true low-Z floor points from `predictions.npz` / `reference_samples.npz` (excluding tabletops/beds/counters), and update BOTH `{pi3x_dir / 'cameras.json'}` (world_transform, floor_alignment, all `c2w` poses) AND `{pi3x_dir / 'reference_samples.npz'}` (vertices, world_transform) consistently.
{outlier_branch}3. Re-run diagnostics on the repaired bundle:
   `{q(python_bin)} {q(str(diagnostics_script))} {q(str(pi3x_dir))}`
4. Confirm `{pi3x_dir / 'inputs.json'}`, `{pi3x_dir / 'cameras.json'}`, and `{pi3x_dir / 'reference_samples.npz'}` exist and are valid, then write a concise final report summarizing the root cause, exact fix applied, and before/after diagnostics metrics.
"""


def _run_anomaly_repair(
    *,
    source: Path,
    pi3x_dir: Path,
    diagnostics: dict,
    runtime_cfg: dict,
    root: Path,
    python_bin: str,
    reconstruct_script: Path,
    upstream_path: str,
    ckpt_path: str,
    num_frames: str | int,
    max_frames: int | None,
    frame_indices: Path | None,
    pixel_limit: int,
    confidence: float,
    gpu: int | None,
    model: str,
    service_tier: str | None,
) -> dict:
    started = time.monotonic()
    codex_bin = shutil.which('codex')
    if not codex_bin:
        msg = 'diagnostics flagged needs_review=true, but codex CLI was not found on PATH; keeping initial Pi3X bundle'
        print(f'[WARN] {msg}', file=sys.stderr)
        return {'attempted': False, 'status': 'skipped', 'reason': msg}

    repair_dir = pi3x_dir.parent / f'{pi3x_dir.name}_repair'
    if repair_dir.exists():
        repair_dir.rename(repair_dir.with_name(f'{repair_dir.name}.prev-{time.time_ns()}'))
    repair_dir.mkdir(parents=True, exist_ok=True)

    attempt1_dir = pi3x_dir.parent / f'{pi3x_dir.name}_attempt1'
    if attempt1_dir.exists():
        attempt1_dir = pi3x_dir.parent / f'{pi3x_dir.name}_attempt1_{time.time_ns()}'
    # Snapshot the full working attempt-1 bundle on the host before invoking Codex.
    shutil.copytree(pi3x_dir, attempt1_dir, symlinks=True)

    diagnostics_script = root / 'tools/pi3x/diagnostics.py'
    prompt = _repair_prompt(
        source=source,
        pi3x_dir=pi3x_dir,
        attempt1_dir=attempt1_dir,
        repair_dir=repair_dir,
        diagnostics=diagnostics,
        python_bin=python_bin,
        reconstruct_script=reconstruct_script,
        diagnostics_script=diagnostics_script,
        upstream_path=upstream_path,
        ckpt_path=ckpt_path,
        num_frames=num_frames,
        max_frames=max_frames,
        frame_indices=frame_indices,
        pixel_limit=pixel_limit,
        confidence=confidence,
    )
    (repair_dir / 'prompt.txt').write_text(prompt)
    trace_log = repair_dir / 'trace.jsonl'
    report_path = repair_dir / 'repair_report.md'
    cmd = codex_exec_command(
        model=model,
        report=report_path,
        reasoning_effort='high',
        service_tier=service_tier,
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(root / 'src'),
        AHA3D_PYTHON=str(runtime_cfg['python']),
        AHA3D_PI3X_PYTHON=python_bin,
        **rt_helpers.gpu_env(gpu),
    )

    returncode = None
    error_msg = None
    restored = False
    completed_ok = False
    try:
        receipt = owned_process.run(cmd, trace_log, cwd=repair_dir, env=env, prompt=prompt)
        returncode = receipt.get('returncode')
        if returncode:
            error_msg = f'Repair agent exited with code {returncode}; see {trace_log}'
            print(f'[WARN] {error_msg}', file=sys.stderr)
        else:
            completed_ok = True
    except Exception as exc:
        error_msg = f'Repair agent failed: {exc}'
        print(f'[WARN] {error_msg}', file=sys.stderr)
    finally:
        # Guarantee the full attempt-1 bundle is restored on interruption, non-zero exit, or invalid output.
        if (not completed_ok or not _is_valid_bundle(pi3x_dir)) and _is_valid_bundle(attempt1_dir):
            if pi3x_dir.exists():
                broken_dst = repair_dir / 'broken_pi3x'
                if broken_dst.exists():
                    broken_dst = repair_dir / f'broken_pi3x_{time.time_ns()}'
                pi3x_dir.rename(broken_dst)
            attempt1_dir.rename(pi3x_dir)
            restored = True
            print(f'[WARN] Repair did not produce a valid bundle; restored original bundle from {attempt1_dir}', file=sys.stderr)

    # Refresh diagnostics if the script exists and diagnostics.json is missing after repair.
    if _is_valid_bundle(pi3x_dir) and not (pi3x_dir / 'diagnostics.json').is_file() and diagnostics_script.is_file():
        subprocess.run([python_bin, str(diagnostics_script), str(pi3x_dir)], cwd=root, env=env, check=False)

    status = 'restored_original' if restored else ('failed' if error_msg else 'completed')
    return {
        'attempted': True,
        'status': status,
        'model': model,
        'service_tier': service_tier,
        'returncode': returncode,
        'seconds': round(time.monotonic() - started, 3),
        'repair_dir': str(repair_dir),
        'attempt1_dir': str(attempt1_dir) if attempt1_dir.exists() else None,
        'trace': str(trace_log),
        'report': str(report_path) if report_path.is_file() else None,
        'restored_attempt1': restored,
        'error': error_msg,
    }


def prepare_room(
    *,
    source: Path,
    out: Path,
    runtime_cfg: dict,
    root: Path,
    upstream: str | None = None,
    checkpoint: str | None = None,
    num_frames: str | int = 'auto',
    max_frames: int | None = None,
    frame_indices: Path | None = None,
    pixel_limit: int = 255000,
    confidence: float = 0.5,
    service_tier: str | None = None,
    model: str = DEFAULT_PREP_MODEL,
    emit_run_json: bool = False,
    run_json_path: Path | None = None,
    runtime_ref: str | None = None,
    room_name: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Run Pi3X prep for one room, escalate once to Codex on diagnostics anomaly, and optionally emit run.json."""
    started = time.monotonic()
    root = Path(root).resolve()
    source = Path(source).resolve()
    pi3x_dir = Path(out).resolve()
    target_run_json = _resolve_run_json_path(pi3x_dir, emit_run_json=emit_run_json, run_json_path=run_json_path)

    python_bin, upstream_path, ckpt_path, script = resolve_pi3x_runtime(
        runtime_cfg, root, upstream=upstream, checkpoint=checkpoint,
    )
    cmd = build_reconstruct_command(
        python_bin=python_bin,
        script=script,
        source=source,
        out=pi3x_dir,
        upstream_path=upstream_path,
        ckpt_path=ckpt_path,
        num_frames=num_frames,
        max_frames=max_frames,
        frame_indices=frame_indices,
        pixel_limit=pixel_limit,
        confidence=confidence,
    )
    gpus = rt_helpers.gpu_choices(runtime_cfg)
    visible = rt_helpers.visible_gpus(gpus)
    gpu = visible[0] if visible else (gpus[0] if gpus else None)
    run_config = (
        _build_run_config(pi3x_dir, target_run_json, runtime_ref=runtime_ref, room_name=room_name)
        if target_run_json is not None
        else None
    )

    if dry_run:
        return {
            'dry_run': True,
            'source': str(source),
            'pi3x': str(pi3x_dir),
            'command': cmd,
            'gpu': gpu,
            'run_json': str(target_run_json) if target_run_json else None,
            'run_config': run_config,
            'on_anomaly_repair': {
                'enabled': True,
                'model': model,
                'service_tier': service_tier,
                'codex_available': bool(shutil.which('codex')),
            },
        }

    if not visible:
        raise ValueError(f'No configured Pi3X GPU {gpus} is visible in CUDA_VISIBLE_DEVICES')

    pi3x_dir.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **rt_helpers.gpu_env(gpu))
    subprocess.run(cmd, cwd=root, env=env, check=True)

    initial_diagnostics = _read_diagnostics(pi3x_dir)
    repair_info: dict = {'attempted': False, 'status': 'not_needed'}
    if initial_diagnostics.get('needs_review') is True:
        repair_info = _run_anomaly_repair(
            source=source,
            pi3x_dir=pi3x_dir,
            diagnostics=initial_diagnostics,
            runtime_cfg=runtime_cfg,
            root=root,
            python_bin=python_bin,
            reconstruct_script=script,
            upstream_path=upstream_path,
            ckpt_path=ckpt_path,
            num_frames=num_frames,
            max_frames=max_frames,
            frame_indices=frame_indices,
            pixel_limit=pixel_limit,
            confidence=confidence,
            gpu=gpu,
            model=model,
            service_tier=service_tier,
        )

    final_diagnostics = _read_diagnostics(pi3x_dir) if repair_info.get('attempted') else initial_diagnostics

    if target_run_json is not None and run_config is not None:
        io.write(target_run_json, run_config)

    result = {
        'schema_version': cfg.SCHEMA_VERSION,
        'source': str(source),
        'pi3x': str(pi3x_dir),
        'run_json': str(target_run_json) if target_run_json else None,
        'diagnostics_path': str(pi3x_dir / 'diagnostics.json') if (pi3x_dir / 'diagnostics.json').is_file() else None,
        'diagnostics': final_diagnostics,
        'initial_diagnostics': initial_diagnostics,
        'repair': repair_info,
        'seconds': round(time.monotonic() - started, 3),
    }
    io.write(pi3x_dir / 'prep_result.json', result)
    return result
