"""Multi-room Master GPT-6.3 partitioning and per-room Pi3X preparation."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import time

from aha3d import io, oss_config as cfg, owned_process
from aha3d.video_input.prep import (
    DEFAULT_PREP_MODEL,
    _build_run_config,
    _is_valid_bundle,
    _read_diagnostics,
    codex_exec_command,
    prepare_room,
)

IMAGE_SUFFIXES = frozenset({'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'})
ROOM_ID_RE = re.compile(r'^[a-z][a-z0-9_]*$')
DEFAULT_FRAMES_PER_SHEET = 20
DEFAULT_VIDEO_EXTRACT_CAP = 300


def _natural_key(name: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', name)]


def _list_images(folder: Path) -> list[str]:
    names = [
        p.name for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(names, key=_natural_key)


def collect_source_frames(
    source: Path,
    extract_dir: Path,
    *,
    video_extract_cap: int = DEFAULT_VIDEO_EXTRACT_CAP,
    dry_run: bool = False,
) -> tuple[Path, list[str], str]:
    """Resolve an image directory or extract video frames into `extract_dir`."""
    source = Path(source).resolve()
    extract_dir = Path(extract_dir).resolve()
    if not source.exists():
        raise ValueError(f'Source not found: {source}')

    if source.is_dir():
        frames = _list_images(source)
        if len(frames) < 2:
            raise ValueError(f'Multi-room source directory requires at least 2 images: {source}')
        return source, frames, 'image_dir'

    if source.suffix.lower() in IMAGE_SUFFIXES:
        raise ValueError(f'Multi-room partitioning requires an image directory or video file, not a single image: {source}')

    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f'Cannot open source video: {source}')
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            total = 0
            while cap.grab():
                total += 1
            cap.release()
            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                raise ValueError(f'Cannot reopen source video: {source}')
        if total < 2:
            raise ValueError(f'Source video has fewer than 2 frames ({total}): {source}')

        if total <= video_extract_cap:
            wanted = list(range(total))
        else:
            wanted = sorted(set(np.linspace(0, total - 1, video_extract_cap).round().astype(int).tolist()))

        expected_names = [f'{idx:06d}.jpg' for idx in wanted]
        if dry_run:
            return extract_dir, expected_names, 'video'

        st = source.stat()
        source_meta = {
            'source': str(source),
            'size': st.st_size,
            'mtime_ns': st.st_mtime_ns,
            'video_extract_cap': int(video_extract_cap),
            'expected_names': expected_names,
        }
        meta_path = extract_dir / 'source_meta.json'
        prior_names: list[str] | None = None
        if extract_dir.is_dir() and meta_path.is_file():
            try:
                prior_meta = io.read(meta_path)
                if prior_meta == source_meta:
                    existing = set(_list_images(extract_dir))
                    if all(name in existing for name in expected_names):
                        return extract_dir, expected_names, 'video'
                if isinstance(prior_meta, dict) and isinstance(prior_meta.get('expected_names'), list):
                    raw_names = prior_meta['expected_names']
                    if all(isinstance(n, str) and re.fullmatch(r'[0-9]{6,}\.jpg', n) for n in raw_names):
                        prior_names = list(raw_names)
            except (OSError, ValueError):
                pass
        if extract_dir.is_dir():
            if not meta_path.is_file():
                if any(extract_dir.iterdir()):
                    raise FileExistsError(
                        f'Refusing to overwrite unowned non-empty directory without source_meta.json: {extract_dir}'
                    )
            else:
                if prior_names is None:
                    raise FileExistsError(
                        f'Refusing to overwrite {extract_dir}: unreadable or invalid source_meta.json'
                    )
                owned = set(prior_names)
                unowned = [n for n in _list_images(extract_dir) if n not in owned]
                if unowned:
                    raise FileExistsError(
                        f'Refusing to overwrite {extract_dir}: contains {len(unowned)} unowned image(s) (e.g. {unowned[0]})'
                    )
                for name in prior_names:
                    old = extract_dir / name
                    if old.is_file():
                        old.unlink()
                meta_path.unlink(missing_ok=True)
        extract_dir.mkdir(parents=True, exist_ok=True)

        wanted_set = set(wanted)
        max_wanted = wanted[-1]
        written: list[str] = []
        idx = 0
        while idx <= max_wanted:
            if not cap.grab():
                break
            if idx in wanted_set:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError(f'Failed to decode frame {idx} from video: {source}')
                name = f'{idx:06d}.jpg'
                if not cv2.imwrite(str(extract_dir / name), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                    raise OSError(f'Failed to write extracted frame: {extract_dir / name}')
                written.append(name)
            idx += 1
        if len(written) < 2:
            raise ValueError(f'Failed to extract frames from video: {source}')
        source_meta['expected_names'] = written
        io.write(meta_path, source_meta)
        return extract_dir, written, 'video'
    finally:
        cap.release()


def build_contact_sheets(
    frames_dir: Path,
    frame_names: list[str],
    out_dir: Path,
    *,
    per_sheet: int = DEFAULT_FRAMES_PER_SHEET,
    cols: int = 5,
    thumb_size: tuple[int, int] = (320, 240),
) -> list[Path]:
    """Render compact numbered contact sheets (`0..M-1`) for the Master Agent."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    frames_dir = Path(frames_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tw, th = thumb_size
    pad = 8
    header_h = 30
    label_h = 22
    cell_w = tw + pad
    cell_h = th + label_h + pad
    total = len(frame_names)
    font = ImageFont.load_default()

    sheets: list[Path] = []
    for sheet_idx, start in enumerate(range(0, total, per_sheet)):
        chunk = frame_names[start:start + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet_w = cols * cell_w + pad
        sheet_h = header_h + rows * cell_h + pad
        canvas = Image.new('RGB', (sheet_w, sheet_h), (18, 18, 22))
        draw = ImageDraw.Draw(canvas)
        end = start + len(chunk) - 1
        draw.text((pad, 8), f'Sheet {sheet_idx:02d}  |  frames {start}..{end}  (total {total})', fill=(235, 235, 240), font=font)

        for local_i, name in enumerate(chunk):
            global_i = start + local_i
            r, c = divmod(local_i, cols)
            x0 = pad + c * cell_w
            y0 = header_h + r * cell_h
            draw.rectangle([x0, y0, x0 + tw - 1, y0 + label_h + th - 1], fill=(32, 32, 38))
            short_name = name if len(name) <= 26 else '...' + name[-23:]
            draw.text((x0 + 5, y0 + 5), f'[{global_i}] {short_name}', fill=(255, 225, 110), font=font)

            with Image.open(frames_dir / name) as img:
                thumb = ImageOps.contain(img.convert('RGB'), (tw, th), Image.Resampling.LANCZOS)
                ox = x0 + (tw - thumb.width) // 2
                oy = y0 + label_h + (th - thumb.height) // 2
                canvas.paste(thumb, (ox, oy))

        sheet_path = out_dir / f'sheet_{sheet_idx:02d}.jpg'
        canvas.save(sheet_path, format='JPEG', quality=85)
        sheets.append(sheet_path)
    return sheets


def _validate_index_list(values: object, *, total: int, label: str, min_len: int = 0) -> list[int]:
    if not isinstance(values, list):
        raise ValueError(f'{label}: must be a list of integers')
    if len(values) < min_len:
        raise ValueError(f'{label}: requires at least {min_len} frame(s), got {len(values)}')
    for item in values:
        if type(item) is not int or item < 0 or item >= total:
            raise ValueError(f'{label}: frame index {item!r} out of range 0..{total - 1}')
    if values != sorted(set(values)):
        raise ValueError(f'{label}: frame indices must be unique and strictly ascending')
    return list(values)


def validate_house_manifest(manifest: dict, expected_frames: list[str]) -> dict:
    """Strictly validate `house_manifest.json` against the converged multi-room schema."""
    if not isinstance(manifest, dict):
        raise ValueError('house_manifest.json must be a JSON object')
    if manifest.get('schema_version') != cfg.SCHEMA_VERSION:
        raise ValueError(f'house_manifest.schema_version must be {cfg.SCHEMA_VERSION}')

    total = len(expected_frames)
    if type(manifest.get('total_frames')) is not int or manifest['total_frames'] != total:
        raise ValueError(f'house_manifest.total_frames must equal {total}, got {manifest.get("total_frames")!r}')

    frames = manifest.get('frames')
    if not isinstance(frames, list) or frames != expected_frames:
        raise ValueError('house_manifest.frames must exactly match the ordered source frame filenames')

    raw_rooms = manifest.get('room_frames')
    if not isinstance(raw_rooms, dict) or not raw_rooms:
        raise ValueError('house_manifest.room_frames must be a non-empty object mapping room_id -> frame indices')

    room_frames: dict[str, list[int]] = {}
    for room_id, indices in raw_rooms.items():
        if not isinstance(room_id, str) or not ROOM_ID_RE.match(room_id):
            raise ValueError(f'Invalid room_id {room_id!r}: must be snake_case matching ^[a-z][a-z0-9_]*$')
        room_frames[room_id] = _validate_index_list(
            indices, total=total, label=f'room_frames.{room_id}', min_len=2,
        )

    bridge_frames = _validate_index_list(
        manifest.get('bridge_frames', []), total=total, label='bridge_frames', min_len=0,
    )
    rejected_frames = _validate_index_list(
        manifest.get('rejected_frames', []), total=total, label='rejected_frames', min_len=0,
    )
    rejected_set = set(rejected_frames)
    for room_id, indices in room_frames.items():
        overlap = sorted(rejected_set.intersection(indices))
        if overlap:
            raise ValueError(f'room_frames.{room_id} overlaps rejected_frames at indices {overlap}')

    raw_details = manifest.get('detail_frames', {})
    if not isinstance(raw_details, dict):
        raise ValueError('house_manifest.detail_frames must be an object')
    detail_frames: dict[str, list[int]] = {}
    for room_id, indices in raw_details.items():
        if room_id not in room_frames:
            raise ValueError(f'detail_frames.{room_id}: unknown room_id not in room_frames')
        detail_frames[room_id] = _validate_index_list(
            indices, total=total, label=f'detail_frames.{room_id}', min_len=0,
        )

    raw_descs = manifest.get('room_descriptions', {})
    if not isinstance(raw_descs, dict):
        raise ValueError('house_manifest.room_descriptions must be an object')
    room_descriptions: dict[str, str] = {}
    for room_id, desc in raw_descs.items():
        if room_id not in room_frames:
            raise ValueError(f'room_descriptions.{room_id}: unknown room_id not in room_frames')
        if not isinstance(desc, str):
            raise ValueError(f'room_descriptions.{room_id}: must be a string')
        room_descriptions[room_id] = desc

    return {
        'schema_version': cfg.SCHEMA_VERSION,
        'source': str(manifest.get('source') or ''),
        'total_frames': total,
        'frames': list(expected_frames),
        'room_frames': room_frames,
        'bridge_frames': bridge_frames,
        'detail_frames': detail_frames,
        'rejected_frames': rejected_frames,
        'room_descriptions': room_descriptions,
    }


def _master_prompt(
    *,
    frames_dir: Path,
    frames_index_path: Path,
    sheets: list[Path],
    manifest_path: Path,
    total_frames: int,
) -> str:
    sheet_lines = '\n'.join(f'  - `{p}`' for p in sheets)
    return f"""You are the Multi-Room Master Partitioning Agent for AHA-3D.

Your task is to inspect an RGB multi-room walkthrough capture ({total_frames} frames, indexed `0..{total_frames - 1}`) and partition it into clean single-room frame sets for per-room Pi3X 3D reconstruction.

## Inputs (RGB-only)
- Ordered frame index JSON: `{frames_index_path}` (contains `"source"`, `"total_frames"`, and the exact ordered `"frames"` list — copy `"frames"` verbatim from this file!)
- Source RGB images directory: `{frames_dir}`
- Numbered contact sheets ({len(sheets)} sheet(s), each tile labeled `[<index>] <filename>`):
{sheet_lines}

## Required Output
Write the validated JSON file to: `{manifest_path}`

Exact schema:
```json
{{
  "schema_version": 1,
  "source": "{frames_dir}",
  "total_frames": {total_frames},
  "frames": ["<exact ordered filenames from frames_index.json>"],
  "room_frames": {{
    "<room_id>": [0, 1, 2, 18]
  }},
  "bridge_frames": [3, 4],
  "detail_frames": {{
    "<room_id>": [19]
  }},
  "rejected_frames": [20],
  "room_descriptions": {{
    "<room_id>": "Short semantic description of the room and key landmarks."
  }}
}}
```

## Partitioning Rules
1. Visually inspect EVERY contact sheet above so you understand the entire capture and revisit structure.
2. Group frames by distinct physical room using clean `snake_case` room IDs (`living_room`, `kitchen`, `bedroom_1`, `bathroom`, `hallway`, etc.; must match `^[a-z][a-z0-9_]*$`).
3. **Merge non-contiguous revisits**: if the camera leaves a room and returns later, put ALL clean views of that same physical room into the SAME `<room_id>` list in strictly ascending index order. If visual revisit matching is ambiguous, you may run a quick Python script (e.g., ORB/SIFT feature matching or SSIM on `{frames_dir}`) to confirm room identity.
4. Put doorway/corridor transition frames straddling two rooms into `bridge_frames` (do not pollute room clouds with transitional doorway swings).
5. Put extreme close-up / texture-only detail frames that lack wide room context into `detail_frames[<room_id>]`.
6. Put severely motion-blurred, dark, occluded, or corrupted frames into `rejected_frames` (never include rejected indices in `room_frames`).
7. Every room in `room_frames` MUST contain at least 2 unique, strictly ascending integer indices in `0..{total_frames - 1}`.
8. Before finishing, verify `{manifest_path}` parses cleanly and satisfies all index bounds, uniqueness, sorting, and schema constraints. Summarize the rooms and frame counts in your final message.
"""


def _run_master_agent(
    *,
    frames_dir: Path,
    frame_names: list[str],
    master_dir: Path,
    manifest_path: Path,
    runtime_cfg: dict,
    root: Path,
    model: str,
    service_tier: str | None,
) -> dict:
    if not shutil.which('codex'):
        raise RuntimeError('codex CLI not found on PATH; required for --multi-room partitioning')

    sheets_dir = master_dir / 'contact_sheets'
    sheets = build_contact_sheets(frames_dir, frame_names, sheets_dir)
    frames_index_path = master_dir / 'frames_index.json'
    io.write(frames_index_path, {
        'source': str(frames_dir),
        'total_frames': len(frame_names),
        'frames': frame_names,
    })

    trace_log = master_dir / 'trace.jsonl'
    if trace_log.exists():
        archive = master_dir / f'prev-{time.time_ns()}'
        archive.mkdir(parents=True, exist_ok=True)
        for name in ('trace.jsonl', 'trace.jsonl.process.json', 'trace.jsonl.exit', 'prompt.txt', 'report.md'):
            p = master_dir / name
            if p.exists():
                p.rename(archive / name)

    report_path = master_dir / 'report.md'
    prompt = _master_prompt(
        frames_dir=frames_dir,
        frames_index_path=frames_index_path,
        sheets=sheets,
        manifest_path=manifest_path,
        total_frames=len(frame_names),
    )
    (master_dir / 'prompt.txt').write_text(prompt)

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
    )
    receipt = owned_process.run(cmd, trace_log, cwd=master_dir, env=env, prompt=prompt)
    if receipt.get('returncode'):
        raise RuntimeError(f"Master partitioning agent exited with {receipt['returncode']}; see {trace_log}")
    if not manifest_path.is_file():
        raise RuntimeError(f'Master partitioning agent did not create {manifest_path}; see {trace_log}')

    manifest = validate_house_manifest(io.read(manifest_path), frame_names)
    io.write(manifest_path, manifest)
    return {
        'manifest': manifest,
        'sheets': [str(p) for p in sheets],
        'trace': str(trace_log),
        'report': str(report_path) if report_path.is_file() else None,
    }


def partition_and_prepare_house(
    *,
    source: Path,
    out: Path,
    runtime_cfg: dict,
    root: Path,
    upstream: str | None = None,
    checkpoint: str | None = None,
    num_frames: str | int = 'auto',
    max_frames: int | None = None,
    pixel_limit: int = 255000,
    confidence: float = 0.5,
    service_tier: str | None = None,
    model: str = DEFAULT_PREP_MODEL,
    runtime_ref: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Partition a multi-room capture via Master GPT-6.3 Agent and prepare every room with Pi3X."""
    started = time.monotonic()
    root = Path(root).resolve()
    source = Path(source).resolve()
    out = Path(out).resolve()

    frames_dir, frame_names, source_kind = collect_source_frames(
        source, out / 'source_frames', dry_run=dry_run,
    )
    master_dir = out / 'master'
    manifest_path = out / 'house_manifest.json'

    if dry_run:
        sample_room = out / 'rooms' / '<room_id>'
        sample_prep = prepare_room(
            source=frames_dir,
            out=sample_room / 'pi3x',
            runtime_cfg=runtime_cfg,
            root=root,
            upstream=upstream,
            checkpoint=checkpoint,
            num_frames=num_frames,
            max_frames=max_frames,
            frame_indices=sample_room / 'selection_master.json',
            pixel_limit=pixel_limit,
            confidence=confidence,
            service_tier=service_tier,
            model=model,
            emit_run_json=True,
            run_json_path=sample_room / 'run.json',
            runtime_ref=runtime_ref,
            room_name='<room_id>',
            dry_run=True,
        )
        master_cmd = codex_exec_command(
            model=model,
            report=master_dir / 'report.md',
            reasoning_effort='high',
            service_tier=service_tier,
        )
        return {
            'dry_run': True,
            'source': str(source),
            'source_kind': source_kind,
            'resolved_frames_dir': str(frames_dir),
            'total_frames': len(frame_names),
            'contact_sheets': {
                'dir': str(master_dir / 'contact_sheets'),
                'per_sheet': DEFAULT_FRAMES_PER_SHEET,
                'num_sheets': math.ceil(len(frame_names) / DEFAULT_FRAMES_PER_SHEET),
            },
            'master_agent': {
                'model': model,
                'service_tier': service_tier,
                'codex_available': bool(shutil.which('codex')),
                'command': master_cmd,
                'manifest_path': str(manifest_path),
            },
            'per_room_prep_template': sample_prep,
        }

    out.mkdir(parents=True, exist_ok=True)
    master_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.is_file():
        manifest = validate_house_manifest(io.read(manifest_path), frame_names)
        master_info = {'reused_manifest': True, 'manifest_path': str(manifest_path)}
    else:
        master_res = _run_master_agent(
            frames_dir=frames_dir,
            frame_names=frame_names,
            master_dir=master_dir,
            manifest_path=manifest_path,
            runtime_cfg=runtime_cfg,
            root=root,
            model=model,
            service_tier=service_tier,
        )
        manifest = master_res['manifest']
        master_info = {
            'reused_manifest': False,
            'manifest_path': str(manifest_path),
            'sheets': master_res['sheets'],
            'trace': master_res['trace'],
            'report': master_res['report'],
        }

    rooms_summary: dict[str, dict] = {}
    run_commands: list[tuple[str, str]] = []
    failed_rooms: list[str] = []

    for room_id, indices in manifest['room_frames'].items():
        room_dir = out / 'rooms' / room_id
        room_dir.mkdir(parents=True, exist_ok=True)
        selection_path = room_dir / 'selection_master.json'
        ordered_names = [frame_names[i] for i in indices]
        io.write(selection_path, ordered_names)

        pi3x_dir = room_dir / 'pi3x'
        run_json_path = room_dir / 'run.json'
        if _is_valid_bundle(pi3x_dir):
            if not run_json_path.is_file():
                io.write(
                    run_json_path,
                    _build_run_config(pi3x_dir, run_json_path, runtime_ref=runtime_ref, room_name=room_id),
                )
            run_cmd = f'aha3d run --config {shlex.quote(str(run_json_path))}'
            run_commands.append((room_id, run_cmd))
            rooms_summary[room_id] = {
                'room_id': room_id,
                'status': 'ok',
                'reused': True,
                'frame_count': len(ordered_names),
                'selection': str(selection_path),
                'pi3x': str(pi3x_dir),
                'run_json': str(run_json_path),
                'run_command': run_cmd,
                'diagnostics': _read_diagnostics(pi3x_dir),
                'repair': {'attempted': False, 'status': 'reused_existing'},
            }
            continue
        if pi3x_dir.exists():
            failed_dst = room_dir / f'pi3x.failed.{time.time_ns()}'
            pi3x_dir.rename(failed_dst)
        try:
            prep_res = prepare_room(
                source=frames_dir,
                out=pi3x_dir,
                runtime_cfg=runtime_cfg,
                root=root,
                upstream=upstream,
                checkpoint=checkpoint,
                num_frames=num_frames,
                max_frames=max_frames,
                frame_indices=selection_path,
                pixel_limit=pixel_limit,
                confidence=confidence,
                service_tier=service_tier,
                model=model,
                emit_run_json=True,
                run_json_path=run_json_path,
                runtime_ref=runtime_ref,
                room_name=room_id,
                dry_run=False,
            )
            run_cmd = f'aha3d run --config {shlex.quote(str(run_json_path))}'
            run_commands.append((room_id, run_cmd))
            rooms_summary[room_id] = {
                'room_id': room_id,
                'status': 'ok',
                'frame_count': len(ordered_names),
                'selection': str(selection_path),
                'pi3x': str(pi3x_dir),
                'run_json': str(run_json_path),
                'run_command': run_cmd,
                'diagnostics': prep_res.get('diagnostics'),
                'repair': prep_res.get('repair'),
            }
        except Exception as exc:
            failed_rooms.append(room_id)
            print(f'[WARN] Room {room_id!r} preparation failed: {exc}', file=sys.stderr)
            rooms_summary[room_id] = {
                'room_id': room_id,
                'status': 'error',
                'frame_count': len(ordered_names),
                'selection': str(selection_path),
                'pi3x': str(pi3x_dir),
                'run_json': str(run_json_path) if run_json_path.is_file() else None,
                'error': str(exc),
            }

    result = {
        'schema_version': cfg.SCHEMA_VERSION,
        'source': str(source),
        'source_kind': source_kind,
        'resolved_frames_dir': str(frames_dir),
        'house_manifest': str(manifest_path),
        'total_frames': len(frame_names),
        'master': master_info,
        'rooms': rooms_summary,
        'failed_rooms': failed_rooms,
        'seconds': round(time.monotonic() - started, 3),
    }
    io.write(out / 'multi_room_result.json', result)

    if run_commands:
        print('\nPrepared rooms — run reconstruction with:')
        for room_id, cmd_str in run_commands:
            print(f'  [{room_id}] {cmd_str}')
    if failed_rooms and not run_commands:
        raise RuntimeError(f'All {len(failed_rooms)} room(s) failed preparation: {", ".join(failed_rooms)}')

    return result
