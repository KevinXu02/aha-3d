"""Unified CLI for AHA-3D scene reconstruction."""
from __future__ import annotations

import argparse
from concurrent.futures import CancelledError
from contextlib import nullcontext
from importlib import import_module
import json
import os
import shlex
import shutil
from pathlib import Path
import subprocess
import sys

from . import oss_config as cfg, plugins
from . import runtime as rt_helpers


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _cmd_plugin(args, root: Path) -> int:
    if args.root is None and not (root / 'configs/run.example.json').is_file():
        raise ValueError('No AHA-3D checkout found. Pass aha3d --root /path/to/project plugin ...')
    folder = root / 'plugins'
    if folder.is_symlink():
        raise ValueError(f'Refusing symlinked plugins directory: {folder}')
    if args.action == 'install':
        plugins.install(folder, args.source)
    elif args.action == 'remove':
        plugins.remove(folder, args.name)
    else:
        plugins.list_installed(folder)
    return 0


def _prompt(label: str, default: str | None = None) -> str:
    suffix = f' [{default}]' if default else ''
    answer = input(f'{label}{suffix}: ').strip()
    return answer if answer else (default or '')


def _cmd_init(args, root: Path) -> int:
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path
    run_path = root / args.scaffold_run if args.scaffold_run else None
    if run_path is not None:
        if out_path.resolve() == run_path.resolve():
            raise ValueError('Choose distinct paths for the runtime profile and starter run config')
        if run_path.exists() and not args.force:
            raise ValueError(f'{run_path} already exists (pass --force to overwrite)')
    if out_path.exists() and not args.force:
        if args.non_interactive:
            print(f'aha3d init: {out_path} already exists (pass --force to overwrite)', file=sys.stderr)
            return 1
        confirm = _prompt(f'{out_path} already exists. Overwrite? (y/N)', 'N')
        if confirm.lower() not in ('y', 'yes'):
            print('Aborted.')
            return 1

    detected = cfg.detect_runtime(root)
    tools = cfg.probe_tools()

    python_bin = args.python if args.python is not None else detected['python']
    blender_bin = args.blender if args.blender is not None else (detected['blender'] or 'blender')
    gpu = args.gpu if args.gpu is not None else detected['gpu']
    threads = args.threads if args.threads is not None else detected['threads']

    pi3x_python = args.pi3x_python or (detected.get('pi3x') or {}).get('python')
    pi3x_repo = args.pi3x_repo or (detected.get('pi3x') or {}).get('repo')
    pi3x_ckpt = args.pi3x_checkpoint or (detected.get('pi3x') or {}).get('checkpoint')

    sam3_python = args.sam3_python or (detected.get('sam3') or {}).get('python')
    sam3_ckpt = args.sam3_checkpoint or (detected.get('sam3') or {}).get('checkpoint')

    if not args.non_interactive:
        print('AHA-3D runtime setup')
        print(f'  Detected GPUs : {tools["gpus"] or ["none (defaulting to 0)"]}')
        print(f'  Detected codex: {tools["codex"] or "not found on PATH"}')
        print(f'  Detected ACP harnesses: {", ".join(tools["harnesses"]) or "none on PATH"}')
        print(f'  Detected node : {tools["node"] or "not found on PATH"}')
        python_bin = _prompt('Python executable', python_bin)
        blender_bin = _prompt('Blender executable', blender_bin)
        gpu_str = _prompt('CUDA GPU index', str(gpu))
        gpu = int(gpu_str)
        threads_str = _prompt('CPU threads (blank for all cores)', '' if threads is None else str(threads))
        threads = int(threads_str) if threads_str else None
        pi3x_python = _prompt('Optional Pi3X Python (blank to skip)', pi3x_python or '') or None
        if pi3x_python:
            pi3x_repo = _prompt('Pi3X repo directory', pi3x_repo or '') or None
            pi3x_ckpt = _prompt('Pi3X checkpoint path (required for prep)', pi3x_ckpt or '') or None
        sam3_python = _prompt('SAM3 Python (used for object measurement, shell patches, and optional Minimum Mode window masks)', sam3_python or '') or None
        if sam3_python:
            sam3_ckpt = _prompt('SAM3 checkpoint path', sam3_ckpt or '') or None

    profile: dict = {
        'schema_version': cfg.SCHEMA_VERSION,
        'python': python_bin,
        'blender': blender_bin,
        'gpu': gpu,
        'threads': threads,
    }
    if pi3x_python or pi3x_repo or pi3x_ckpt:
        pi3x_block: dict = {
            'python': pi3x_python or python_bin,
            'repo': pi3x_repo or '',
        }
        if pi3x_ckpt:
            pi3x_block['checkpoint'] = pi3x_ckpt
        profile['pi3x'] = pi3x_block
    if sam3_python or sam3_ckpt:
        profile['sam3'] = {
            'python': sam3_python or '',
            'checkpoint': sam3_ckpt or '',
        }

    cfg.save_json(out_path, profile)
    print(f'Wrote runtime profile: {out_path}')

    if run_path is not None:
        try:
            runtime_ref = str(out_path.resolve().relative_to(root))
        except ValueError:
            runtime_ref = str(out_path.resolve())
        run_name = run_path.parent.name if run_path.stem == 'run' else run_path.stem.removesuffix('.run')
        cfg.save_json(run_path, cfg.scaffold_run_config(runtime_ref, name=run_name))
        print(f'Wrote starter run config: {run_path}')

    return 0


def _print_table(rows: list[tuple[str, str]]) -> None:
    width = max((len(k) for k, _ in rows), default=12)
    for key, value in rows:
        print(f'  {key:<{width}} : {value}')


def _check_agents(roles, runtime, probe, rows, errors, warnings):
    """Check a harness once, then validate each role against its capabilities."""
    by_harness = {}
    for role, settings in roles:
        name, model = settings['harness'], settings.get('model')
        rows.append((f'{role} agent', f'harness={name} model={model or "(harness default)"}'))
        by_harness.setdefault(name, []).append((role, model))

    for name, assignments in by_harness.items():
        command = ['codex'] if name == 'native' else runtime['harnesses'].get(name)
        if not command:
            errors.append(f'Unknown harness {name!r}. Register it in runtime.harnesses')
            continue
        if not shutil.which(command[0]):
            (errors if probe else warnings).append(f'Agent executable for {name} not found: {command[0]}')
            continue
        if not probe or name == 'native':
            continue

        from .engine import harness
        try:
            info = harness.probe(name, runtime)
        except (OSError, ValueError) as error:
            errors.append(f'Cannot start {name}: {error}')
            continue
        efforts = ', '.join(info['efforts']) or 'agent default'
        rows.append((name, f'images={info["images"]} restore={info["restore"]} '
                           f'default_model={info["model"]} effort={efforts}'))
        for role, model in assignments:
            if not info['images'] and role in ('Geometry', 'Inventory', 'Inventory / shell', 'Workers', 'Merge'):
                errors.append(f'{role}: {name} does not accept image prompts')
            if model and model not in info['models']:
                errors.append(f'{role}: {name} does not advertise model {model!r}')


def _cmd_check_config(args, root: Path) -> int:
    if not args.config and not args.runtime:
        print('aha3d check-config: provide --config <run.json> and/or --runtime <runtime.json>', file=sys.stderr)
        return 1

    errors: list[str] = []
    warnings: list[str] = []
    rows: list[tuple[str, str]] = []

    run_cfg = None
    runtime_spec = args.runtime

    if args.config:
        run_path = Path(args.config)
        if not run_path.is_absolute():
            run_path = (Path.cwd() / run_path).resolve()
        rows.append(('Run config', str(run_path)))
        if not run_path.is_file():
            errors.append(f'Run config not found: {run_path}')
        else:
            try:
                raw_run = cfg.read(run_path)
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f'Failed to read run config: {exc}')
            else:
                run_cfg, r_errs, r_warns = cfg.validate_run_config(
                    raw_run, root, check_exists=True, stage=args.stage, harness_override=args.harness,
                )
                errors.extend(r_errs)
                warnings.extend(r_warns)
                if runtime_spec is None:
                    runtime_spec = run_cfg.get('runtime')
                rows.append(('Scene name', str(run_cfg.get('name'))))
                rows.append(('Output dir', str(run_cfg.get('out'))))
                geom = run_cfg.get('geometry', {})
                app = run_cfg.get('appearance', {})
                exp = run_cfg.get('export_browser', {})
                shell = geom.get('shell_stage')
                shell_state = 'on' if isinstance(shell, dict) and shell.get('enabled') else 'off'
                rows.append((
                    'Geometry',
                    f'enabled={geom.get("enabled")} mode={geom.get("coverage_mode")} '
                    f'parallel_workers={geom.get("parallel_workers")} objects={geom.get("object_coverage")} '
                    f'shell={shell_state} rounds={geom.get("max_refinement_rounds")}',
                ))
                rows.append(('Appearance', f'enabled={app.get("enabled")}'))
                rows.append(('Browser export', f'enabled={exp.get("enabled")} bake_lighting={exp.get("bake_lighting")}'))

    rt_path = cfg.resolve_runtime_path(root, runtime_spec)
    rows.append(('Runtime config', str(rt_path)))
    runtime_cfg = None
    if not rt_path.is_file():
        errors.append(f'Runtime config not found: {rt_path} (run `aha3d init` to create it)')
    else:
        try:
            raw_rt = cfg.read(rt_path)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f'Failed to read runtime config: {exc}')
        else:
            runtime_cfg, rt_errs, rt_warns = cfg.validate_runtime(raw_rt, root, check_exists=True)
            errors.extend(rt_errs)
            warnings.extend(rt_warns)
            rows.append(('Python', str(runtime_cfg.get('python', '<missing>'))))
            rows.append(('Blender', str(runtime_cfg.get('blender', '<missing>'))))
            rows.append(('GPU / Threads', f'gpu={runtime_cfg.get("gpu")} threads={runtime_cfg.get("threads") or "auto"}'))
            if runtime_cfg.get('service_tier'):
                rows.append(('Service tier', str(runtime_cfg['service_tier'])))
            if runtime_cfg.get('pi3x'):
                rows.append(('Pi3X', str(runtime_cfg['pi3x'].get('python'))))
            if runtime_cfg.get('sam3'):
                rows.append(('SAM3', str(runtime_cfg['sam3'].get('python'))))

    stage = args.stage or (cfg.default_stage(run_cfg) if run_cfg else None)
    if run_cfg and runtime_cfg:
        plan = run_cfg.get('plugins', [])
        errors.extend(plugins.runtime_errors(plan, runtime_cfg))
        for plugin in plan:
            roles = [plugin.get('hook'), *plugin.get('guides', {})]
            detail = ', '.join(filter(None, roles)) or 'local'
            state = 'enabled' if plugin['enabled'] else 'disabled'
            rows.append(('Plugins', f"{plugin['id']} ({detail}, {state})"))
        minimum = run_cfg.get('minimum', {})
        if minimum.get('enabled') or stage == 'minimum':
            rows.append(('Minimum', f'enabled={minimum["enabled"]} rounds={minimum["rounds"]}'))
        geom = run_cfg.get('geometry', {})
        shell = geom.get('shell_stage')
        inp = run_cfg.get('input', {})
        geometry = stage in ('geometry', 'all') and geom.get('enabled')
        if not runtime_cfg.get('sam3'):
            if stage == 'minimum':
                warnings.append('sam3_measure and window_screens (when window/blind masks are needed) require runtime.sam3')
            elif geometry and (shell or {}).get('enabled'):
                errors.append('runtime.sam3 is required for shell patches')
            elif geometry:
                warnings.append('Configure runtime.sam3 for geometry object measurement and masks')
        if not (inp.get('reference') or inp.get('pi3x')):
            if stage == 'minimum':
                warnings.append('Photos and cameras only. View search, overviews and plane picks work. Measured depth and Pi3X landmarks are unavailable.')
            elif geometry and (shell or {}).get('enabled'):
                errors.append('geometry.shell_stage.enabled=true requires input.reference or input.pi3x')

    if runtime_cfg and (run_cfg or args.probe_agents):
        roles = cfg.agent_roles(run_cfg, stage) if run_cfg else [('Default', dict(harness=args.harness or cfg.DEFAULT_HARNESS))]
        _check_agents(roles, runtime_cfg, args.probe_agents and not errors, rows, errors, warnings)
    print('AHA-3D Configuration Check')
    _print_table(rows)
    if warnings:
        print('\nWarnings:')
        for item in warnings:
            print(f'  [WARN] {item}')
    if errors:
        print('\nErrors:')
        for item in errors:
            print(f'  [ERR]  {item}')
        return 1
    print('\nStatus: OK')
    return 0


def _parse_num_frames(value: str) -> str | int:
    text = str(value).strip().lower()
    if text == 'auto':
        return 'auto'
    try:
        parsed = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be 'auto' or an integer >= 2") from exc
    if parsed < 2:
        raise argparse.ArgumentTypeError("must be 'auto' or an integer >= 2")
    return parsed


def _cmd_prep(args, root: Path) -> int:
    if args.multi_room and args.frame_indices:
        raise ValueError('--frame-indices cannot be combined with --multi-room')

    runtime_cfg = cfg.load_runtime(args.runtime, root, check_exists=not args.dry_run)
    source = args.source or args.image or args.video
    if args.runtime:
        rt_path = cfg.resolve_runtime_path(root, args.runtime)
        try:
            runtime_ref = str(rt_path.relative_to(root))
        except ValueError:
            runtime_ref = str(rt_path)
    else:
        runtime_ref = None

    name = args.harness or cfg.DEFAULT_HARNESS
    if name != 'native' and name not in runtime_cfg['harnesses']:
        raise ValueError(f'Unknown harness {name!r}. Register it in runtime.harnesses')
    if name != 'native' and not args.dry_run:
        import_module('.engine.acp_session', __package__)
    if args.multi_room:
        from .video_input import partition
        result = partition.partition_and_prepare_house(
            source=source,
            out=args.out,
            runtime_cfg=runtime_cfg,
            root=root,
            upstream=str(args.upstream) if args.upstream else None,
            checkpoint=str(args.checkpoint) if args.checkpoint else None,
            num_frames=args.num_frames,
            max_frames=args.max_frames,
            pixel_limit=args.pixel_limit,
            confidence=args.confidence,
            harness=name,
            model=args.model,
            runtime_ref=runtime_ref,
            dry_run=args.dry_run,
        )
    else:
        from .video_input import prep
        result = prep.prepare_room(
            source=source,
            out=args.out,
            runtime_cfg=runtime_cfg,
            root=root,
            upstream=str(args.upstream) if args.upstream else None,
            checkpoint=str(args.checkpoint) if args.checkpoint else None,
            num_frames=args.num_frames,
            max_frames=args.max_frames,
            frame_indices=args.frame_indices,
            pixel_limit=args.pixel_limit,
            confidence=args.confidence,
            harness=name,
            model=args.model,
            emit_run_json=args.emit_run_json,
            runtime_ref=runtime_ref,
            dry_run=args.dry_run,
        )

    if args.dry_run:
        print(json.dumps(result, indent=2))
    return 0


def _export_browser(
    scene: Path,
    out_dir: Path,
    runtime_cfg: dict,
    root: Path,
    *,
    bake_lighting: bool = False,
    bake_indirect: bool = False,
    no_albedo_bake: bool = False,
    static: bool = False,
    serve: Path | None = None,
    dry_run: bool = False,
) -> int:
    script = root / 'tools/roomkit_browser/demo.py'
    if not script.is_file():
        raise ValueError(f'Missing browser export script: {script}')
    cmd = [
        runtime_cfg['python'], str(script),
        '--source', str(Path(scene).resolve()),
        '--out', str(Path(out_dir).resolve()),
        '--blender', runtime_cfg['blender'],
    ]
    if bake_lighting:
        cmd.append('--bake-lighting')
    if bake_indirect:
        cmd.append('--bake-indirect')
    if no_albedo_bake:
        cmd.append('--no-albedo-bake')
    if static:
        cmd.append('--static')
    if serve:
        cmd += ['--serve', str(Path(serve).resolve())]
    if dry_run:
        print(json.dumps({'command': cmd}, indent=2))
        return 0
    devices = rt_helpers.gpu_choices(runtime_cfg)
    env = dict(os.environ, **rt_helpers.gpu_env(devices[0] if devices else None))
    return subprocess.run(cmd, cwd=root, env=env).returncode


def _cmd_export_browser(args, root: Path) -> int:
    if args.runtime or cfg.resolve_runtime_path(root, None).is_file():
        runtime_cfg = cfg.load_runtime(args.runtime, root, check_exists=not args.dry_run)
    else:
        detected = cfg.detect_runtime(root)
        runtime_cfg, errs, _ = cfg.validate_runtime(detected, root, check_exists=not args.dry_run)
        if errs:
            raise ValueError('Cannot resolve runtime for browser export:\n  - ' + '\n  - '.join(errs))
    if not args.dry_run:
        runtime_cfg, _ = cfg.resolve_devices(runtime_cfg)
    return _export_browser(
        args.scene,
        args.out,
        runtime_cfg,
        root,
        bake_lighting=args.bake_lighting,
        bake_indirect=args.bake_indirect,
        no_albedo_bake=args.no_albedo_bake,
        static=args.static,
        serve=args.serve,
        dry_run=args.dry_run,
    )


def _cmd_run(args, root: Path) -> int:
    run_cfg = cfg.load_run_config(args.config, root, stage=args.stage, harness_override=args.harness)
    runtime_spec = args.runtime if args.runtime is not None else run_cfg.get('runtime')
    runtime_cfg = cfg.load_runtime(runtime_spec, root, check_exists=not args.dry_run)
    runtime_cfg, note = cfg.resolve_devices(runtime_cfg, args.gpus)
    if note:
        print(f'[INFO] {note}', file=sys.stderr)

    stage = args.stage or cfg.default_stage(run_cfg)
    out_dir = Path(args.out).resolve() if args.out else Path(run_cfg['out']).resolve()

    pipeline_cfg = cfg.compile_pipeline_config(
        dict(run_cfg, out=str(out_dir)),
        runtime_cfg,
        root,
        stage=stage,
        model_override=args.model,
        rounds_override=args.rounds,
        coverage_mode_override=args.coverage_mode,
        parallel_workers_override=args.parallel_workers,
        object_coverage_override=args.object_coverage,
    )

    geom_compiled = pipeline_cfg.get('geometry', {})
    if stage in ('geometry', 'all') and geom_compiled.get('coverage_mode') == 'parallel':
        warning = cfg.parallel_mode_warning(geom_compiled['model'], geom_compiled['harness'])
        print(f'[WARN] {warning}', file=sys.stderr)

    export_cfg = dict(run_cfg.get('export_browser', {}))
    if args.export_browser:
        export_cfg['enabled'] = True
    if export_cfg.get('enabled') and not export_cfg.get('out'):
        export_cfg['out'] = str(out_dir / 'browser_demo')

    if args.dry_run:
        preview = {
            'stage': stage,
            'out': str(out_dir),
            'export_browser': export_cfg,
            'pipeline_config': pipeline_cfg,
        }
        if 'plugins' in pipeline_cfg:
            preview['plugin_plan'] = pipeline_cfg['plugins']
        print(json.dumps(preview, indent=2))
        return 0

    # Resolve the optional SDK before spending model calls on an earlier native stage.
    if any(settings['harness'] != 'native' for _, settings in cfg.agent_roles(pipeline_cfg, stage)):
        import_module('.engine.acp_session', __package__)

    from .gpu_broker import GpuBroker
    from .video_input.fixed_pipeline import run as run_video

    start_broker = rt_helpers.gpu_choices(runtime_cfg) and 'AHA3D_GPU_BROKER' not in os.environ
    with GpuBroker(log_path=out_dir / 'gpu_broker_events.jsonl') if start_broker else nullcontext():
        result = run_video(pipeline_cfg, out_dir, root, stage=stage)
        if result.get('status'):
            # The stage stopped before producing a usable geometry handoff.
            print(json.dumps(result, indent=2))
            return 1

        if export_cfg.get('enabled'):
            final_scene = (
                (result.get('minimum') or {}).get('scene')
                or (result.get('appearance') or {}).get('scene')
                or (result.get('geometry') or {}).get('scene')
            )
            if not final_scene:
                raise ValueError('Browser export requested, but no output scene was produced')
            options = {k: bool(export_cfg.get(k)) for k in ('bake_lighting', 'bake_indirect', 'no_albedo_bake', 'static')}
            if _export_browser(Path(final_scene), Path(export_cfg['out']), runtime_cfg, root, **options):
                retry = ['aha3d', 'export-browser', '--scene', str(final_scene), '--out', export_cfg['out'] + '_retry']
                retry.extend(['--runtime', str(cfg.resolve_runtime_path(root, runtime_spec))])
                retry.extend('--' + k.replace('_', '-') for k, enabled in options.items() if enabled)
                raise RuntimeError('Reconstructed geometry was already saved. Retry browser export independently '
                                   'in a new directory with ' + shlex.join(retry))
            result['browser_demo'] = str(Path(export_cfg['out']) / 'demo.html')

    print(json.dumps(result, indent=2))
    return 0


def _agent_options(parser):
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--harness', help='Run default (native Codex unless configured). Use codex for Codex via ACP.')
    selection.add_argument('--native', dest='harness', action='store_const', const='native',
                           help='Override the run default with native Codex, keeping explicit role choices')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='aha3d',
        description='AHA-3D: editable indoor 3D scene reconstruction CLI',
    )
    parser.add_argument(
        '--root', type=Path, default=os.environ.get('AHA3D_ROOT') or os.environ.get('INDOOR_PROJECT_ROOT') or None,
        help='Project root directory (defaults to repo root or $AHA3D_ROOT)',
    )
    subs = parser.add_subparsers(dest='command', required=True)

    plugin = subs.add_parser('plugin', help='Manage plugin directories under plugins/')
    actions = plugin.add_subparsers(dest='action', required=True)
    actions.add_parser('list', help='List installed plugins')
    actions.add_parser('install', help='Copy a directory or clone an HTTPS or SSH Git URL').add_argument('source')
    actions.add_parser('remove', help='Delete an installed plugin directory').add_argument('name')

    # init
    p_init = subs.add_parser('init', help='Create a machine-local runtime profile (and optional starter run.json)')
    p_init.add_argument('--out', default=cfg.DEFAULT_RUNTIME_REL, help='Output path for runtime JSON')
    p_init.add_argument('--non-interactive', action='store_true', help='Write from flags and auto-detected defaults without prompting')
    p_init.add_argument('--python', default=None, help='Python executable path')
    p_init.add_argument('--blender', default=None, help='Blender executable path')
    p_init.add_argument('--gpu', type=int, default=None, help='CUDA GPU index (default: auto-detected or 0)')
    p_init.add_argument('--threads', type=int, default=None, help='CPU thread count (omit for all cores)')
    p_init.add_argument('--pi3x-python', default=None, help='Optional Pi3X Python executable')
    p_init.add_argument('--pi3x-repo', default=None, help='Optional Pi3X repository directory')
    p_init.add_argument('--pi3x-checkpoint', default=None, help='Pi3X checkpoint path (required for prep unless supplied with --checkpoint)')
    p_init.add_argument('--sam3-python', default=None, help='SAM3 Python executable (object measurement, shell patches, optional Minimum Mode window masks)')
    p_init.add_argument('--sam3-checkpoint', default=None, help='SAM3 checkpoint path')
    p_init.add_argument('--scaffold-run', default=None, help='Also write a starter run config JSON to this path')
    p_init.add_argument('--force', action='store_true', help='Overwrite existing config files')

    stages = ('geometry', 'appearance', 'all', 'minimum')
    # check-config
    p_check = subs.add_parser('check-config', help='Validate run and runtime configs and verify executables/paths')
    p_check.add_argument('--stage', choices=stages, help='Override pipeline stage')
    _agent_options(p_check)
    p_check.add_argument('--probe-agents', action='store_true',
                         help='Open temporary ACP sessions to check advertised capabilities without sending prompts')
    p_check.add_argument('--config', type=Path, default=None, help='Path to run.json')
    p_check.add_argument('--runtime', default=None, help='Override runtime profile path or name')

    # prep
    p_prep = subs.add_parser('prep', help='Prepare Pi3X reference geometry and cameras from a video, photo directory, or photograph')
    src = p_prep.add_mutually_exclusive_group(required=True)
    src.add_argument('--source', type=Path, help='Input video file, photo directory, or single photograph')
    src.add_argument('--video', type=Path, help='Input video file (or single image)')
    src.add_argument('--image', type=Path, help='Single input photograph')
    p_prep.add_argument('--out', type=Path, required=True, help='New output directory for Pi3X bundle (or house root with --multi-room)')
    p_prep.add_argument('--runtime', default=None, help='Runtime profile path or name')
    p_prep.add_argument('--upstream', type=Path, default=None, help='Override runtime.pi3x.repo')
    p_prep.add_argument('--checkpoint', type=Path, default=None, help='Override runtime.pi3x.checkpoint')
    p_prep.add_argument('--num-frames', type=_parse_num_frames, default='auto', help="Frame budget: 'auto' (default) or any integer >= 2")
    p_prep.add_argument('--max-frames', type=int, default=None, help='Optional upper bound when --num-frames auto is used')
    p_prep.add_argument('--frame-indices', type=Path, default=None, help='Optional JSON list of native frame indices or filenames')
    p_prep.add_argument('--pixel-limit', type=int, default=255000, help='Pi3X processed pixel budget')
    p_prep.add_argument('--confidence', type=float, default=0.5, help='Pi3X point confidence threshold')
    p_prep.add_argument('--multi-room', action='store_true', help='Partition a multi-room house with the selected agent and prepare each room')
    p_prep.add_argument('--emit-run-json', action='store_true', help='Also write a minimal sibling run.json for single-room prep')
    _agent_options(p_prep)
    p_prep.add_argument('--model', help='Model ID for anomaly repair and --multi-room partitioning')
    p_prep.add_argument('--dry-run', action='store_true', help='Print resolved Pi3X prep plan without running')

    # run
    p_run = subs.add_parser('run', help='Run reconstruction from a run.json config')
    p_run.add_argument('--config', type=Path, required=True, help='Path to run.json')
    p_run.add_argument('--out', type=Path, default=None, help='Override output directory from run.json')
    p_run.add_argument('--runtime', default=None, help='Override runtime profile path or name')
    p_run.add_argument('--gpus', default=None,
                       help="GPUs of this run: one index (e.g. 2), a comma list (1,3) or 'cpu'; default the runtime "
                            "profile's gpus, else its single gpu. Without a usable GPU the run uses the CPU.")
    p_run.add_argument('--stage', choices=stages, default=None, help='Override pipeline stage')
    _agent_options(p_run)
    p_run.add_argument('--model', default=None, help='Override model ID for the selected stages')
    p_run.add_argument('--rounds', type=int, default=None, help='Minimum Mode total sessions (1 or 2), or geometry refinement rounds (0 or more)')
    p_run.add_argument(
        '--coverage-mode', choices=cfg.COVERAGE_MODES, default=None,
        help='Override geometry.coverage_mode (default: parallel; parallel workers can incur high API costs)',
    )
    p_run.add_argument('--parallel-workers', type=int, help='Maximum spatial zones and concurrent geometry workers')
    p_run.add_argument(
        '--object-coverage', choices=cfg.OBJECT_COVERAGE_LEVELS, default=None,
        help='Override geometry.object_coverage (all: include all visible small objects [default]; main: major/obvious furniture only)',
    )
    p_run.add_argument('--export-browser', action='store_true', help='Export standalone browser demo after reconstruction')
    p_run.add_argument('--dry-run', action='store_true', help='Print compiled pipeline config JSON and exit without running')

    # export-browser
    p_exp = subs.add_parser('export-browser', help='Convert a saved Blender scene into a standalone interactive browser demo')
    p_exp.add_argument('--scene', type=Path, required=True, help='Input .blend scene file')
    p_exp.add_argument('--out', type=Path, required=True, help='New output directory for browser demo')
    p_exp.add_argument('--runtime', default=None, help='Runtime profile path or name')
    p_exp.add_argument('--bake-lighting', action='store_true', help='Bake scene lighting into atlases with Cycles')
    p_exp.add_argument('--bake-indirect', action='store_true', help='Bake indirect daylight GI with Cycles')
    p_exp.add_argument('--no-albedo-bake', action='store_true', help='Skip albedo texture atlases')
    p_exp.add_argument('--static', action='store_true', help='Static showroom mode (non-movable objects, no joints, full-scene indirect bake, no realtime shadow overlays on --bake-lighting)')
    p_exp.add_argument('--pack-html', action='store_true', help='Emit packed standalone demo.html (default behavior)')
    p_exp.add_argument('--serve', type=Path, default=None, help='Optional destination path to mirror validated demo.html')
    p_exp.add_argument('--dry-run', action='store_true', help='Print resolved browser export command without running')

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve() if args.root else _default_root()
    handlers = {
        'init': _cmd_init,
        'plugin': _cmd_plugin,
        'check-config': _cmd_check_config,
        'prep': _cmd_prep,
        'run': _cmd_run,
        'export-browser': _cmd_export_browser,
    }
    try:
        return handlers[args.command](args, root)
    except (CancelledError, KeyboardInterrupt):
        print('aha3d: cancelled', file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, subprocess.SubprocessError) as exc:
        print(f'aha3d: {exc}', file=sys.stderr)
        return 1
