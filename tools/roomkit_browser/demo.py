#!/usr/bin/env python3
"""One-command saved Blender scene -> validated standalone browser demo."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import shutil
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from aha3d import runtime  # noqa: E402


def publish_html(source, target):
    """Replace the served page only after copying it into the same filesystem."""
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.demo-') as staging:
        page = Path(staging) / 'demo.html'
        shutil.copyfile(source, page)
        if target.exists():
            shutil.copymode(target, page)
        page.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='New output directory')
    p.add_argument('--blender', default=os.environ.get('BLENDER_BIN', shutil.which('blender') or 'blender'))
    p.add_argument('--bake-indirect', action='store_true', help='Bake fixed daylight GI and a diffuse room probe with Cycles')
    p.add_argument('--tabletop', action='store_true', help='Enable tabletop physics and seeded asset swaps')
    p.add_argument('--chairs', action='store_true', help='Enable constrained native-size chair swaps')
    p.add_argument('--no-albedo-bake', action='store_true', help='Skip colour atlases; image-driven materials keep one colour')
    p.add_argument('--bake-lighting', action='store_true', help='Bake the scene lighting into the atlases (Cycles); realtime shadows for movable objects')
    p.add_argument('--static', action='store_true', help='Static showroom mode: non-movable objects, no joints, full-scene indirect bake, no extra realtime shadow overlays on --bake-lighting')
    p.add_argument('--albedo-cameras', type=Path, help='Optional camera JSON for colour-atlas comparison screenshots')
    p.add_argument('--background', action='store_true', help='Run build and QA as a detached local process; prints its pid and log')
    p.add_argument('--serve', type=Path, help='Atomically mirror validated HTML to this explicitly requested file')
    a = p.parse_args()
    source, out = a.source.resolve(), a.out.resolve()
    target = a.serve.resolve() if a.serve else None
    if target == source:
        raise ValueError('Serve destination must differ from the source scene')
    if not source.is_file():
        p.error('Source file does not exist')
    if out.exists():
        p.error('Output directory already exists; choose a new run directory')
    if a.background:
        out.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), '--source', str(source), '--out', str(out), '--blender', a.blender]
        if a.bake_indirect:
            command += ['--bake-indirect']
        if a.tabletop:
            command += ['--tabletop']
        if a.chairs:
            command += ['--chairs']
        if a.no_albedo_bake:
            command += ['--no-albedo-bake']
        if a.bake_lighting:
            command += ['--bake-lighting']
        if a.static:
            command += ['--static']
        if a.albedo_cameras:
            command += ['--albedo-cameras', str(a.albedo_cameras.resolve())]
        if a.serve:
            command += ['--serve', str(a.serve.resolve())]
        script = out.parent/('browser-demo-'+time.strftime('%Y%m%dT%H%M%S')+'-'+out.name+'.sh')
        script.write_text('#!/bin/bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+'\nsource tools/env.sh\n'+' '.join(shlex.quote(x) for x in command)+'\n')
        log = script.with_suffix('.log')
        pid = runtime.start_background(script, log, env={**os.environ, 'INDOOR_RUN_ID': runtime.run_id()})
        print(json.dumps({'pid':pid,'log':str(log),'output':str(out),'status':'started, not validated'}));return
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    if (HERE/'node_modules/.browsers').is_dir():
        env.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(HERE/'node_modules/.browsers'))
    def git(*args):
        if not shutil.which('git') or not (ROOT / '.git').exists():
            return None
        result = subprocess.run(['git', *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
        return result.stdout.strip() if result.returncode == 0 else None
    report = {'source':source.name,'output':out.name,'status':'running',
              'git': {'commit': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
                      'dirty': bool(git('status', '--porcelain', '--untracked-files=no'))},
              'tabletop': a.tabletop, 'chairs': a.chairs, 'bake_indirect': a.bake_indirect, 'albedo_bake': not a.no_albedo_bake, 'bake_lighting': a.bake_lighting, 'static': a.static}
    def save():
        (out/'run.json').write_text(json.dumps(report,indent=2))
    save()
    log_path = out/'pipeline.log'

    def run_stage(cmd):
        stage = Path(cmd[1]).name if cmd[0] == 'node' else 'export_scene.py'
        with log_path.open('a+', errors='replace') as log:
            start = log.tell()
            try:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
            except (subprocess.CalledProcessError, OSError) as error:
                log.seek(start)
                tail = ''.join(deque(log, maxlen=25)).strip()
                hint = f'Check the {stage} output in {log_path}.'
                if cmd[0] == 'node' and any(text in tail for text in (
                        'MODULE_NOT_FOUND', 'Cannot find package', 'Cannot find module', 'esbuild')):
                    hint += ' Install browser dependencies with npm ci --prefix tools/roomkit_browser'
                detail = f'exit code {error.returncode}' if isinstance(error, subprocess.CalledProcessError) else str(error)
                print(f'Browser export failed at {stage} ({detail}). {hint}\n{tail}', file=sys.stderr)
                raise

    try:
        for cmd in ([a.blender,'--background','--factory-startup','--python-exit-code','1','--python',str(HERE/'export_scene.py'),'--','--source',str(source),'--out',str(out/'scene.json'),'--auto'] + (['--tabletop'] if a.tabletop else []) + (['--chairs'] if a.chairs else []) + (['--bake-indirect'] if a.bake_indirect else []) + (['--no-albedo-bake'] if a.no_albedo_bake else []) + (['--bake-lighting'] if a.bake_lighting else []) + (['--static'] if a.static else []),
                    ['node',str(HERE/'build.mjs'),str(out/'scene.json'),str(out/'demo.html')],
                    ['node',str(HERE/'qa-lighting.mjs'),str(out/'demo.html'),str(out)],
                    ['node',str(HERE/'qa-generic.mjs'),str(out/'demo.html'),str(out)],
                    ['node',str(HERE/'qa-scene-graph.mjs'),str(out/'demo.html'),str(out)],
                    ['node',str(HERE/'qa-streaming.mjs'),str(out/'demo-fast.html'),str(out)]):
            run_stage(cmd)
        payload = json.loads((out/'scene.json').read_text())
        if 'albedo_atlases' in payload:
            run_stage(['node', str(HERE/'qa-albedo.mjs'), str(out/'demo.html'), str(out)]
                      + ([str(a.albedo_cameras.resolve())] if a.albedo_cameras else []))
        if a.tabletop:
            run_stage(['node', str(HERE/'qa-tabletop.mjs'), str(out/'demo.html'), str(out)])
        if a.chairs:
            run_stage(['node', str(HERE/'qa-chairs.mjs'), str(out/'demo.html'), str(out)])
            chair_check = json.loads((out/'chair-validation.json').read_text())
            if chair_check.get('alternativeToSourceAssetExercised'):
                run_stage(['node', str(HERE/'qa-chair-interaction.mjs'), str(out/'demo.html'), str(out)])
        # Persist discovery separately so callers need not read geometry payloads.
        (out/'discovery.json').write_text(json.dumps(payload.get('discovery',{}),indent=2))
        report.update(status='validated',objects=len(payload['objects']),joints=len(payload['joints']),actors=len((payload.get('animation') or {}).get('actors',[])),source_file=payload['source_file'])
        if target:
            publish_html(out / 'demo.html', target)
            report['served_file'] = target.name
        save();print(json.dumps(report))
    except Exception as error:
        report.update(status='failed',error=type(error).__name__,log='pipeline.log');save();raise


if __name__=='__main__':
    try:
        main()
    except subprocess.CalledProcessError:
        sys.exit(1)
