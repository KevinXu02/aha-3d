"""Shared subprocess execution, file leases, model command helpers, and artifact records."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess


from aha3d.io import digest, file_record
from aha3d.core.image_grid import _crops, session_image_evidence

MODEL = 'gpt-6-astra'


class StageFailure(RuntimeError):
    def __init__(self, message, returncode):
        super().__init__(message)
        self.returncode = returncode


def backend_files(paths):
    return [dict(path=str(Path(path).resolve()), file=file_record(path)) for path in paths]


def verify_files(bindings):
    for entry in bindings:
        path = Path(entry['path'])
        if not path.is_file() or file_record(path) != entry['file']:
            raise ValueError('Frozen file identity changed: ' + str(path))


@contextmanager
def lease(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute_process(command, log, *, cwd, timeout, prompt=None, env=None):
    """Regular logs survive coordinator handoff; every invocation retains its exit."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        raise ValueError('Process logs are immutable: ' + str(log))
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1',
                       PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='8',
                       OPENBLAS_NUM_THREADS='8', MKL_NUM_THREADS='8')
    environment.update(env or {})
    from aha3d.owned_process import run
    try:
        receipt = run(command, log, cwd=cwd, env=environment, timeout=timeout, prompt=prompt)
    except subprocess.TimeoutExpired:
        raise StageFailure('Process failed; see ' + str(log), 124) from None
    code = receipt['returncode']
    if code:
        raise StageFailure('Process failed; see ' + str(log), code)
    return receipt


def model_command(cwd, schema, result, images, *, thread=None, model=MODEL, attach=True, disable=()):
    """`attach=False` leaves images to the prompt's view_image inspection, so each enters the context once."""
    command = ['codex', 'exec', *[part for feature in disable for part in ('--disable', feature)],
               '-C', str(cwd), '-c', 'approval_policy="never"', '--sandbox', 'read-only']
    if thread:
        command += ['resume']
    command += ['--model', model, '-c', 'model_reasoning_effort="high"', '--json',
                '--output-schema', str(schema), '--output-last-message', str(result)]
    for path in images if attach else ():
        command += ['--image', str(Path(path).resolve())]
    if thread:
        command.append(thread)
    return command + ['-']


def _events(log):
    events = []
    if Path(log).exists():
        for line in Path(log).read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    return events


def export_artifacts(out):
    names = dict(scene='scene.blend', render='render.png', mesh='scene_full.glb',
                 furniture_mesh='furniture.glb', camera='camera.json')
    return {role: dict(path=str((Path(out) / name).resolve()), sha256=digest(Path(out) / name))
            for role, name in names.items()}


__all__ = [
    'MODEL', 'StageFailure', '_crops', '_events', 'execute_process',
    'export_artifacts', 'lease', 'model_command', 'session_image_evidence', 'verify_files',
]
