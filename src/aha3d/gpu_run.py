"""Run a plugin GPU tool under the reconstruction task's device policy."""
import argparse
import os
from pathlib import Path

from . import owned_process, runtime
from .io import read


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', required=True)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cmd = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not cmd:
        parser.error('Expected -- CMD [ARGS...]')
    cfg = read(args.context)
    if 'gpu_lock' not in cfg:
        parser.error('Missing gpu_lock in context')
    gpus = runtime.gpu_choices(cfg['runtime'])
    if not gpus:
        parser.error('GPU tools cannot run in CPU-only mode')
    env = os.environ.copy()
    cache = args.log.resolve().parent / '.plugin_cache'
    for key, name in dict(XDG_CACHE_HOME='', TORCH_HOME='torch', HF_HOME='hf', TORCH_EXTENSIONS_DIR='extensions',
                          HF_HUB_CACHE='hf/hub', HUGGINGFACE_HUB_CACHE='hf/hub', TRANSFORMERS_CACHE='hf/hub',
                          TRITON_CACHE_DIR='triton', TMPDIR='tmp').items():
        path = cache / name
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    if cfg['gpu_lock'] is None:
        return owned_process.run(cmd, args.log, env=env)['returncode']
    with runtime.gpu_slot(cfg['gpu_lock'], gpus) as gpu:
        env.update(runtime.gpu_env(gpu))
        return owned_process.run(cmd, args.log, env=env)['returncode']


if __name__ == '__main__':
    raise SystemExit(main())
