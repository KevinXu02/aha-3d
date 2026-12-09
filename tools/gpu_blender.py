"""Run a background Blender worker through the shared GPU admission queue.

python tools/gpu_blender.py --runtime RUNTIME.json --gpu-lock LOCK --out RECEIPTS -- -b SCENE --python WORKER -- WORKER_ARGS
The exact original worker arguments are preserved. No CPU fallback is allowed.
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aha3d.blender.gpu_execution import prepare_command
from aha3d.io import now,read,write
from aha3d.runtime import gpu_choices,gpu_env,gpu_slot


def run(runtime, lock, out, arguments):
    if not lock:
        raise ValueError('A shared GPU lock is required')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    command=prepare_command([runtime['blender'],*map(str,arguments)],out/'gpu_execution.json')
    write(out/'request.json',dict(command=command,runtime=runtime,gpu_lock=str(lock),at=now()))
    from aha3d.owned_process import run as run_owned
    with gpu_slot(lock,gpu_choices(runtime)) as gpu:
        try:
            result = run_owned(command, out/'blender.log', env=dict(os.environ,**gpu_env(gpu)))
        finally:
            process = Path(str(out/'blender.log')+'.process.json')
            if process.is_file(): write(out/'process.json',dict(read(process),gpu=gpu))
    return result['returncode']



def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',required=True,type=Path)
    parser.add_argument('--gpu-lock',required=True)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    args=parser.parse_args(argv)
    arguments=args.arguments[1:]if args.arguments[:1]==['--']else args.arguments
    return run(read(args.runtime),args.gpu_lock,args.out,arguments)


if __name__=='__main__':sys.exit(main())
