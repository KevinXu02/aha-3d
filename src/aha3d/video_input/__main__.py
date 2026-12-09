"""Video reconstruction defaults to program-controlled fixed stages."""
import argparse
import json
from pathlib import Path

from aha3d.io import read
from aha3d.video_input.fixed_pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('run')
    command.add_argument('--config', type=Path, required=True)
    command.add_argument('--out', type=Path, required=True)
    command.add_argument('--stage', choices=('geometry', 'appearance', 'all'), default='all')
    args = parser.parse_args(argv)
    result = run(read(args.config), args.out, Path(__file__).resolve().parents[3], stage=args.stage)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
