"""Apply photographed window and blind screens."""
from pathlib import Path

from aha3d.io import read
from aha3d.video_input import window_screens


def run(spec, out):
    config = read(spec['config'])
    return window_screens.run(config, str(Path(spec['scene']).resolve()), config['frames'], config['cameras'],
                              out, config['runtime'])
