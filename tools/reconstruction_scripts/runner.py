"""Blender entrypoint for ordinary reusable Python helpers."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
from aha3d.video_input.reconstruction_scripts import main
main(sys.argv[sys.argv.index('--')+1:])
