"""Submit a user update to an existing geometry controller, or inspect delivery."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
from aha3d.video_input import agent_inbox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry-output', type=Path, required=True)
    parser.add_argument('--message-file', type=Path, help='UTF-8 user instruction; omit to inspect delivery status')
    args = parser.parse_args()
    if args.message_file:
        value = agent_inbox.enqueue(args.geometry_output, args.message_file.read_text())
    else:
        value = agent_inbox.status(args.geometry_output)
    print(json.dumps(value, indent=2))

if __name__ == '__main__': main()
