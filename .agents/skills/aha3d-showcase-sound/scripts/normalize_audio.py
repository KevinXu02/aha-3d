"""Master a local recording with FFmpeg."""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess


def master(args):
    codec = {
        ".mp3": ["libmp3lame", "-b:a", "192k"],
        ".opus": ["libopus", "-b:a", "128k"],
        ".wav": ["pcm_s16le"],
    }[args.output.suffix.lower()]
    layout = "mono" if args.mono else "stereo"
    chain = f"[0:a:0]aformat=sample_rates=48000:channel_layouts={layout},"
    if args.loop:
        # Rotate at 0.5 s so the new wrap joins adjacent samples.
        chain += ("asplit=2[head][tail];"
                  "[head]atrim=end_sample=24000,asetpts=PTS-STARTPTS[a];"
                  "[tail]atrim=start_sample=24000,asetpts=PTS-STARTPTS[b];"
                  "[b][a]acrossfade=d=0.25:c1=qsin:c2=qsin,")
    base = ["ffmpeg", "-nostdin", "-hide_banner", "-n", "-i", str(args.input),
            "-filter_complex"]
    target = f"loudnorm=I={args.lufs}:TP=-1.5:LRA=11"
    log = subprocess.run(base + [chain + "volumedetect," + target + ":print_format=json",
                                 "-f", "null", "-"], stderr=subprocess.PIPE,
                         universal_newlines=True)
    if log.returncode:
        raise RuntimeError(log.stderr)
    measured = json.loads(log.stderr[log.stderr.rindex("{"):log.stderr.rindex("}") + 1])
    if math.isfinite(float(measured["input_i"])):
        gain = target + (":measured_I={input_i}:measured_TP={input_tp}:measured_LRA={input_lra}"
                         ":measured_thresh={input_thresh}:offset={target_offset}:linear=true"
                         ).format(**measured)
        stats = {"input_lufs": float(measured["input_i"]), "target_lufs": args.lufs}
    else:
        # Short contacts may fall entirely below the LUFS gate.
        mean, peak = (float(re.search(key + r"_volume: ([-.0-9]+)", log.stderr)[1])
                      for key in ("mean", "max"))
        change = min(args.lufs - mean, -1.5 - peak)
        gain = f"volume={change}dB"
        stats = {"input_rms_db": mean, "gain_db": change}
    subprocess.run(base + [chain + gain, "-loglevel", "error", "-ar", "48000",
                           "-ac", "1" if args.mono else "2", "-c:a", *codec,
                           str(args.output)], check=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    track = commands.add_parser("master", help="Two-pass normalization and transcoding")
    track.add_argument("input", type=Path)
    track.add_argument("output", type=Path, help="New .mp3, .opus or .wav file")
    track.add_argument("--mono", action="store_true", help="Downmix for point sources")
    track.add_argument("--loop", action="store_true", help="Crossfade a bed longer than 0.75 s")
    track.add_argument("--lufs", type=float, default=-17.5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stats = master(args)
    print(json.dumps({"output": str(args.output), **stats}))


if __name__ == "__main__":
    main()
