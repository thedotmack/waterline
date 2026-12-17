"""Render the Waterline composition or inspect a single instant."""

import argparse
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import cv2 as cv

from camera import S, base, depth, shutter
from composition import Composition
from lockup import finish

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
DURATION = 20
MIX = ROOT / "audio/approved.m4a"


def picture(t, width, height, *, fps=30, titles=True):
    scene = base(t, width, height)
    exposed = shutter(scene, t, fps)
    return finish(exposed, t) if titles else exposed


def prepare(start, end):
    """Only build the derived crowd and street textures when the camera needs them."""

    def rebuild(inputs, outputs, script):
        latest = max(Path(p).stat().st_mtime_ns for p in [script, *inputs])
        if any(
            not Path(p).is_file() or Path(p).stat().st_mtime_ns < latest
            for p in outputs
        ):
            subprocess.run([sys.executable, script], check=True)

    lo, hi = depth(start) / S, depth(end) / S
    if hi >= 0.79 and lo < 73:
        rebuild(
            ["sources/B.png"], [f"cache/ocean{i}.jpg" for i in range(3)], "field.py"
        )
    if hi >= 20 and lo <= 160:
        rebuild(["sources/C.png"], ["streets/detail.png"], "streets/streets.py")


def stems():
    """Regenerate both original 48 kHz stems and mix them into a stereo soundtrack."""
    directory = BUILD / "audio"
    directory.mkdir(parents=True, exist_ok=True)
    for source in ["foley/scene.py", "score/score.py"]:
        subprocess.run([sys.executable, ROOT / source], cwd=directory, check=True)
    output = directory / "remix.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            directory / "Waterline.wav",
            "-i",
            directory / "foley.wav",
            "-filter_complex",
            "[0:a]volume=-2dB[m];[1:a]volume=-7.7dB[f];[m][f]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-2:LRA=10",
            "-ar",
            "48000",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            output,
        ],
        check=True,
    )
    return output


def check():
    for tool in ["ffmpeg", "ffprobe", "g++"]:
        if not shutil.which(tool):
            raise RuntimeError(f"Install {tool} and make sure it is on PATH.")
    encoders = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-encoders"], text=True
    )
    if " libx264 " not in encoders:
        raise RuntimeError("The FFmpeg build must include libx264.")
    if not MIX.is_file():
        raise FileNotFoundError(MIX)
    for plate in "ABCD":
        source = cv.imread(f"sources/{plate}.png")
        if source is None or source.shape[:2] != (941, 1671 if plate == "D" else 1672):
            raise RuntimeError(f"Check sources/{plate}.png.")
    comp = Composition(picture, 640, 360)
    for moment in (0.5, 2.0, 14.0, 19.0):
        comp.at(moment)
    print("Sources, native effects, end title and encoder ready.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("check", help="test dependencies and native effects")
    subs.add_parser("live", help="build the standalone WebGL demo")
    subs.add_parser("audio", help="synthesize and remix both stems")
    for name, helptext in [
        ("frame", "save a PNG at a time in seconds"),
        ("preview", "render a 540p draft at 12 fps"),
        ("render", "render the 1080p film at 30 fps"),
    ]:
        p = subs.add_parser(name, help=helptext)
        p.add_argument(
            "--clean", action="store_true", help="hide the Claude-Mem end title"
        )
        p.add_argument("-o", "--output", type=Path)
        if name == "frame":
            p.add_argument("time", type=float, metavar="SECONDS")
        else:
            p.add_argument(
                "--start", type=float, default=0.0, help="start time in seconds"
            )
            p.add_argument(
                "--end",
                type=float,
                default=float(DURATION),
                help="exclusive end in seconds",
            )
            p.add_argument(
                "--audio",
                type=Path,
                default=MIX,
                help="use a custom WAV or AAC .m4a mix",
            )
    args = parser.parse_args()
    # Keep caller-relative paths meaningful when running this file from elsewhere.
    if getattr(args, "output", None):
        args.output = args.output.resolve()
    if getattr(args, "audio", None):
        args.audio = args.audio.resolve()
    os.chdir(ROOT)
    cv.setNumThreads(2)
    BUILD.mkdir(exist_ok=True)
    if args.command == "check":
        return check()
    if args.command == "audio":
        return print(stems())
    if args.command == "live":
        from live.build import build

        return print(build())
    draft = args.command == "preview"
    w, h, fps = (960, 540, 12) if draft else (1920, 1080, 30)
    comp = Composition(
        partial(picture, fps=fps, titles=not args.clean), w, h, fps, DURATION * fps
    )
    if args.command == "frame":
        if not 0 <= args.time < DURATION:
            parser.error("Time must be in [0,20) seconds.")
        path = args.output or BUILD / f"frame-{args.time:g}.png"
        if path.suffix.lower() != ".png":
            parser.error("Use a .png output path for a frame.")
        prepare(args.time, args.time)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv.imwrite(str(path), comp.at(args.time)):
            raise OSError(f"Cannot write {path}")
        return print(path)
    if not 0 <= args.start < args.end <= DURATION:
        parser.error("Choose an interval inside 0–20 seconds.")
    start, stop = round(args.start * fps), round(args.end * fps)
    if start == stop:
        parser.error("Choose an interval that includes at least one frame.")
    name = "preview" if draft else "Waterline"
    if args.clean:
        name += "-clean"
    if (start, stop) != (0, comp.frames):
        name += f"-{start}-{stop}"
    path = args.output or BUILD / (name + ".mp4")
    if path.suffix.lower() != ".mp4":
        parser.error("Use an .mp4 output path for a movie.")
    if not args.audio.is_file():
        parser.error(f"Missing soundtrack {args.audio}")
    prepare(start / fps, (stop - 1) / fps)
    print(
        comp.write(
            path, start=start, stop=stop, audio=args.audio, crf=20 if draft else 15
        )
    )


if __name__ == "__main__":
    main()
