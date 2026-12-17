"""A reusable frame callback and an FFmpeg writer. No Waterline assets required."""

import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The arguments are seconds, width and height. OpenCV uses BGR channel order.
Picture = Callable[[float, int, int], np.ndarray]


@dataclass(frozen=True)
class Composition:
    picture: Picture
    width: int = 1920
    height: int = 1080
    fps: int = 30
    frames: int = 600

    def __post_init__(self):
        if min(self.width, self.height, self.fps, self.frames) < 1:
            raise ValueError("Dimensions, frame count and fps must be positive.")
        if self.width % 2 or self.height % 2:
            raise ValueError("H.264 4:2:0 requires even dimensions.")

    def at(self, seconds: float) -> np.ndarray:
        """Evaluate the composition at any point without replaying earlier frames."""
        if not 0 <= seconds < self.frames / self.fps:
            raise ValueError("Time is outside the composition.")
        frame = self.picture(seconds, self.width, self.height)
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(
                f"Expected a {self.height}×{self.width}×3 uint8 BGR frame."
            )
        return np.ascontiguousarray(frame)

    def write(self, target, *, start=0, stop=None, audio: Path | None = None, crf=15):
        """Stream a half-open frame range, retaining the original clock and audio sync."""
        stop = self.frames if stop is None else stop
        if not 0 <= start < stop <= self.frames:
            raise ValueError("Invalid frame range.")
        if audio is not None and not Path(audio).is_file():
            raise FileNotFoundError(audio)
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmpdir:
            stage = Path(tmpdir) / "film.mp4"
            command = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-s",
                f"{self.width}x{self.height}",
                "-framerate",
                str(self.fps),
                "-pixel_format",
                "bgr24",
                "-i",
                "pipe:0",
            ]
            if audio is not None:
                # Seeking to zero would discard the AAC priming packet.
                if start:
                    command += ["-ss", str(start / self.fps)]
                command += [
                    "-i",
                    str(audio),
                    "-map",
                    "0:v",
                    "-map",
                    "1:a:0",
                ]
                # A full-length AAC mix can be copied. Trim on decoded samples for excerpts.
                if start == 0 and stop == self.frames and Path(audio).suffix == ".m4a":
                    command += ["-c:a", "copy"]
                else:
                    command += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
            command += [
                "-filter_threads",
                "1",
                "-vf",
                "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                str(crf),
                "-g",
                str(self.fps * 2),
                "-t",
                str((stop - start) / self.fps),
                "-movflags",
                "+faststart",
                str(stage),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
                try:
                    with proc.stdin as pipe:
                        for i in range(start, stop):
                            pipe.write(memoryview(self.at(i / self.fps)))
                            if (i - start) % self.fps == 0:
                                print(f"Rendering frame {i + 1} of {stop}", flush=True)
                except BrokenPipeError as exc:
                    raise RuntimeError(
                        "FFmpeg stopped. Check the encoder log above."
                    ) from exc
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, command)
            stage.replace(target)
        return target
