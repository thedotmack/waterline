"""Regression checks for time, projection, masks, titles and the encoded excerpt."""

import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from camera import depth, pos, smooth
from composition import Composition
from lockup import finish
from swim.swim import _mask
from waterline import MIX, picture


class TimelineTests(unittest.TestCase):
    def test_time_bounds_and_shape(self):
        comp = Composition(
            lambda t, w, h: np.zeros((h, w, 3), np.uint8), 32, 18, fps=30, frames=60
        )
        self.assertEqual(comp.at(0).shape, (18, 32, 3))
        comp.at(59 / 30)
        for t in (-0.1, 2.0, float("nan")):
            with self.assertRaises(ValueError):
                comp.at(t)
        with self.assertRaises(ValueError):
            Composition(comp.picture, 33, 18)
        with self.assertRaises(ValueError):
            Composition(lambda t, w, h: np.zeros((h, w, 3))).at(0)

    def test_camera_always_retreats(self):
        widths = [depth(i / 30) for i in range(601)]
        self.assertTrue(np.all(np.diff(widths) > 0))
        self.assertGreater(widths[-1] / widths[0], 3500)
        self.assertAlmostEqual(pos(20)[0], 835.5)
        self.assertEqual([smooth(t, 1, 3) for t in (0, 1, 2, 3, 4)], [0, 0, 0.5, 1, 1])

    def test_laptop_stays_dry(self):
        wet, depth_mask, sun = _mask(cv.imread("sources/A.png"))
        self.assertEqual(wet.shape, (941, 1672))
        self.assertEqual(wet[560, 830], 0)
        self.assertEqual(depth_mask[560, 830], 0)
        self.assertGreater(wet[390, 420], 250)
        self.assertGreater(sun[390, 70], sun[390, 850])

    def test_title_and_native_effects(self):
        im = picture(0.75, 320, 180)
        self.assertGreater(np.mean(cv.absdiff(im, picture(0.85, 320, 180))), 1)
        self.assertIs(finish(im, 16), im)
        self.assertGreater(np.mean(cv.absdiff(im, finish(im, 19))), 5)
        dawn = picture(11, 320, 180, titles=False)
        night = picture(17, 320, 180, titles=False)
        self.assertGreater(dawn.mean(), night.mean() + 10)

    def test_clip_includes_only_requested_frames_and_sound(self):
        times = []

        def shot(t, w, h):
            times.append(t)
            return np.full((h, w, 3), int(t * 80), np.uint8)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "cut.mp4"
            comp = Composition(shot, 64, 36, 12, 36)
            comp.write(path, start=12, stop=18, audio=MIX)
            self.assertEqual(times, [i / 12 for i in range(12, 18)])
            data = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
                )
            )
            tracks = {tr["codec_type"]: tr for tr in data["streams"]}
            self.assertEqual(int(tracks["video"]["nb_frames"]), 6)
            self.assertEqual(tracks["audio"]["codec_name"], "aac")
            for tr in tracks.values():
                self.assertAlmostEqual(float(tr["duration"]), 0.5, delta=0.025)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "null", "-"],
                check=True,
            )

    def test_failed_frame_preserves_previous_render(self):
        def bad_frame(t, w, h):
            raise ValueError("bad frame")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "previous.mp4"
            path.write_bytes(b"untouched")
            with self.assertRaisesRegex(ValueError, "bad frame"):
                Composition(bad_frame, 32, 18).write(path)
            self.assertEqual(path.read_bytes(), b"untouched")


if __name__ == "__main__":
    unittest.main()
