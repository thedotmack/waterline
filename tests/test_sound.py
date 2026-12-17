"""A full-length render must include the AAC priming packet."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from composition import Composition
from waterline import MIX


def audio_digest(path):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:a",
            "-c",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ]
    )


class SoundTests(unittest.TestCase):
    def test_original_audio_preserved(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "master.mp4"
            comp = Composition(
                lambda t, w, h: np.zeros((h, w, 3), np.uint8), 32, 18, 2, 40
            )
            comp.write(target, audio=MIX)
            self.assertEqual(audio_digest(target), audio_digest(MIX))
