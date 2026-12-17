"""Use the Waterline writer for a completely separate, procedural composition."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from composition import Composition


def rings(t, width, height):
    """Each circle starts when the previous one is halfway across the image."""
    y, x = np.ogrid[:height, :width]
    r = np.hypot(x - width / 2, y - height / 2) / height
    phase = (r * 2 - t / 2) % 1.0
    ripple = np.exp(-(((phase - 0.5) / 0.056) ** 2))
    pool = np.array([77, 56, 8]) + ripple[:, :, None] * np.array([111, 131, 52])
    image = pool.astype(np.uint8)
    cv.circle(
        image,
        (width // 2, height // 2),
        height // 10,
        (44, 118, 255),
        height // 25,
        cv.LINE_AA,
    )
    return image


if __name__ == "__main__":
    # Two seconds at 24 fps. Neither the native effects nor the film assets are used.
    clip = Composition(rings, width=640, height=360, fps=24, frames=48)
    print(clip.write("build/rings.mp4"))
