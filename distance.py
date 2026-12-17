"""High-altitude pool surface. Fine detail from the crowd to the width of the peninsula."""

from functools import lru_cache

import cv2 as cv
import numpy as np


@lru_cache(1)
def strata():
    r = np.random.default_rng(654)
    # Project 16 samples per final city pixel to keep tiny bathers and highlights in focus.
    h, w = 1064, 8336

    def waves(x, y):
        return cv.resize(
            r.normal(0, 1, (y, x)).astype("f"), (w, h), interpolation=cv.INTER_CUBIC
        )

    a = r.random((h, w), dtype="f")
    cloud = waves(140, 19)
    density = np.clip(0.080 + cloud * 0.017 + waves(640, 86) * 0.017, 0.026, 0.162)
    actors = a < density
    fine = np.zeros((h, w, 3), np.float32)
    dye = np.float32(
        [
            [19, 43, 120],
            [-43, -56, -10],
            [-83, -103, -23],
            [-60, -89, -30],
            [10, 24, 90],
            [89, 80, 138],
            [-61, -58, 35],
            [-33, -37, 128],
            [-47, -73, -13],
            [-18, -28, -11],
            [-78, -80, -22],
            [30, 31, 45],
            [-70, -94, -9],
        ]
    )
    fine[actors] = dye[r.integers(len(dye), size=int(actors.sum()))]
    # Convolve highlights and shadows across the waterline.
    wet = cv.GaussianBlur(fine, (5, 5), 0.58) * 2.54 + 0.65 * fine
    wet -= wet.mean(axis=(0, 1))
    sun = np.clip(11.0 * waves(1200, 430) + 7.0 * cloud + 5 * waves(41, 8), -40, 55)
    sun += (a > 0.994) * 139.0
    wet += sun[:, :, None]
    wet = np.uint8(np.clip(wet + 127.5, 0, 255))
    levels = [wet]
    for i in range(3):
        levels.append(
            cv.resize(levels[-1], None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        )
    return levels


def detail(affine, ang, w, h, wx, wy, ww):
    """Blend adjacent resolutions as the view crosses between texture levels."""
    a = strata()
    fov = ww * 16 / w
    ix = max(0, min(2.99, np.log2(fov) + 0.3))

    def sample(j):
        u = (wx - 548) * 16
        v = (wy - 624.28) * 16
        return affine(
            a[j],
            a[j].shape[1] * 0.5 - 0.5 + u / (2**j),
            a[j].shape[0] * 0.5 - 0.5 + v / (2**j),
            ww * 16 / (2**j),
            w,
            h,
            ang,
        )

    level = int(ix)
    s = ix - level
    return cv.addWeighted(sample(level), 1.0 - s, sample(level + 1), s, 0)
