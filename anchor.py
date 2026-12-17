"""Register the opening photograph to the first wide view of the pool."""

from functools import lru_cache

import cv2 as cv
import numpy as np
from scipy.interpolate import RBFInterpolator


@lru_cache(1)
def anchors():
    """Return the smooth inverse offsets for sampling the crowd photograph."""
    # Each row maps a landmark (x, y) in A to its location (x, y) in B.
    a = np.array(
        [
            [282, 32, 666, 374],
            [336, 130, 679, 394],
            [469, 15, 710, 351],
            [113, 607, 628, 507],
            [182, 576, 643, 496],
            [58, 766, 620, 535],
            [386, 903, 699, 578],
            [1500, 45, 988, 374],
            [1441, 131, 970, 396],
            [1522, 445, 931, 474],
            [1642, 713, 1006, 523],
            [1494, 763, 980, 541],
            [848, 397, 827, 470],
            [876, 178, 832, 432],
            [835, 518, 828, 485],
            [600, 427, 781, 471],
            [1095, 411, 872, 470],
            [823, 840, 827, 554],
            [898, 680, 848, 513],
        ],
        float,
    )
    centers = (a[:, :2] - [836, 470]) / 5.52 + [827, 478]
    delta = a[:, 2:] - centers
    # Anchor distant pixels so local corrections fade away outside the close shot.
    guard = np.array(
        [
            (x, y)
            for x in range(340, 1380, 110)
            for y in range(180, 820, 75)
            if abs(x - 827) > 315 or abs(y - 478) > 220
        ]
    )
    p = np.r_[centers, guard]
    v = np.r_[delta, np.zeros_like(guard)]
    rb = RBFInterpolator(p, v, smoothing=445.0)
    u = np.arange(418) * 4 + 1.5
    w = np.arange(236) * 941 / 236 + (941 / 236 - 1) * 0.5
    b = (
        rb(np.stack(np.meshgrid(u, w), 2).reshape(-1, 2))
        .astype("f")
        .reshape(236, 418, 2)
    )
    # Rigid zones prevent stretching of small figures and of the blue float.
    x, y = np.meshgrid(u, w)
    for j, r in [(0, 29), (3, 25), (6, 24), (7, 25), (9, 29), (10, 22)]:
        dx = x - centers[j, 0]
        dy = y - centers[j, 1]
        a = np.clip((r * 1.84 - np.hypot(dx, dy)) / (1.18 * r), 0, 1)
        a = (a * a * (3.0 - 2.0 * a))[:, :, None]
        b += (delta[j] - b) * a * 0.93
    return tuple(
        cv.resize(b[:, :, i], (1672, 941), interpolation=cv.INTER_CUBIC)
        for i in range(2)
    )
