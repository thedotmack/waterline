"""Fade the optional Claude-Mem end title over the night aerial."""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from camera import smooth


@lru_cache(1)
def layers():
    y, x = np.ogrid[:1080, :1920]
    # Preserve the warm lights and cyan pool at the outside edges.
    mask = np.exp(-(((x - 960) / 643) ** 2) - ((y - 531) / 381) ** 2) * 0.69 + 0.135
    scrim = cv.cvtColor(np.uint8(np.clip(255 * mask, 0, 255)), cv.COLOR_GRAY2BGR)
    with np.load(
        Path(__file__).parent / "brand/title-ink.npz", allow_pickle=False
    ) as title:
        return scrim, title["ink"], title["alpha"]


def finish(image, t):
    if t <= 17.04:
        return image
    scrim, ink, alpha = layers()
    shadow = cv.convertScaleAbs(scrim, alpha=smooth(t, 17.04, 17.91))
    matte = alpha.copy()
    for top, bottom, onset in [(0, 540, 17.31), (540, 620, 17.54), (620, 1080, 17.73)]:
        matte[top:bottom] = cv.convertScaleAbs(
            matte[top:bottom], alpha=smooth(t, onset, onset + 0.53)
        )
    matte = cv.cvtColor(matte, cv.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    if (w, h) != (1920, 1080):
        ink, matte, shadow = (
            cv.resize(x, (w, h), interpolation=cv.INTER_AREA)
            for x in (ink, matte, shadow)
        )
    base = cv.multiply(image, 255 - shadow, scale=1 / 255)
    return cv.add(
        cv.multiply(base, 255 - matte, scale=1 / 255),
        cv.multiply(ink, matte, scale=1 / 255),
    )
