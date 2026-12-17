"""Continuous sunset area-light and block-level light animation. Input and output BGR."""

import ctypes as ct
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

_here = Path(__file__).resolve().parent
_src = _here.parent / "sources"


def _read(filename):
    path = _src / filename
    f = cv.imread(str(path))
    if f is None:
        raise FileNotFoundError(f"Cannot read {path}")
    return f


def _blur(a, r):
    if r < 5:
        return cv.GaussianBlur(a, (0, 0), r)
    h, w = a.shape[:2]
    reduced = cv.resize(
        a, (round(w * 3 / r), round(h * 3 / r)), interpolation=cv.INTER_AREA
    )
    return cv.resize(
        cv.GaussianBlur(reduced, (0, 0), 3), (w, h), interpolation=cv.INTER_LINEAR
    )


def _u(a):
    return np.uint8(np.clip(a + 0.5, 0, 255))


def _unit(a):
    return np.clip(a, 0, 1)


def _smooth(a):
    return (3 - 2 * a) * a * a


def _sat(a):
    return _smooth(_unit(a))


def _load_render():
    here = _here / "illum.so"
    cc = _here / "illum.cpp"
    if not here.is_file() or here.stat().st_mtime < cc.stat().st_mtime:
        import os

        tmp = _here / f"illum.{os.getpid()}.so"
        subprocess.run(
            [
                "g++",
                "-std=c++14",
                "-shared",
                "-fPIC",
                "-O3",
                "-ffast-math",
                "-march=native",
                str(cc),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        os.replace(tmp, here)
    func = ct.CDLL(str(here)).draw
    func.restype = None
    func.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_float]
    return func


@lru_cache(None)
def _prepare():
    """Precompute the lighting stages and the time each part of the city switches on."""
    fn = _load_render()
    day = _read("C.png")
    night = _read("D.png")
    h, w = day.shape[:2]
    if (h, w) != (941, 1672) or night.shape[:2] not in [(941, 1671), (941, 1672)]:
        raise ValueError(
            "The city maps require C at 1672×941 and D at 1671×941 or 1672×941."
        )
    # Measured common structure across late and early frames has a 1 px displacement to the left.
    night = cv.copyMakeBorder(night, 0, 0, w - night.shape[1], 0, cv.BORDER_REPLICATE)
    g = cv.cvtColor(day, cv.COLOR_BGR2GRAY).astype("f")
    m = cv.cvtColor(night, cv.COLOR_BGR2GRAY).astype("f")
    x, y = np.meshgrid(np.arange(w, dtype="f") / w, np.arange(h, dtype="f") / h)
    rng = np.random.default_rng(193860)

    def noise(sh, mode=cv.INTER_CUBIC):
        return cv.resize(
            rng.standard_normal(sh).astype("f"), (w, h), interpolation=mode
        )

    high = noise((6, 12))
    horizon = (
        (x - 0.55) * 0.168 + 0.04 * (0.44 - y) + 0.012 * high + 0.006 * noise((13, 25))
    )
    # The pool center (x=.3) is the subtle origin of the switch-on wave.
    radial = np.hypot(x - 0.30, (y - 0.663) * 0.563)
    jitter = np.clip(
        noise((32, 57)) * 0.015
        + noise((65, 90), cv.INTER_NEAREST) * 0.012
        + noise((135, 220), cv.INTER_NEAREST) * 0.012,
        -0.068,
        0.068,
    )
    trigger = 0.491 + 0.50 * radial + 0.022 * high + jitter
    # Programmable circuits in the skyscrapers turn on slightly earlier, west coast streetlights later.
    trigger -= np.exp(-((x - 0.743) ** 2 * 89 + (y - 0.252) ** 2 * 39)) * 0.033
    trigger += 0.048 * _sat((0.185 - x) * 14)
    trigger = np.clip(trigger, 0.429, 0.897)
    # Separate the lamps and light spill from neutral building textures.
    r = night[:, :, 2]
    light = _sat((m - 38) / 97)
    light = np.maximum(light, 0.9 * _sat((r.astype("f") - 70) / 103))
    light = np.maximum(light, 0.40 * _blur(light, 1.6))
    glow = np.maximum(night.astype("f") - 33, 0) * light[:, :, None]
    halation = _u(
        1.9 * _blur(glow, 1.4) + 1.5 * _blur(glow, 5.5) + 1.4 * _blur(glow, 23.0)
    )
    del glow
    # Shaded ambient and raking sun components keyed by local brightness and color.
    d = day.astype("f")
    sea = _sat((d[:, :, 0] - d[:, :, 2] - 14) / 48)
    face = _sat((g - 46) / 150)
    sky = 0.65 * sea + 0.35 * (1 - face)
    sun = _u(
        cv.merge(
            [
                d[:, :, 0] * (0.57 + 0.37 * sky) + 6 + 6 * sky,
                d[:, :, 1] * (0.837 + 0.071 * sky) + 1 + 3 * sky,
                d[:, :, 2] * (1.12 - 0.18 * sky) + 10 + 16 * face,
            ]
        )
    )
    twilight = _u(
        cv.merge(
            [
                d[:, :, 0] * 0.54 + 20 + 0.07 * g,
                d[:, :, 1] * 0.375 + 8 + 0.024 * g,
                d[:, :, 2] * 0.335 + 5,
            ]
        )
    )
    # Shadow reaches out from edges of existing occluders. High-frequency textures stay registered.
    sunward = _blur(g, 1)
    occlusion = np.ones_like(g) * 2.0
    yy, xx = np.indices(g.shape, dtype="f")
    for dist in [1, 2, 4, 6, 8, 11, 15, 19]:
        v = cv.remap(
            sunward,
            xx - dist,
            yy + dist * 0.58,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        weight = _sat((sunward - v - 12) / 36) * (1 - sea)
        occlusion = np.minimum(occlusion, 0.11 + dist * 0.038 + (1 - weight) * 1.4)
    glint = _sat((g - 110) / 94) * (0.04 + 0.128 * np.exp(-x * 4)) + 0.28 * _sat(
        (g - 75) / 130
    ) * sea * np.exp(-x * 6)
    return (
        fn,
        np.ascontiguousarray(np.stack([day, sun, twilight, night])),
        np.ascontiguousarray(halation),
        np.ascontiguousarray(
            np.stack([horizon, trigger, light, occlusion, glint]), dtype="f"
        ),
    )


def make_city(progress: float) -> np.ndarray:
    """Frame at normalized time 0..1, uint8 BGR, shape (941,1672,3)."""
    fn, stages, glow, fields = _prepare()
    if progress <= 0.0:
        return stages[0].copy()
    if progress >= 1.0:
        return stages[-1].copy()
    out = np.empty_like(stages[0])
    fn(
        stages.ctypes.data,
        glow.ctypes.data,
        fields.ctypes.data,
        out.ctypes.data,
        out.shape[0] * out.shape[1],
        float(progress),
    )
    return out
