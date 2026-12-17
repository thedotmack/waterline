"""Staged pool shot, local time t. Frames returned at original 1672x941, BGR."""

import ctypes as ct
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

P = Path(__file__).resolve().parent


def _native():
    so, cc = P / "waves.so", P / "waves.cpp"
    if not so.is_file() or cc.stat().st_mtime > so.stat().st_mtime:
        tmp = P / f"waves.{os.getpid()}.so"
        subprocess.check_call(
            [
                "g++",
                "-std=c++17",
                "-march=native",
                "-fPIC",
                "-shared",
                "-O3",
                "-ffast-math",
                str(cc),
                "-o",
                str(tmp),
            ]
        )
        os.replace(tmp, so)
    f = ct.CDLL(str(so)).render
    f.restype = None
    f.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_float]
    return f


def _mask(a):
    """Stack the wetness, distance from a dry surface and sunlight masks for C++."""
    h, w = a.shape[:2]
    dry = np.zeros((h, w), np.uint8)

    def poly(coords, i=255):
        cv.fillPoly(dry, [np.int32(coords).reshape(-1, 2)], i)

    # fmt: off
    poly([
        593, 400,  599, 360,  608, 324,  629, 277,  649, 247,  685, 213,
        728, 186,  754, 169,  803, 154,  843, 150,  863, 139,  890, 156,
        927, 167,  965, 185,  995, 206,  1024, 235,  1052, 273,  1076, 324,
        1091, 379,  1094, 422,  1087, 477,  1069, 533,  1037, 591,  998, 637,
        967, 665,  950, 681,  942, 702,  917, 725,  891, 713,  884, 697,
        823, 698,  765, 690,  762, 714,  708, 714,  700, 694,  701, 653,
        661, 616,  634, 573,  608, 522,  596, 462,
    ])
    poly([
        704, 696,  706, 736,  717, 761,  720, 811,  711, 847,  723, 874,
        762, 876,  764, 845,  751, 797,  756, 753,  771, 723,  764, 695,
    ],128)
    poly([
        875, 694,  867, 741,  850, 775,  829, 840,  841, 871,  874, 868,
        887, 820,  894, 790,  919, 774,  947, 724,  949, 696,
    ],134)
    poly([
        230, 0,  320, 0,  325, 65,  350, 63,  386, 39,  440, 20,
        447, 0,  487, 0,  490, 43,  438, 73,  411, 85,  393, 150,
        356, 181,  304, 201,  239, 185,  165, 173,  170, 129,  196, 89,
        184, 67,  216, 47,  241, 57,  232, 85,  203, 120,  196, 146,
        230, 113,  277, 91,  267, 78,  237, 46,
    ])
    poly([
        274, 187,  417, 119,  450, 188,  414, 237,  321, 291,
    ],147)
    poly([
        1403, 165,  1355, 129,  1315, 173,  1322, 133,  1355, 90,  1398, 69,
        1431, 89,  1450, 67,  1455, 38,  1477, 9,  1514, 1,  1546, 29,
        1548, 67,  1540, 108,  1554, 150,  1508, 200,  1451, 210,
    ])
    poly([
        1290, 184,  1353, 127,  1414, 167,  1482, 225,  1435, 269,  1297, 222,
    ],117)
    poly([
        0, 552,  43, 520,  114, 511,  173, 517,  227, 549,  247, 597,
        215, 664,  169, 685,  167, 647,  120, 662,  80, 680,  11, 694,
        0, 665,
    ])
    poly([
        0, 683,  48, 666,  60, 715,  103, 671,  164, 649,  222, 654,
        182, 733,  118, 841,  70, 892,  2, 930,  0, 859,  64, 809,
        0, 765,
    ],135)
    poly([
        1672, 636,  1625, 647,  1599, 686,  1595, 722,  1546, 722,  1497, 739,
        1469, 764,  1447, 744,  1468, 713,  1534, 687,  1523, 674,  1470, 689,
        1433, 720,  1417, 774,  1435, 806,  1494, 813,  1539, 858,  1672, 889,
    ])
    poly([
        300, 941,  347, 899,  351, 881,  392, 860,  422, 885,  436, 915,
        552, 931,  572, 941,
    ])
    # fmt: on
    cv.ellipse(dry, (1520, 444), (175, 143), 36, 0, 360, 246, -1)
    cv.ellipse(dry, (1527, 439), (65, 50), 35, 0, 360, 0, -1)
    dry = cv.dilate(dry, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    depth = cv.distanceTransform(np.uint8(dry < 219), cv.DIST_L2, 5)
    depth = np.uint8(np.clip((depth - 6) * 2.82, 0, 255))
    wet = 255 - cv.GaussianBlur(dry, (0, 0), 3.1)
    y, x = np.ogrid[:h, :w]
    glint = (
        0.98 * np.exp(-(((x - 80) / 365) ** 2) - ((y - 255) / 627) ** 2)
        + 0.13
        + 0.4 * np.exp(-(((x - 1530) / 185) ** 2) - ((y - 505) / 227) ** 2)
    )
    return np.stack([wet, depth, np.uint8(np.clip(glint * 255, 0, 255))])


def _keys(src):
    events = np.asarray(
        json.loads((P.parent / "foley/foley.json").read_text())["events"]["key_downs"]
    )
    fingers = np.asarray(
        [
            [804, 515],
            [816, 517],
            [825, 517],
            [834, 509],
            [860, 509],
            [865, 518],
            [876, 521],
            [892, 518],
        ]
    )
    # Give each key-down event a finger, wrapping if new taps are added.
    seq = np.resize(
        [3, 5, 2, 5, 6, 1, 3, 6, 4, 5, 2, 5, 1, 6, 7, 3, 4, 3, 2, 5, 6], len(events)
    )
    # Separate hand mattes with an underlying keyboard plate for tiny articulated lifts.
    y, x = np.mgrid[390:548, 697:984].astype("f")
    masks = []

    def poly(pts):
        out = np.zeros(x.shape, np.uint8)
        cv.fillPoly(out, [np.int32(pts).reshape(-1, 2) - [697, 390]], 255)
        masks.append(cv.GaussianBlur(out, (0, 0), 0.82).astype("f") / 255)

    # fmt: off
    poly([
        673, 385,  701, 359,  746, 415,  773, 437,  818, 460,  837, 485,
        836, 489,  832, 489,  839, 502,  836, 509,  831, 508,  828, 517,
        820, 514,  816, 519,  809, 514,  805, 517,  799, 513,  775, 478,
        738, 447,  702, 424,
    ])
    poly([
        991, 358,  1020, 395,  999, 423,  973, 441,  939, 455,  923, 474,
        899, 513,  893, 519,  890, 519,  889, 514,  880, 522,  873, 522,
        872, 517,  865, 519,  863, 511,  858, 509,  860, 501,  865, 491,
        860, 487,  878, 464,  917, 444,
    ])
    # fmt: on
    plate = src[390:548, 697:984].copy()
    kb = cv.inpaint(
        plate,
        cv.dilate(np.uint8((masks[0] + masks[1]) > 0.18), np.ones((3, 3), "uint8")),
        3,
        cv.INPAINT_TELEA,
    )
    # Real key texture visible under the moving fingertips
    for i in range(2):
        ys, xs = np.where((masks[i] > 0.15) & (y > 506) & (y < 525))
        kb[ys, xs] = np.uint8(0.8 * plate[ys + 20, xs])
    joints = []
    for i, (x0, y0) in enumerate(fingers):
        dx = x - x0
        dy = y - y0
        r = (dx + (0.58 if i > 3 else -0.50) * dy) / 7.35
        joints.append(np.exp(-r * r - (dy / 24) ** 2))
    return events, seq, x, y, masks, plate, kb, np.stack(joints)


def _typing(image, t, props):
    """Displace each finger around a key-down event and composite the hand mattes."""
    events, seq, x, y, masks, plate, kb, joints = props
    a = kb.astype("f")
    ts = t - events
    pulse = np.exp(-((ts / 0.044) ** 2)) - 0.64 * np.exp(-(((ts + 0.054) / 0.046) ** 2))
    spring = np.exp(-((ts / 0.074) ** 2))
    for i in range(2):
        inds = seq // 4 == i
        lift = np.bincount(seq[inds], pulse[inds], minlength=8).astype("f")
        dy = np.einsum("ijk,i->jk", joints, lift, optimize=False)
        amp = spring[inds].sum()
        soft = np.clip((y - 406) / 60, 0, 1)
        offset = np.sin(6.2 * t + i * 0.39) * 1.45 + np.sin(10.1 * t + i) * 0.50
        uv = x - soft * offset - dy * (1.07 if i == 0 else -1.07)
        vv = y - soft * (0.88 * amp + np.sin(7.6 * t + 4 * i) * 0.90) - 2.93 * dy
        uv, vv = uv.astype("f") - 697, vv.astype("f") - 390
        A = cv.remap(masks[i], uv, vv, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        layer = cv.remap(plate, uv, vv, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        a += A[:, :, None] * (layer - a)
    w = np.maximum(masks[0], masks[1])
    w = np.clip((y - 409) / 17, 0, 1) * np.minimum(
        1, cv.dilate(w, np.ones((11, 11), np.uint8)) * 2
    )
    image[390:548, 697:984] = np.clip(
        plate + w[:, :, None] * (a - plate), 0, 255
    ).astype("uint8")


@lru_cache(None)
def _init():
    a = cv.imread(str(P.parent / "sources/A.png"))
    if a is None or a.shape != (941, 1672, 3):
        raise ValueError("The opening shot requires sources/A.png at 1672×941.")
    fn = _native()
    return a, _mask(a), _keys(a), fn


def near(t):
    """0 to 4.5 s close pool layer before camera transform."""
    a, mask, keys, fn = _init()
    if t <= 0:
        return a.copy()
    frame = a.copy()
    _typing(frame, t, keys)
    result = np.empty_like(a)
    fn(
        frame.ctypes.data,
        mask.ctypes.data,
        result.ctypes.data,
        a.shape[1],
        a.shape[0],
        float(t),
    )
    return result
