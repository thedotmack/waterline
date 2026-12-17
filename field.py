"""Multi-resolution world-space crowd and pool floor for a high-speed vertical camera."""

import os
import time
from pathlib import Path

import cv2 as cv
import numpy as np

# actors in the key frame: optical centres, radii & height above the surface
bounds = [
    (315, 182, 59, 75),
    (392, 303, 60, 69),
    (556, 228, 57, 67),
    (669, 117, 48, 57),
    (217, 472, 63, 66),
    (445, 545, 53, 62),
    (1130, 585, 52, 48),
    (1197, 689, 59, 65),
    (1268, 401, 49, 51),
    (1373, 526, 74, 65),
    (1434, 742, 61, 66),
    (1563, 354, 56, 56),
    (1321, 145, 66, 67),
    (1202, 893, 53, 56),
    (164, 102, 39, 40),
    (202, 175, 41, 33),
    (220, 273, 43, 40),
    (293, 309, 31, 36),
    (196, 381, 50, 38),
    (268, 407, 36, 40),
    (352, 385, 32, 43),
    (491, 433, 44, 53),
    (517, 309, 35, 35),
    (607, 167, 35, 40),
    (636, 524, 33, 44),
    (676, 384, 58, 48),
    (854, 647, 42, 33),
    (706, 598, 44, 41),
    (1001, 548, 45, 44),
    (1088, 298, 44, 40),
    (1013, 352, 30, 42),
    (931, 299, 50, 40),
    (971, 387, 44, 45),
    (1240, 534, 33, 35),
    (1251, 486, 39, 30),
    (1088, 619, 30, 35),
    (1474, 618, 32, 33),
    (1552, 478, 28, 32),
    (1630, 192, 47, 37),
    (1447, 104, 30, 34),
    (1219, 166, 30, 29),
    (1302, 285, 52, 45),
    (1046, 64, 51, 36),
    (1165, 60, 40, 36),
    (369, 647, 41, 40),
    (460, 856, 52, 58),
    (537, 730, 42, 43),
    (1074, 711, 30, 35),
    (1460, 446, 56, 39),
    (862, 224, 42, 37),
    (837, 232, 50, 38),
    (692, 171, 39, 33),
    (1150, 477, 62, 36),
    (1136, 217, 78, 50),
    (517, 676, 56, 32),
    (566, 619, 74, 39),
    (952, 809, 80, 46),
]
# Construct a reusable refraction field from clear-water microtiles.
seeds = [
    (775, 373),
    (876, 389),
    (745, 491),
    (645, 595),
    (845, 563),
    (744, 675),
    (548, 380),
    (1045, 486),
    (495, 536),
    (764, 141),
    (514, 155),
    (1236, 286),
    (1029, 261),
    (898, 532),
    (735, 295),
    (272, 321),
    (475, 349),
    (396, 415),
]


def sm(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


def water(plate, rng):
    """Feather rotated patches of empty water into one background tile."""
    atlas = np.zeros((870, 870, 3), "f")
    for y in range(0, 800, 26):
        for x in range(0, 800, 26):
            X, Y = seeds[rng.integers(len(seeds))]
            t = plate[Y - 22 : Y + 22, X - 22 : X + 22].astype("f")
            t = np.rot90(t, rng.integers(4))
            m = (t[:, :, 2].astype("f") - t[:, :, 1]) > -3
            t[m] = [107, 91, 17]
            m = np.minimum(np.arange(44) / 18, 1)
            m = np.minimum(m[:, None], m[None, :])[..., None]
            a = atlas[y : y + 44, x : x + 44]
            a[:] = a + (t - a) * m
    return np.uint8(atlas[80:720, 80:720])


def get_actor(a, d, i, plate, rng):
    """Return one randomized swimmer as premultiplied BGR and inverse alpha."""
    X, Y, rx, ry = a
    s = 2 * max(rx, ry) + 14
    P = cv.getRectSubPix(plate, (s, s), (X, Y))
    u, v = np.mgrid[:s, :s].astype("f") - s / 2
    r = np.sqrt((u / (ry + 3)) ** 2 + (v / (rx + 3)) ** 2)
    mask = sm((1.07 - r) / 0.26)
    # Do not import the exact same color patches of pool with every actor.
    base = sm((P[:, :, 2].astype("f") - P[:, :, 1] + 35) / 27)
    if i >= 14:
        mask *= np.maximum(0.73, cv.GaussianBlur(base, (17, 17), 3))
    j = np.zeros((s, s, 4), np.float32)
    j[:, :, :3] = P
    angle = rng.uniform(-40, 40)
    mat = cv.getRotationMatrix2D((s / 2, s / 2), angle, 1.0)
    if rng.random() < 0.45:
        mat[0, 0] *= -1
        mat[0, 2] += s * -mat[0, 0]
    j[:, :, 3] = mask
    j = cv.warpAffine(j, mat, (s, s))
    # Vary tube and clothing dye. Leave skin natural.
    if i < 14 and rng.random() < 0.75:
        tint = np.array(
            [
                [175, 155, 49],
                [25, 95, 249],
                [56, 50, 166],
                [45, 201, 229],
                [145, 178, 188],
                [155, 92, 42],
                [64, 57, 35],
            ],
            "f",
        )[rng.integers(7)]
        rim = sm((r - 0.61) / 0.13) * 0.7
        lum = cv.cvtColor(j[:, :, :3], cv.COLOR_BGR2GRAY)
        j[:, :, :3] += rim[:, :, None] * ((tint * lum[:, :, None] / 140) - j[:, :, :3])
    n = max(3, round(s / d * rng.uniform(0.85, 1.15)))
    j = cv.resize(j, (n, n), interpolation=cv.INTER_AREA)
    alpha = j[:, :, 3:4]
    return j[:, :, :3] * alpha, 1.0 - alpha


def splat(d, W, H, water0, plate, rng):
    base = cv.resize(water0, (max(15, int(640 / d)),) * 2, interpolation=cv.INTER_AREA)
    im = cv.copyMakeBorder(
        base, 0, H - base.shape[0], 0, W - base.shape[1], cv.BORDER_REFLECT
    ).astype("f")
    sprites = [
        get_actor(a, d, i, plate, rng) for _ in range(4) for i, a in enumerate(bounds)
    ]
    cells = 112 / d
    nx = int((W - 8) / cells)
    ny = int((H - 8) / cells)
    y, x = np.mgrid[0:ny, 0:nx].astype("f")
    for axis in [x, y]:
        axis += 0.5 + rng.uniform(-0.43, 0.43, (ny, nx)).astype("f")
        axis += cv.resize(
            rng.normal(0, 0.58, (max(3, ny // 5), nx // 6)).astype("f"),
            (nx, ny),
            interpolation=cv.INTER_CUBIC,
        )
    pos = np.int32(np.stack((x.ravel(), y.ravel()), 1) * cells)
    choice = rng.integers(len(sprites), size=len(pos))
    for (x, y), key in zip(pos, choice):
        a, m = sprites[key]
        h, w = a.shape[:2]
        lx = x - w // 2
        ly = y - h // 2
        if lx < 0 or ly < 0 or lx + w >= W or ly + h >= H:
            continue
        p = im[ly : ly + h, lx : lx + w]
        p *= m
        p += a
    for step, lev in [(1250, 0.072), (430, 0.054), (112, 0.031)]:
        cloud = cv.resize(
            rng.normal(
                0, lev, (max(3, round(H * d / step)), max(3, round(W * d / step)))
            ).astype("f"),
            (W, H),
            interpolation=cv.INTER_CUBIC,
        )
        im *= np.clip(cloud + 0.997, 0.6, 1.4)[:, :, None]
    return np.uint8(np.clip(im, 0, 255))


def insert(bg, fg, edge):
    """Feather the last view into the center of the next, coarser view."""
    H, W = bg.shape[:2]
    h, w = fg.shape[:2]
    x = (W - w) // 2
    y = (H - h) // 2
    A = bg[y : y + h, x : x + w]
    q, r = np.ogrid[:h, :w]
    dist = np.minimum(np.minimum(q, h - 1 - q), np.minimum(r, w - 1 - r))
    a = sm(dist / edge).astype("f")[:, :, None]
    A[:] = np.clip(np.round(a * fg + (1 - a) * A), 0, 255).astype("uint8")


def precomp():
    """Write three nested crowd textures, preserving the center of each preceding view."""
    cv.setNumThreads(3)
    Path("cache").mkdir(exist_ok=True)
    rng = np.random.default_rng(50093)
    plate = cv.imread("sources/B.png")
    if plate is None or plate.shape != (941, 1672, 3):
        raise ValueError("Building the crowd requires sources/B.png at 1672×941.")
    water0 = water(plate, rng)
    prev = plate
    for i, (d, W, H) in enumerate([(1, 6512, 4050), (4, 6376, 3780), (16, 6192, 2420)]):
        start = time.time()
        im = splat(d, W, H, water0, plate, rng)
        if i > 0:
            prev = cv.resize(
                prev,
                (prev.shape[1] // 4, prev.shape[0] // 4),
                interpolation=cv.INTER_AREA,
            )
        if i == 0:
            y, x = np.ogrid[:H, :W]
            px = x - W / 2
            py = y - H / 2
            glint = np.exp(-(((px + 850 - 0.14 * py) / 407) ** 2)) * np.exp(
                -((py / 1700) ** 2)
            )
            lum = np.clip((im[:, :, 1].astype("f") - 90) * 0.4, 0, 110)
            im = np.clip(im + (glint * (lum + 9))[:, :, None], 0, 255).astype("uint8")
            inds = np.random.default_rng(79).random((H, W), dtype="f") < (0.011 * glint)
            sparkle = cv.dilate(np.uint8(inds) * 255, np.ones((3, 2), np.uint8))
            sparkle = cv.GaussianBlur(sparkle, (7, 7), 1.1)
            im = cv.add(im, cv.cvtColor(sparkle, cv.COLOR_GRAY2BGR))
        insert(im, prev, 115 if i == 0 else 182)
        target = Path("cache") / f"ocean{i}.jpg"
        tmp = target.with_suffix(f".{os.getpid()}.jpg")
        flags = [
            cv.IMWRITE_JPEG_QUALITY,
            98,
            cv.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv.IMWRITE_JPEG_SAMPLING_FACTOR_444,
        ]
        if not cv.imwrite(str(tmp), im, flags):
            raise OSError(f"Could not write {tmp}")
        tmp.replace(target)
        prev = im
        print(f"Built {target} in {time.time() - start:.1f} seconds", flush=True)


if __name__ == "__main__":
    precomp()
