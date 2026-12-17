"""Rebuild the pool decks and the city blocks visible during the fast aerial pullback."""

import os
import random
from pathlib import Path

import cv2 as cv
import numpy as np


def build():
    """Work at eight times the city resolution to keep the deck and street edges crisp."""
    directory = Path(__file__).resolve().parent
    cv.setNumThreads(2)
    R = random.Random(808)
    rg = np.random.default_rng(1912)
    ri = R.randint
    rr = R.random
    ch = R.choice
    city = cv.imread(str(directory.parent / "sources/C.png"))
    if city is None or city.shape != (941, 1672, 3):
        raise ValueError("Street generation requires sources/C.png at 1672×941.")
    S = city[500:740, 200:1050]
    W, H = 6800, 1920

    def resize(x, w=W, h=H, ip=cv.INTER_CUBIC):
        return cv.resize(x, (w, h), interpolation=ip)

    def smooth(t):
        return np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))

    def noise(d, w=W, h=H):
        return resize(rg.standard_normal((h // d, w // d), dtype=np.float32), w, h)

    orig = resize(S).astype("float32")
    # reference rectified for slope of principal streets
    base = cv.warpAffine(
        orig,
        np.float32([[1, 0, 0], [0.0046, 1, 0]]),
        (W, H),
        borderMode=cv.BORDER_REPLICATE,
    )
    luminance = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
    img = base.copy()

    def color(v):
        return (v * 0.89 - 1, v * 0.986, v * 1.08 + 2)

    def rect(x, y, a, b, c):
        if a > 0 and b > 0:
            cv.rectangle(img, (x, y), (x + a - 1, y + b - 1), c, -1)

    def dot(x, y, r, c):
        cv.circle(img, (x, y), r, c, -1)

    def car(x, y, vy=1):
        col = ch([40, 50, 55, 80, 119, 137, 152, 177, 225, 238])
        a, b = (2, 5) if vy else (5, 2)
        rect(x + 1, y + 1, a, b, (26, 26, 23))
        rect(x, y, a, b, color(col))
        if vy:
            rect(x, y + 1, a, 1, color(col * 0.5))
        else:
            rect(x + 1, y, 1, b, color(col * 0.5))

    def tree(x, y, r):
        dot(x + int(1.4 * r), y + int(r * 0.5), r, (33, 39, 26))
        dot(x, y, r, (27, 39, 31))
        v = ri(50, 102)
        for _ in range(ri(6, 14)):
            a = ri(-r, r)
            b = ri(-r, r)
            k = v * (0.86 - a * 0.37 / r) * R.uniform(0.6, 1.3)
            dot(
                x + a * 2 // 3,
                y + b * 2 // 3,
                ri(1, 1 + r // 2),
                (0.48 * k, k, k * 0.87),
            )

    def roof(x, y, w, h):
        cy = max(0, min(H - 1, y + h // 2))
        cx = max(0, min(W - 1, x + w // 2))
        t = luminance[cy, cx]
        v = ri(-49, 45) + 88 + float(t) * 0.52
        v = max(65, min(v, 235))
        tint = R.uniform(0.8, 1.14)
        if rr() < 0.11:
            tint = 0.57
        c = (v * tint * 0.94, v * 0.98, v * 1.1)
        rect(x, y, w, h, c)
        if rr() < 0.48:
            k = ri(2, max(3, w - 3))
            rect(x + k, y, w - k, h, color(v * 0.7))
            rect(x + k - 1, y, 1, h, color(v * 1.24))
        else:
            rect(x + 1, y + 1, w - 2, 1, color(0.63 * v))
            rect(x + 1, y + 1, 1, h - 2, color(0.56 * v))
            rect(x + w - 1, y, 1, h, color(v * 1.29))
        if rr() < 0.44:
            j = ri(2, max(2, w - 5))
            i = ri(1, max(1, h - 4))
            rect(x + j + 1, y + i + 1, 4, 2, color(0.3 * v))
            rect(x + j, y + i, 3, 2, color(1.2 * v))
        if rr() < 0.35:
            j = ri(2, max(2, w - 6))
            i = ri(1, max(1, h - 5))
            rect(x + j + 1, y + i, 4, 3, (67, 60, 48))
        if rr() < 0.66:
            rect(x, y, w, 1, color(1.17 * v))
        rect(x, y + h - 1, w, 1, color(v * 0.52))

    streets = [
        -3,
        12,
        25,
        38,
        52,
        65,
        77,
        91,
        104,
        118,
        134,
        152,
        168,
        183,
        199,
        214,
        225,
        238,
        253,
        267,
        282,
        297,
        313,
        328,
        342,
        357,
        371,
        384,
        398,
        414,
        429,
        444,
        458,
        472,
        486,
        499,
        512,
        526,
        540,
        553,
        567,
        581,
        594,
        609,
        625,
        640,
        656,
        671,
        688,
        703,
        718,
        733,
        747,
        764,
        780,
        797,
        811,
        826,
        840,
        856,
    ]
    X = [k * 8 + 2 for k in streets]
    trees = []
    for a, b in [(69, 91), (158, 187), (187, 217), (217, 247)]:
        y0 = a * 8
        y1 = b * 8
        rect(0, y0, W, y1 - y0, color(100))
        for k in range(len(X) - 1):
            left, right = X[k : k + 2]
            for yc in range(y0 + 8, y1 - 8, 10):
                rect(left, yc, 1, 4, color(159))
            for yc in range(y0 + 8, y1 - 8, 7):
                if rr() < 0.48:
                    car(left + ri(-5, -4), yc)
                if rr() < 0.48:
                    car(left + 5, yc)
            for x in range(left + 8, right - 8, 7):
                if rr() < 0.45:
                    car(x, y0 - 5, 0)
                if rr() < 0.36:
                    car(x, y0 + 5, 0)
                rect(x, y0, 3, 1, color(160))
            x_left = left + 7
            r = right - 6
            ya = y0 + 7
            yb = y1 - 6
            rect(x_left, ya, r - x_left, yb - ya, color(152))
            rect(x_left + 3, ya + 3, r - x_left - 6, yb - ya - 6, (55, 75, 67))
            for _ in range((yb - ya) // 3):
                x = ri(x_left + 4, r - 5)
                y = ri(ya + 2, yb - 4)
                rect(x, y, ri(2, 6), ri(2, 9), color(ri(50, 121)))
            for x, sgn in [(x_left, 1), (r, -1)]:
                y = ya + 3
                x0 = x + sgn * ri(4, 10)
                while y < yb - 10:
                    h = ri(7, 13)
                    if y + h > yb - 8:
                        h = yb - y - 3
                    w = ri(14, 24)
                    xx = x0 + ri(-2, 2)
                    if sgn == -1:
                        xx -= w
                    if rr() < 0.055:
                        trees.append((xx + w // 2, y + h // 2, ri(3, 6)))
                        y += h
                        continue
                    rect(xx + 7, y + 2, w + ri(1, 7), h, (44, 49, 39))
                    rect(xx, y + 1, w + 3, h, (50, 58, 52))
                    roof(xx, y, w, h)
                    if rr() < 0.32:
                        trees.append((x + sgn * ri(0, 3), y + 2, ri(2, 4)))
                    if rr() < 0.72:
                        trees.append(
                            (
                                xx + (w + ri(5, 9) if sgn > 0 else -ri(4, 9)),
                                y + 1,
                                ri(3, 6),
                            )
                        )
                    if rr() < 0.44:
                        p = xx + (w + ri(9, 15) if sgn > 0 else -ri(12, 15))
                        rect(p + 2, y + 2, 7, h - 1, color(49))
                        rect(p, y, 7, h - 1, color(ri(91, 167)))
                    y += h
            if rr() < 0.55:
                for j in range(5):
                    rect(x_left + ri(-6, -4), ya - 10 + j * 2, 3, 1, color(160))
    for p in trees:
        tree(*p)
    # stone sun deck. Intermittent umbrella groups, swimmers, planters and service sheds
    for y0, y1, sgn in [(733, 773, 1), (1244, 1261, -1)]:
        rect(0, y0, 5038, y1 - y0, (150, 190, 209))
        yr = y1 - 1 if sgn == 1 else y0
        line = yr - 3 * sgn
        rect(0, line, 5040, 2, (182, 227, 248))
        for j in range(0, 5038, 27):
            rect(j, y0, 1, y1 - y0, color(151))
        for j in range(0, 5038, 7):
            cy = line - 7 * sgn
            if rr() < 0.45:
                rect(j, cy, 2, 3, (200, 218, 225))
            if rr() < 0.47:
                dot(j + 2, cy + 1, 2, (66, 100, 125))
                c = ch(
                    [
                        (104, 167, 241),
                        (185, 186, 235),
                        (177, 185, 127),
                        (205, 235, 246),
                        (227, 240, 250),
                    ]
                )
                dot(j, cy, 2, c)
                dot(j - 1, cy, 1, (221, 245, 250))
            if rr() < 0.7:
                rect(j + ri(1, 3), cy + ri(-4, 5), 2, 1, (54, 85, 114))
        if sgn == 1:
            for j in range(0, 5020, 23):
                if rr() < 0.46:
                    tree(j, ri(y0 + 1, y0 + 7), ri(4, 7))
                if rr() < 0.16:
                    roof(j, y0 + 4, ri(17, 31), ri(9, 16))
            rect(0, y1, 5030, 5, (67, 78, 29))
    # reunite bands and blend reference frequencies
    img = cv.warpAffine(
        img,
        np.float32([[1, 0, 0], [-0.0046, 1, 0]]),
        (W, H),
        borderMode=cv.BORDER_REPLICATE,
    )
    rows = (
        np.arange(H, dtype="float32")[:, None]
        + np.arange(W, dtype="float32")[None, :] * 0.0046
    )
    cols = np.arange(W, dtype="float32")[None, :]
    z = np.maximum(
        smooth((rows - 530) / 18) * smooth((782 - rows) / 8), smooth((rows - 1236) / 8)
    )
    z *= 1 - 0.63 * smooth((cols - 4940) / 130)
    z *= 0.37 + 0.63 * smooth(
        (cv.GaussianBlur(cv.cvtColor(orig, cv.COLOR_BGR2GRAY), (0, 0), 9) - 52) / 49
    )
    img = cv.GaussianBlur(img, (3, 3), 0.48)

    def low(x):
        return resize(
            cv.GaussianBlur(
                cv.resize(x, (W // 4, H // 4), interpolation=cv.INTER_AREA),
                (0, 0),
                1.45,
            )
        )

    img += 0.78 * (low(orig) - low(img))
    fine = orig - low(orig)
    img += fine * 0.23
    trees = noise(4) * 12 + noise(2) * 6 + noise(6) * 7
    trees = trees - np.roll(trees, 3, axis=1) * 0.68
    off = (
        orig
        + fine * 0.39
        + (
            trees
            * (0.38 + 0.62 * smooth((105 - cv.cvtColor(orig, cv.COLOR_BGR2GRAY)) / 43))
        )[:, :, None]
    )
    img = off + (img - off) * z[:, :, None]
    img += (noise(1) * 5.6 + noise(2) * 3.9)[:, :, None]
    img = img.clip(0, 255).astype("uint8")
    tmp = directory / f"detail.{os.getpid()}.png"
    if not cv.imwrite(str(tmp), img, [cv.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(f"Could not write {tmp}")
    tmp.replace(directory / "detail.png")


if __name__ == "__main__":
    build()
