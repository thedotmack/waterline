"""One continuous camera path across the float, crowd, shoreline and city layers."""

import math
from functools import lru_cache

import cv2 as cv
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from anchor import anchors
from city.citylight import make_city
from distance import detail
from swim.swim import near as frame_A

# Width ratios between the first photo, the crowd and the aerial image.
S = 5.52
R = 512.0
height = R * S
# (seconds, visible width in multiples of photo A, log-width velocity).
# Interpolating log width keeps the pullback continuous across powers of ten.
knots = [
    (0, 0.799, 0.038),
    (0.9, 0.887, 0.201),
    (1.85, 1.23, 0.49),
    (3.35, 2.86, 0.61),
    (4.45, 5.85, 0.73),
    (5.5, 13.76, 0.95),
    (6.5, 39, 1.16),
    (7.7, 197, 1.54),
    (8.7, 864, 1.30),
    (9.6, 2010, 0.545),
    (10.5, 2580, 0.100),
    (11.8, 2695, 0.011),
    (14, 2743, 0.006),
    (17.5, 2795, 0.0035),
    (20, 2810, 0.0001),
]
fly = CubicHermiteSpline(
    [k[0] for k in knots], np.log([k[1] for k in knots]), [k[2] for k in knots]
)


def ease(u):
    v = min(1.0, max(0.0, u))
    return v * v * (3.0 - 2.0 * v)


def smooth(u, a, b):
    return ease((u - a) / (b - a))


def mix(a, b, alpha):
    if alpha <= 0.0001:
        return a
    if alpha >= 0.9999:
        return b
    return cv.addWeighted(a, 1.0 - alpha, b, alpha, 0.0)


def affine(
    im, x, y, field, w, h, angle=0.0, it=cv.INTER_LINEAR, bd=cv.BORDER_REFLECT_101
):
    """Sample a rotated crop centered at (x, y) with horizontal span field."""
    s = field / w
    c = math.cos(angle) * s
    d = math.sin(angle) * s
    m = np.array(
        [
            [c, -d, x - (w - 1) * c * 0.5 + (h - 1) * d * 0.5],
            [d, c, y - (h - 1) * c * 0.5 - (w - 1) * d * 0.5],
        ],
        np.float64,
    )
    return cv.warpAffine(im, m, (w, h), flags=cv.WARP_INVERSE_MAP | it, borderMode=bd)


def _read(path):
    image = cv.imread(path)
    if image is None:
        raise FileNotFoundError(
            f"Could not read {path}. Check the source images and regenerate the scene caches."
        )
    return image


@lru_cache(4)
def tex(i):
    im = _read(f"cache/ocean{i}.jpg")
    out = [im]
    for k in range(3):
        out.append(
            cv.resize(out[-1], None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        )
    return out


@lru_cache(1)
def street():
    return _read("streets/detail.png")


@lru_cache(1)
def day():
    return _read("sources/C.png")


@lru_cache(1)
def amap():
    y, x = np.indices((941, 1672), dtype=np.float32)
    return x, y


@lru_cache(1)
def water_maps():
    a = _read("sources/B.png")
    m = cv.GaussianBlur(
        ((a[:, :, 1].astype("f") - a[:, :, 2]) > 25).astype("f"), (0, 0), 1.5
    )
    rng = np.random.default_rng(1932)
    shade = cv.resize(
        rng.normal(0, 1, (255, 395)).astype("f"),
        (1672, 941),
        interpolation=cv.INTER_CUBIC,
    )
    dx, dy = amap()
    return a, m, shade, dx.copy(), dy.copy()


def crowd_motion(t):
    a, mask, shade, x, y = water_maps()
    # particle orbits in a shallow pool + caustic light variation
    dx1 = cv.resize(
        np.sin(x[::8, ::8] * 0.022 + y[::8, ::8] * 0.035 + 3.75 * t) * 2.7,
        (1672, 941),
        interpolation=cv.INTER_CUBIC,
    )
    dy1 = cv.resize(
        np.cos(y[::8, ::8] * 0.028 - x[::8, ::8] * 0.012 + 3.07 * t) * 2.65,
        (1672, 941),
        interpolation=cv.INTER_CUBIC,
    )
    dx2 = cv.resize(
        np.sin(x[::4, ::4] * 0.12 - y[::4, ::4] * 0.056 - 6 * t) * 2,
        (1672, 941),
        interpolation=cv.INTER_CUBIC,
    )
    dy2 = cv.resize(
        np.sin(0.124 * y[::4, ::4] + x[::4, ::4] * 0.079 - 6.2 * t) * 1.69,
        (1672, 941),
        interpolation=cv.INTER_CUBIC,
    )
    f = 1.0 - smooth(t, 4, 5.9)
    offx = x + f * (dx1 + dx2 * mask)
    offy = y + f * (dy1 + dy2 * mask)
    if t < 3.84:
        ux, uy = anchors()
        hold = 1 - smooth(t, 1.31, 3.84)
        offx += hold * ux
        offy += hold * uy
    o = cv.remap(a, offx, offy, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
    spec = shade * mask * np.sin((dx1 - dy2) * 1.29)
    hits = np.clip(spec - 1.67, 0, 1) ** 2
    d = (hits * 148 + spec * 8) * f
    o = cv.add(o, cv.cvtColor(d, cv.COLOR_GRAY2BGR), dtype=cv.CV_8U)
    return o


@lru_cache(1)
def amask():
    x, y = amap()
    # central tube and the neighboring swimmers share the same water surface
    c = ((x - 840) / 349) ** 2 + ((y - 480) / 443) ** 2
    clip = np.minimum.reduce([x, 1671 - x, y, 940 - y])
    return clip, c


def masknear(t):
    clip, c = amask()
    cut = smooth(t, 1.02, 1.65)
    a = np.minimum(
        np.clip(clip / (90 + 65 * cut), 0, 1),
        np.clip(1.29 - c * 0.54, 0.0, 1.0) * cut + (1.0 - cut),
    )
    a = np.maximum(a, np.clip((1.20 - c) * 3, 0, 1))
    a = (1.0 - smooth(t, 3.2, 4.38)) * a * a * (3.0 - 2 * a)
    return np.uint8(a * 255)


def depth(t):
    return math.exp(float(fly(t)))


def heading(t):
    return (
        -0.027 * (1 - smooth(t, 0, 2.7))
        + 0.011 * math.sin(t * 1.2) * smooth(t, 0.3, 3.0) * (1 - smooth(t, 3.0, 4.55))
        - 0.035 * smooth(t, 4.7, 7.25) * (1.0 - smooth(t, 7.25, 10.4))
    )


def pos(t):
    """Return (center x, center y, fractional width) in the aerial photograph."""
    z = depth(t) / height
    a = smooth(z, 0.08, 0.82)
    return 548 + 287.5 * a, 624.28 - 154.28 * a, z


def base(t, w, h):
    """Composite one BGR frame at time t in seconds, before camera motion blur."""
    z = depth(t)
    ang = heading(t)
    if t <= 0.98:
        src = frame_A(t)
        return affine(src, 836, 470, z * 1672, w, h, ang, cv.INTER_CUBIC)
    q = z / S
    # Register the float and crowd, then hand off to the procedural crowd.
    if t < 4.97:
        c = crowd_motion(t)
        field = 1672 * q
        if t < 4.50:
            # smooth matched perspective change between floating man and crowd
            k = smooth(t, 1.4, 4.41)
            bx = 827 + 8.5 * k
            by = 478.0 - 8 * k
            dst = affine(c, bx, by, field, w, h, ang, cv.INTER_CUBIC)
            if t < 4.38:
                im = frame_A(t)
                # integrate across subpixel footprints
                r = 1672 * z / w
                if r > 1.42:
                    im = cv.GaussianBlur(im, (0, 0), r * 0.355)
                a = affine(
                    masknear(t),
                    836 + (bx - 827) * S,
                    470 + (by - 478) * S,
                    z * 1672,
                    w,
                    h,
                    ang,
                    bd=cv.BORDER_CONSTANT,
                )
                a = cv.cvtColor(a, cv.COLOR_GRAY2BGR)
                near = affine(
                    im,
                    836 + (bx - 827) * S,
                    470 + (by - 478) * S,
                    z * 1672,
                    w,
                    h,
                    ang,
                    cv.INTER_CUBIC,
                )
                # Do not change framing or water at first camera transition
                if t < 1.23:
                    light = 1.0 - smooth(t, 0.98, 1.23)
                    edge = affine(
                        np.ones((941, 1672), np.uint8) * 255,
                        836,
                        470,
                        z * 1672,
                        w,
                        h,
                        ang,
                        bd=cv.BORDER_CONSTANT,
                    )
                    a = mix(a, cv.cvtColor(edge, cv.COLOR_GRAY2BGR), light)
                dst = cv.add(
                    cv.multiply(dst, 255 - a, scale=1 / 255),
                    cv.multiply(near, a, scale=1 / 255),
                )
            if q < 0.79:
                return dst
        else:
            dst = affine(c, 835.5, 470, field, w, h, ang, cv.INTER_CUBIC)
        return mix(dst, fieldview(q, t, w, h, ang), smooth(q, 0.77, 0.98))
    if q < 20:
        return fieldview(q, t, w, h, ang)
    # Resolve the pool edge before revealing the day and night aerials.
    wx, wy, ratio = pos(t)
    ww = ratio * 1672
    if t < 10.89:
        city = day()
    else:
        city = make_city(max(0, min(1, (t - 10.89) / 5.55)))
    geo = affine(city, wx, wy, ww, w, h, ang, cv.INTER_CUBIC)
    if q > 160:
        return geo
    local = affine(
        street(),
        (wx - 200 + 0.5) * 8 - 0.5,
        (wy - 500 + 0.5) * 8 - 0.5,
        ww * 8,
        w,
        h,
        ang,
        cv.INTER_CUBIC,
    )
    blend = smooth(q, 49, 144)
    land = mix(local, geo, blend)
    if q > 143:
        return land
    pool_mask = surface(w, h, wx, wy, ww, ang)
    portion = land
    weight = smooth(q, 20, 47) * (1 - smooth(q, 66, 143))
    if q < 73:
        group = fieldview(q, t, w, h, ang)
        amount = smooth(q, 20, 73)
        # far highlights stay small as the waterfront enters the frame
        portion = cv.addWeighted(group, 1 - amount, land, amount, 0.0)
    if weight > 0.0001:
        d = detail(affine, ang, w, h, wx, wy, ww)
        portion = cv.addWeighted(portion, 1, d, weight, -127 * weight)
    return cv.blendLinear(portion, land, pool_mask, 1 - pool_mask)


def surface(w, h, x, y, ww, a):
    dy = (np.arange(h, dtype="f") - (h - 1) * 0.5)[:, None]
    dx = (np.arange(w, dtype="f") - (w - 1) * 0.5)[None, :]
    dist = np.abs(
        (math.cos(a) - 0.0046 * math.sin(a)) * dy * (ww / w)
        + (math.sin(a) + 0.0046 * math.cos(a)) * dx * (ww / w)
        + y
        - (626.05 - (x - 200) * 0.0046)
    )
    return np.clip((29.53 - dist) / 0.51, 0, 1)


def fieldview(q, t, w, h, ang):
    """Blend nested crowd images, then select the texture resolution for each view."""

    def draw(i):
        scale = 4**i
        field = q * 1672 / scale
        a = tex(i)
        fov = field / w
        lv = np.clip(math.log2(fov) + 0.25, 0, 2.998)
        ix = int(lv)

        def sample(j):
            sh, sw = a[j].shape[:2]
            return affine(
                a[j],
                sw * 0.5 - 0.5 + (pos(t)[0] - 548) * 512 / (scale * 2**j),
                sh * 0.5 - 0.5 + (pos(t)[1] - 624.28) * 512 / (scale * 2**j),
                field / 2**j,
                w,
                h,
                ang,
                cv.INTER_LINEAR if fov >= 1 else cv.INTER_CUBIC,
            )

        im = sample(ix)
        if lv > ix + 0.02:
            im = mix(im, sample(ix + 1), lv - ix)
        return im

    i = 0 if q < 3.65 else 1 if q < 14.4 else 2
    op = draw(i)
    if i < 2:
        weight = smooth(q, *[(1.9, 3.65), (7.6, 14.4)][i])
        if weight > 0:
            op = mix(op, draw(i + 1), weight)
    # Water volume and haze: warm deep blue at eye level, more sky reflection at altitude
    trans = smooth(math.log(q), math.log(3.0), math.log(55))
    if trans > 0:
        lut = np.arange(256, dtype="f")[:, None]
        lut = np.clip(
            lut * (1 + 0.06 * trans) + np.float32([43, 43, -14])[None, :] * trans,
            0,
            255,
        ).astype("uint8")
        op = cv.LUT(op, lut[None, :, :])
    return op


def shutter(im, t, fps=30):
    """Average nearby camera transforms over 46% of the frame interval."""
    h, w = im.shape[:2]
    # track translation and scale during exposure for a film shutter
    f = float(fly(t, 1))
    r = f * min(w, 1600) * 0.5 / fps * 0.45
    if r < 0.7:
        return im
    k = 2 if r < 3.0 else 3 if r < 8 else 5 if r < 13 else 8
    x, y, z = pos(t)
    center = (w * 0.5, h * 0.5)
    buf = im.astype("uint16")
    for d in range(1, k + 1):
        for sign in (-1, 1):
            dt = d / (2 * k + 1) * sign * 0.46 / fps
            xn, yn, zn = pos(t + dt)
            nx = center[0] + (xn - x) * w / (1672 * z)
            ny = center[1] + (yn - y) * w / (1672 * z)
            buf += affine(
                im, nx - 0.5, ny - 0.5, w * zn / z, w, h, heading(t + dt) - heading(t)
            )
    return cv.convertScaleAbs(buf, alpha=1 / (2 * k + 1))
