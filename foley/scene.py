"""One pass of ascending pool ambience. Time in seconds, no sample loops."""

import json
from pathlib import Path

import numpy as np
import scipy.signal as s
from scipy.io import wavfile

r = np.random.default_rng(61217)
u = r.uniform
rate = 48000
sec = 20
n = sec * rate
t = np.arange(n) / rate
tau = 2 * np.pi


def noise(length, lo, hi, order=2):
    a = s.sosfilt(
        s.butter(order, [lo, hi], fs=rate, btype="bandpass", output="sos"),
        r.standard_normal(length),
    )
    return a / np.std(a)


def filt(x, lo, hi, order=2):
    return s.sosfilt(
        s.butter(order, [lo, hi], fs=rate, btype="bandpass", output="sos"), x, axis=0
    )


def envelope(points):
    x, y = np.array(points).T
    v = np.interp(t, x, np.arange(len(x)))
    i = np.minimum(v.astype(int), len(x) - 2)
    f = v - i
    return (y[i] + (y[i + 1] - y[i]) * (3 - 2 * f) * f * f)[:, None]


def bell(t, c, w):
    return np.exp(-0.5 * ((t - c) / w) ** 2)


def swish(start, end, span=2):
    return envelope([(start, 0), (end, 1)])


def add(x, at, a, p=0.0, delay=True):
    # Pan, subtle interaural delay, no hard starting edges
    for i, pp in enumerate([-p, p]):
        idx = int((at + (max(0, -pp) * 0.00051 if delay else 0)) * rate)
        length = min(n - idx, len(a))
        h = max(0, -idx)
        if h < length:
            x[idx + h : idx + length, i] += a[h:length] * np.sqrt(0.5 + 0.46 * pp)


def stereo(lo, hi, cor=0.30, order=2):
    m = noise(n, lo, hi, order)
    a = np.column_stack([noise(n, lo, hi, order), noise(n, lo, hi, order)])
    return a * np.sqrt(1 - cor) + m[:, None] * np.sqrt(cor)


def modulation(speed, strength):
    a = s.sosfilt(
        s.butter(2, speed, fs=rate, output="sos"), r.standard_normal(n + rate)
    )[rate:]
    return (1 + strength * np.tanh(a / np.std(a)))[:, None]


def diffuse(x, amount, rt, lag, cut):
    out = np.zeros_like(x)
    for k in range(2):
        h = np.arange(int(rt * rate)) / rate
        refl = (
            noise(len(h), 170, cut)
            * np.exp(-6.9 * h / rt)
            * np.minimum(1, h / 0.017) ** 2
        )
        refl[: int(lag * rate)] = 0
        refl *= amount / np.sqrt(np.sum(refl * refl))
        out[:, k] = s.fftconvolve(x.mean(axis=1), refl)[:n]
    return out


def scale_rms(x, a, b, target):
    return x * (
        10 ** (target / 20) / np.sqrt(np.mean(x[int(a * rate) : int(b * rate)] ** 2))
    )


def base():
    return np.zeros((n, 2))


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-10))


def info(label, x):
    print(
        label,
        "peak",
        round(db(abs(x).max()), 1),
        "seconds",
        np.round(db(np.sqrt(np.mean(x.reshape(sec, rate, 2) ** 2, axis=(1, 2)))), 1),
    )


pool = base()
# Ripples undulating from swimmer to swimmer
for j, (lo, hi, gain) in enumerate(
    [(130, 550, 0.20), (470, 1600, 0.19), (1300, 7800, 0.11), (4100, 7600, 0.034)]
):
    pool += (
        stereo(lo, hi, 0.15, 2)
        * modulation(u(2, 4), 0.49)
        * modulation(u(12, 29), 0.32)
        * gain
    )
near = base()
bubbles = base()


def surface_hit(at, pan, size, amt):
    span = 1.2 * size
    q = np.arange(int(rate * span)) / rate
    # A natural impact, then wake of lapping water and spray
    core = noise(len(q), 75 / size, 380 / size) * 1.53 + noise(
        len(q), 150 / size, 1260 / size
    )
    edge = (
        noise(len(q), 840 / size, 3300 / size) * 0.45
        + noise(len(q), 2600 / size, min(17000, 7000 / size)) * 0.26
    )
    onset = 1 - np.exp(-q / u(0.002, 0.015))
    hit = onset * np.exp(-q / (u(0.033, 0.071) * size))
    tail = (q / (0.11 * size)) ** 0.83 * np.exp(-q / (0.151 * size))
    splash = (
        core * hit
        + (core * 0.51 + edge * 0.95)
        * tail
        * (0.68 + 0.32 * np.tanh(noise(len(q), 15, 65)))
    ) * amt
    add(near, at, splash, pan)
    # Minnaert-type bubble groups. Frequency spreads as wake breaks up
    for _ in range(int(65 + 180 * amt)):
        z = r.exponential(0.114) * size
        if r.random() < 0.20:
            z += 0.14 * size
        f = min(10700, np.exp(u(np.log(340), np.log(4700))) / size * (1 + min(1.1, z)))
        decay = u(3.5, 11.5) / f + 0.00045
        k = np.arange(int(5.6 * decay * rate)) / rate
        v = k / decay
        ph = tau * f * (k + u(0.012, 0.067) * k * v) + u(-0.6, 0.6)
        level = (
            u(0.3, 1.2)
            * r.lognormal(-0.23, 0.39)
            * np.exp(-z * 0.58 / size)
            * (1800 / f) ** 0.25
        )
        a = np.sin(ph) * np.exp(-v) * (1.0 - np.exp(-v * 7))
        add(
            bubbles,
            at + z,
            a * level * amt,
            np.clip(pan + u(-0.055, 0.055), -0.99, 0.99),
        )


for at, pan, m, a in [
    (-0.35, -0.45, 0.85, 1.15),
    (0.05, 0.64, 1.2, 0.59),
    (0.28, -0.65, 0.93, 0.68),
    (0.63, -0.7, 0.64, 0.36),
    (0.86, 0.1, 0.82, 0.45),
    (1.26, 0.65, 0.95, 1.12),
    (1.67, 0.45, 0.68, 0.52),
    (1.9, -0.27, 0.80, 0.75),
    (2.24, -0.28, 0.84, 0.69),
    (2.75, 0.94, 0.6, 0.62),
    (3.37, -0.71, 1.05, 0.78),
    (3.64, -0.85, 0.79, 0.56),
    (4.14, 0.24, 1.16, 0.85),
    (4.76, 0.66, 0.7, 0.71),
    (5.55, 0.55, 0.87, 0.69),
]:
    surface_hit(at, pan, m, a)
for i in range(76):
    surface_hit(u(-0.6, 7.45), u(-1, 1), u(0.6, 1.31), u(0.09, 0.36))
pool *= 0.70
pool += near * 1.00 + filt(bubbles, 340, 8900, 2) * 1.35
pool += diffuse(pool, 0.25, 0.51, 0.026, 4150)
pbg = scale_rms(pool, 0, 4.5, -24.5) * envelope(
    [
        (0, 1),
        (0.47, 0.96),
        (2.55, 0.79),
        (3.86, 0.87),
        (5.12, 0.51),
        (6.24, 0.13),
        (7.45, 0),
    ]
)
pbg = pbg * (1 - swish(1.4, 6.6)) + filt(pbg, 110, 2000) * swish(1.4, 6.6)
typing = base()
# Damped membrane clicks, key return and deck modes
times = json.loads(Path(__file__).with_name("foley.json").read_text())["events"][
    "key_downs"
]
for j, at in enumerate(times):
    pan = u(-0.135, 0.135)
    weight = u(0.77, 1.22)
    space = j in (3, 9, 15, 18)
    for release in (0, 1):
        q = np.arange(int(rate * 0.12)) / rate
        q0 = at + release * u(0.042, 0.112)
        a = np.zeros(len(q))
        for f, w, d in [
            (214, 0.39, 0.014),
            (406, 0.56, 0.009),
            (624, 0.27, 0.011),
            (1550, 0.22, 0.004),
            (2530, 0.13, 0.0035),
            (3610, 0.09, 0.0023),
        ]:
            a += (
                np.sin(
                    tau
                    * q
                    * f
                    * u(0.92, 1.055)
                    * (1 + 0.13 * release)
                    * (0.85 if space else 1)
                    + u(-1, 1)
                )
                * w
                * np.exp(-q / (d * u(0.83, 1.19)))
            )
        a += noise(len(q), 820, 4850) * 0.38 * np.exp(-q / 0.0036) + noise(
            len(q), 140, 950
        ) * 0.52 * np.exp(-q / 0.0069)
        a += noise(len(q), 2600, 9500) * 0.18 * np.exp(-q / 0.0016)
        a *= (
            (1 - np.exp(-q / 0.00045))
            * weight
            * (0.39 if release else 1)
            * (1.23 if space else 1)
        )
        add(typing, q0, a, pan)
typing = filt(typing, 136, 6850, 1)
typing += diffuse(typing, 0.14, 0.22, 0.012, 4800)
typing = scale_rms(typing, 0.1, 2.0, -28.4) * envelope(
    [(0, 1), (1.7, 0.95), (2.50, 0.54), (3.05, 0.22), (3.7, 0.04), (4.25, 0)]
)
# More distant pool, small spray bursts, removing near high-frequency content progressively
far = (
    stereo(160, 480, 0.22) * 0.53
    + stereo(340, 1360, 0.20) * 0.33
    + stereo(870, 3200, 0.18) * 0.21
    + stereo(2400, 5550, 0.14) * 0.11
)
far = far * modulation(2.5, 0.21) * modulation(5.5, 0.21)
far = scale_rms(far, 0, 5, -27.3) * envelope(
    [(0, 0.17), (2.1, 0.3), (4.25, 1), (5.32, 0.85), (6.12, 0.46), (7.05, 0.1), (8, 0)]
)
# Travel gusts follow rate of ascent. Broad turbulence and a coherent low pressure front.
air = base()
for lo, hi, vol, sp, peak, w, c in [
    (32, 98, 0.52, 2.3, 7.84, 1.2, 0.89),
    (72, 210, 0.48, 3.8, 7.78, 1.36, 0.60),
    (135, 480, 0.36, 4.3, 7.6, 1.74, 0.28),
    (350, 1100, 0.17, 3.3, 7.49, 1.64, 0.21),
    (790, 2610, 0.069, 6.5, 7.20, 1.15, 0.19),
    (1500, 6900, 0.022, 6.5, 7.44, 0.84, 0.13),
]:
    air += stereo(lo, hi, c) * vol * modulation(sp, 0.19) * bell(t, peak, w)[:, None]
# Doppler-shifted plume of air crossing the listener
for i, (basefreq, quality, w, g, mid, p) in enumerate(
    [
        (143, 2.2, 0.61, 0.18, 7.65, 0.3),
        (87, 3.5, 0.84, 0.45, 7.94, 0.12),
        (423, 1.85, 0.39, 0.13, 7.53, -0.53),
        (50, 4.9, 0.63, 0.26, 8.29, 0.12),
        (260, 2.3, 0.63, 0.17, 8.16, -0.56),
    ]
):
    x = t - mid
    phase = basefreq * (x - 0.39 * 0.53 * np.log(np.cosh(x / 0.53)))
    wav = noise(n, basefreq * 0.75, basefreq * 1.25, quality.__round__())
    z = np.interp((phase / basefreq + mid) * rate, np.arange(n), wav)
    z *= g * bell(t, mid, w)
    pp = p * np.tanh(x / 0.5)
    air += z[:, None] * np.sqrt(0.5 + 0.45 * np.c_[-pp, pp])
air = scale_rms(air, 7.22, 8.25, -18.6)
# Low-level exterior and distance: soft urban traffic drifting at dusk
city = (
    stereo(42, 148, 0.71) * 0.73
    + stereo(135, 410, 0.42) * 0.55
    + stereo(380, 1200, 0.27) * 0.235
    + stereo(820, 2800, 0.28) * 0.09
)
city *= modulation(0.37, 0.14) * modulation(0.91, 0.075)
for j in range(13):
    fr = u(115, 405)
    q0 = u(10, 20)
    x = t - q0
    q = u(0.45, 1.57)
    ph = fr * (x - 0.045 * q * np.log(np.cosh(x / q)))
    a = 0
    for mul in (1, 2.07, 3.06):
        a += (
            np.sin(tau * (ph * mul + 0.11 * np.sin(x * 2.3)))
            * bell(t, q0, q)
            * (0.069 / mul)
        )
    add(city, 0, a, u(-0.8, 0.8))
city = scale_rms(city, 12, 15, -32) * envelope(
    [
        (0, 0.04),
        (4.54, 0.2),
        (7.6, 0.28),
        (10.38, 0.79),
        (11.97, 1),
        (14.32, 0.83),
        (17, 0.49),
        (18.86, 0.28),
        (19.98, 0),
    ]
)
mix = typing + pbg + far + air + city
fade = envelope([(0, 0), (0.064, 1), (19.5, 1), (19.996, 0)])
mix = filt(mix, 30, 14500, 2) * fade
mix = np.tanh(mix * 1.25)
mix = mix / np.max(abs(mix)) * 10 ** (-3 / 20)
for name, x in [
    ("keys", typing),
    ("pool", pbg),
    ("spray", far),
    ("wind", air),
    ("distant_city", city),
    ("mixed", mix),
]:
    info(name, x)
wavfile.write("foley.wav", rate, np.round(mix * 32767).astype("int16"))
