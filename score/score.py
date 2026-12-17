"""Waterline. Original 20s cue for the Claude-Mem pool film.
48 kHz, additive felt/piano, virtual strings, resonant bass, designed stereo IRs.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import signal as sig
from scipy.io import wavfile

R = 48000
T = 20.0
frames = int(R * T)
r = np.random.default_rng(8672)


def blank():
    return np.zeros((frames, 2))


pno, pulse, haze, bow, bass, glass, air = [blank() for _ in range(7)]


def hz(note):
    return 440 * 2 ** ((note - 69) / 12)


def tm(len_sec):
    return np.arange(round(R * len_sec)) / R


def win(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def cen(c):
    return 2 ** (c / 1200.0)


def band(x, F, kind="lowpass", N=2):
    return sig.sosfilt(sig.butter(N, F, btype=kind, fs=R, output="sos"), x, axis=0)


def noise(t):
    return r.normal(0, 1, len(t))


def add(bus, at, x, pan=0, amp=1):
    ix = round(at * R)
    i = max(0, -ix)
    j = min(len(x), frames - ix)
    if j <= i:
        return
    if np.ndim(x) == 1:
        x = x[:, None]
    bus[ix + i : ix + j] += (
        x[i:j]
        * np.array([np.cos(0.25 * np.pi * (1 + pan)), np.sin(0.25 * np.pi * (1 + pan))])
        * amp
    )


def felt(at, n, amp=1, pan=0, dur=3.5, damp=1.0, bus=pno):
    f = hz(n)
    t = tm(dur + 0.35)
    tv = 2 * np.pi * t * f
    out = np.zeros(len(t))
    per = 2 if n <= 45 else 3
    for j in range(per):
        det = cen([-1.2, 0, 1.3][j] + r.uniform(-0.26, 0.26))
        part = np.zeros(len(t))
        start = r.uniform(0, 0.45)
        for k, v in enumerate(
            [
                0.91,
                0.58,
                0.245,
                0.089,
                0.15,
                0.069,
                0.028,
                0.04,
                0.02,
                0.022,
                0.011,
                0.007,
            ]
        ):
            h = k + 1
            omega = h * det * (1 + (f / 410) ** 0.85 * 0.000085 * h * h) ** 0.5
            decay = (0.49 + 0.20 * h + 0.099 * h * h**0.55) * (f / 365) ** 0.36 * damp
            env = v * np.exp(-decay * t) * (1 + 0.29 * np.exp(-t * (16 + k * 3.4)))
            part += env * np.sin(tv * omega + start + r.uniform(-0.6, 0.6))
        out += part / per
    attack = 0.004 + 0.002 * r.random()
    out *= win(t / attack)
    knock = 0.165 * noise(t) * np.exp(-t * 71) * win(t / 0.002)
    out += knock + 0.29 * band(noise(t), 960) * np.exp(-t * 42) * win(t / 0.0018)
    out = band(out, min(4700, 2900 + f))
    out *= win((dur + 0.35 - t) / 0.35)
    add(bus, at, out, pan, amp * 0.5)


def chime(at, n, v=1, p=0, dur=4.3):
    t = tm(dur)
    f = hz(n)
    oy = 0
    for k, level, ds in [
        (1, 0.76, 1.25),
        (2, 0.185, 2.75),
        (2.015, 0.08, 2.4),
        (3.996, 0.17, 4.3),
        (5.478, 0.034, 7.9),
        (6.863, 0.025, 9.6),
        (9.21, 0.008, 10),
    ]:
        if f * k > 12600:
            continue
        oy += (
            level
            * np.sin(2 * np.pi * f * t * k + 0.025 * np.sin(2 * np.pi * 2.5 * t) + 0.2)
            * np.exp(-ds * t)
        )
    oy += 0.046 * noise(t) * np.exp(-t * 90)
    oy = band(oy, 5000) * win(t / 0.011) * win((dur - t) / 0.23)
    add(glass, at, oy, p, v * 0.33)


def ensemble(at, n, dur, vol, kind="pad", pan=0, atk=1.0, rel=1.0):
    t = tm(dur + rel)
    f = hz(n)
    env = win(t / atk) * win((dur + rel - t) / rel)
    osc = 2 * np.pi * t
    count = 5 if kind == "viola" else 4
    for i in range(count):
        pos = 2.0 * (i + 0.5) / count - 1
        ff = f * cen(pos * (6.0 if kind == "viola" else 7) + r.uniform(-1.8, 1.8))
        vibrato = (
            (0.037 if kind == "viola" else 0.009)
            * f
            / 180
            * np.sin(osc * r.uniform(4.3, 5.5) + r.uniform(0, 6))
            * (0.45 + 0.55 * win(t / 0.4))
        )
        p = (
            ff * osc
            + 0.12 * np.sin(osc * 0.9 + r.uniform(-0.5, 0.5))
            + vibrato
            + r.uniform(0, 6.28)
        )
        if kind == "viola":
            # Smooth band-limited, moderately bright bowed section, individual vibrato
            snd = (
                np.sin(p)
                + 0.455 * np.sin(p * 2 + 0.21)
                + 0.302 * np.sin(p * 3 + 0.19)
                + 0.149 * np.sin(p * 4 + 0.16)
                + 0.147 * np.sin(p * 5 + 0.17)
                + 0.109 * np.sin(p * 6 + 0.22)
                + 0.11 * np.sin(p * 7)
                + 0.065 * np.sin(p * 8)
                + 0.064 * np.sin(p * 9)
                + 0.052 * np.sin(p * 10)
            )
            snd = band(snd, 0.46 * ff + 2150)
            snd += 0.044 * band(noise(t), [800, 4700], "bandpass")
        else:
            snd = (
                np.sin(p)
                + 0.243 * np.sin(p * 2)
                + 0.18 * np.sin(3 * p + 0.45)
                + 0.042 * np.sin(4 * p + 0.39)
                + 0.025 * np.sin(5 * p)
            )
        snd *= env * (
            0.92 + 0.08 * np.sin(osc * r.uniform(0.18, 0.65) + r.uniform(0, 6.28))
        )
        add(
            bow if kind == "viola" else haze,
            at,
            snd,
            np.clip(pan + pos * 0.64, -0.91, 0.91),
            vol / np.sqrt(count),
        )


def low(at, n, v, d, crush=0):
    t = tm(d + 0.92)
    f = hz(n)
    w = 2 * np.pi * (f * t + 0.30 * (1 - np.exp(-19 * t)))
    env = win(t / 0.14) * (0.67 + 0.33 * np.exp(-t * 2)) * win((d + 0.74 - t) / 0.87)
    x = (
        0.97 * np.sin(w)
        + 0.36 * np.sin(2 * w)
        + 0.202 * np.sin(3 * w + 0.33)
        + 0.042 * np.sin(5 * w)
        + 0.025 * np.sin(7 * w)
    )
    add(bass, at, np.tanh(x * 1.21) * env, 0, 0.57 * v)
    if crush:
        t = tm(2.6)
        q = 2 * np.pi * (f * t + 1.18 * (1 - np.exp(-24 * t)))
        lo = band(noise(t), 93)
        z = win(t / 0.024) * np.exp(-t * 2.9) * win((2.6 - t) / 0.3)
        add(
            bass, at, (np.sin(q) + 0.32 * np.sin(2 * q) + 1.8 * lo) * z, 0, 0.37 * crush
        )


def flutter(begin, end, v, reverse=False):
    t = tm(end - begin)
    d = end - begin
    for j in (-1, 1):
        w = band(noise(t), [1150, 7300], "bandpass")
        ww = band(noise(t), [250, 1800], "bandpass")
        wt = win(t / (d * 0.81)) * win((d - t) / (d * 0.19))
        x = (0.095 * w + 0.45 * ww) * wt
        add(air, begin, x[::-1] if reverse else x, j * 0.79, v)


def place_motif(t, vol, closing=False):
    # A E F# D; the ascending fifth returns as the logo.
    for i, (o, n, a, p) in enumerate(
        [
            (0, 69, 0.78, -0.19),
            (0.55, 76, 0.62, 0.12),
            (0.84, 78, 0.51, 0.20),
            (1.684, 74, 0.97, 0.01),
        ]
    ):
        hit = t + o
        felt(hit, n, a * vol, p, dur=2.4 if not closing else 1.75)
        chime(hit + 0.005, n + 12, a * vol * (0.29 if i < 3 else 0.34), p + 0.08)
        if closing and i == 3:
            felt(hit + 0.008, 62, 0.63 * vol, -0.24, dur=1.7)
            chime(hit + 0.002, 81, 0.28 * vol, 0.27, dur=3)


# Rhythm anchors (106 2/3 bpm). Swell into i at 2.5. Final cadence at 16.
place_motif(0.267, 0.47)
felt(0.17, 50, 0.365, -0.28)
felt(0.21, 57, 0.212, -0.14)
for n, p in [(50, -0.33), (57, 0.06), (64, 0.25)]:
    ensemble(-0.18, n, 2.56, 0.074, "pad", p, 1.77, 1.55)
flutter(0.39, 2.75, 0.12)
# root, sustained pad notes, string notes, energy, high piano and countermelody
chords = [
    (
        35,
        [47, 54, 62, 69],
        [62, 66, 73],
        0.6,
        [
            (0, 59, 0.43),
            (0.07, 66, 0.32),
            (0.57, 69, 0.55),
            (1.115, 74, 0.84),
            (1.971, 73, 0.49),
        ],
    ),  # Bm9
    (
        31,
        [43, 50, 59, 66],
        [57, 62, 71],
        0.73,
        [
            (0.008, 55, 0.51),
            (0.045, 62, 0.49),
            (0.095, 71, 0.85),
            (0.851, 69, 0.59),
            (1.4, 66, 0.48),
            (1.679, 74, 0.81),
        ],
    ),  # Gmaj 9
    (
        28,
        [40, 47, 55, 62],
        [55, 62, 66, 71],
        0.88,
        [
            (0, 52, 0.89),
            (0.066, 59, 0.62),
            (0.127, 67, 1),
            (0.84, 71, 0.64),
            (1.39, 76, 0.91),
            (1.69, 78, 0.67),
        ],
    ),  # Em9
    (
        33,
        [45, 52, 57, 64],
        [57, 62, 69, 76],
        1,
        [
            (0, 57, 0.84),
            (0.055, 64, 0.55),
            (0.096, 74, 0.86),
            (0.57, 69, 0.66),
            (0.84, 76, 0.91),
            (1.682, 73, 0.955),
        ],
    ),  # A
    (
        35,
        [47, 54, 62, 69],
        [54, 62, 66, 73, 81],
        1.17,
        [
            (0, 59, 0.51),
            (0.044, 66, 0.62),
            (0.071, 74, 0.95),
            (0.088, 81, 0.87),
            (1.13, 78, 0.73),
            (1.95, 76, 0.7),
        ],
    ),  # Bm9
    (
        31,
        [43, 50, 59, 66],
        [55, 62, 69, 74, 78],
        0.995,
        [
            (0, 55, 0.64),
            (0.054, 62, 0.63),
            (0.081, 71, 0.7),
            (0.117, 78, 0.65),
            (0.832, 76, 0.73),
            (1.42, 74, 0.81),
            (1.68, 71, 0.62),
        ],
    ),  # G
    (
        26,
        [38, 45, 54, 62],
        [50, 57, 64, 66, 74],
        1.02,
        [(0, 50, 0.77), (0.045, 57, 0.55), (0.068, 62, 0.49)],
    ),  # D add9
]
for k, (n, pads, strings, v, score) in enumerate(chords):
    at = 2.5 + k * 2.25
    closing = k == 6
    low(
        at,
        n,
        v * 0.86,
        1.85 if closing else 2.11,
        [0.45, 0.2, 0.75, 0.57, 1, 0.36, 0.83][k],
    )
    for i, q in enumerate(pads):
        ensemble(
            at - 0.418 + r.uniform(-0.07, 0.07),
            q,
            2.36 if not closing else 1.54,
            (0.143 - 0.015 * i) * v,
            "pad",
            -0.17 + i * 0.11,
            1.11,
            1.18 if not closing else 1.55,
        )
    for i, q in enumerate(strings):
        if k == 3 and q == 62:
            ensemble(at - 0.25, q, 1.49, 0.084, "viola", 0.21, 0.69, 0.46)
            ensemble(at + 1.12, 61, 1.08, 0.095, "viola", 0.21, 0.46, 0.62)
            continue
        ensemble(
            at - 0.40 + r.uniform(-0.06, 0.06),
            q,
            2.46 if not closing else 1.62,
            (0.088 - 0.006 * i) * v * min(1, 0.47 + 0.186 * k),
            "viola",
            0.19 - i * 0.085,
            0.85 if k in [4, 6] else 1.57,
            1.09 if not closing else 1.8,
        )
    for j, (offset, note, vel) in enumerate(score):
        felt(at + offset, note, vel * 0.52, (note - 64) * 0.012, 2.25)
        if note >= 74:
            chime(
                at + offset + 0.007, note + 12, vel * 0.163, r.uniform(-0.32, 0.33), 2.5
            )
    if not closing:
        for i, idx in enumerate([0, 2, 1, 2, 3, 2, 1, 2]):
            if k == 0 and i < 3:
                continue
            val = pads[idx] + 12
            weight = [0.13, 0.23, 0.22, 0.2, 0.19, 0.2, 0.14, 0.22][i] * [
                0.38,
                0.66,
                0.91,
                1,
                0.76,
                0.46,
            ][k]
            j = at + i * 0.28125 + r.uniform(-0.01, 0.01)
            felt(j, val, weight, 0.36 * (-1) ** i, dur=0.49, damp=2.1, bus=pulse)
            if k in [2, 3, 4]:
                chime(j + 0.004, val + 12, weight * 0.29, 0.36 * (-1) ** i, dur=1.52)
place_motif(16.076, 0.72, True)
flutter(5.64, 7.25, 0.18)
flutter(8.42, 11.99, 0.35)
flutter(11.34, 14.19, 0.22, True)
flutter(13.86, 16.17, 0.232)
flutter(16.01, 18, 0.145, True)


# Tailored diffuse rooms: independently decaying low, mid and high reflections.
def ambiance(x, rt=2.9, pre=0.038, width=0.83):
    t = tm(rt * 1.28)
    out = blank()
    for c in range(2):
        h = noise(t)
        j = band(h, 680)
        b = band(h, 4100) - j
        hi = h - b - j
        impulse = (
            j * np.exp(-6.9 * t / rt)
            + 0.467 * b * np.exp(-8.3 * t / rt)
            + 0.175 * hi * np.exp(-13 * t / rt)
        ) * win(t / 0.077)
        impulse /= np.linalg.norm(impulse)
        for a, vv in [
            (0.003, 0.17),
            (0.014, 0.19),
            (0.028, 0.15),
            (0.048, -0.19),
            (0.067, 0.11),
        ]:
            impulse[round(R * (a + r.uniform(-0.003, 0.003)))] += vv
        output = sig.oaconvolve(0.76 * x[:, c] + 0.24 * x[:, 1 - c], impulse)
        out[round(pre * R) :, c] = output[: frames - round(pre * R)]
    m = out.mean(axis=1)
    return band(out * width + (1 - width) * m[:, None], 163, "highpass")


def delay(x, t, damp):
    y = blank()
    for i in range(1, 4):
        ix = int(R * t * i)
        y[ix:] += x[:-ix, :: (-1) ** i] * damp**i
    return band(y, [390, 5900], "bandpass")


key = pno + 0.83 * pulse + glass
key += delay(pno + 0.5 * glass, 0.421875, 0.176)
strings = haze + 0.94 * bow
mix = key + strings + bass + air
mix += (
    0.57 * ambiance(key + 0.62 * air, 3.65, 0.035)
    + 0.615 * ambiance(strings + 0.08 * bass, 3.42, 0.056)
    + 0.14 * ambiance(key + strings, 1.45, 0.015)
)
mix = band(mix, 32, "highpass")
# Gentle multiband control and shaped tail
lo = band(mix, 133)
mix = mix - 0.08 * lo
t = tm(T)
mix *= (win(t / 0.034) * win((T - t) / 1.69))[:, None]
mix /= np.max(abs(mix)) * 0.91
mix = np.tanh(mix * 0.98) / 1.32
print(
    "buses",
    [
        (round(20 * np.log10(np.std(o)), 1), round(max(abs(o.flat[:])), 3))
        for o in (pno, pulse, glass, bow, haze, bass, air, mix)
    ],
)
print(
    "by second dB", np.round(20 * np.log10(np.std(mix.reshape(20, R * 2), axis=1)), 1)
)
print("Stereo corr", np.corrcoef(mix.T)[1, 0])
wavfile.write("Waterline.wav", R, (mix * 32766).astype("int16"))
cue = {
    "title": "Waterline",
    "duration": 20,
    "format": "48 kHz stereo 16-bit PCM",
    "composer": "Original instrumental composition for pool film, synthesized locally",
    "start": 0,
    "cues": [
        {"at": 0.267, "description": "Four-note felt keyboard motif"},
        {"at": 2.5, "description": "B minor and first bass swell"},
        {"at": 7, "description": "Midrange string flight and fast figures"},
        {"at": 11.5, "description": "Suspended lift over city"},
        {"at": 13.75, "description": "Turn toward G major"},
        {"at": 16, "description": "D add9 resolution, motif returns"},
        {"at": 17.76, "description": "Logo strike"},
        {"at": 20, "description": "Tail complete"},
    ],
    "sha256": hashlib.sha256(Path("Waterline.wav").read_bytes()).hexdigest(),
}
Path("cue.json").write_text(json.dumps(cue, indent=2) + "\n")
