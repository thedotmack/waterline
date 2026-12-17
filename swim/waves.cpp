#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using U = uint8_t;
using namespace std;

static inline float sat(float x) { return max(0.f, min(1.f, x)); }
static inline float ramp(float x) {
    float a = sat(x);
    return a * a * (3.f - 2.f * a);
}
static inline float sq(float v) { return v * v; }
static inline float bell(float x, float y, float w, float h) {
    return ramp(1.f - sq(x / w) - sq(y / h));
}
static inline float ell(float x, float y, float w, float h, float a) {
    return ramp((1.f - sq(x / w) - sq(y / h)) / a);
}
static inline float s(float x) { return sinf(x); }

// p traces a destination pixel back to its source in the photograph.
struct V {
    float x, y;
    void move(float a, float b, float wt) {
        x -= wt * a;
        y -= wt * b;
    }
    void yaw(float cx, float cy, float theta, float wt) {
        float dx = x - cx, dy = y - cy;
        float u = theta * wt;
        x += u * dy - .5f * dx * u * u;
        y -= u * dx + .5f * dy * u * u;
    }
};

struct Wave {
    float wl, ang, amp, phi;
};
// Wavelength (pixels), direction (radians), slope amplitude, phase.
static Wave waves[] = {
    {334, .22, .60, .91},    {241, 2.08, .51, 4.13}, {157, -1.05, .49, 1.78},
    {137, -2.49, .37, 1.4},  {89, .77, .36, 2.91},   {76, 2.39, .31, 1.07},
    {63, -2.74, .26, 2.26},  {49, -1.26, .21, 3.33}, {40, .56, .18, 2.07},
    {31, -.9, .14, 1.9},     {25, 1.08, .089, 4.82}, {17, -.19, .069, 5.1},
    {11, -.93, .0356, 4.62}, {9, 2.06, .033, 3.04},  {7, -2.08, .0278, 1.35}};

// Packed BGR input and output. The mask holds three full planes in the order
// returned by swim._mask (wetness, effective depth and sunlight).
extern "C" void render(const U *__restrict__ src, const U *__restrict__ mask, U *__restrict__ dst,
                       int W, int H, float t) {
    int N = W * H;
    // Expand sin(x + y) so each row reuses the column terms. Accumulate two
    // gradients, curvature and a high-frequency component for fine glints.
    vector<float> F(4 * N, 0.f), Xs(2 * W);
    float *sx = F.data(), *sy = sx + N, *k = sy + N, *gl = k + N;
    for (auto wave : waves) {
        float q = 6.2831853f / wave.wl, dx = cosf(wave.ang), dy = s(wave.ang);
        // Local scale is 360 px/m. The 0.44 factor slows the gravity-wave motion.
        float time = t * sqrtf(9.81f * 360.f * q) * .44f + wave.phi;
        for (int x = 0; x < W; x++) {
            Xs[x] = wave.amp * cosf(dx * q * x - time);
            Xs[x + W] = wave.amp * s(dx * q * x - time);
        }
        float fac = .7f * sqrtf(q), rough = .005f / (.03f + wave.amp);
        for (int y = 0; y < H; y++) {
            float c = cosf(dy * q * y), z = s(dy * q * y);
            int j = W * y;
            for (int x = 0; x < W; x++) {
                float a = (Xs[x] * c - Xs[x + W] * z), b = (Xs[x] * z + Xs[x + W] * c);
                sx[j + x] += a * dx;
                sy[j + x] += a * dy;
                k[j + x] += b * fac;
                gl[j + x] += b * rough;
            }
        }
    }
    float rise = ramp(t / .32f);
    float ringX = 6.4f * s(t * 1.46f) + 1.4f * s(t * 3.9f) + 2.2f * t;
    float ringY = 6.5f * s(t * 1.93f) + 1.4f * s(t * 4.2f);
    float yaw = .027f * s(t * 1.41f) + .003f * t;
    float bob = s(t * 3.72f), breath = s(t * 2.45f);
    float nod = s(t * 3.15f) - .59f * s(t * 5.31f);
    float look = s(t * 3.51f) - .49f * s(t * 8.2f);
    float leftKick = s(t * 2.75f) + .22f * s(t * 4.6f), rightKick = s(t * 2.95f + 1.19f) - .93f;
    float paddle = s(t * 1.61f), push = s(t * 2.32f), push2 = s(t * 2.91f);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int i = y * W + x;
            V p = {(float)x, (float)y};
            float spec = 1.f;
            if (x >= 470 && x < 1240 && y > 36) {
                float R =
                    max(ell(x - 843, y - 424, 370, 372, .46), ell(x - 788, y - 741, 230, 208, .64));
                p.move(ringX, ringY, R);
                p.yaw(840, 431, yaw, R);
                float a = p.x, b = p.y;
                if (b < 480) {
                    // Upper body springs against the air cushion and breathes.
                    p.move(breath * 1.45f, 1.52f * breath - .80f * bob,
                           bell(a - 853, b - 265, 190, 193));
                    float neck = ell(a - 859, b - 227, 105, 126, .60f);
                    p.yaw(856, 299, .026f * look, neck);
                    p.move(.85f * look, 3.16f * nod, neck);
                    p.y += .022f * (b - 207) * neck * nod;
                }
                if (b > 619) {
                    // Legs and feet pivot about each knee at different phases.
                    float j = ramp((b - 628) / 112.f);
                    float wl = ell(a - 723, b - 778, 110, 185, .65f) * ramp((815.f - a) / 52);
                    float wr = ell(a - 880, b - 771, 102, 191, .67f) * ramp((a - 787.f) / 50);
                    float toe = ramp((b - 761) / 76.f);
                    p.yaw(727, 654, .091f * leftKick, wl * j);
                    p.yaw(924, 661, -.052f * rightKick, wr * j);
                    p.move(-3 * push * toe, 6 * leftKick + 4 * toe * push, wl * j);
                    p.move(-3 * paddle * toe, 5 * rightKick - 2 * toe * bob, wr * j);
                    p.yaw(737, 796, .112f * push, wl * toe);
                    p.yaw(850, 793, -.084f * paddle, wr * toe);
                }
                // White reflection on the orange PVC surface shifts with the rocking float.
                spec += .118f * (bob + .35f * breath) * bell(a - 695, b - 263, 118, 145) -
                        .056f * bob * bell(a - 1010, b - 404, 112, 213);
                spec += .037f * nod * bell(a - 846, b - 190, 84, 105);
            }
            if (x < 622 && y < 403) {
                float z = ell(x - 313, y - 99, 307, 288, .70f);
                p.move(11 * t + 8 * paddle, -7 * t + 7 * push, z);
                p.yaw(303, 119, -.080f * paddle, z);
                p.yaw(358, 85, -.19f * push, z * ramp((x - 351) / 94.f));
                p.yaw(227, 141, .26f * push, z * ramp((245.f - x) / 68.f));
            }
            if (x < 408 && y > 374) {
                float z = ell(x - 102, y - 705, 270, 333, .62f);
                p.move(-4 * t + 6 * paddle, 8 * t - 4 * push, z);
                p.yaw(121, 607, .054f * paddle, z);
                p.move(3 * push, -4 * push, bell(x - 105, y - 600, 123, 127));
                p.yaw(153, 660, .275f * push, z * ramp((y - 633) / 122.f));
                p.move(-17 * paddle, 12 * push, z * ramp((y - 678) / 110.f));
            }
            if (x > 213 && x < 710 && y > 741) {
                float z = bell(x - 427, y - 945, 242, 205);
                p.move(6 * paddle - 7 * t, -3 * t + 7 * push2, z);
                p.yaw(410, 903, .051f * push, z);
            }
            if (x > 861 && y < 175 && x < 1237) {
                p.move(14 * paddle, -5 * push, bell(x - 1067, y - 27, 151, 141));
            }
            if (x > 1171 && y < 354) {
                float z = ell(x - 1450, y - 118, 279, 221, .49);
                p.move(-8 * t + 9 * paddle, -3 * t - 4 * push, z);
                p.yaw(1433, 147, .16f * paddle, z);
                p.yaw(1364, 115, .19f * push, z * ramp((1377.f - x) / 81.f));
                p.yaw(1507, 123, .045f * push, z * ramp((x - 1427.f) / 74.f));
            }
            if (x > 1227 && y > 184 && y < 680) {
                float z = ell(x - 1525, y - 446, 271, 217, .53f);
                p.move(3 * t - 7 * paddle, 7 * push + 4 * t, z);
                p.yaw(1515, 443, .143f * paddle, z);
                spec -= .11f * push * z;
            }
            if (x > 1270 && y > 549) {
                float z = ell(x - 1580, y - 779, 305, 221, .47f);
                p.move(11 * t + 7 * push, -7 * t + 10 * paddle, z);
                p.yaw(1568, 772, -.097f * paddle, z);
                p.yaw(1511, 765, .265f * push, z * ramp((1524.f - x) / 102.f));
            }
            int mx = max(0, min(int(p.x + .5f), W - 1)), my = max(0, min(int(p.y + .5f), H - 1));
            int mi = my * W + mx;
            float wet = mask[mi] / 255.f, depth = mask[mi + N] / 255.f;
            float nx = sx[i], ny = sy[i], fz = k[i], rough = gl[i];
            // Refracted rays integrated over depth under the surface.
            float ref = wet * depth * rise;
            p.x += ref * (5.8f * nx + 5.6f * paddle - 1.8f * t);
            p.y += ref * (5.5f * ny + 3.29f * push + 1.89f * t);
            if (p.x < x)
                p.x = x + (p.x - x) * ramp(x / (1.6f * (x - p.x) + 1.f));
            if (p.x > x)
                p.x = x + (p.x - x) * ramp((W - x - 1) / (1.6f * (p.x - x) + 1.f));
            if (p.y < y)
                p.y = y + (p.y - y) * ramp(y / (1.6f * (y - p.y) + 1.f));
            if (p.y > y)
                p.y = y + (p.y - y) * ramp((H - 1 - y) / (1.6f * (p.y - y) + 1.f));
            float X = fabsf(p.x), Y = fabsf(p.y);
            X = min(X, 2 * W - 2.001f - X);
            Y = min(Y, 2 * H - 2.001f - Y);
            // Clamp the bilinear footprint even if single precision rounds up at a border.
            int u = min(int(X), W - 2), v = min(int(Y), H - 2);
            float fx = X - u, fy = Y - v;
            int j = (v * W + u) * 3;
            float c[3];
            for (int h = 0; h < 3; h++) {
                float A = src[j + h] * (1 - fx) + src[j + 3 + h] * fx;
                float B = src[j + h + 3 * W] * (1 - fx) + src[j + 3 + h + 3 * W] * fx;
                c[h] = A * (1 - fy) + B * fy;
            }
            // Fresnel glints on the left and bright caustic ribbons on the floor.
            float sunlight = mask[mi + 2 * N] / 255.f;
            float glint = rise * wet * sunlight * ramp((nx + rough * 16.f - 1.46f) * 2.3f) *
                          ramp((.32f - fabs(ny - rough * 7.5f + .37f)) * 3.7f);
            float focal = ramp((fz - .125f) * 9.f);
            float gain =
                1.f + rise * wet * (.27f * fz + .16f * focal - .016f) + (1.f - wet) * (spec - 1.f);
            float highlight = rise * wet * ramp((c[2] - 28.f) / 197.f);
            gain *= 1.f - highlight * (1.f - ramp((nx + rough * 6.f + .41f) * 1.8f)) * .30f;
            for (int h = 0; h < 3; h++) {
                float val = c[h] * gain + rise * wet * focal * (h == 2 ? 3.f : 8.f);
                val += glint * (278.f - val);
                dst[3 * i + h] = (U)max(0.f, min(255.f, val + .5f));
            }
        }
}
