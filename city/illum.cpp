#include <algorithm>
#include <cmath>
#include <cstdint>

static inline float sat(float a) { return std::min(1.0f, std::max(0.0f, a)); }
static inline float ease(float raw) {
    float x = sat(raw);
    return x * x * (3.f - 2.f * x);
}
static inline float blend(float x, float y, float t) { return x + t * (y - x); }

// Stages are packed BGR images in day, sunset, twilight and night order.
// The five fields arrive as planar float arrays built in citylight._prepare.
extern "C" void draw(const unsigned char *__restrict__ stages,
                     const unsigned char *__restrict__ glow, const float *__restrict__ fields,
                     unsigned char *__restrict__ out, const int N, const float t) {
    // Position on sunset/dusk curve, measured against local horizon.
    const float sunRamp = ease(t / .25f);
    const float earlyLift = ease(t / .24f) * ease((.48f - t) / .21f);
    const float nightQ = ease(t / .16f) * ease((.67f - t) / .37f);
    const float dynamic = ease((t - .06f) / .16f) * ease((.65f - t) / .19f);
    const float lamphaze = ease((t - .27f) / .18f) * ease((1.f - t) / .17f);
    for (int i = 0; i < N; i++) {
        const float when = fields[i], trigger = fields[i + N], light = fields[i + 2 * N];
        const float s = t + when * nightQ;
        const float dusk = ease((s - .205f) * 3.84f);
        const float ambient = ease((t - .441f + .40f * when) * 1.99f);
        const float power = ease((t - trigger) * 7.6f + .5f);
        const float bank = ease((t - trigger) * 4.72f + .4f);
        const float electrical = blend(ambient, power, light);
        const float glowStrength = lamphaze * bank * (.12f + .29f * (1.f - bank));
        // Longer shadows sweep east over the sunlit structures.
        const float sh = 1.f - dynamic * 0.39f * ease((s * 2.28f - fields[i + N * 3]) / .21f);
        const float sheen = 1.f + earlyLift * fields[i + N * 4] * (1.f - sat(when * 4.f));
        const float g = sunRamp * sh * sheen;
        for (int c = 0; c < 3; c++) {
            const int j = 3 * i + c;
            const float a = stages[j], b = stages[3 * N + j], d = stages[6 * N + j],
                        n = stages[9 * N + j];
            const float sunset = a * (1.f - sunRamp) + g * b;
            const float f = blend(blend(sunset, d, dusk), n, electrical) + glowStrength * glow[j];
            out[j] = (uint8_t)std::min(255.f, std::max(0.f, f + .5f));
        }
    }
}
