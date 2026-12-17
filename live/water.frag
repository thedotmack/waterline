#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec2 v_uv;
uniform sampler2D u_image;
uniform sampler2D u_mask;  // Wetness, edge falloff and sun exposure.
uniform sampler2D u_waves; // Slopes in x and y, curvature and fine crests.
uniform int u_mode;       // 0 original, 1 mask, 2 refraction, 3 live.
uniform float u_time;
uniform float u_amount;

// Distances stay in the original plate's pixel coordinates at any resolution.
const vec2 sourceSize = vec2(1672.0, 941.0);

float oval(vec2 distancePx, vec2 radii, float core) {
    vec2 v = distancePx / radii;
    return 1.0 - smoothstep(core, 1.0, dot(v, v));
}

vec2 floatMotion(vec2 p, float t) {
    // Move the laptop with the float. Give the shoulders a gentle rise and fall.
    vec2 d = p - vec2(840.0, 431.0);
    float ring = max(oval(d, vec2(368.0, 377.0), 0.58),
                     oval(p - vec2(807.0, 738.0), vec2(206.0, 200.0), 0.52));
    vec2 drift = 6.0 * sin(t * vec2(1.46, 1.93)) + 1.35 * sin(t * vec2(3.9, 4.2));
    float yaw = 0.022 * sin(1.41 * t);
    vec2 motion = ring * (yaw * vec2(d.y, -d.x) - drift);
    float chest = oval(d + vec2(-13.0, 166.0), vec2(172.0, 175.0), 0.07);
    motion.y -= chest * 1.5 * sin(2.45 * t);
    return motion;
}

void main() {
    if (u_mode == 1) {
        vec3 mask = texture2D(u_mask, v_uv).rgb;
        gl_FragColor = vec4(vec3(mask.r * mask.g), 1.0);
        return;
    }
    if (u_mode == 0 || u_amount == 0.0) {
        gl_FragColor = texture2D(u_image, v_uv);
        return;
    }

    float t = u_time;
    vec2 p = v_uv * sourceSize;
    vec2 uv = (p + u_amount * floatMotion(p, t)) / sourceSize;
    vec3 mask = texture2D(u_mask, uv).rgb;

    // Three views of the same repeating patch travel in different directions.
    // Rotate each sampled gradient back to image space before summing it.
    mat2 r = mat2(0.6, 0.8, -0.8, 0.6);
    mat2 s = mat2(-0.8, 0.6, -0.6, -0.8);
    vec4 a = texture2D(u_waves, p / 1800.0 - t * vec2(0.062, 0.021)) - 0.5;
    vec4 b = texture2D(u_waves, r * p / 805.0 - t * vec2(0.032, -0.102)) - 0.5;
    vec4 c = texture2D(u_waves, s * p / 322.0 + t * vec2(0.153, 0.067)) - 0.5;
    vec2 slope = 2.82 * a.rg + 2.04 * (b.rg * r) + 1.25 * (c.rg * s);

    // Fade displacement near the crop to avoid stretching edge pixels.
    float wet = mask.r * u_amount;
    vec2 bend = slope * vec2(5.8, 5.5) + vec2(3.6, -2.0) * sin(1.61 * t);
    vec2 border = min(p, sourceSize - p);
    bend *= smoothstep(0.0, 19.0, min(border.x, border.y));
    vec3 rgb = texture2D(u_image, uv + bend * (wet * mask.g) / sourceSize).rgb;
    if (u_mode == 2) {
        gl_FragColor = vec4(rgb, 1.0);
        return;
    }

    // Concentrate light on the floor and add glints where the surface faces the sun.
    float curvature = dot(vec3(a.b, b.b, c.b), vec3(0.26, 0.43, 0.64));
    float rough = 1.06 * c.a + 0.27 * b.a;
    float sun = smoothstep(1.43, 1.89, slope.x + rough)
              * (1.0 - smoothstep(0.04, 0.32, abs(slope.y - 0.47 * rough + 0.37)));
    float focus = smoothstep(0.125, 0.236, curvature);
    rgb *= 1.0 + wet * (0.27 * curvature + 0.16 * focus - 0.016);
    rgb += wet * focus * vec3(0.012, 0.031, 0.031);
    rgb *= 1.0 - 0.28 * wet * smoothstep(0.11, 0.88, rgb.r)
               * (1.0 - smoothstep(-0.41, 0.15, slope.x + 0.4 * rough));
    rgb = mix(rgb, vec3(1.09), wet * mask.b * sun);
    gl_FragColor = vec4(rgb, 1.0);
}
