#version 450

// AMD FidelityFX Super Resolution 1.0 — RCAS (Robust Contrast-Adaptive Sharpening)
// 5-tap non-ringing contrast-adaptive sharpening pass.

layout(set = 0, binding = 0) uniform texture2D u_src;
layout(set = 1, binding = 0) uniform sampler u_samp;

layout(push_constant) uniform RcasParams {
    vec2 inv_size;
    float sharpness; // 0.0 = off, 0.8 = crisp default, 1.0 = max
    float pad;
} pc;

layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

float luma(vec3 c) {
    return c.g * 0.5 + (c.r + c.b) * 0.25;
}

void main() {
    vec3 b = texture(sampler2D(u_src, u_samp), in_uv + vec2(0.0, -pc.inv_size.y)).rgb;
    vec3 d = texture(sampler2D(u_src, u_samp), in_uv + vec2(-pc.inv_size.x, 0.0)).rgb;
    vec3 e = texture(sampler2D(u_src, u_samp), in_uv).rgb;
    vec3 f = texture(sampler2D(u_src, u_samp), in_uv + vec2(pc.inv_size.x, 0.0)).rgb;
    vec3 h = texture(sampler2D(u_src, u_samp), in_uv + vec2(0.0, pc.inv_size.y)).rgb;

    float b_l = luma(b);
    float d_l = luma(d);
    float e_l = luma(e);
    float f_l = luma(f);
    float h_l = luma(h);

    // Local noise suppression (exact AMD FSR 1.0 RCAS noise gate)
    float nz = 0.25 * (b_l + d_l + f_l + h_l) - e_l;
    float range_l = max(max(max(b_l, d_l), max(f_l, h_l)), e_l)
                  - min(min(min(b_l, d_l), min(f_l, h_l)), e_l);
    nz = clamp(abs(nz) / max(range_l, 1e-5), 0.0, 1.0);
    nz = -0.5 * nz + 1.0;

    // Min/max of 4 cardinal neighbors per channel
    vec3 mn4 = min(min(b, d), min(f, h));
    vec3 mx4 = max(max(b, d), max(f, h));

    // Non-ringing lobe bounds across RGB channels
    vec3 hit_min = mn4 / max(4.0 * mx4, vec3(1e-5));
    vec3 hit_max = (vec3(1.0) - mx4) / min(4.0 * mn4 - vec3(4.0), vec3(-1e-5));
    vec3 lobe_rgb = max(-hit_min, hit_max);
    float lobe = max(
        -0.1875,
        min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)
    ) * clamp(pc.sharpness, 0.0, 1.0) * nz;

    vec3 sharp = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
    out_color = vec4(clamp(sharp, 0.0, 1.0), 1.0);
}
