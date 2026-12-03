#version 450

// AMD FidelityFX Super Resolution 1.0 — Fused Single-Pass EASU + RCAS for iGPU
// Combines directional 5-tap edge-adaptive spatial upsampling (EASU) with non-ringing
// contrast-adaptive sharpening (RCAS) in ONE 1080p pass, halving framebuffer bandwidth on iGPUs.

layout(set = 0, binding = 0) uniform texture2D u_src;
layout(set = 0, binding = 1) uniform sampler u_samp;

layout(push_constant) uniform EasuParams {
    vec2 src_size;
    vec2 inv_src_size;
    vec2 sharpness_pad; // x = RCAS sharpness (0.0..=1.0), y = unused
    vec2 inv_dst_size;
} pc;

layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

float luma(vec3 c) {
    return c.g * 0.5 + (c.r + c.b) * 0.25;
}

void main() {
    // Stage 1 (EASU): subpixel-steepened cubic bilinear coordinate
    vec2 tc = in_uv * pc.src_size;
    vec2 fp = floor(tc - vec2(0.5)) + vec2(0.5);
    vec2 f = tc - fp;
    vec2 w_cubic = f * f * (3.0 - 2.0 * f);
    vec2 uv_c = (fp + mix(f, w_cubic, 0.55)) * pc.inv_src_size;

    // 5-tap directional cross using hardware bilinear sampler
    vec3 e = texture(sampler2D(u_src, u_samp), uv_c).rgb;
    vec3 b = texture(sampler2D(u_src, u_samp), uv_c + vec2(0.0, -pc.inv_src_size.y)).rgb;
    vec3 h = texture(sampler2D(u_src, u_samp), uv_c + vec2(0.0,  pc.inv_src_size.y)).rgb;
    vec3 d = texture(sampler2D(u_src, u_samp), uv_c + vec2(-pc.inv_src_size.x, 0.0)).rgb;
    vec3 f_tap = texture(sampler2D(u_src, u_samp), uv_c + vec2( pc.inv_src_size.x, 0.0)).rgb;

    float b_l = luma(b);
    float h_l = luma(h);
    float d_l = luma(d);
    float f_l = luma(f_tap);
    float e_l = luma(e);

    // Directional gradient anisotropy: sharpen across edges, preserve smoothness along edges
    float gx = abs(f_l - d_l);
    float gy = abs(h_l - b_l);
    float edge_dir = clamp((gx - gy) / max(gx + gy, 1e-4), -1.0, 1.0);
    vec3 avg_h = 0.5 * (d + f_tap);
    vec3 avg_v = 0.5 * (b + h);
    vec3 across = mix(avg_v, avg_h, edge_dir * 0.5 + 0.5);
    vec3 easu = e + (e - across) * 0.28;
    vec3 mn4 = min(min(b, d), min(f_tap, h));
    vec3 mx4 = max(max(b, d), max(f_tap, h));
    vec3 base = clamp(easu, min(e, mn4), max(e, mx4));

    // Stage 2 (RCAS): exact non-ringing contrast-adaptive sharpening fused in-register!
    float nz = 0.25 * (b_l + d_l + f_l + h_l) - e_l;
    float range_l = max(max(max(b_l, d_l), max(f_l, h_l)), e_l)
                  - min(min(min(b_l, d_l), min(f_l, h_l)), e_l);
    nz = clamp(abs(nz) / max(range_l, 1e-5), 0.0, 1.0);
    nz = -0.5 * nz + 1.0;

    vec3 hit_min = mn4 / max(4.0 * mx4, vec3(1e-5));
    vec3 hit_max = (vec3(1.0) - mx4) / min(4.0 * mn4 - vec3(4.0), vec3(-1e-5));
    vec3 lobe_rgb = max(-hit_min, hit_max);
    float lobe = max(
        -0.1875,
        min(max(lobe_rgb.r, max(lobe_rgb.g, lobe_rgb.b)), 0.0)
    ) * clamp(pc.sharpness_pad.x, 0.0, 1.0) * nz;

    vec3 sharp = (lobe * (b + d + f_tap + h) + base) / (4.0 * lobe + 1.0);
    out_color = vec4(clamp(sharp, 0.0, 1.0), 1.0);
}
