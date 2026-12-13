#version 450

// Build the additional palette variant beside gs_prim.vert.spv with
// glslangValidator -V -DREDUCE_CLUT_ALPHA gs_prim.vert -o gs_clut.vert.spv

layout(location = 0) in vec3 in_pos_ndc;
layout(location = 1) in uvec4 in_rgba;
layout(location = 2) in vec3 in_stq;
layout(location = 3) in uvec4 in_fog_and_tex;

layout(location = 0) out vec4 frag_color;
layout(location = 1) noperspective out vec3 frag_stq;
layout(location = 2) out float frag_fog;
layout(location = 3) out float frag_tex_enable;

#ifdef REDUCE_CLUT_ALPHA
// Four successive 2:1 bilinear reductions of a 16x16 visibility test.
// Evaluate once per vertex, even when the flare covers the entire screen.
layout(set = 1, binding = 0) uniform sampler u_samp;
layout(set = 2, binding = 0) uniform texture2D u_visibility;
layout(push_constant) uniform PushConstants {
    layout(offset = 32) vec4 probe; // GS origin and internal resolution scale
} pc;

float coverage() {
    ivec2 extent = textureSize(sampler2D(u_visibility, u_samp), 0);
    float total = 0.0;
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            ivec2 p = ivec2(floor((pc.probe.xy + vec2(x, y) + 0.5) * pc.probe.zw));
            total += texelFetch(sampler2D(u_visibility, u_samp), clamp(p, ivec2(0), extent - 1), 0).a;
        }
    }
    return floor(total * 0.5) / 128.0;
}
#endif

void main() {
    gl_Position = vec4(in_pos_ndc, 1.0);
    uint tex_mode = in_fog_and_tex.y;
    bool modulates_rgb = tex_mode != 0u && tex_mode != 3u && tex_mode != 4u;
    float rgb_scale = modulates_rgb ? (1.0 / 128.0) : (1.0 / 255.0);
    frag_color = vec4(vec3(in_rgba.rgb) * rgb_scale, min(float(in_rgba.a) / 128.0, 1.0));
#ifdef REDUCE_CLUT_ALPHA
    // The GS wrote this same alpha to every palette entry, preserving RGB.
    frag_color.a *= coverage();
#endif
    frag_stq = in_stq;
    frag_fog = float(in_fog_and_tex.x) * (1.0 / 255.0);
    frag_tex_enable = float(tex_mode);
}
