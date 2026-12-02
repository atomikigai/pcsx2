#version 450

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(push_constant) uniform PushConstants {
    float alpha_ref;
} pc;

layout(location = 0) in vec4 frag_color;
layout(location = 1) in vec2 frag_uv;
layout(location = 2) in float frag_tex_enable;

layout(location = 0) out vec4 out_color;

void main() {
    int mode = int(frag_tex_enable + 0.5);
    if (mode <= 0) {
        out_color = frag_color;
    } else {
        vec4 texel = texture(u_tex, frag_uv);
        if (mode == 1) {
            // TFX=0 MODULATE, TCC=1 (RGBA)
            out_color = vec4(clamp(texel.rgb * frag_color.rgb, 0.0, 1.0), texel.a * frag_color.a);
        } else if (mode == 2) {
            // TFX=0 MODULATE, TCC=0 (RGB only)
            out_color = vec4(clamp(texel.rgb * frag_color.rgb, 0.0, 1.0), frag_color.a);
        } else if (mode == 3) {
            // TFX=1 DECAL, TCC=1 (RGBA)
            out_color = texel;
        } else if (mode == 4) {
            // TFX=1 DECAL, TCC=0 (RGB only)
            out_color = vec4(texel.rgb, frag_color.a);
        } else if (mode == 5) {
            // TFX=2/3 HIGHLIGHT, TCC=1 (RGBA)
            vec3 c = clamp(texel.rgb * frag_color.rgb + vec3(frag_color.a), 0.0, 1.0);
            out_color = vec4(c, texel.a);
        } else {
            // TFX=2/3 HIGHLIGHT, TCC=0 (RGB only)
            vec3 c = clamp(texel.rgb * frag_color.rgb + vec3(frag_color.a), 0.0, 1.0);
            out_color = vec4(c, frag_color.a);
        }
    }
    if (pc.alpha_ref >= 0.0 && out_color.a < pc.alpha_ref) {
        discard;
    }
}
