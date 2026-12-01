#version 450

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(location = 0) in vec4 frag_color;
layout(location = 1) in vec2 frag_uv;
layout(location = 2) in float frag_tex_enable;

layout(location = 0) out vec4 out_color;

void main() {
    if (frag_tex_enable > 0.5) {
        vec4 texel = texture(u_tex, frag_uv);
        // PS2 GS MODULATE (TFX=0): Cs = clamp(Ct * Cf * 2.0) or direct modulation
        vec3 modulated = clamp(texel.rgb * frag_color.rgb, 0.0, 1.0);
        out_color = vec4(modulated, texel.a * frag_color.a);
    } else {
        out_color = frag_color;
    }
}
