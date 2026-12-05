#version 450

layout(location = 0) in vec3 in_pos_ndc;
layout(location = 1) in uvec4 in_rgba;
layout(location = 2) in vec3 in_stq;
layout(location = 3) in uvec4 in_fog_and_tex;

layout(location = 0) out vec4 frag_color;
layout(location = 1) noperspective out vec3 frag_stq;
layout(location = 2) out float frag_fog;
layout(location = 3) out float frag_tex_enable;

void main() {
    gl_Position = vec4(in_pos_ndc, 1.0);
    uint tex_mode = in_fog_and_tex.y;
    bool modulates_rgb = tex_mode != 0u && tex_mode != 3u && tex_mode != 4u;
    float rgb_scale = modulates_rgb ? (1.0 / 128.0) : (1.0 / 255.0);
    frag_color = vec4(vec3(in_rgba.rgb) * rgb_scale, min(float(in_rgba.a) / 128.0, 1.0));
    frag_stq = in_stq;
    frag_fog = float(in_fog_and_tex.x) * (1.0 / 255.0);
    frag_tex_enable = float(tex_mode);
}
