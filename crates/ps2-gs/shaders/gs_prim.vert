#version 450

layout(location = 0) in vec3 in_pos_ndc;
layout(location = 1) in vec4 in_color;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in float in_tex_enable;

layout(location = 0) out vec4 frag_color;
layout(location = 1) out vec2 frag_uv;
layout(location = 2) out float frag_tex_enable;

void main() {
    gl_Position = vec4(in_pos_ndc, 1.0);
    frag_color = in_color;
    frag_uv = in_uv;
    frag_tex_enable = in_tex_enable;
}
