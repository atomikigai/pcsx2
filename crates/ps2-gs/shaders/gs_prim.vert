#version 450

layout(location = 0) in vec3 in_pos_ndc;
layout(location = 1) in vec4 in_color;
layout(location = 2) in vec3 in_stq;
layout(location = 3) in float in_fog;
layout(location = 4) in float in_tex_enable;

layout(location = 0) out vec4 frag_color;
layout(location = 1) noperspective out vec3 frag_stq;
layout(location = 2) out float frag_fog;
layout(location = 3) out float frag_tex_enable;

void main() {
    gl_Position = vec4(in_pos_ndc, 1.0);
    frag_color = in_color;
    frag_stq = in_stq;
    frag_fog = in_fog;
    frag_tex_enable = in_tex_enable;
}
