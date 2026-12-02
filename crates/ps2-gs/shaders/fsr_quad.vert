#version 450

layout(location = 0) out vec2 out_uv;

void main() {
    // Vertex-less fullscreen triangle covering [-1, 1] NDC with exact [0, 1] UVs
    vec2 pos = vec2((gl_VertexIndex == 1) ? 3.0 : -1.0, (gl_VertexIndex == 2) ? 3.0 : -1.0);
    out_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
