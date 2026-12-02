#version 450

layout(set = 0, binding = 0) uniform texture2D u_tex;
layout(set = 0, binding = 1) uniform sampler u_samp;

layout(push_constant) uniform PushConstants {
    float alpha_ref;
    uint flags;
    vec2 tex_size;
    vec4 clamp_region;
    vec4 fog_color;
} pc;

layout(location = 0) in vec4 frag_color;
layout(location = 1) noperspective in vec3 frag_stq;
layout(location = 2) in float frag_fog;
layout(location = 3) in float frag_tex_enable;

layout(location = 0) out vec4 out_color;

void main() {
    int mode = int(frag_tex_enable + 0.5);
    if (mode <= 0) {
        out_color = frag_color;
    } else {
        // Exact PS2 GS perspective-correct STQ division: linearly interpolated (S, T, Q) -> (S/Q, T/Q)
        vec2 uv = (abs(frag_stq.z) > 1e-7) ? (frag_stq.xy / frag_stq.z) : frag_stq.xy;

        uint wms = (pc.flags >> 4) & 3u;
        uint wmt = (pc.flags >> 6) & 3u;
        if (wms == 2u) {
            float lo = (pc.clamp_region.x + 0.5) / pc.tex_size.x;
            float hi = (pc.clamp_region.y + 0.5) / pc.tex_size.x;
            uv.x = clamp(uv.x, lo, hi);
        } else if (wms == 3u) {
            int iu = int(floor(uv.x * pc.tex_size.x));
            int wrapped = (iu & int(pc.clamp_region.x)) | int(pc.clamp_region.y);
            uv.x = (float(wrapped) + 0.5) / pc.tex_size.x;
        }
        if (wmt == 2u) {
            float lo = (pc.clamp_region.z + 0.5) / pc.tex_size.y;
            float hi = (pc.clamp_region.w + 0.5) / pc.tex_size.y;
            uv.y = clamp(uv.y, lo, hi);
        } else if (wmt == 3u) {
            int iv = int(floor(uv.y * pc.tex_size.y));
            int wrapped = (iv & int(pc.clamp_region.z)) | int(pc.clamp_region.w);
            uv.y = (float(wrapped) + 0.5) / pc.tex_size.y;
        }

        vec4 texel = texture(sampler2D(u_tex, u_samp), uv);
        if (mode == 1) {
            // TFX=0 MODULATE, TCC=1 (RGBA)
            out_color = vec4(clamp(texel.rgb * frag_color.rgb, 0.0, 1.0), clamp(texel.a * frag_color.a, 0.0, 1.0));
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
            // TFX=2 HIGHLIGHT, TCC=1 (RGBA: A = clamp(At + Af, 0, 1))
            vec3 c = clamp(texel.rgb * frag_color.rgb + vec3(frag_color.a), 0.0, 1.0);
            out_color = vec4(c, clamp(texel.a + frag_color.a, 0.0, 1.0));
        } else if (mode == 6) {
            // TFX=2/3 HIGHLIGHT/HIGHLIGHT2, TCC=0 (RGB only: A = Af)
            vec3 c = clamp(texel.rgb * frag_color.rgb + vec3(frag_color.a), 0.0, 1.0);
            out_color = vec4(c, frag_color.a);
        } else {
            // TFX=3 HIGHLIGHT2, TCC=1 (RGBA: A = At)
            vec3 c = clamp(texel.rgb * frag_color.rgb + vec3(frag_color.a), 0.0, 1.0);
            out_color = vec4(c, texel.a);
        }
    }

    // PS2 GS Hardware Alpha Test (`TEST_1.ATE` with `AFAIL=KEEP`)
    uint atst = pc.flags & 0xFu;
    if (atst != 0u) {
        bool pass = true;
        if (atst == 1u) {
            pass = false; // NEVER
        } else if (atst == 2u) {
            pass = out_color.a < pc.alpha_ref; // LESS
        } else if (atst == 3u) {
            pass = out_color.a <= pc.alpha_ref; // LEQUAL
        } else if (atst == 4u) {
            pass = abs(out_color.a - pc.alpha_ref) <= (0.5 / 128.0); // EQUAL
        } else if (atst == 5u) {
            pass = out_color.a >= pc.alpha_ref; // GEQUAL
        } else if (atst == 6u) {
            pass = out_color.a > pc.alpha_ref; // GREATER
        } else if (atst == 7u) {
            pass = abs(out_color.a - pc.alpha_ref) > (0.5 / 128.0); // NOTEQUAL
        }
        if (!pass) {
            discard;
        }
    }

    // PS2 GS Hardware Fog (`PRIM.FGE`: C_out = (C * F + FOGCOL * (255 - F)) / 255)
    if ((pc.flags & 256u) != 0u) {
        out_color.rgb = mix(pc.fog_color.rgb, out_color.rgb, clamp(frag_fog, 0.0, 1.0));
    }
}
