#version 450

layout(set = 0, binding = 0) uniform texture2D u_tex;
layout(set = 1, binding = 0) uniform sampler u_samp;
layout(set = 2, binding = 0) uniform texture2D u_palette;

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

const uint GREEN_ALPHA = 1u << 9;
const uint ADD_DST_ALPHA = 1u << 10;
const uint RGB5 = 1u << 11;
const uint FILTER_TAPS = 1u << 12;
const uint DEPTH_INDEX = 1u << 13;

float paletteAlpha(float green) {
    int index = int(round(green * 255.0));
    return texelFetch(sampler2D(u_palette, u_samp), ivec2(index, 0), 0).a * (255.0 / 128.0);
}

// textureGather returns the lower row first, then the upper row in reverse.
float bilinear(vec4 taps, vec2 weight) {
    return mix(mix(taps.w, taps.z, weight.x), mix(taps.x, taps.y, weight.x), weight.y);
}

vec4 rgb5(vec4 c) {
    return floor(round(c * 255.0) / 8.0) * (8.0 / 255.0);
}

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
        // Convert the GS format before filtering, especially for nonlinear CLUTs.
        if ((pc.flags & DEPTH_INDEX) != 0u) {
            // The GS shuffled the high byte of Z16 into alpha, except
            // where the copy failed its Z <= 0xffff test.
            float z = texel.r * 4294967296.0;
            int index = z <= 65535.0 ? int(z / 256.0) : int(pc.flags >> 16);
            texel = texelFetch(sampler2D(u_palette, u_samp), ivec2(index, 0), 0);
            texel.a *= 255.0 / 128.0;
        } else if ((pc.flags & FILTER_TAPS) != 0u) {
            vec2 weight = fract(uv * pc.tex_size - 0.5);
            vec4 g = textureGather(sampler2D(u_tex, u_samp), uv, 1);
            if ((pc.flags & GREEN_ALPHA) != 0u) {
                vec4 a = vec4(paletteAlpha(g.x), paletteAlpha(g.y), paletteAlpha(g.z), paletteAlpha(g.w));
                texel.a = bilinear(a, weight);
            } else {
                texel.r = bilinear(rgb5(textureGather(sampler2D(u_tex, u_samp), uv, 0)), weight);
                texel.g = bilinear(rgb5(g), weight);
                texel.b = bilinear(rgb5(textureGather(sampler2D(u_tex, u_samp), uv, 2)), weight);
            }
        } else if ((pc.flags & RGB5) != 0u) {
            texel.rgb = rgb5(texel).rgb;
        } else if ((pc.flags & GREEN_ALPHA) != 0u) {
            texel.a = paletteAlpha(texel.g);
        }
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
    if ((pc.flags & ADD_DST_ALPHA) != 0u) {
        out_color.rgb = vec3(out_color.a);
    }
}
