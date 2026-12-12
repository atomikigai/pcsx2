//! Submit draws through GS registers and inspect their swizzled VRAM output.

use ps2_gs::{GsState, addr_psmct32};

#[test]
fn vulkan_preserves_distant_geometry_and_depth_order_across_24_bits() {
    use ps2_gs::{VulkanGsRenderer, probe_vulkan, software::reg};

    if !probe_vulkan().available {
        return;
    }
    let mut vk = VulkanGsRenderer::new(320, 224).unwrap();
    let red = [255, 0, 0];
    let blue = [0, 0, 255];
    // ZTST 1 always passes, 2 allows equality, 3 requires strictly greater Z.
    // Adjacent 32-bit depths beyond f32 precision still need hardware testing.
    for (first, second, z1, z2, mask_first, mask_second, expected) in [
        (2, 2, 400u64, 399u64, false, false, red),
        (2, 2, 0x0100_0000, 0x00ff_ffff, false, false, red),
        (2, 2, 400, 400, false, false, blue),
        (2, 3, 400, 400, false, false, red),
        (2, 2, 400, 400, false, true, blue),
        (2, 3, 400, 400, false, true, red),
        (1, 2, 400, 399, false, false, red),
        (1, 2, 400, 399, true, false, blue),
        (3, 3, 400, 399, true, false, blue),
    ] {
        let mut gs = GsState::new();
        gs.write_internal_reg(reg::PRIM, 3);
        for (ztst, z, mask, color) in [
            (first, z1, mask_first, 0x8000_00ff),
            (second, z2, mask_second, 0x80ff_0000),
        ] {
            gs.write_internal_reg(reg::ZBUF_1, 70 | (u64::from(mask) << 32));
            gs.write_internal_reg(reg::TEST_1, (1 << 16) | (ztst << 17));
            gs.write_internal_reg(reg::RGBAQ, color);
            for (x, y) in [(0, 0), (128, 0), (0, 128)] {
                gs.write_internal_reg(reg::XYZ2, (x << 4) | (y << 20) | (z << 32));
            }
        }
        let mut rgba = Vec::new();
        vk.render_scene(&gs, Some(&mut rgba)).unwrap();
        let offset = (32 * 320 + 32) * 4;
        assert_eq!(
            rgba[offset..offset + 3],
            expected,
            "ZTST={first}/{second} Z={z1}/{z2} mask={mask_first}/{mask_second}"
        );
    }
}

#[test]
fn vulkan_color_and_depth_clears_sample_the_same_integer_coordinates() {
    use ps2_gs::{VulkanGsRenderer, probe_vulkan, software::reg};
    if !probe_vulkan().available {
        return;
    }
    let mut vk = VulkanGsRenderer::new(320, 224).unwrap();
    let mut gs = GsState::new();
    gs.write_internal_reg(reg::PRIM, 6);
    gs.write_internal_reg(reg::ZBUF_1, 70);
    // A red sprite at (0.25, 0.25)..(2.25, 2.25) covers only samples 1 and 2.
    // A blue sprite behind it also reveals any extra pixels in the Z clear.
    for (test, start, end, z, color) in [
        (1, 4u64, 36u64, 800u64, 0x8000_00ff),
        (2, 0, 64, 400, 0x80ff_0000),
    ] {
        gs.write_internal_reg(reg::TEST_1, (1 << 16) | (test << 17));
        gs.write_internal_reg(reg::RGBAQ, color);
        for xy in [start, end] {
            gs.write_internal_reg(reg::XYZ2, xy | (xy << 16) | (z << 32));
        }
    }
    let mut rgba = Vec::new();
    vk.render_scene(&gs, Some(&mut rgba)).unwrap();
    for y in 0..4 {
        for x in 0..4 {
            let offset = (y * 320 + x) * 4;
            let expected = if (1..=2).contains(&x) && (1..=2).contains(&y) {
                [255, 0, 0]
            } else {
                [0, 0, 255]
            };
            assert_eq!(rgba[offset..offset + 3], expected, "pixel ({x}, {y})");
        }
    }
}

#[test]
fn vulkan_depth_palette_controls_destination_alpha_without_overwriting_rgb() {
    use ps2_gs::{VulkanGsRenderer, probe_vulkan, software::reg, swizzle::addr_clut32_csm1};
    if !probe_vulkan().available {
        return;
    }
    let mut vk = VulkanGsRenderer::new(320, 224).unwrap();
    let mut gs = GsState::new();
    gs.skip_main_fb_sw_raster = true;
    let sprite = |gs: &mut GsState, x: u64, width: u64, z: u64, color: u64| {
        gs.write_internal_reg(reg::RGBAQ, color);
        gs.write_internal_reg(reg::UV, x << 4);
        gs.write_internal_reg(reg::XYZ2, (x << 4) | (z << 32));
        let end = ((x + width) << 4) | (32 << 20);
        gs.write_internal_reg(reg::UV, end);
        gs.write_internal_reg(reg::XYZ2, end | (z << 32));
    };
    let main = 5 << 16;
    let depth = 100 | (1 << 24);
    gs.write_internal_reg(reg::FRAME_1, main);
    gs.write_internal_reg(reg::PRIM, 6);
    gs.write_internal_reg(reg::ZBUF_1, depth);
    gs.write_internal_reg(reg::TEST_1, 0x30000);
    for (x, z) in [(0, 255), (16, 256), (32, 65536)] {
        sprite(&mut gs, x, 16, z, 0x8000_00ff);
    }
    // Shuffle depth into alpha, fill the scratch target and copy Z <= 65535.
    let texture = (5 << 14) | (9 << 26) | (8 << 30) | (1 << 34);
    let textured = 6 | (1 << 4) | (1 << 8);
    gs.write_internal_reg(reg::ZBUF_1, depth | (1 << 32));
    gs.write_internal_reg(reg::FRAME_1, main | (2 << 24) | (0x3fff << 32));
    gs.write_internal_reg(reg::TEX0_1, texture | (100 << 5) | (0x32 << 20) | (1 << 35));
    gs.write_internal_reg(reg::PRIM, textured);
    sprite(&mut gs, 8, 8, 0, 0x8080_8080);
    gs.write_internal_reg(reg::FRAME_1, main | 50 | (0x00ff_ffff << 32));
    gs.write_internal_reg(reg::PRIM, 6);
    sprite(&mut gs, 0, 48, 0, 2 << 24);
    gs.write_internal_reg(reg::TEST_1, 0x50000);
    gs.write_internal_reg(reg::TEX0_1, texture | (1 << 35));
    gs.write_internal_reg(reg::PRIM, textured);
    sprite(&mut gs, 0, 48, 65535, 0x8080_8080);
    // Index 0 selects blue, 1 mixes both colors, and the fill index 2 keeps red.
    for (i, alpha) in [128, 64, 0].into_iter().enumerate() {
        gs.vram_mut()[addr_clut32_csm1(8192, i, false) + 3] = alpha;
    }
    gs.write_internal_reg(reg::FRAME_1, main);
    gs.write_internal_reg(reg::TEST_1, 0x30000);
    gs.write_internal_reg(
        reg::TEX0_1,
        texture | (50 << 5) | (0x1b << 20) | (8192 << 37) | (1 << 61),
    );
    gs.write_internal_reg(reg::ALPHA_1, 1 << 6);
    gs.write_internal_reg(reg::PRIM, textured | (1 << 6));
    sprite(&mut gs, 0, 48, 0, 0x8080_8080);
    gs.write_internal_reg(reg::ALPHA_1, 0x54);
    gs.write_internal_reg(reg::PRIM, 6 | (1 << 6));
    sprite(&mut gs, 0, 48, 0, 0x80ff_0000);
    let mut rgba = Vec::new();
    vk.render_scene(&gs, Some(&mut rgba)).unwrap();
    let pixel = |x: usize| {
        let offset = (16 * 320 + x) * 4;
        &rgba[offset..offset + 3]
    };
    assert_eq!(pixel(8), [0, 0, 255]);
    // Half opacity falls between two representable UNORM8 values.
    assert!(matches!(pixel(24), [127..=128, 0, 127..=128]));
    assert_eq!(pixel(40), [255, 0, 0]);
}

#[test]
fn vulkan_reuses_reflection_pages_for_postprocessing_after_self_blending() {
    use ps2_gs::{VulkanGsRenderer, probe_vulkan, software::reg, swizzle::addr_clut32_csm1};
    if !probe_vulkan().available {
        return;
    }
    let mut vk = VulkanGsRenderer::new(320, 224).unwrap();
    let mut gs = GsState::new();
    gs.skip_main_fb_sw_raster = true;
    let sprite = |gs: &mut GsState, x: u64, width: u64, rgba: u64| {
        gs.write_internal_reg(reg::RGBAQ, rgba);
        for (u, y) in [(0, 0), (width, 32)] {
            gs.write_internal_reg(reg::UV, (u << 4) | (y << 20));
            gs.write_internal_reg(reg::XYZ2, ((x + u) << 4) | (y << 20));
        }
    };
    let main = 5 << 16;
    let scratch = 50 | (1 << 16);
    let face = scratch | (2 << 24);
    let tex = (50 << 5) | (1 << 14) | (6 << 26) | (6 << 30) | (1 << 34);
    let textured = 6 | (1 << 4) | (1 << 8);
    gs.write_internal_reg(reg::ZBUF_1, 100 | (1 << 32));
    gs.write_internal_reg(reg::TEST_1, 0x30000);
    gs.write_internal_reg(reg::PRIM, 6);
    gs.write_internal_reg(reg::FRAME_1, face);
    sprite(&mut gs, 0, 32, 0x809f_3f27);
    gs.write_internal_reg(reg::FRAME_1, main);
    sprite(&mut gs, 0, 32, 0x8010_2028);
    gs.write_internal_reg(reg::TEX0_1, tex | (2 << 20) | (1 << 35));
    gs.write_internal_reg(reg::TEX1_1, 1 << 5);
    gs.write_internal_reg(reg::PRIM, textured);
    sprite(&mut gs, 64, 32, 0x8080_8080);
    // Halve the display in place. The next pass must see green 16, not 32.
    gs.write_internal_reg(reg::TEX0_1, (5 << 14) | (9 << 26) | (8 << 30) | (1 << 34));
    sprite(&mut gs, 0, 32, 0x8040_4040);
    gs.write_internal_reg(reg::FRAME_1, scratch);
    sprite(&mut gs, 0, 32, 0x8080_8080);
    gs.write_internal_reg(reg::FRAME_1, face | (0x3fff << 32));
    gs.write_internal_reg(reg::TEX0_1, tex | (2 << 20) | (1 << 35));
    sprite(&mut gs, 8, 8, 0x8080_8080);
    // The same palette drives Cd + Cd*As, then Cd*As.
    gs.vram_mut()[addr_clut32_csm1(8192, 16, false) + 3] = 64;
    gs.write_internal_reg(reg::FRAME_1, main | (0xff00_0000 << 32));
    gs.write_internal_reg(reg::TEX0_1, tex | (0x1b << 20) | (8192 << 37) | (1 << 61));
    gs.write_internal_reg(reg::PRIM, textured | (1 << 6));
    for d in [1, 2] {
        gs.write_internal_reg(reg::ALPHA_1, 1 | (2 << 2) | (d << 6));
        sprite(&mut gs, 0, 32, 0x8080_8080);
    }
    let mut pixels = Vec::new();
    vk.render_scene(&gs, Some(&mut pixels)).unwrap();
    let pixel = |x: usize| &pixels[(16 * 320 + x) * 4..][..3];
    assert_eq!(pixel(80), [32, 56, 152]);
    assert_eq!(pixel(16), [15, 12, 6]);
}

#[test]
fn vulkan_clips_tall_textured_overlays_and_preserves_tiled_sampling() {
    use ps2_gs::{VulkanGsRenderer, probe_vulkan, software::reg};
    if !probe_vulkan().available {
        return;
    }
    let mut vk = VulkanGsRenderer::new(320, 224).unwrap();
    let mut gs = GsState::new();
    gs.skip_main_fb_sw_raster = true;
    let base = 2048;
    for y in 0..2 {
        for x in 0..2 {
            let index = addr_psmct32(base / 32, 1, x, y);
            gs.vram_mut()[index..index + 4].copy_from_slice(&[128, 64, 32, 128]);
        }
    }
    gs.write_internal_reg(reg::FRAME_1, 5 << 16);
    gs.write_internal_reg(reg::ZBUF_1, 100 | (1 << 32));
    gs.write_internal_reg(reg::TEST_1, 0x30000);
    gs.write_internal_reg(reg::PRIM, 4 | (1 << 4) | (1 << 6) | (1 << 8));
    gs.write_internal_reg(
        reg::TEX0_1,
        base as u64 | (1 << 14) | (1 << 26) | (1 << 30) | (1 << 34),
    );
    gs.write_internal_reg(reg::TEX1_1, 1 << 5);
    gs.write_internal_reg(reg::ALPHA_1, 0x44);
    gs.write_internal_reg(reg::RGBAQ, 0x4080_8080);
    gs.write_internal_reg(reg::XYOFFSET_1, 1024 << 36);
    for (x, y) in [(0, 0), (320, 0), (0, 2080), (320, 2080)] {
        gs.write_internal_reg(reg::UV, (x << 4) | (y << 18));
        gs.write_internal_reg(reg::XYZ2, (x << 4) | (y << 20));
    }
    let mut pixels = Vec::new();
    vk.render_scene(&gs, Some(&mut pixels)).unwrap();
    for x in [16, 304] {
        let off = (112 * 320 + x) * 4;
        assert_eq!(pixels[off..off + 3], [64, 32, 16]);
    }
}

fn vertex(gs: &mut GsState, x: u32, y: u32, rgba: [u8; 4]) {
    gs.write_internal_reg(0x01, u32::from_le_bytes(rgba).into());
    gs.write_internal_reg(0x05, (u64::from(x) << 4) | (u64::from(y) << 20));
}

#[test]
fn sprite_clears_match_pixel_addressing_through_wrap_and_scissor() {
    let mut gs = GsState::new();
    gs.write_internal_reg(0x4c, 511 | (5 << 16));
    let mut expected = gs.vram().to_vec();
    for (i, (x0, y0, x1, y1)) in [
        (0, 0, 320, 224),
        (3, 1, 319, 221),
        (1, 7, 8, 9),
        (7, 8, 9, 64),
        (63, 31, 129, 97),
        (56, 24, 72, 40),
        (128, 100, 128, 120),
    ]
    .into_iter()
    .enumerate()
    {
        let color = [i as u8, 37, 253, 126];
        gs.write_internal_reg(0x00, 6);
        vertex(&mut gs, x1, y1, [0; 4]);
        vertex(&mut gs, x0, y0, color);
        for y in y0..y1 {
            for x in x0..x1 {
                let off = addr_psmct32(511, 5, x, y);
                expected[off..off + 4].copy_from_slice(&color);
            }
        }
        assert!(gs.vram() == expected, "rectangle {i}");
    }

    gs.write_internal_reg(0x40, 3 | (70 << 16) | (5 << 32) | (34 << 48));
    vertex(&mut gs, 0, 0, [0; 4]);
    vertex(&mut gs, 320, 224, [0; 4]);
    for y in 5..=34 {
        for x in 3..=70 {
            let off = addr_psmct32(511, 5, x, y);
            expected[off..off + 4].fill(0);
        }
    }
    assert!(
        gs.vram() == expected,
        "scissor includes its right and bottom edges"
    );
    gs.write_internal_reg(0x4c, 511 | (5 << 16) | (0xffff_ffff << 32));
    vertex(&mut gs, 0, 0, [255; 4]);
    vertex(&mut gs, 320, 224, [255; 4]);
    assert!(gs.vram() == expected, "fully masked framebuffer changed");
}

#[test]
fn flat_triangles_use_last_color_in_both_windings_and_preserve_alpha() {
    for [(x1, y1), (x2, y2)] in [[(0, 64), (64, 0)], [(64, 0), (0, 64)]] {
        let mut gs = GsState::new();
        gs.write_internal_reg(0x00, 3);
        vertex(&mut gs, 0, 0, [1; 4]);
        vertex(&mut gs, x1, y1, [2; 4]);
        vertex(&mut gs, x2, y2, [19, 31, 251, 65]);
        let off = addr_psmct32(0, 5, 13, 18);
        assert_eq!(gs.vram()[off..off + 4], [19, 31, 251, 65]);
    }
}

#[test]
fn gouraud_rgba_matches_scalar_interpolation_at_every_interior_pixel() {
    let mut gs = GsState::new();
    gs.write_internal_reg(0x00, 3 | (1 << 3));
    let a = [0, 255, 1, 128];
    let b = [127, 255, 225, 0];
    let c = [255, 1, 125, 254];
    vertex(&mut gs, 0, 0, a);
    vertex(&mut gs, 0, 128, b);
    vertex(&mut gs, 128, 0, c);
    for y in 1..128 {
        for x in 1..128 - y {
            let expected: [u8; 4] = std::array::from_fn(|i| {
                ((u32::from(a[i]) * (128 - x - y) + u32::from(b[i]) * y + u32::from(c[i]) * x)
                    / 128) as u8
            });
            let off = addr_psmct32(0, 5, x, y);
            assert_eq!(gs.vram()[off..off + 4], expected, "pixel ({x}, {y})");
        }
    }
}
