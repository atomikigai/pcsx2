//! Submit draws through GS registers and inspect their swizzled VRAM output.

use ps2_gs::{GsState, addr_psmct32};

#[test]
fn vulkan_preserves_distant_geometry_and_depth_order_across_24_bits() {
    use ps2_gs::{VulkanGsRenderer, probe_vulkan, software::reg};

    if !probe_vulkan().available {
        return;
    }
    let mut vk = VulkanGsRenderer::new(320, 224).unwrap();
    for near in [400u64, 0x0100_0000] {
        let mut gs = GsState::new();
        gs.write_internal_reg(reg::ZBUF_1, 70);
        gs.write_internal_reg(reg::TEST_1, (1 << 16) | (2 << 17));
        gs.write_internal_reg(reg::PRIM, 3);
        for (z, color) in [(near, 0x8000_00ff), (near - 1, 0x80ff_0000)] {
            gs.write_internal_reg(reg::RGBAQ, color);
            for (x, y) in [(0, 0), (128, 0), (0, 128)] {
                gs.write_internal_reg(reg::XYZ2, (x << 4) | (y << 20) | (z << 32));
            }
        }
        let mut rgba = Vec::new();
        vk.render_scene(&gs, Some(&mut rgba)).unwrap();
        let offset = (32 * 320 + 32) * 4;
        assert_eq!(&rgba[offset..offset + 3], &[255, 0, 0], "Z={near}");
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
