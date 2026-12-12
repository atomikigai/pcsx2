//! Exercise texture slot exhaustion, eviction and alias validation on Vulkan.
use ps2_gs::{GsState, VulkanGsRenderer, probe_vulkan, software::reg};

fn color(i: u32) -> [u8; 4] {
    [i as u8, (i >> 8) as u8, 0x54, 0x80]
}

fn sprite(gs: &mut GsState, i: u32) {
    let base = 2048 + u64::from(i);
    let log_size = 2 + (i & 1) as u64;
    let tex = base | (1 << 14) | (log_size << 26) | (log_size << 30) | (3 << 34);
    gs.write_internal_reg(reg::TEX0_1, tex);
    gs.write_internal_reg(reg::PRIM, 6 | (1 << 4) | (1 << 8));
    gs.write_internal_reg(reg::RGBAQ, 0x8080_8080);
    gs.write_internal_reg(reg::UV, 0);
    gs.write_internal_reg(reg::XYZ2, 0);
    gs.write_internal_reg(reg::UV, (16 << log_size) | (16 << (log_size + 16)));
    gs.write_internal_reg(reg::XYZ2, (8 << 4) | (8 << 20));
}

#[test]
fn movie_upload_replaces_a_render_target_before_palette_reuse() {
    if !probe_vulkan().available {
        return;
    }
    let mut gs = GsState::new();
    gs.skip_main_fb_sw_raster = true;
    // The same GS page serves as a 16-bit target, a movie and then a CLUT.
    gs.write_internal_reg(reg::FRAME_1, 64 | (1 << 16) | (0x0a << 24));
    gs.write_internal_reg(reg::PRIM, 6);
    gs.write_internal_reg(reg::RGBAQ, 0x8000_0000);
    for _ in 0..2 {
        gs.write_internal_reg(reg::XYZ2, 0);
        gs.write_internal_reg(reg::XYZ2, (64 << 4) | (32 << 20));
    }
    gs.write_internal_reg(reg::FRAME_1, 5 << 16);
    gs.write_internal_reg(reg::BITBLTBUF, (2048 << 32) | (1 << 48));
    let upload = |gs: &mut GsState, y: u64, width: u64, color: u64| {
        gs.write_internal_reg(reg::TRXPOS, y << 48);
        gs.write_internal_reg(reg::TRXREG, width | (2 << 32));
        gs.write_internal_reg(reg::TRXDIR, 0);
        for _ in 0..width {
            gs.write_internal_reg(reg::HWREG, color | (color << 32));
        }
    };
    upload(&mut gs, 0, 64, 0x8000_00ff);
    upload(&mut gs, 2, 64, 0x80ff_0000);
    sprite(&mut gs, 0);
    upload(&mut gs, 0, 8, 0x8000_0000);

    gs.begin_vblank();
    let mut shadow = GsState::new();
    assert!(gs.take_completed_frame_into(&mut shadow));
    let mut vk = VulkanGsRenderer::new(320, 224).unwrap();
    let mut rgba = Vec::new();
    vk.render_scene(&shadow, Some(&mut rgba)).unwrap();
    for (y, rgb) in [(1, [255, 0, 0]), (6, [0, 0, 255])] {
        let offset = (y * 320 + 3) * 4;
        assert_eq!(rgba[offset..offset + 3], rgb);
    }
}

#[test]
fn a_texture_deferred_by_a_full_frame_can_be_drawn_on_the_next_frame() {
    if !probe_vulkan().available {
        return;
    }
    let mut gs = GsState::new();
    let mut vk = VulkanGsRenderer::new(320, 224).unwrap();
    // Each 4×4 or 8×8 PSMCT32 texture fits in one contiguous block.
    for i in 0..2050 {
        let off = (2048 + i as usize) * 256;
        gs.vram_mut()[off..off + 256]
            .as_chunks_mut::<4>()
            .0
            .fill(color(i));
        if i < 2048 {
            sprite(&mut gs, i);
        }
    }
    vk.render_scene(&gs, None).unwrap();
    assert_eq!(vk.stats.cached_textures, 2047);
    let mut rgba = Vec::new();
    for i in [2047, 0, 2048, 2049, 1, 0, 2047] {
        gs.clear_frame_capture();
        sprite(&mut gs, i);
        vk.render_scene(&gs, Some(&mut rgba)).unwrap();
        let center = (320 * 4 + 4) * 4;
        assert_eq!(rgba[center..center + 3], color(i)[..3], "texture {i}");
    }
}
