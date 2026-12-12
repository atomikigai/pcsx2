//! Render a real GS packet through each upscaler, reusing the same Vulkan device.
use ps2_gs::{ColorTargetFormat, FsrMode, GsState, UpscaleConfig, VulkanGsRenderer, software::reg};

#[test]
fn switch_temporal_versions_and_disable_without_stale_history() {
    let require_temporal = std::env::var_os("PS2_REQUIRE_FSR").is_some();
    let runtime = FsrMode::runtime_path().is_some();
    if require_temporal {
        assert!(runtime, "install the runtime next to the integration test");
    }
    let mut gs = GsState::new();
    gs.fb_width = 512;
    gs.fb_height = 448;
    gs.disp_base_bytes = Some(0);
    gs.skip_main_fb_sw_raster = true;
    gs.write_internal_reg(reg::FRAME_1, 8 << 16);
    gs.write_internal_reg(reg::SCISSOR_1, 511u64 << 16 | (447u64 << 48));
    gs.write_internal_reg(reg::PRIM, 6);
    gs.write_internal_reg(reg::RGBAQ, 0x8020_60E0);
    gs.write_internal_reg(reg::XYZ2, 0);
    gs.write_internal_reg(reg::XYZ2, (512 * 16) | ((448 * 16) << 16));
    gs.begin_vblank();
    let mut shadow = GsState::new();
    assert!(gs.take_completed_frame_into(&mut shadow));
    for format in [ColorTargetFormat::Rgba8888, ColorTargetFormat::Bgra8888] {
        let mut vk = match VulkanGsRenderer::new_with_format(512, 448, format) {
            Ok(vk) => vk,
            Err(e) if !require_temporal => {
                eprintln!("Vulkan unavailable: {e}");
                return;
            }
            Err(e) => panic!("FSR validation requires Vulkan: {e}"),
        };
        let mut rgba = Vec::new();
        use FsrMode::{Fsr2, Fsr3, Fsr4, Off, Spatial};
        for fsr in [Off, Spatial, Fsr2, Fsr3, Fsr4, Off] {
            vk.set_upscale_config(UpscaleConfig {
                fsr,
                ..Default::default()
            });
            for frame in 0..4 {
                if frame == 2 {
                    vk.reset_upscale_history();
                }
                vk.render_scene(&shadow, Some(&mut rgba))
                    .expect("switch upscaler");
                let (w, h) = if fsr.enabled() {
                    (768, 672)
                } else {
                    (512, 448)
                };
                assert_eq!((vk.output_width(), vk.output_height()), (w, h));
                assert_eq!(rgba.len(), (w * h * 4) as usize);
                let mid = ((h / 2 * w + w / 2) * 4) as usize;
                let mut rgb = [rgba[mid], rgba[mid + 1], rgba[mid + 2]];
                if format == ColorTargetFormat::Bgra8888 {
                    rgb.reverse();
                }
                assert_eq!(rgba[mid + 3], 255, "{fsr:?} compositor alpha");
                assert!(
                    rgb[0] > 190 && rgb[1] > 60 && rgb[2] < 64,
                    "{fsr:?} {rgb:?}"
                );
                if !fsr.temporal() {
                    assert_eq!(vk.stats.fsr, fsr);
                } else if !runtime {
                    assert_eq!(vk.stats.fsr, Spatial);
                } else if require_temporal {
                    if fsr == Fsr4 && std::env::var_os("PS2_REQUIRE_FSR4").is_none() {
                        assert!(matches!(vk.stats.fsr, Fsr3 | Fsr4));
                    } else {
                        assert_eq!(vk.stats.fsr, fsr);
                    }
                }
            }
        }
    }
}
