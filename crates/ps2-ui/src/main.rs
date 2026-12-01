//! PCSX2-RS Bare-Metal PS2 Emulator & Reverse Engineering Studio built on `gpui-kit`.

#![forbid(unsafe_code)]

mod audio;

use std::sync::Arc;
use std::time::{Duration, Instant};

use audio::HostAudioOut;
use gpui_kit::assets::{AllAssets, IconName as LucideIcon};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::status_bar::StatusBar;
use gpui_kit::component::tab::{Tab, TabBar};
use gpui_kit::component::{
    ActiveTheme, Icon, Sizable, StyledExt as _, Theme, ThemeMode, TitleBar, h_flex, v_flex,
};
use gpui_kit::{actions, prelude::FluentBuilder as _, *};
use image::{Frame, RgbaImage};
use ps2_core::{GPR_NAMES, Ps2Machine, ee::cop0, pad_button};
use ps2_gs::{VulkanBackendInfo, VulkanGsRenderer, probe_vulkan};
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use ps2_jit::NativeJit;
use ps2_jit::{BlockCache, HostCpuCaps};
use ps2_re::{AnalysisReport, InsnCategory, decode_insn};
use smallvec::SmallVec;
use smol::Timer;

actions!(ps2_studio, [Quit]);

const FRAME_TICK: Duration = Duration::from_millis(16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReTab {
    Disasm = 0,
    Decompiler = 1,
    Memory = 2,
    GsDraws = 3,
}

impl ReTab {
    fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Disasm,
            1 => Self::Decompiler,
            2 => Self::Memory,
            3 => Self::GsDraws,
            _ => Self::Disasm,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemViewRegion {
    EeCode,
    GifPacketBuf,
    Scratchpad,
    GsVram,
}

impl MemViewRegion {
    const fn label(self) -> &'static str {
        match self {
            Self::EeCode => "EE .text (0x00100000)",
            Self::GifPacketBuf => "GIF Buf (0x00120000)",
            Self::Scratchpad => "Scratchpad (0x70000000)",
            Self::GsVram => "GS VRAM (0x000000)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngineMode {
    Interpreter,
    MicroIrJit,
    NativeX86Jit,
}

struct Ps2Studio {
    focus_handle: FocusHandle,
    audio_out: HostAudioOut,
    machine: Ps2Machine,
    jit_cache: BlockCache,
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    native_jit: Option<NativeJit>,
    vulkan_renderer: Option<VulkanGsRenderer>,
    use_vulkan_submit: bool,
    report: AnalysisReport,
    cpu_caps: HostCpuCaps,
    vulkan_info: VulkanBackendInfo,

    running: bool,
    engine_mode: EngineMode,
    active_tab: ReTab,
    mem_region: MemViewRegion,
    selected_fn_idx: usize,
    decompiled_cache: String,

    prev_gpr: [u128; 32],
    rgba_scratch: Vec<u8>,
    bgra_scratch: Vec<u8>,
    frame_image: Option<Arc<RenderImage>>,
    last_fps_sample: Instant,
    frames_in_window: u32,
    measured_fps: f32,
    status_note: String,
}

impl Ps2Studio {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut machine = Ps2Machine::new();
        let status_note = match std::env::args().nth(1) {
            Some(path) => match std::fs::read(&path) {
                Ok(bytes) if bytes.starts_with(&[0x7F, b'E', b'L', b'F']) => {
                    match machine.load_elf_bytes(&bytes) {
                        Ok(_) => format!("Loaded ELF: {path}"),
                        Err(e) => format!("ELF error ({e}); fell back to built-in demo"),
                    }
                }
                Ok(bytes)
                    if bytes.len() > 17 * 2048
                        && bytes[16 * 2048 + 1..16 * 2048 + 6] == *b"CD001" =>
                {
                    match machine.load_iso_bytes(&bytes) {
                        Ok((disc, boot)) => format!("Loaded ISO {} ({boot})", disc.volume_id),
                        Err(e) => format!("ISO error ({e}); fell back to built-in demo"),
                    }
                }
                Ok(bytes) => match machine.load_bios_bytes(&bytes) {
                    Ok(_) => format!("Loaded BIOS: {path}"),
                    Err(e) => format!("BIOS error ({e}); fell back to built-in demo"),
                },
                Err(e) => format!("Read error ({e}); fell back to built-in demo"),
            },
            None => {
                let _ = machine.load_builtin_demo();
                "Built-in Bare-Metal PS2 R5900 ELF Demo".to_string()
            }
        };

        if machine.loaded_elf.is_none() && machine.loaded_bios.is_none() {
            let _ = machine.load_builtin_demo();
        }

        // Render initial frame so viewport immediately displays live GS output on boot.
        machine.run_frame();

        let report = if let Some(elf) = &machine.loaded_elf {
            AnalysisReport::analyze_elf(elf, &machine.mem)
        } else if let Some(bios) = &machine.loaded_bios {
            AnalysisReport::analyze_bios(bios, &machine.mem)
        } else {
            AnalysisReport::default()
        };

        let selected_fn_idx = report
            .functions
            .iter()
            .position(|f| f.name == "render_frame")
            .unwrap_or(0);
        let decompiled_cache = report
            .decompile_index(selected_fn_idx)
            .unwrap_or_else(|| "// No function discovered".to_string());

        let prev_gpr = machine.ee.gpr;
        let cpu_caps = HostCpuCaps::detect();
        let vulkan_info = probe_vulkan();
        let vulkan_renderer = VulkanGsRenderer::new(machine.gs.fb_width, machine.gs.fb_height).ok();
        let use_vulkan_submit = vulkan_renderer.is_some();
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let native_jit = NativeJit::new(4 * 1024 * 1024).ok();
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let initial_engine = if native_jit.is_some() {
            EngineMode::NativeX86Jit
        } else {
            EngineMode::MicroIrJit
        };
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        let initial_engine = EngineMode::MicroIrJit;

        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        let mut studio = Self {
            focus_handle,
            audio_out: HostAudioOut::new(),
            machine,
            jit_cache: BlockCache::new(),
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            native_jit,
            vulkan_renderer,
            use_vulkan_submit,
            report,
            cpu_caps,
            vulkan_info,
            running: true,
            engine_mode: initial_engine,
            active_tab: ReTab::Disasm,
            mem_region: MemViewRegion::EeCode,
            selected_fn_idx,
            decompiled_cache,
            prev_gpr,
            rgba_scratch: Vec::new(),
            bgra_scratch: Vec::new(),
            frame_image: None,
            last_fps_sample: Instant::now(),
            frames_in_window: 0,
            measured_fps: 60.0,
            status_note,
        };
        studio.refresh_framebuffer_image();

        // Spawn 60 Hz frame ticker on the GPUI executor
        cx.spawn_in(window, async move |this, cx| {
            loop {
                Timer::after(FRAME_TICK).await;
                let ok = this.update(cx, |studio, cx| {
                    if studio.running {
                        studio.tick_frame();
                        cx.notify();
                    }
                });
                if ok.is_err() {
                    break;
                }
            }
        })
        .detach();

        studio
    }

    fn refresh_framebuffer_image(&mut self) {
        let w = self.machine.gs.fb_width.max(1);
        let h = self.machine.gs.fb_height.max(1);
        let used_gpu_raster = if self.use_vulkan_submit
            && let Some(vk) = &mut self.vulkan_renderer
            && !self.machine.gs.captured_draw_calls().is_empty()
            && vk
                .render_scene(&self.machine.gs, Some(&mut self.rgba_scratch))
                .is_ok()
        {
            // Convert GPU-rasterized RGBA8888 directly to GPUI BGRA8888
            self.bgra_scratch.resize(self.rgba_scratch.len(), 0);
            for (dst, px) in self
                .bgra_scratch
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(self.rgba_scratch.as_chunks::<4>().0.iter())
            {
                *dst = [px[2], px[1], px[0], 0xFF];
            }
            true
        } else {
            false
        };

        if !used_gpu_raster {
            self.machine.gs.scanout_bgra(&mut self.bgra_scratch);
        }

        if let Some(img_buf) = RgbaImage::from_raw(w, h, self.bgra_scratch.clone()) {
            let render_img = Arc::new(RenderImage::new(SmallVec::from_buf([Frame::new(img_buf)])));
            self.frame_image = Some(render_img);
        }
    }

    fn tick_frame(&mut self) {
        self.prev_gpr = self.machine.ee.gpr;
        match self.engine_mode {
            EngineMode::Interpreter => {
                self.machine.run_frame();
            }
            EngineMode::MicroIrJit => {
                let start_frame = self.machine.gs.stats.frames_presented;
                for _ in 0..120 {
                    if self.machine.ee.halted
                        || self.machine.gs.stats.frames_presented != start_frame
                    {
                        break;
                    }
                    self.jit_cache.execute_block(&mut self.machine);
                }
                if self.machine.gs.stats.frames_presented == start_frame {
                    self.machine.run_frame();
                }
            }
            EngineMode::NativeX86Jit => {
                let start_frame = self.machine.gs.stats.frames_presented;
                #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                if let Some(native) = &mut self.native_jit {
                    for _ in 0..120 {
                        if self.machine.ee.halted
                            || self.machine.gs.stats.frames_presented != start_frame
                        {
                            break;
                        }
                        native.execute_block(&mut self.machine);
                    }
                }
                if self.machine.gs.stats.frames_presented == start_frame {
                    self.machine.run_frame();
                }
            }
        }
        self.refresh_framebuffer_image();
        // Mix 1 NTSC frame of 48 kHz stereo SPU2 audio (48000 / 60 = 800 samples)
        if self.machine.spu2.active_voice_count() > 0 && !self.audio_out.muted {
            let pcm = self.machine.spu2.mix_samples(800);
            self.audio_out.push_stereo(pcm);
        }
        self.frames_in_window += 1;
        let dt = self.last_fps_sample.elapsed().as_secs_f32();
        if dt >= 0.5 {
            self.measured_fps = (self.frames_in_window as f32) / dt;
            self.frames_in_window = 0;
            self.last_fps_sample = Instant::now();
        }
    }

    fn step_insns(&mut self, count: usize) {
        self.running = false;
        self.prev_gpr = self.machine.ee.gpr;
        for _ in 0..count {
            self.machine.step();
        }
        self.refresh_framebuffer_image();
    }

    fn reset_machine(&mut self) {
        self.prev_gpr = [0; 32];
        self.machine.reset();
        self.jit_cache.clear();
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if let Some(native) = &mut self.native_jit {
            native.clear();
        }
        self.machine.run_frame();
        self.refresh_framebuffer_image();
    }

    fn map_key_to_pad(key: &str) -> Option<u16> {
        match key {
            "up" | "w" => Some(pad_button::UP),
            "down" | "s" => Some(pad_button::DOWN),
            "left" | "a" => Some(pad_button::LEFT),
            "right" | "d" => Some(pad_button::RIGHT),
            "z" | "k" => Some(pad_button::CROSS),
            "x" | "l" => Some(pad_button::CIRCLE),
            "c" | "j" => Some(pad_button::SQUARE),
            "v" | "i" => Some(pad_button::TRIANGLE),
            "enter" => Some(pad_button::START),
            "backspace" => Some(pad_button::SELECT),
            "q" => Some(pad_button::L1),
            "e" => Some(pad_button::R1),
            "1" => Some(pad_button::L2),
            "3" => Some(pad_button::R2),
            _ => None,
        }
    }

    fn format_pressed_buttons(&self) -> String {
        let pressed = !self.machine.sio2.pad0.buttons;
        if pressed == 0 {
            return "IDLE".to_string();
        }
        let mut names = Vec::new();
        for (mask, label) in [
            (pad_button::UP, "UP"),
            (pad_button::DOWN, "DN"),
            (pad_button::LEFT, "LT"),
            (pad_button::RIGHT, "RT"),
            (pad_button::CROSS, "X"),
            (pad_button::CIRCLE, "O"),
            (pad_button::SQUARE, "SQ"),
            (pad_button::TRIANGLE, "TR"),
            (pad_button::START, "ST"),
            (pad_button::SELECT, "SL"),
            (pad_button::L1, "L1"),
            (pad_button::R1, "R1"),
        ] {
            if (pressed & mask) != 0 {
                names.push(label);
            }
        }
        names.join("+")
    }

    fn select_function(&mut self, idx: usize) {
        self.selected_fn_idx = idx;
        self.decompiled_cache = self
            .report
            .decompile_index(idx)
            .unwrap_or_else(|| "// Unable to decompile selection".to_string());
    }

    fn primary_gpu_label(&self) -> String {
        if self.use_vulkan_submit
            && let Some(vk) = &self.vulkan_renderer
        {
            format!(
                "Vulkan (ash) · {} ({} us)",
                vk.stats.device_name, vk.stats.last_submit_us
            )
        } else if let Some(dev) = self.vulkan_info.devices.first() {
            format!("SW SIMD · GPU: {}", dev.name)
        } else {
            "GS Software SIMD".to_string()
        }
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let running = self.running;
        let engine_label = match self.engine_mode {
            EngineMode::Interpreter => "Engine: Interpreter",
            EngineMode::MicroIrJit => "Engine: Micro-IR",
            EngineMode::NativeX86Jit => "Engine: x86_64 JIT",
        };

        h_flex()
            .w_full()
            .px_3()
            .py_2()
            .gap_2()
            .items_center()
            .justify_between()
            .bg(theme.title_bar)
            .border_b_1()
            .border_color(theme.border)
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(
                        Button::new("btn-run-pause")
                            .primary()
                            .small()
                            .icon(if running {
                                Icon::new(LucideIcon::Pause)
                            } else {
                                Icon::new(LucideIcon::Play)
                            })
                            .label(if running { "Pause" } else { "Run" })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.running = !this.running;
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-step-1")
                            .small()
                            .icon(Icon::new(LucideIcon::StepForward))
                            .label("Step")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.step_insns(1);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-step-100")
                            .small()
                            .label("Step x100")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.step_insns(100);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-frame")
                            .small()
                            .icon(Icon::new(LucideIcon::SkipForward))
                            .label("Frame +1")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.running = false;
                                this.tick_frame();
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-reset")
                            .small()
                            .ghost()
                            .icon(Icon::new(LucideIcon::RotateCcw))
                            .label("Reset")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.reset_machine();
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-engine")
                            .small()
                            .ghost()
                            .icon(Icon::new(LucideIcon::Cpu))
                            .label(engine_label)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.engine_mode = match this.engine_mode {
                                    EngineMode::NativeX86Jit => EngineMode::MicroIrJit,
                                    EngineMode::MicroIrJit => EngineMode::Interpreter,
                                    EngineMode::Interpreter => EngineMode::NativeX86Jit,
                                };
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-gs-backend")
                            .small()
                            .ghost()
                            .icon(Icon::new(LucideIcon::Layers))
                            .label(if self.use_vulkan_submit {
                                "GS: Vulkan"
                            } else {
                                "GS: SW SIMD"
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                if this.vulkan_renderer.is_some() {
                                    this.use_vulkan_submit = !this.use_vulkan_submit;
                                    cx.notify();
                                }
                            })),
                    )
                    .child(
                        Button::new("btn-audio")
                            .small()
                            .ghost()
                            .tooltip(format!("SPU2 Host Audio ({})", self.audio_out.backend_name))
                            .label(if self.audio_out.muted {
                                "Audio: Off"
                            } else {
                                "Audio: 48kHz"
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.audio_out.muted = !this.audio_out.muted;
                                cx.notify();
                            })),
                    ),
            )
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(
                        div()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .bg(theme.secondary)
                            .text_color(theme.foreground)
                            .child(format!("{:.1} FPS", self.measured_fps)),
                    )
                    .child(
                        div()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .bg(theme.secondary)
                            .child(self.cpu_caps.simd_profile()),
                    )
                    .child(
                        div()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .bg(theme.secondary)
                            .child(self.primary_gpu_label()),
                    ),
            )
    }

    fn render_left_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let selected = self.selected_fn_idx;

        v_flex()
            .w(px(248.))
            .h_full()
            .border_r_1()
            .border_color(theme.border)
            .bg(theme.sidebar)
            .child(
                h_flex()
                    .px_3()
                    .py_2()
                    .gap_2()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.border)
                    .text_xs()
                    .font_semibold()
                    .text_color(theme.foreground)
                    .child(Icon::new(LucideIcon::FileCode).xsmall())
                    .child(format!("FUNCTIONS ({})", self.report.functions.len())),
            )
            .child(
                div()
                    .id("fn-list-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_1()
                    .children(self.report.functions.iter().enumerate().map(|(idx, f)| {
                        let is_sel = idx == selected;
                        let bg = if is_sel { theme.accent } else { theme.sidebar };
                        let fg = if is_sel {
                            theme.accent_foreground
                        } else {
                            theme.foreground
                        };
                        div()
                            .id(("fn-item", idx))
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(bg)
                            .text_color(fg)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.select_function(idx);
                                cx.notify();
                            }))
                            .child(
                                h_flex()
                                    .justify_between()
                                    .items_center()
                                    .text_xs()
                                    .child(div().font_semibold().child(f.name.clone()))
                                    .child(
                                        div()
                                            .text_color(theme.muted_foreground)
                                            .child(format!("{}B", f.end_addr - f.start_addr)),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .justify_between()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(format!("0x{:08X}", f.start_addr))
                                    .child(format!(
                                        "{} bb · {} xr",
                                        f.blocks.len(),
                                        f.callers.len()
                                    )),
                            )
                    })),
            )
            .child(
                v_flex()
                    .border_t_1()
                    .border_color(theme.border)
                    .p_2()
                    .gap_1()
                    .text_xs()
                    .child(
                        div()
                            .font_semibold()
                            .text_color(theme.foreground)
                            .child(format!(
                                "EE SYSCALLS ({})",
                                self.machine.syscall_log().len()
                            )),
                    )
                    .children(self.machine.syscall_log().iter().rev().take(6).map(|ev| {
                        h_flex()
                            .justify_between()
                            .text_color(theme.muted_foreground)
                            .child(format!("{} (0x{:02X})", ev.name, ev.code))
                            .child(format!("@{:06X}", ev.pc & 0xFF_FFFF))
                    })),
            )
    }

    fn render_viewport(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let gs = &self.machine.gs;

        v_flex()
            .w_full()
            .p_3()
            .gap_2()
            .border_b_1()
            .border_color(theme.border)
            .child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .text_xs()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .font_semibold()
                            .text_color(theme.foreground)
                            .child(Icon::new(LucideIcon::Layers).xsmall())
                            .child("GS LIVE VIEWPORT · GIF PATH 3"),
                    )
                    .child(
                        h_flex()
                            .gap_3()
                            .text_color(theme.muted_foreground)
                            .child(format!("{}x{}", gs.fb_width, gs.fb_height))
                            .child(format!("Frames: {}", gs.stats.frames_presented))
                            .child(format!("Draws: {}", gs.stats.draw_calls))
                            .child(format!(
                                "DMA: {} ({} qw)",
                                self.machine.dmac.total_transfers, self.machine.dmac.total_qwords
                            )),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .h(px(270.))
                    .rounded_md()
                    .bg(rgb(0x070B14))
                    .border_1()
                    .border_color(theme.border)
                    .flex()
                    .items_center()
                    .justify_center()
                    .overflow_hidden()
                    .map(|this| {
                        if let Some(frame) = &self.frame_image {
                            this.child(
                                img(frame.clone())
                                    .w(px(384.))
                                    .h(px(268.))
                                    .object_fit(ObjectFit::Contain),
                            )
                        } else {
                            this.child(
                                div()
                                    .text_sm()
                                    .text_color(theme.muted_foreground)
                                    .child("Waiting for first GS frame..."),
                            )
                        }
                    }),
            )
    }

    fn render_disasm_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let cur_pc = self.machine.ee.pc;

        let base_addr = self
            .report
            .functions
            .get(self.selected_fn_idx)
            .map(|f| f.start_addr)
            .unwrap_or(cur_pc & !3);

        let rows: Vec<_> = (0..40u32)
            .map(|i| {
                let pc = base_addr.wrapping_add(i * 4);
                let word = self.machine.mem.fetch_u32(pc);
                decode_insn(pc, word)
            })
            .collect();

        v_flex()
            .id("disasm-scroll")
            .size_full()
            .overflow_y_scroll()
            .p_2()
            .gap_0p5()
            .font_family("monospace")
            .text_xs()
            .children(rows.into_iter().map(|insn| {
                let is_pc = insn.pc == cur_pc;
                let has_bp = self.machine.breakpoints.contains(&insn.pc);
                let sym = self.report.symbol_map.get(&insn.pc).cloned();

                let mn_color = match insn.category {
                    InsnCategory::Call | InsnCategory::Jump => rgb(0x38BDF8),
                    InsnCategory::Branch => rgb(0xF59E0B),
                    InsnCategory::Return => rgb(0xF43F5E),
                    InsnCategory::Syscall => rgb(0xC084FC),
                    InsnCategory::Load | InsnCategory::Store => rgb(0x34D399),
                    InsnCategory::Nop => rgb(0x64748B),
                    _ => rgb(0xE2E8F0),
                };

                let row_bg = if is_pc {
                    rgba(0x38BDF82A)
                } else if has_bp {
                    rgba(0xF43F5E24)
                } else {
                    rgba(0x00000000)
                };

                let addr = insn.pc;
                v_flex()
                    .when_some(sym, |el, s| {
                        el.child(
                            div()
                                .pt_1()
                                .text_color(rgb(0x38BDF8))
                                .font_semibold()
                                .child(format!("{s}:")),
                        )
                    })
                    .child(
                        h_flex()
                            .id(("disasm-row", addr as usize))
                            .px_2()
                            .py_0p5()
                            .gap_3()
                            .rounded_xs()
                            .bg(row_bg)
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.machine.toggle_breakpoint(addr);
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .w(px(14.))
                                    .text_color(if has_bp {
                                        rgb(0xF43F5E).into()
                                    } else if is_pc {
                                        rgb(0x38BDF8).into()
                                    } else {
                                        theme.muted_foreground
                                    })
                                    .child(if has_bp {
                                        "●"
                                    } else if is_pc {
                                        "▶"
                                    } else {
                                        " "
                                    }),
                            )
                            .child(
                                div()
                                    .w(px(72.))
                                    .text_color(theme.muted_foreground)
                                    .child(format!("{:08X}", insn.pc)),
                            )
                            .child(
                                div()
                                    .w(px(72.))
                                    .text_color(theme.muted_foreground)
                                    .child(format!("{:08X}", insn.word)),
                            )
                            .child(
                                div()
                                    .w(px(64.))
                                    .font_semibold()
                                    .text_color(mn_color)
                                    .child(insn.mnemonic),
                            )
                            .child(div().text_color(theme.foreground).child(insn.operands)),
                    )
            }))
    }

    fn render_decompiler_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        v_flex()
            .id("decomp-scroll")
            .size_full()
            .overflow_y_scroll()
            .p_3()
            .gap_0p5()
            .font_family("monospace")
            .text_xs()
            .children(self.decompiled_cache.lines().enumerate().map(|(i, line)| {
                let color = if line.trim_start().starts_with("//") {
                    rgb(0x64748B)
                } else if line.contains("ee_syscall_") {
                    rgb(0xC084FC)
                } else if line.contains("GS_") || line.contains("D2_") {
                    rgb(0x34D399)
                } else if line.starts_with("void ") || line.starts_with("loc_") {
                    rgb(0x38BDF8)
                } else {
                    theme.foreground.into()
                };
                h_flex()
                    .gap_3()
                    .child(
                        div()
                            .w(px(28.))
                            .text_color(theme.muted_foreground)
                            .child(format!("{:>3}", i + 1)),
                    )
                    .child(div().text_color(color).child(line.to_string()))
            }))
    }

    fn render_memory_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let (base_addr, slice): (u32, &[u8]) = match self.mem_region {
            MemViewRegion::EeCode => (
                0x0010_0000,
                self.machine.mem.read_slice(0x0010_0000, 512).unwrap_or(&[]),
            ),
            MemViewRegion::GifPacketBuf => (
                0x0012_0000,
                self.machine.mem.read_slice(0x0012_0000, 512).unwrap_or(&[]),
            ),
            MemViewRegion::Scratchpad => (0x7000_0000, &self.machine.mem.scratchpad()[..512]),
            MemViewRegion::GsVram => (0x0000_0000, &self.machine.gs.vram()[..512]),
        };

        let mut rows = Vec::new();
        for (idx, chunk) in slice.chunks(16).enumerate() {
            let addr = base_addr.wrapping_add((idx * 16) as u32);
            let hex: String = chunk
                .iter()
                .map(|b| format!("{b:02X}"))
                .collect::<Vec<_>>()
                .join(" ");
            let ascii: String = chunk
                .iter()
                .map(|&b| {
                    if (0x20..=0x7E).contains(&b) {
                        b as char
                    } else {
                        '.'
                    }
                })
                .collect();
            rows.push((addr, hex, ascii));
        }

        v_flex()
            .size_full()
            .child(
                h_flex()
                    .px_2()
                    .py_1()
                    .gap_1()
                    .border_b_1()
                    .border_color(theme.border)
                    .children(
                        [
                            MemViewRegion::EeCode,
                            MemViewRegion::GifPacketBuf,
                            MemViewRegion::Scratchpad,
                            MemViewRegion::GsVram,
                        ]
                        .into_iter()
                        .enumerate()
                        .map(|(i, r)| {
                            let active = self.mem_region == r;
                            Button::new(("mem-region", i))
                                .xsmall()
                                .map(|b| if active { b.primary() } else { b.ghost() })
                                .label(r.label())
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.mem_region = r;
                                    cx.notify();
                                }))
                        }),
                    ),
            )
            .child(
                v_flex()
                    .id("mem-hex-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_2()
                    .gap_0p5()
                    .font_family("monospace")
                    .text_xs()
                    .children(rows.into_iter().map(|(addr, hex, ascii)| {
                        h_flex()
                            .gap_3()
                            .child(
                                div()
                                    .w(px(72.))
                                    .text_color(rgb(0x38BDF8))
                                    .child(format!("{addr:08X}")),
                            )
                            .child(div().text_color(theme.foreground).child(hex))
                            .child(div().text_color(theme.muted_foreground).child(ascii))
                    })),
            )
    }

    fn render_gs_draws_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let draws = self.machine.gs.captured_draw_calls();

        v_flex()
            .id("gs-draws-scroll")
            .size_full()
            .overflow_y_scroll()
            .p_2()
            .gap_1()
            .font_family("monospace")
            .text_xs()
            .children(draws.iter().map(|d| {
                let c = d.vertices[0].rgba;
                let swatch = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
                h_flex()
                    .px_2()
                    .py_1()
                    .gap_3()
                    .items_center()
                    .rounded_sm()
                    .bg(theme.secondary)
                    .child(
                        div()
                            .w(px(12.))
                            .h(px(12.))
                            .rounded_xs()
                            .bg(rgb(swatch))
                            .border_1()
                            .border_color(theme.border),
                    )
                    .child(
                        div()
                            .w(px(48.))
                            .text_color(theme.muted_foreground)
                            .child(format!("#{}", d.index)),
                    )
                    .child(
                        div()
                            .w(px(120.))
                            .font_semibold()
                            .text_color(rgb(0x38BDF8))
                            .child(format!(
                                "{}{}",
                                d.prim.label(),
                                if d.gouraud { " [G]" } else { "" }
                            )),
                    )
                    .child(div().text_color(theme.foreground).child(format!(
                        "v0=({},{}) v1=({},{}) · {} px",
                        d.vertices[0].x,
                        d.vertices[0].y,
                        d.vertices[1].x,
                        d.vertices[1].y,
                        d.pixels_written
                    )))
            }))
    }

    fn render_right_registers(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let ee = &self.machine.ee;

        v_flex()
            .w(px(276.))
            .h_full()
            .border_l_1()
            .border_color(theme.border)
            .bg(theme.sidebar)
            .child(
                h_flex()
                    .px_3()
                    .py_2()
                    .gap_2()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.border)
                    .text_xs()
                    .font_semibold()
                    .text_color(theme.foreground)
                    .child(Icon::new(LucideIcon::Cpu).xsmall())
                    .child("EE R5900 REGISTERS (128-BIT)"),
            )
            .child(
                v_flex()
                    .p_2()
                    .gap_1()
                    .border_b_1()
                    .border_color(theme.border)
                    .font_family("monospace")
                    .text_xs()
                    .child(
                        h_flex()
                            .justify_between()
                            .child(div().text_color(theme.muted_foreground).child("PC"))
                            .child(
                                div()
                                    .font_semibold()
                                    .text_color(rgb(0x38BDF8))
                                    .child(format!("0x{:08X}", ee.pc)),
                            ),
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child("COP0.PRId / STAT"),
                            )
                            .child(div().text_color(theme.foreground).child(format!(
                                "{:04X} / {:08X}",
                                ee.cop0[cop0::PRID] & 0xFFFF,
                                ee.cop0[cop0::STATUS]
                            ))),
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child("Cycles / Insns"),
                            )
                            .child(div().text_color(theme.foreground).child(format!(
                                "{} / {}",
                                self.machine.scheduler.cycle(),
                                ee.insns_executed
                            ))),
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child("JIT Code / Fused"),
                            )
                            .child(div().text_color(rgb(0x34D399)).child({
                                #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                                if self.engine_mode == EngineMode::NativeX86Jit
                                    && let Some(nj) = &self.native_jit
                                {
                                    format!(
                                        "{}B · {} blk/{}c",
                                        nj.stats.code_bytes_emitted,
                                        nj.stats.blocks_compiled,
                                        nj.stats.total_fused_consts
                                    )
                                } else {
                                    format!(
                                        "{} blk / {} const",
                                        self.jit_cache.stats.blocks_compiled,
                                        self.jit_cache.stats.total_fused_consts
                                    )
                                }
                                #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
                                {
                                    format!(
                                        "{} blk / {} const",
                                        self.jit_cache.stats.blocks_compiled,
                                        self.jit_cache.stats.total_fused_consts
                                    )
                                }
                            })),
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child("TLB / IOP / SIF"),
                            )
                            .child(div().text_color(theme.foreground).child(format!(
                                "{}t · {:04X} · {}w",
                                ee.tlb.active_count(),
                                self.machine.iop.pc & 0xFFFF,
                                self.machine.hw.sif.ee_to_iop_words
                                    + self.machine.hw.sif.iop_to_ee_words
                            ))),
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child("VU1 / VIF1 / GPU"),
                            )
                            .child(div().text_color(rgb(0x38BDF8)).child(format!(
                                "{}x · {}m · {}Δ",
                                self.machine.vu1.xgkick_count,
                                self.machine.vif1.mscal_launches,
                                self.vulkan_renderer
                                    .as_ref()
                                    .map(|v| v.stats.gpu_triangles_drawn)
                                    .unwrap_or(0)
                            ))),
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child("SPU2 / PAD0"),
                            )
                            .child(div().text_color(theme.foreground).child(format!(
                                "{}v · {}",
                                self.machine.spu2.active_voice_count(),
                                self.format_pressed_buttons()
                            ))),
                    ),
            )
            .child(
                v_flex()
                    .id("gpr-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_2()
                    .gap_0p5()
                    .font_family("monospace")
                    .text_xs()
                    .children((0..32usize).map(|idx| {
                        let val = ee.gpr[idx];
                        let changed = val != self.prev_gpr[idx];
                        let lo64 = val as u64;
                        h_flex()
                            .px_1()
                            .justify_between()
                            .rounded_xs()
                            .when(changed, |el| el.bg(rgba(0x10B98122)))
                            .child(
                                div()
                                    .w(px(50.))
                                    .text_color(if changed {
                                        rgb(0x34D399).into()
                                    } else {
                                        theme.muted_foreground
                                    })
                                    .child(format!("${}", GPR_NAMES[idx])),
                            )
                            .child(
                                div()
                                    .text_color(if changed {
                                        rgb(0x34D399).into()
                                    } else {
                                        theme.foreground
                                    })
                                    .child(format!("{lo64:016X}")),
                            )
                    })),
            )
    }
}

impl Render for Ps2Studio {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bg = cx.theme().background;
        let fg = cx.theme().foreground;
        let muted_fg = cx.theme().muted_foreground;
        let active_tab_idx = self.active_tab as usize;

        let toolbar = self.render_toolbar(cx);
        let left_sidebar = self.render_left_sidebar(cx);
        let viewport = self.render_viewport(cx);
        let active_pane = match self.active_tab {
            ReTab::Disasm => self.render_disasm_pane(cx).into_any_element(),
            ReTab::Decompiler => self.render_decompiler_pane(cx).into_any_element(),
            ReTab::Memory => self.render_memory_pane(cx).into_any_element(),
            ReTab::GsDraws => self.render_gs_draws_pane(cx).into_any_element(),
        };
        let right_registers = self.render_right_registers(cx);

        v_flex()
            .id("ps2-studio-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                if let Some(mask) = Self::map_key_to_pad(ev.keystroke.key.as_str()) {
                    this.machine.sio2.pad0.set_button(mask, true);
                    cx.notify();
                }
            }))
            .on_key_up(cx.listener(|this, ev: &KeyUpEvent, _, cx| {
                if let Some(mask) = Self::map_key_to_pad(ev.keystroke.key.as_str()) {
                    this.machine.sio2.pad0.set_button(mask, false);
                    cx.notify();
                }
            }))
            .size_full()
            .bg(bg)
            .text_color(fg)
            .child(
                TitleBar::new().child(
                    h_flex()
                        .w_full()
                        .px_3()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .child(
                            h_flex()
                                .gap_2()
                                .items_center()
                                .font_semibold()
                                .child("PCSX2-RS · Bare-Metal PS2 Studio"),
                        )
                        .child(div().text_color(muted_fg).child(self.status_note.clone())),
                ),
            )
            .child(toolbar)
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(left_sidebar)
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .child(viewport)
                            .child(
                                TabBar::new("re-tabs")
                                    .selected_index(active_tab_idx)
                                    .on_click(cx.listener(|this, idx: &usize, _, cx| {
                                        this.active_tab = ReTab::from_index(*idx);
                                        cx.notify();
                                    }))
                                    .child(Tab::new().label("Disassembler (R5900)"))
                                    .child(Tab::new().label("Decompiler (C-like)"))
                                    .child(Tab::new().label("Memory Hex"))
                                    .child(Tab::new().label("GS Draw Calls")),
                            )
                            .child(div().flex_1().min_h_0().w_full().child(active_pane)),
                    )
                    .child(right_registers),
            )
            .child(
                StatusBar::new()
                    .left(
                        div()
                            .text_xs()
                            .text_color(if self.running {
                                rgb(0x34D399)
                            } else {
                                rgb(0xF59E0B)
                            })
                            .child(if self.running {
                                "● RUNNING"
                            } else {
                                "❚❚ PAUSED"
                            }),
                    )
                    .left(div().text_xs().text_color(muted_fg).child(format!(
                        "Breakpoints: {} · Target: 2c / 4GB Bare-Metal",
                        self.machine.breakpoints.len()
                    )))
                    .child(div().text_xs().text_color(muted_fg).child(format!(
                        "Pixels Rasterized: {}",
                        self.machine.gs.stats.pixels_rasterized
                    ))),
            )
    }
}

fn main() {
    let app = gpui_kit::application().with_assets(AllAssets);

    app.run(move |cx| {
        gpui_kit::init(cx);

        cx.bind_keys([
            #[cfg(target_os = "macos")]
            KeyBinding::new("cmd-q", Quit, None),
            #[cfg(not(target_os = "macos"))]
            KeyBinding::new("alt-f4", Quit, None),
        ]);
        cx.on_action(|_: &Quit, cx: &mut App| cx.quit());

        let window_options = WindowOptions {
            window_bounds: Some(WindowBounds::centered(None, size(px(1280.), px(800.)), cx)),
            ..TitleBar::window_options()
        };

        gpui_kit::open_window(window_options, cx, |window, cx| {
            window.activate_window();
            window.set_window_title("PCSX2-RS · Bare-Metal PS2 Studio");
            Theme::change(ThemeMode::Dark, Some(window), cx);
            cx.new(|cx| Ps2Studio::new(window, cx))
        })
        .expect("failed to open PCSX2-RS Studio window");
    });
}
