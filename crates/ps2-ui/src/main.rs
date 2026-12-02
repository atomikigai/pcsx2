//! PCSX2-RS Bare-Metal PS2 Emulator & Reverse Engineering Studio built on `gpui-kit`.

#![forbid(unsafe_code)]

mod audio;

use std::collections::BTreeMap;
use std::path::Path;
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
use ps2_core::{CdvdDiscType, GPR_NAMES, Ps2Machine, ee::cop0, pad_button};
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
    selected_insn_addr: u32,
    live_patches: BTreeMap<u32, u32>,
    quick_save_slot: Option<Vec<u8>>,
    decompiled_cache: String,

    prev_gpr: [u128; 32],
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
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut primary: Option<String> = None;
        let mut iso_mount: Option<String> = None;
        let mut fast_boot = false;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--iso" if i + 1 < args.len() => {
                    iso_mount = Some(args[i + 1].clone());
                    i += 2;
                }
                "--fast-boot" => {
                    fast_boot = true;
                    i += 1;
                }
                other if !other.starts_with("--") && primary.is_none() => {
                    primary = Some(other.to_string());
                    i += 1;
                }
                _ => {
                    i += 1;
                }
            }
        }
        let mut status_note = match primary {
            Some(path) => Self::load_bytes_into_machine(&mut machine, Path::new(&path)),
            None => {
                let _ = machine.load_builtin_demo();
                "Built-in Bare-Metal PS2 R5900 ELF Demo".to_string()
            }
        };
        if let Some(iso_path) = iso_mount {
            match machine.mount_iso_file(Path::new(&iso_path)) {
                Ok(disc) => {
                    let vid = if disc.volume_id.is_empty() {
                        Path::new(&iso_path)
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("DVD")
                            .to_string()
                    } else {
                        disc.volume_id.clone()
                    };
                    let boot = if fast_boot {
                        machine.enable_fast_boot().unwrap_or_default()
                    } else {
                        String::new()
                    };
                    status_note = if boot.is_empty() {
                        format!("{status_note} + ISO {vid}")
                    } else {
                        format!("FastBoot {vid} ({boot})")
                    };
                }
                Err(e) => status_note = format!("ISO mount error ({e})"),
            }
        }

        if machine.loaded_elf.is_none() && machine.loaded_bios.is_none() {
            let _ = machine.load_builtin_demo();
        }

        // Render initial frame for ELFs; let BIOS boot cleanly with exact 295 MHz JIT timing.
        if machine.loaded_bios.is_none() {
            machine.run_frame();
        }

        let report = Self::build_report(&machine);
        let selected_fn_idx = report
            .functions
            .iter()
            .position(|f| f.name == "render_frame")
            .unwrap_or(0);
        let selected_insn_addr = report
            .functions
            .get(selected_fn_idx)
            .map(|f| f.start_addr)
            .unwrap_or(machine.ee.pc & !3);
        let decompiled_cache = report
            .decompile_index(selected_fn_idx)
            .unwrap_or_else(|| "// No function discovered".to_string());

        let prev_gpr = machine.ee.gpr;
        let cpu_caps = HostCpuCaps::detect();
        let vulkan_info = probe_vulkan();
        // Zero-swizzle native BGRA8888 Vulkan render target (+ DMA-BUF export on supported GPUs)
        let vulkan_renderer =
            VulkanGsRenderer::new_bgra(machine.gs.fb_width, machine.gs.fb_height).ok();
        let use_vulkan_submit = vulkan_renderer.is_some();
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let native_jit = NativeJit::new(16 * 1024 * 1024).ok();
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
            selected_insn_addr,
            live_patches: BTreeMap::new(),
            quick_save_slot: None,
            decompiled_cache,
            prev_gpr,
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

    fn build_report(machine: &Ps2Machine) -> AnalysisReport {
        if let Some(elf) = &machine.loaded_elf {
            AnalysisReport::analyze_elf(elf, &machine.mem)
        } else if let Some(bios) = &machine.loaded_bios {
            AnalysisReport::analyze_bios(bios, &machine.mem)
        } else {
            AnalysisReport::default()
        }
    }

    fn load_bytes_into_machine(machine: &mut Ps2Machine, path: &Path) -> String {
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("binary");
        if std::fs::metadata(path).is_ok_and(|m| m.len() > 17 * 2048)
            && ps2_core::Iso9660Disc::parse_file(path).is_ok()
        {
            return match machine.load_iso_file(path) {
                Ok((disc, boot)) => format!("Loaded ISO {} ({boot})", disc.volume_id),
                Err(e) => format!("ISO error ({e})"),
            };
        }
        match std::fs::read(path) {
            Ok(bytes) if bytes.starts_with(&[0x7F, b'E', b'L', b'F']) => {
                match machine.load_elf_bytes(&bytes) {
                    Ok(_) => format!("Loaded ELF: {label}"),
                    Err(e) => format!("ELF error ({e})"),
                }
            }
            Ok(bytes) => match machine.load_bios_bytes(&bytes) {
                Ok(info) => format!(
                    "Loaded BIOS {} ({label})",
                    info.romver.as_deref().unwrap_or("ROM")
                ),
                Err(e) => format!("BIOS error ({e})"),
            },
            Err(e) => format!("Read error ({e})"),
        }
    }

    fn invalidate_jit_caches(&mut self) {
        self.jit_cache.clear();
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if let Some(native) = &mut self.native_jit {
            native.clear();
        }
    }

    fn refresh_re_views(&mut self) {
        self.report = Self::build_report(&self.machine);
        if self.selected_fn_idx >= self.report.functions.len() {
            self.selected_fn_idx = 0;
        }
        self.decompiled_cache = self
            .report
            .decompile_index(self.selected_fn_idx)
            .unwrap_or_else(|| "// No function discovered".to_string());
    }

    fn load_file_path(&mut self, path: &Path) {
        self.status_note = Self::load_bytes_into_machine(&mut self.machine, path);
        self.live_patches.clear();
        self.invalidate_jit_caches();
        self.machine.run_frame();
        self.refresh_re_views();
        if let Some(f) = self.report.functions.get(self.selected_fn_idx) {
            self.selected_insn_addr = f.start_addr;
        } else {
            self.selected_insn_addr = self.machine.ee.pc & !3;
        }
        self.refresh_framebuffer_image();
    }

    fn open_file_dialog(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open PS2 ELF, ISO/BIN, or BIOS ROM".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await
                && let Some(path) = paths.into_iter().next()
            {
                let _ = this.update(cx, |studio, cx| {
                    studio.load_file_path(&path);
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn export_decompiled_c(&mut self, cx: &mut Context<Self>) {
        let fn_name = self
            .report
            .functions
            .get(self.selected_fn_idx)
            .map(|f| f.name.clone())
            .unwrap_or_else(|| "ps2_func".to_string());
        let suggested = format!("{fn_name}.c");
        let export_body = format!(
            "/* Exported by PCSX2-RS Bare-Metal PS2 Studio */\n/* Function: {fn_name} */\n\n{}\n",
            self.decompiled_cache
        );
        let dir = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let res = std::fs::write(&path, export_body);
                let _ = this.update(cx, |studio, cx| {
                    studio.status_note = match res {
                        Ok(()) => format!("Exported C: {}", path.display()),
                        Err(e) => format!("Export error: {e}"),
                    };
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn apply_live_patch(&mut self, addr: u32, new_word: u32) {
        let aligned = addr & !3;
        if let Some(prev) = self.machine.mem.patch_u32(aligned, new_word) {
            self.live_patches.entry(aligned).or_insert(prev);
            self.invalidate_jit_caches();
            self.refresh_re_views();
            self.status_note =
                format!("Patched 0x{aligned:08X} -> 0x{new_word:08X} (JIT invalidated)");
        } else {
            self.status_note = format!("0x{aligned:08X} is read-only (BIOS/MMIO)");
        }
    }

    fn revert_patch(&mut self, addr: u32) {
        let aligned = addr & !3;
        if let Some(orig) = self.live_patches.remove(&aligned) {
            let _ = self.machine.mem.patch_u32(aligned, orig);
            self.invalidate_jit_caches();
            self.refresh_re_views();
            self.status_note = format!("Reverted patch at 0x{aligned:08X} -> 0x{orig:08X}");
        }
    }

    fn revert_all_patches(&mut self) {
        if self.live_patches.is_empty() {
            return;
        }
        let patches: Vec<(u32, u32)> = self.live_patches.iter().map(|(&a, &w)| (a, w)).collect();
        self.live_patches.clear();
        for (addr, orig) in patches {
            let _ = self.machine.mem.patch_u32(addr, orig);
        }
        self.invalidate_jit_caches();
        self.refresh_re_views();
        self.status_note = "Reverted all live RAM patches (JIT invalidated)".to_string();
    }

    fn refresh_framebuffer_image(&mut self) {
        let w = self.machine.gs.fb_width.max(1);
        let h = self.machine.gs.fb_height.max(1);
        let expected_len = (w as usize) * (h as usize) * 4;
        let mut bgra_buf = std::mem::take(&mut self.bgra_scratch);
        if bgra_buf.capacity() < expected_len {
            bgra_buf.reserve(expected_len - bgra_buf.len());
        }

        // Native GPU `B8G8R8A8_UNORM` rasterization with 128-slot multi-texture LRU cache,
        // dynamic resolution switches (640x256 interlaced OSDSYS / 512x512 PAL), and Context 2
        // double-buffer filtering. Falls back cleanly to full-VRAM GS scanout when a frame has
        // no captured draw calls or performs direct Host->VRAM framebuffer BITBLTs (e.g. FMVs).
        let used_gpu_raster = self.use_vulkan_submit
            && self.machine.gs.presentable_fb_blits() == 0
            && self.vulkan_renderer.as_mut().is_some_and(|vk| {
                !self.machine.gs.presentable_draw_calls().is_empty()
                    && vk
                        .render_scene(&self.machine.gs, Some(&mut bgra_buf))
                        .is_ok()
                    && bgra_buf.len() == expected_len
            });

        if !used_gpu_raster {
            self.machine.gs.scanout_bgra(&mut bgra_buf);
        }

        // Pass buffer ownership directly into `RgbaImage::from_raw` (0 `.clone()` per frame!)
        if let Some(img_buf) = RgbaImage::from_raw(w, h, bgra_buf) {
            let render_img = Arc::new(RenderImage::new(SmallVec::from_buf([Frame::new(img_buf)])));
            self.frame_image = Some(render_img);
        }
    }

    fn tick_frame(&mut self) {
        self.prev_gpr = self.machine.ee.gpr;
        self.machine.gs.skip_main_fb_sw_raster =
            self.use_vulkan_submit && self.vulkan_renderer.is_some();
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
                    if self.machine.loaded_bios.is_some() {
                        // Run 1 real-time PS2 frame (~4.9M EE cycles @ 295 MHz / 60 Hz) per UI tick.
                        // `GsState::begin_vblank()` automatically double-buffers draw calls at VBlank.
                        let mut ran = 0u64;
                        while ran < 4_915_200 && !self.machine.ee.halted {
                            let step = native.execute_budget(&mut self.machine, 65_536) as u64;
                            if step == 0 {
                                break;
                            }
                            ran += step;
                        }
                    } else {
                        for _ in 0..120 {
                            if self.machine.ee.halted
                                || self.machine.gs.stats.frames_presented != start_frame
                            {
                                break;
                            }
                            native.execute_block(&mut self.machine);
                        }
                        if self.machine.gs.stats.frames_presented == start_frame {
                            self.machine.run_frame();
                        }
                    }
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

    fn quick_save_state(&mut self) {
        let blob = self.machine.save_state_bytes();
        let kib = (blob.len() as f64) / 1024.0;
        let frame = self.machine.gs.stats.frames_presented;
        let pc = self.machine.ee.pc;
        self.quick_save_slot = Some(blob);
        self.status_note =
            format!("Quick Save [Slot 0] · {kib:.1} KiB · Frame {frame} · PC 0x{pc:08X}");
    }

    fn quick_load_state(&mut self) {
        let Some(blob) = self.quick_save_slot.clone() else {
            self.status_note = "Quick Load: Slot 0 empty (press F5 to save)".to_string();
            return;
        };
        match self.machine.load_state_bytes(&blob) {
            Ok(()) => {
                self.invalidate_jit_caches();
                self.prev_gpr = self.machine.ee.gpr;
                self.refresh_framebuffer_image();
                self.refresh_re_views();
                self.status_note = format!(
                    "Quick Load [Slot 0] restored · Frame {} · PC 0x{:08X}",
                    self.machine.gs.stats.frames_presented, self.machine.ee.pc
                );
            }
            Err(err) => {
                self.status_note = format!("Quick Load error: {err}");
            }
        }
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
        if let Some(f) = self.report.functions.get(idx) {
            self.selected_insn_addr = f.start_addr;
        }
        self.decompiled_cache = self
            .report
            .decompile_index(idx)
            .unwrap_or_else(|| "// Unable to decompile selection".to_string());
    }

    fn primary_gpu_label(&self) -> String {
        if self.use_vulkan_submit
            && let Some(vk) = &self.vulkan_renderer
        {
            let mode = match (vk.stats.native_bgra, vk.stats.dmabuf_capable) {
                (true, true) => "Vulkan BGRA · DMA-BUF",
                (true, false) => "Vulkan BGRA",
                (false, true) => "Vulkan · DMA-BUF",
                (false, false) => "Vulkan (ash)",
            };
            format!(
                "{mode} · {} ({} us · {} tex)",
                vk.stats.device_name, vk.stats.last_submit_us, vk.stats.cached_textures
            )
        } else if let Some(dev) = self.vulkan_info.devices.first() {
            format!("SW SIMD · GPU: {}", dev.name)
        } else {
            "GS Software SIMD".to_string()
        }
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let savestate_controls = self.render_savestate_controls(cx);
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
                        Button::new("btn-open-file")
                            .small()
                            .ghost()
                            .icon(Icon::new(LucideIcon::FolderOpen))
                            .label("Open")
                            .tooltip("Open PS2 ELF, ISO/BIN, or BIOS ROM")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_file_dialog(cx);
                            })),
                    )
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
                    )
                    .child(savestate_controls),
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

    fn render_savestate_controls(&self, cx: &mut Context<Self>) -> AnyElement {
        h_flex()
            .gap_1()
            .items_center()
            .child(
                Button::new("btn-quick-save")
                    .small()
                    .ghost()
                    .tooltip("Save State to Slot 0 (F5)")
                    .label("Save (F5)")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.quick_save_state();
                        cx.notify();
                    })),
            )
            .child(
                Button::new("btn-quick-load")
                    .small()
                    .ghost()
                    .tooltip("Restore State from Slot 0 (F8)")
                    .label(if self.quick_save_slot.is_some() {
                        "Load (F8) ●"
                    } else {
                        "Load (F8)"
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.quick_load_state();
                        cx.notify();
                    })),
            )
            .into_any_element()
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
                    .h(px(320.))
                    .rounded_md()
                    .bg(rgb(0x070B14))
                    .border_1()
                    .border_color(theme.border)
                    .flex()
                    .items_center()
                    .justify_center()
                    .overflow_hidden()
                    .map(|this| {
                        if gs.stats.draw_calls == 0 && !self.machine.hw.ee_stdout.is_empty() {
                            let bios_hdr = self
                                .machine
                                .loaded_bios
                                .as_ref()
                                .map(|b| {
                                    format!(
                                        "PS2 BIOS {} ({}) · {} ROMDIR modules · IOP POST2: {:?}",
                                        b.version_str,
                                        b.region,
                                        b.modules.len(),
                                        self.machine.iop.post_codes
                                    )
                                })
                                .unwrap_or_else(|| "EE Serial Console (0x1000_F180)".to_string());
                            let lines: Vec<String> = self
                                .machine
                                .hw
                                .ee_stdout
                                .lines()
                                .map(|l| l.trim_end_matches('\r').to_string())
                                .filter(|l| !l.is_empty())
                                .collect();
                            this.items_start().justify_start().p_3().child(
                                v_flex()
                                    .w_full()
                                    .gap_0p5()
                                    .font_family("monospace")
                                    .text_xs()
                                    .child(
                                        div()
                                            .text_color(rgb(0x38BDF8))
                                            .font_semibold()
                                            .pb_1()
                                            .child(bios_hdr),
                                    )
                                    .children(
                                        lines.into_iter().take(15).map(|line| {
                                            div().text_color(rgb(0x86EFAC)).child(line)
                                        }),
                                    ),
                            )
                        } else if let Some(frame) = &self.frame_image {
                            this.child(
                                img(frame.clone())
                                    .w(px(416.))
                                    .h(px(312.))
                                    .object_fit(ObjectFit::Fill),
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
        let sel_addr = self.selected_insn_addr;
        let sel_word = self.machine.mem.fetch_u32(sel_addr);
        let sel_is_patched = self.live_patches.contains_key(&sel_addr);
        let total_patches = self.live_patches.len();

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
            .size_full()
            .child(
                h_flex()
                    .px_2()
                    .py_1()
                    .gap_2()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border)
                    .bg(theme.sidebar)
                    .text_xs()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .font_family("monospace")
                            .child(
                                div()
                                    .text_color(rgb(0xF59E0B))
                                    .font_semibold()
                                    .child(format!("PATCH @ 0x{sel_addr:08X}")),
                            )
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child(format!("0x{sel_word:08X}")),
                            ),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .child(
                                Button::new("btn-patch-nop")
                                    .xsmall()
                                    .ghost()
                                    .label("NOP")
                                    .tooltip("Patch selected instruction to NOP (0x00000000)")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.apply_live_patch(sel_addr, 0x0000_0000);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("btn-patch-ret")
                                    .xsmall()
                                    .ghost()
                                    .label("RET")
                                    .tooltip("Patch selected instruction to jr $ra (0x03E00008)")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.apply_live_patch(sel_addr, 0x03E0_0008);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("btn-patch-inc")
                                    .xsmall()
                                    .ghost()
                                    .label("Imm +1")
                                    .tooltip("Increment immediate / opcode word by +1")
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.apply_live_patch(sel_addr, sel_word.wrapping_add(1));
                                        cx.notify();
                                    })),
                            )
                            .when(sel_is_patched, |el| {
                                el.child(
                                    Button::new("btn-patch-revert-one")
                                        .xsmall()
                                        .ghost()
                                        .label("Revert")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.revert_patch(sel_addr);
                                            cx.notify();
                                        })),
                                )
                            })
                            .when(total_patches > 0, |el| {
                                el.child(
                                    Button::new("btn-patch-revert-all")
                                        .xsmall()
                                        .ghost()
                                        .label(format!("Revert All ({total_patches})"))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.revert_all_patches();
                                            cx.notify();
                                        })),
                                )
                            }),
                    ),
            )
            .child(
                v_flex()
                    .id("disasm-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_2()
                    .gap_0p5()
                    .font_family("monospace")
                    .text_xs()
                    .children(rows.into_iter().map(|insn| {
                        let is_pc = insn.pc == cur_pc;
                        let is_sel = insn.pc == sel_addr;
                        let is_patched = self.live_patches.contains_key(&insn.pc);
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
                        } else if is_patched {
                            rgba(0xF59E0B22)
                        } else if is_sel {
                            rgba(0x94A3B824)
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
                                        this.selected_insn_addr = addr;
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .id(("bp-gutter", addr as usize))
                                            .w(px(16.))
                                            .cursor_pointer()
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.machine.toggle_breakpoint(addr);
                                                this.selected_insn_addr = addr;
                                                cx.notify();
                                            }))
                                            .text_color(if has_bp {
                                                rgb(0xF43F5E).into()
                                            } else if is_patched {
                                                rgb(0xF59E0B).into()
                                            } else if is_pc {
                                                rgb(0x38BDF8).into()
                                            } else {
                                                theme.muted_foreground
                                            })
                                            .child(if has_bp {
                                                "●"
                                            } else if is_patched {
                                                "✎"
                                            } else if is_pc {
                                                "▶"
                                            } else {
                                                "·"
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
                                            .text_color(if is_patched {
                                                rgb(0xF59E0B).into()
                                            } else {
                                                theme.muted_foreground
                                            })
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
                    })),
            )
    }

    fn render_decompiler_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let fn_header = self
            .report
            .functions
            .get(self.selected_fn_idx)
            .map(|f| {
                format!(
                    "{} · 0x{:08X}..0x{:08X} ({} bb)",
                    f.name,
                    f.start_addr,
                    f.end_addr,
                    f.blocks.len()
                )
            })
            .unwrap_or_else(|| "No function selected".to_string());

        v_flex()
            .size_full()
            .child(
                h_flex()
                    .px_3()
                    .py_1()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border)
                    .bg(theme.sidebar)
                    .text_xs()
                    .child(
                        div()
                            .font_family("monospace")
                            .text_color(rgb(0x38BDF8))
                            .child(fn_header),
                    )
                    .child(
                        Button::new("btn-export-c")
                            .xsmall()
                            .ghost()
                            .icon(Icon::new(LucideIcon::Save))
                            .label("Export .c")
                            .tooltip("Export decompiled C source to disk")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.export_decompiled_c(cx);
                            })),
                    ),
            )
            .child(
                v_flex()
                    .id("decomp-scroll")
                    .flex_1()
                    .min_h_0()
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
                    })),
            )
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
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child("CDVD / RTC / IRQ"),
                            )
                            .child(div().text_color(theme.foreground).child(format!(
                                "{} · {:02}:{:02} · {}i",
                                match self.machine.cdvd.disc_type {
                                    CdvdDiscType::NoDisc => "NO",
                                    CdvdDiscType::Ps2Cd => "CD",
                                    CdvdDiscType::Ps2Dvd => "DVD",
                                },
                                self.machine.cdvd.rtc.hour,
                                self.machine.cdvd.rtc.minute,
                                self.machine.iop.irqs_delivered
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
                let key = ev.keystroke.key.as_str();
                if key.eq_ignore_ascii_case("f5") {
                    this.quick_save_state();
                    cx.notify();
                    return;
                }
                if key.eq_ignore_ascii_case("f8") {
                    this.quick_load_state();
                    cx.notify();
                    return;
                }
                if let Some(mask) = Self::map_key_to_pad(key) {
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
                        "Breakpoints: {} · Patches: {} · MC0: {}R/{}W/{}E · ZTE:{} · Target: 2c / 4GB",
                        self.machine.breakpoints.len(),
                        self.live_patches.len(),
                        self.machine.sio2.memcard0.reads,
                        self.machine.sio2.memcard0.writes,
                        self.machine.sio2.memcard0.erases,
                        u8::from(self.machine.gs.test_1.zte),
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
