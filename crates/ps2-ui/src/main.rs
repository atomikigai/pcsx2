//! PCSX2-RS Bare-Metal PS2 Emulator & Reverse Engineering Studio built on `gpui-kit`.

#![deny(unsafe_code)]

mod audio;
#[cfg(target_os = "linux")]
mod direct;
mod emu_thread;
#[cfg(target_os = "linux")]
mod gamepad;
mod library;
mod live;
mod settings;
mod shell;
mod studio_assets;

use std::sync::Arc;
use std::time::{Duration, Instant};

use emu_thread::{
    EmuCommand, EmuHandle, EmuLaunchConfig, EngineMode, HUD_HISTORY_LEN, InspectRequest,
    MAX_INSPECT_DRAWS, MemViewRegion, PacingMode, PublishedState, ReTab,
};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::status_bar::StatusBar;
use gpui_kit::component::tab::{Tab, TabBar};
use gpui_kit::component::{
    ActiveTheme, Icon, Sizable, StyledExt as _, Theme, ThemeMode, TitleBar, h_flex, v_flex,
};
use gpui_kit::{actions, prelude::FluentBuilder as _, *};
use gpui_kit_assets::IconName as LucideIcon;
use ps2_core::{ADMA_FIFO_CAPACITY, CdvdDiscType, GPR_NAMES, pad_button};
use ps2_gs::{DeinterlaceMode, GpuPreference, UpscaleConfig};
use ps2_jit::HostCpuCaps;
use ps2_re::{InsnCategory, decode_insn};
use studio_assets::StudioAssets;

actions!(ps2_studio, [Quit]);

struct Ps2Studio {
    focus_handle: FocusHandle,
    stick_buttons: u16,
    held_buttons: u16,
    live: live::LiveBar,
    emu: EmuHandle,
    state: PublishedState,
    cpu_caps: HostCpuCaps,

    active_tab: ReTab,
    mem_region: MemViewRegion,
    selected_fn_idx: usize,
    selected_insn_addr: u32,
    decompiled_cache: String,
    seen_report_gen: u64,

    frame_image: Option<Arc<RenderImage>>,
    /// Keeps the previously presented frame alive for 1 VSync before freeing its GPUI
    /// GPU sprite-atlas tile (`window.drop_image`), eliminating atlas VRAM growth & stutters.
    prev_frame_image: Option<Arc<RenderImage>>,
    status_override: Option<String>,
    console_mode: bool,
    show_perf_hud: bool,
    from_library: bool,
}

/// Everything needed to start an emulator session inside the Studio view.
pub struct StudioLaunch {
    pub emu: EmuLaunchConfig,
    pub fullscreen: bool,
    pub audio: bool,
    /// Started from the game library: Esc / Guide go back to it.
    pub from_library: bool,
}

/// Emitted when the player leaves a game started from the library.
pub struct ExitToLibrary;

impl EventEmitter<ExitToLibrary> for Ps2Studio {}

impl StudioLaunch {
    /// True when the command line names something to boot; otherwise the
    /// library opens.
    fn args_request_session(args: &[String]) -> bool {
        args.iter().any(|a| {
            matches!(a.as_str(), "--bios" | "--iso" | "--load-state" | "--studio")
                || !a.starts_with("--")
        })
    }

    fn from_args(args: &[String]) -> Self {
        let mut primary: Option<String> = None;
        let mut iso_mount: Option<String> = None;
        let mut load_state: Option<String> = None;
        let mut save_state = None;
        let mut memcard = None;
        let mut fast_boot = false;
        let mut console_mode = true;
        let mut fullscreen = false;
        let mut show_perf_hud = false;
        let mut gpu_pref = GpuPreference::from_env();
        let mut upscale_cfg = UpscaleConfig::default();
        let mut pacing_mode = PacingMode::HardwareNative;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--bios" if i + 1 < args.len() => {
                    primary = Some(args[i + 1].clone());
                    i += 2;
                }
                "--iso" if i + 1 < args.len() => {
                    iso_mount = Some(args[i + 1].clone());
                    i += 2;
                }
                "--load-state" if i + 1 < args.len() => {
                    load_state = Some(args[i + 1].clone());
                    i += 2;
                }
                "--save-state" if i + 1 < args.len() => {
                    save_state = Some(std::path::PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--memcard" if i + 1 < args.len() => {
                    memcard = Some(std::path::PathBuf::from(&args[i + 1]));
                    i += 2;
                }
                "--gpu" if i + 1 < args.len() => {
                    gpu_pref = GpuPreference::parse(&args[i + 1]);
                    i += 2;
                }
                "--scale" if i + 1 < args.len() => {
                    if let Ok(s) = args[i + 1].parse::<u32>() {
                        upscale_cfg.internal_scale = s.clamp(1, 4);
                    }
                    i += 2;
                }
                "--aspect-ratio" if i + 1 < args.len() => {
                    upscale_cfg.aspect_ratio = ps2_gs::AspectRatio::parse(&args[i + 1]);
                    i += 2;
                }
                "--smooth-3d-textures" => {
                    upscale_cfg.smooth_3d_textures = true;
                    i += 1;
                }
                "--output-res" if i + 1 < args.len() => {
                    if let Some((w_s, h_s)) = args[i + 1]
                        .split_once('x')
                        .or_else(|| args[i + 1].split_once('X'))
                        && let (Ok(w), Ok(h)) = (w_s.parse::<u32>(), h_s.parse::<u32>())
                        && w >= 64
                        && h >= 64
                    {
                        upscale_cfg.output_resolution = Some((w, h));
                    }
                    i += 2;
                }
                "--fsr" => {
                    let next = args.get(i + 1).and_then(|s| ps2_gs::FsrMode::parse(s));
                    upscale_cfg.fsr = next.unwrap_or(ps2_gs::FsrMode::Spatial);
                    i += 1 + usize::from(next.is_some());
                }
                flag if flag.starts_with("--fsr=") => {
                    upscale_cfg.fsr = ps2_gs::FsrMode::parse(&flag[6..]).unwrap_or_default();
                    i += 1;
                }
                "--fast-boot" => {
                    fast_boot = true;
                    i += 1;
                }
                "--console" | "--studio" => {
                    console_mode = args[i] == "--console";
                    i += 1;
                }
                "--fullscreen" => {
                    fullscreen = true;
                    i += 1;
                }
                "--hud" => {
                    show_perf_hud = true;
                    i += 1;
                }
                "--unlock-fps" => {
                    pacing_mode = PacingMode::Uncapped;
                    i += 1;
                }
                "--target-fps" if i + 1 < args.len() => {
                    pacing_mode = match args[i + 1].as_str() {
                        "0" | "max" | "off" => PacingMode::Uncapped,
                        "60" => PacingMode::Display60Hz,
                        _ => PacingMode::HardwareNative,
                    };
                    i += 2;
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

        Self {
            emu: EmuLaunchConfig {
                volume: 100,
                pad: settings::PadSettings::default(),
                #[cfg(target_os = "linux")]
                direct_window: None,
                primary,
                iso_mount,
                load_state,
                save_state,
                memcard,
                nvram: None,
                fast_boot,
                console_mode,
                show_perf_hud,
                gpu_pref,
                upscale_cfg,
                pacing_mode,
            },
            fullscreen,
            audio: true,
            from_library: false,
        }
    }
}

impl Ps2Studio {
    fn new(launch: StudioLaunch, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let StudioLaunch {
            emu: config,
            fullscreen: _,
            audio,
            from_library,
        } = launch;
        let console_mode = config.console_mode;
        let show_perf_hud = config.show_perf_hud;
        #[cfg(target_os = "linux")]
        let deadzone = config.pad.deadzone;
        let emu = EmuHandle::spawn(config);
        if !audio {
            emu.send(EmuCommand::ToggleAudio);
        }
        #[cfg(target_os = "linux")]
        gamepad::set_target_deadzone(Some(emu.command_sender()), deadzone);
        let state = emu.snapshot();
        let selected_fn_idx = state
            .report
            .functions
            .iter()
            .position(|f| f.name == "render_frame")
            .unwrap_or(0);
        let selected_insn_addr = state
            .report
            .functions
            .get(selected_fn_idx)
            .map(|f| f.start_addr)
            .unwrap_or(state.telemetry.ee_pc & !3);
        let decompiled_cache = state
            .report
            .decompile_index(selected_fn_idx)
            .unwrap_or_else(|| "// No function discovered".to_string());
        let seen_report_gen = state.report_gen;
        let frame_image = state.frame_image.clone();

        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        cx.observe_window_activation(window, |studio, window, _| {
            if !window.is_window_active() {
                if studio.stick_buttons != 0 {
                    studio.stick_buttons = 0;
                    studio.emu.send(EmuCommand::SetLeftStick { x: 128, y: 128 });
                }
                while studio.held_buttons != 0 {
                    let mask = 1 << studio.held_buttons.trailing_zeros();
                    studio.held_buttons &= !mask;
                    studio.emu.send(EmuCommand::SetButton {
                        mask,
                        pressed: false,
                    });
                }
            }
        })
        .detach();

        let notify_rx = emu.notify_receiver();
        cx.spawn_in(window, async move |this, cx| {
            const DISPLAY_FRAME_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 60);
            let log_display = std::env::var_os("PS2_STUDIO_PERF_LOG").is_some();
            let mut display_deadline: Option<Instant> = None;
            let mut display_window_start = Instant::now();
            let mut display_images = 0;
            let mut frames_pending = false;
            loop {
                if frames_pending {
                    let _ = notify_rx.try_recv();
                } else if notify_rx.recv().await.is_err() {
                    break;
                }
                if let Some(deadline) = display_deadline
                    && Instant::now() < deadline
                {
                    smol::Timer::at(deadline).await;
                    // The snapshot read below already includes this notification.
                    let _ = notify_rx.try_recv();
                }
                let result = this.update_in(cx, |studio, window, cx| {
                    let new_image = studio.apply_published_state(window);
                    cx.notify();
                    let active = studio.state.running;
                    let paced = active && studio.state.pacing_mode == PacingMode::Display60Hz;
                    (active, paced, new_image, studio.state.telemetry.frames_presented,
                        paced && studio.emu.display_frames_pending())
                });
                let Ok((active, paced, new_image, field, pending)) = result else {
                    break;
                };
                frames_pending = pending;
                let now = Instant::now();
                display_deadline = paced.then(|| {
                    // Advance the refresh deadline from its previous phase. A
                    // slow callback should not delay every later display slot.
                    display_deadline
                        .map(|deadline| deadline + DISPLAY_FRAME_INTERVAL)
                        .filter(|&deadline| deadline > now)
                        .unwrap_or(now + DISPLAY_FRAME_INTERVAL)
                });
                if log_display {
                    if !active {
                        display_window_start = now;
                        display_images = 0;
                    } else if new_image {
                        display_images += 1;
                        let elapsed = now.duration_since(display_window_start);
                        if elapsed >= Duration::from_secs(2) {
                            eprintln!(
                                "[ps2-display] field={field} images={display_images} elapsed_ms={:.2} image_hz={:.2}",
                                elapsed.as_secs_f64() * 1000.0,
                                f64::from(display_images) / elapsed.as_secs_f64(),
                            );
                            display_window_start = now;
                            display_images = 0;
                        }
                    }
                }
            }
        })
        .detach();

        let studio = Self {
            focus_handle,
            stick_buttons: 0,
            held_buttons: 0,
            live: live::LiveBar::default(),
            emu,
            state,
            cpu_caps: HostCpuCaps::detect(),
            active_tab: ReTab::Disasm,
            mem_region: MemViewRegion::EeCode,
            selected_fn_idx,
            selected_insn_addr,
            decompiled_cache,
            seen_report_gen,
            frame_image,
            prev_frame_image: None,
            status_override: None,
            console_mode,
            show_perf_hud,
            from_library,
        };
        if show_perf_hud {
            studio.sync_inspect_request();
        }
        studio
    }

    fn apply_published_state(&mut self, window: &mut Window) -> bool {
        let next = self.emu.snapshot();
        let image = if next.running && next.pacing_mode == PacingMode::Display60Hz {
            self.emu
                .next_display_frame()
                .or_else(|| self.frame_image.clone())
        } else {
            next.frame_image.clone()
        };

        let image_changed = match (&self.frame_image, &image) {
            (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
            (None, Some(_)) | (Some(_), None) => true,
            (None, None) => false,
        };
        if image_changed {
            if let Some(old) = self.prev_frame_image.take() {
                let _ = window.drop_image(old);
            }
            self.prev_frame_image = self.frame_image.take();
            self.frame_image = image;
        }

        if next.report_gen != self.seen_report_gen {
            self.seen_report_gen = next.report_gen;
            if self.selected_fn_idx >= next.report.functions.len() {
                self.selected_fn_idx = 0;
            }
            if let Some(f) = next.report.functions.get(self.selected_fn_idx) {
                self.selected_insn_addr = f.start_addr;
            } else {
                self.selected_insn_addr = next.telemetry.ee_pc & !3;
            }
            self.decompiled_cache = next
                .report
                .decompile_index(self.selected_fn_idx)
                .unwrap_or_else(|| "// No function discovered".to_string());
            self.status_override = None;
            self.state = next;
            self.sync_inspect_request();
        } else {
            self.state = next;
        }
        image_changed && self.frame_image.is_some()
    }

    fn current_disasm_base(&self) -> u32 {
        self.state
            .report
            .functions
            .get(self.selected_fn_idx)
            .map(|f| f.start_addr)
            .unwrap_or(self.state.telemetry.ee_pc & !3)
    }

    fn sync_inspect_request(&self) {
        self.emu.send(EmuCommand::SetInspect(InspectRequest {
            console_mode: self.console_mode,
            show_perf_hud: self.show_perf_hud,
            active_tab: self.active_tab,
            mem_region: self.mem_region,
            disasm_base: self.current_disasm_base(),
            selected_insn: self.selected_insn_addr,
        }));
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
                    studio.status_override = None;
                    studio.emu.send(EmuCommand::LoadFile(path));
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn export_decompiled_c(&mut self, cx: &mut Context<Self>) {
        let fn_name = self
            .state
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
                    studio.status_override = Some(match res {
                        Ok(()) => format!("Exported C: {}", path.display()),
                        Err(e) => format!("Export error: {e}"),
                    });
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn map_key_to_pad(key: &str) -> Option<u16> {
        match key {
            "up" => Some(pad_button::UP),
            "down" => Some(pad_button::DOWN),
            "left" => Some(pad_button::LEFT),
            "right" => Some(pad_button::RIGHT),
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

    fn set_pad_key(&mut self, key: &str, pressed: bool) {
        if let Some(mask) = Self::map_key_to_pad(key) {
            if pressed {
                self.held_buttons |= mask;
            } else {
                self.held_buttons &= !mask;
            }
        }
        Self::send_pad_key(&self.emu, &mut self.stick_buttons, key, pressed);
    }

    fn send_pad_key(emu: &EmuHandle, stick: &mut u16, key: &str, pressed: bool) {
        let direction = match key {
            "w" => pad_button::UP,
            "s" => pad_button::DOWN,
            "a" => pad_button::LEFT,
            "d" => pad_button::RIGHT,
            _ => {
                if let Some(mask) = Self::map_key_to_pad(key) {
                    emu.send(EmuCommand::SetButton { mask, pressed });
                }
                return;
            }
        };
        if pressed {
            *stick |= direction;
        } else {
            *stick &= !direction;
        }
        let axis = |negative, positive| match (*stick & negative != 0, *stick & positive != 0) {
            (true, false) => 0,
            (false, true) => 255,
            _ => 128,
        };
        emu.send(EmuCommand::SetLeftStick {
            x: axis(pad_button::LEFT, pad_button::RIGHT),
            y: axis(pad_button::UP, pad_button::DOWN),
        });
    }

    fn format_pressed_buttons(&self) -> String {
        let pressed = !self.state.telemetry.pad0_buttons;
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
        if let Some(f) = self.state.report.functions.get(idx) {
            self.selected_insn_addr = f.start_addr;
        }
        self.decompiled_cache = self
            .state
            .report
            .decompile_index(idx)
            .unwrap_or_else(|| "// Unable to decompile selection".to_string());
        self.sync_inspect_request();
    }

    fn status_line(&self) -> &str {
        self.status_override
            .as_deref()
            .unwrap_or(&self.state.status_note)
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let savestate_controls = self.render_savestate_controls(cx);
        let theme = cx.theme();
        let running = self.state.running;
        let engine_mode = self.state.engine_mode;
        let engine_label = match engine_mode {
            EngineMode::Interpreter => "Interp",
            EngineMode::MicroIrJit => "Micro-IR",
            EngineMode::NativeX86Jit => "x86_64 JIT",
        };
        let fps_badge = if self.state.emu_ms_avg > 0.0 {
            format!(
                "{:.1} FPS · {:.1}ms [F3]",
                self.state.measured_fps, self.state.emu_ms_avg
            )
        } else {
            format!("{:.1} FPS [F3]", self.state.measured_fps)
        };

        h_flex()
            .w_full()
            .px_2()
            .py_1p5()
            .gap_2()
            .items_center()
            .justify_between()
            .bg(theme.title_bar)
            .border_b_1()
            .border_color(theme.border)
            .child(
                h_flex()
                    .gap_1()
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
                                this.emu.send(EmuCommand::SetRunning(!this.state.running));
                                cx.notify();
                            })),
                    )
                    .child(
                            Button::new("btn-step-1")
                                .small()
                                .icon(Icon::new(LucideIcon::StepForward))
                                .label("Step")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.emu.send(EmuCommand::StepInsns(1));
                                    cx.notify();
                                })),
                        )
                        .child(
                            Button::new("btn-step-100")
                                .small()
                                .label("x100")
                                .tooltip("Step 100 EE instructions")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.emu.send(EmuCommand::StepInsns(100));
                                    cx.notify();
                                })),
                        )
                        .child(
                            Button::new("btn-frame")
                                .small()
                                .icon(Icon::new(LucideIcon::SkipForward))
                                .label("+1f")
                                .tooltip("Advance one PS2 frame")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.emu.send(EmuCommand::TickOneFrame);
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
                                this.emu.send(EmuCommand::Reset);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-engine")
                            .small()
                            .ghost()
                            .icon(Icon::new(LucideIcon::Cpu))
                            .label(engine_label)
                            .tooltip(
                                "Cycle EE execution engine (x86_64 JIT / Micro-IR / Interpreter)",
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                let next = match this.state.engine_mode {
                                    EngineMode::NativeX86Jit => EngineMode::MicroIrJit,
                                    EngineMode::MicroIrJit => EngineMode::Interpreter,
                                    EngineMode::Interpreter => EngineMode::NativeX86Jit,
                                };
                                this.emu.send(EmuCommand::SetEngine(next));
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-gs-backend")
                            .small()
                            .ghost()
                            .icon(Icon::new(LucideIcon::Layers))
                            .label(if self.state.use_vulkan_submit {
                                "Vulkan"
                            } else {
                                "SW SIMD"
                            })
                            .tooltip("Toggle GS Vulkan GPU vs Software SIMD renderer")
                            .on_click(cx.listener(|this, _, _, cx| {
                                if this.state.vulkan_available {
                                    this.emu.send(EmuCommand::ToggleVulkan);
                                    cx.notify();
                                }
                            })),
                    )
                    .child(
                        Button::new("btn-gpu-select")
                            .small()
                            .ghost()
                            .label(match self.state.gpu_pref {
                                GpuPreference::Auto => "GPU: Auto",
                                GpuPreference::Integrated => "GPU: iGPU",
                                GpuPreference::Discrete => "GPU: dGPU",
                                _ => "GPU: Custom",
                            })
                            .tooltip("Switch live Vulkan GPU (Auto / Intel iGPU / RTX dGPU)")
                            .on_click(cx.listener(|this, _, _, cx| {
                                if this.state.vulkan_available {
                                    this.emu.send(EmuCommand::CycleGpu);
                                    cx.notify();
                                }
                            })),
                    )
                    .child(
                        Button::new("btn-pacing")
                            .small()
                            .ghost()
                            .label(self.state.pacing_mode.label())
                            .tooltip("Cycle frame pacing (Native 50/59.94Hz / Fixed 60Hz / Max)")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.emu.send(EmuCommand::CyclePacing);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-res-scale")
                            .small()
                            .ghost()
                            .label(
                                match (
                                    self.state.upscale_cfg.internal_scale,
                                    self.state.upscale_cfg.output_resolution,
                                ) {
                                    (_, Some((_, 1080))) => "1080p",
                                    (2, None) => "2x IR",
                                    (3, None) => "3x IR",
                                    (4, None) => "4x IR",
                                    _ => "1x IR",
                                },
                            )
                            .tooltip("Cycle internal resolution scaling (1x / 2x / 3x / 1080p)")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.emu.send(EmuCommand::CycleResolutionScale);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-texture-filter")
                            .small()
                            .ghost()
                            .label(if self.state.upscale_cfg.smooth_3d_textures {
                                "Textures: Smooth"
                            } else {
                                "Textures: PS2"
                            })
                            .tooltip("Smooth magnified opaque 3D textures at 2× internal resolution or higher")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.emu.send(EmuCommand::ToggleTextureFilter);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-fsr")
                            .small()
                            .ghost()
                            .label(if self.state.upscale_cfg.fsr.enabled(){self.state.upscale_cfg.fsr.label()}else{"FSR · Off"})
                            .tooltip("Cambiar versión de FSR. El indicador de rendimiento muestra la versión activa.")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.emu.send(EmuCommand::ToggleFsr);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-audio")
                            .small()
                            .ghost()
                            .tooltip(format!("SPU2 Host Audio ({})", self.state.audio_backend))
                            .label(if self.state.audio_muted {
                                "Audio: Off"
                            } else {
                                "48kHz"
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.emu.send(EmuCommand::ToggleAudio);
                                cx.notify();
                            })),
                    )
                    .child(savestate_controls),
            )
            .child(
                h_flex()
                    .flex_shrink_0()
                    .gap_1p5()
                    .items_center()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(
                        div()
                            .id("btn-fps-hud-toggle")
                            .flex_shrink_0()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .cursor_pointer()
                            .border_1()
                            .border_color(if self.show_perf_hud {
                                rgb(0x38BDF8).into()
                            } else {
                                theme.border
                            })
                            .bg(if self.show_perf_hud {
                                rgba(0x38BDF824).into()
                            } else {
                                theme.secondary
                            })
                            .text_color(theme.foreground)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.show_perf_hud = !this.show_perf_hud;
                                this.sync_inspect_request();
                                cx.notify();
                            }))
                            .child(fps_badge),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .px_1p5()
                            .py_0p5()
                            .rounded_sm()
                            .bg(theme.secondary)
                            .child(self.cpu_caps.simd_profile()),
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
                        this.status_override = None;
                        this.emu.send(EmuCommand::QuickSave);
                        cx.notify();
                    })),
            )
            .child(
                Button::new("btn-quick-load")
                    .small()
                    .ghost()
                    .tooltip("Restore State from Slot 0 (F8)")
                    .label(if self.state.quick_save_present {
                        "Load (F8) ●"
                    } else {
                        "Load (F8)"
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.status_override = None;
                        this.emu.send(EmuCommand::QuickLoad);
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
                    .child(format!("FUNCTIONS ({})", self.state.report.functions.len())),
            )
            .child(
                div()
                    .id("fn-list-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_1()
                    .children(
                        self.state
                            .report
                            .functions
                            .iter()
                            .enumerate()
                            .map(|(idx, f)| {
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
                                                div().text_color(theme.muted_foreground).child(
                                                    format!("{}B", f.end_addr - f.start_addr),
                                                ),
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
                            }),
                    ),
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
                                self.state.inspect.syscalls_total
                            )),
                    )
                    .children(
                        self.state
                            .inspect
                            .recent_syscalls
                            .iter()
                            .map(|(name, code, pc)| {
                                h_flex()
                                    .justify_between()
                                    .text_color(theme.muted_foreground)
                                    .child(format!("{name} (0x{code:02X})"))
                                    .child(format!("@{:06X}", pc & 0xFF_FFFF))
                            }),
                    ),
            )
    }

    fn render_perf_hud_overlay(&self) -> AnyElement {
        let hud = &self.state.hud;
        let budget = hud.video_std.frame_budget_ms();
        let max_ms = (budget * 1.6).max(25.0);
        let graph_h = 46.0f32;
        let budget_top = (graph_h * (1.0 - (budget / max_ms).clamp(0.0, 1.0))).max(1.0);
        let drop_color = if hud.audio_frames_dropped == 0 {
            rgb(0x34D399)
        } else {
            rgb(0xF43F5E)
        };
        let n = hud.history_len.min(HUD_HISTORY_LEN);
        let pad_empty = HUD_HISTORY_LEN.saturating_sub(n);

        v_flex()
            .id("perf-hud-overlay")
            .absolute()
            .top_2()
            .right_2()
            .w(px(332.))
            .p_2()
            .gap_1()
            .rounded_md()
            .bg(rgba(0x090E1AE8))
            .border_1()
            .border_color(rgba(0x38BDF870))
            .font_family("monospace")
            .text_xs()
            .child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .font_semibold()
                            .text_color(rgb(0x38BDF8))
                            .child(format!("PERF HUD · {}", hud.video_std.label())),
                    )
                    .child(
                        div()
                            .font_semibold()
                            .text_color(rgb(0xE2E8F0))
                            .child(format!("{:.2} FPS", self.state.measured_fps)),
                    ),
            )
            .child(
                h_flex()
                    .justify_between()
                    .text_color(rgb(0xCBD5E1))
                    .child(format!(
                        "CPU {:.2}ms (p50 {:.2})",
                        hud.cpu_ms_last, hud.cpu_ms_p50
                    ))
                    .child(format!(
                        "GPU {:.2}ms ({}us)",
                        hud.gfx_ms_last, hud.vk_submit_us
                    )),
            )
            .child(
                h_flex()
                    .justify_between()
                    .text_color(rgb(0x94A3B8))
                    .child(format!(
                        "dt p50 {:.2} / p95 {:.2}ms",
                        hud.dt_ms_p50, hud.dt_ms_p95
                    ))
                    .child(
                        h_flex()
                            .gap_2()
                            .child(format!("tex_up {}/s", hud.tex_up_per_sec))
                            .child(
                                div()
                                    .text_color(drop_color)
                                    .child(format!("drop {}", hud.audio_frames_dropped)),
                            ),
                    ),
            )
            .child(
                div()
                    .relative()
                    .w(px(312.))
                    .h(px(graph_h))
                    .rounded_xs()
                    .bg(rgba(0x020617CC))
                    .border_1()
                    .border_color(rgba(0x33415599))
                    .overflow_hidden()
                    .child(
                        // Reference horizontal line at exact frame budget (16.68 ms NTSC / 20.0 ms PAL)
                        div()
                            .absolute()
                            .left_0()
                            .right_0()
                            .top(px(budget_top))
                            .h(px(1.))
                            .bg(rgba(0xF59E0B88)),
                    )
                    .child(
                        h_flex()
                            .size_full()
                            .items_end()
                            .px(px(2.))
                            .gap(px(0.5))
                            .children((0..pad_empty).map(|_| div().w(px(2.)).h(px(1.))))
                            .children((0..n).map(|i| {
                                let ms = hud.history_tot_ms[i];
                                let bar_h =
                                    ((ms / max_ms).clamp(0.03, 1.0) * (graph_h - 2.0)).max(1.5);
                                let bar_color = if ms <= 12.0 {
                                    rgb(0x34D399)
                                } else if ms <= budget {
                                    rgb(0xF59E0B)
                                } else {
                                    rgb(0xF43F5E)
                                };
                                div().w(px(2.)).h(px(bar_h)).bg(bar_color)
                            })),
                    ),
            )
            .child(
                h_flex()
                    .justify_between()
                    .text_color(rgb(0x64748B))
                    .child(format!(
                        "120f tot p50 {:.2} / p95 {:.2}ms",
                        hud.tot_ms_p50, hud.tot_ms_p95
                    ))
                    .child(format!("budget {:.2}ms", budget)),
            )
            .into_any_element()
    }

    fn render_viewport(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let t = &self.state.telemetry;
        let show_hud = self.show_perf_hud;
        let hud_overlay = if show_hud {
            Some(self.render_perf_hud_overlay())
        } else {
            None
        };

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
                            .child(format!(
                                "GS LIVE VIEWPORT · {} · {}",
                                t.video_mode_label,
                                t.video_std.label()
                            )),
                    )
                    .child(
                        h_flex()
                            .gap_3()
                            .text_color(theme.muted_foreground)
                            .child(format!("{}x{}", t.fb_width, t.fb_height))
                            .child(format!("Frames: {}", t.frames_presented))
                            .child(format!("Draws: {}", t.draw_calls))
                            .child(format!("DMA: {} ({} qw)", t.dma_transfers, t.dma_qwords)),
                    ),
            )
            .child(
                div()
                    .relative()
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
                        if t.draw_calls == 0 && !t.ee_stdout_lines.is_empty() {
                            let bios_hdr = t
                                .bios_header
                                .clone()
                                .unwrap_or_else(|| "EE Serial Console (0x1000_F180)".to_string());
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
                                        t.ee_stdout_lines.iter().take(15).cloned().map(|line| {
                                            div().text_color(rgb(0x86EFAC)).child(line)
                                        }),
                                    ),
                            )
                        } else if let Some(frame) = &self.frame_image {
                            let (rw, rh) = self.state.upscale_cfg.display_ratio();
                            let scale = (416.0 / rw as f32).min(312.0 / rh as f32);
                            this.child(
                                img(frame.clone())
                                    .w(px(rw as f32 * scale))
                                    .h(px(rh as f32 * scale))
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
                    })
                    .when_some(hud_overlay, |this, overlay| this.child(overlay)),
            )
    }

    fn render_disasm_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let cur_pc = self.state.telemetry.ee_pc;
        let sel_addr = self.selected_insn_addr;
        let sel_word = self.state.inspect.selected_insn_word;
        let sel_is_patched = self.state.live_patches.contains_key(&sel_addr);
        let total_patches = self.state.live_patches.len();

        let rows: Vec<_> = self
            .state
            .inspect
            .disasm_words
            .iter()
            .map(|&(pc, word, has_bp)| (decode_insn(pc, word), has_bp))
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
                                        this.status_override = None;
                                        this.emu.send(EmuCommand::ApplyPatch {
                                            addr: sel_addr,
                                            word: 0x0000_0000,
                                        });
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
                                        this.status_override = None;
                                        this.emu.send(EmuCommand::ApplyPatch {
                                            addr: sel_addr,
                                            word: 0x03E0_0008,
                                        });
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
                                        this.status_override = None;
                                        this.emu.send(EmuCommand::ApplyPatch {
                                            addr: sel_addr,
                                            word: sel_word.wrapping_add(1),
                                        });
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
                                            this.status_override = None;
                                            this.emu.send(EmuCommand::RevertPatch(sel_addr));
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
                                            this.status_override = None;
                                            this.emu.send(EmuCommand::RevertAllPatches);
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
                    .children(rows.into_iter().map(|(insn, has_bp)| {
                        let is_pc = insn.pc == cur_pc;
                        let is_sel = insn.pc == sel_addr;
                        let is_patched = self.state.live_patches.contains_key(&insn.pc);
                        let sym = self.state.report.symbol_map.get(&insn.pc).cloned();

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
                                        this.sync_inspect_request();
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .id(("bp-gutter", addr as usize))
                                            .w(px(16.))
                                            .cursor_pointer()
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.emu.send(EmuCommand::ToggleBreakpoint(addr));
                                                this.selected_insn_addr = addr;
                                                this.sync_inspect_request();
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
            .state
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
        let base_addr = self.state.inspect.mem_base;
        let slice = &self.state.inspect.mem_bytes;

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
                                    this.sync_inspect_request();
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
        let t = &self.state.telemetry;
        let draws = &self.state.inspect.gs_draws;
        let draws_total = self.state.inspect.gs_draws_total;
        let disp_str = t
            .disp_base_bytes
            .map(|d| format!("0x{d:X}"))
            .unwrap_or_else(|| "None".to_string());
        let smode2_int = t.smode2 & 1;
        let smode2_ffmd = (t.smode2 >> 1) & 1;
        let field_str = if t.field_odd { "ODD" } else { "EVEN" };
        let deint_mode = t.deinterlace_mode;

        v_flex()
            .size_full()
            .child(
                h_flex()
                    .flex_shrink_0()
                    .px_2()
                    .py_1()
                    .gap_3()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border)
                    .bg(theme.sidebar)
                    .font_family("monospace")
                    .text_xs()
                    .child(
                        div()
                            .font_semibold()
                            .text_color(rgb(0x38BDF8))
                            .child(format!(
                                "GS FRAME: {draws_total} draws (showing {}) · {}x{} · FBP=0x{:X} DISP={disp_str} · Blits={}",
                                draws.len().min(MAX_INSPECT_DRAWS),
                                t.fb_width,
                                t.fb_height,
                                t.fb_base_bytes,
                                t.presentable_fb_blits,
                            )),
                    )
                    .child(div().text_color(theme.muted_foreground).child(format!(
                        "Tex: {}u / {}c · GPU {} us",
                        t.vk_uniq_tex, t.vk_cached_tex, t.vk_submit_us
                    ))),
            )
            .child(
                h_flex()
                    .flex_shrink_0()
                    .px_2()
                    .py_1()
                    .gap_2()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border)
                    .bg(theme.sidebar)
                    .font_family("monospace")
                    .text_xs()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .px_1p5()
                                    .py_0p5()
                                    .rounded_xs()
                                    .bg(rgba(0x38BDF824))
                                    .font_semibold()
                                    .text_color(rgb(0x38BDF8))
                                    .child(t.video_mode_label),
                            )
                            .child(div().text_color(rgb(0x34D399)).child(format!(
                                "SMODE2:{:X} INT={smode2_int} FFMD={smode2_ffmd} {field_str}",
                                t.smode2
                            )))
                            .child(div().text_color(theme.muted_foreground).child(format!(
                                "XY1({:.1},{:.1}) XY2({:.1},{:.1})",
                                (t.xyoffset_1.0 as f32) / 16.0,
                                (t.xyoffset_1.1 as f32) / 16.0,
                                (t.xyoffset_2.0 as f32) / 16.0,
                                (t.xyoffset_2.1 as f32) / 16.0,
                            ))),
                    )
                    .child(
                        h_flex()
                            .flex_shrink_0()
                            .gap_1()
                            .items_center()
                            .child(div().text_color(theme.muted_foreground).child("Deint:"))
                            .children(
                                [
                                    DeinterlaceMode::Auto,
                                    DeinterlaceMode::Off,
                                    DeinterlaceMode::Bob,
                                ]
                                .into_iter()
                                .enumerate()
                                .map(|(i, mode)| {
                                    let active = deint_mode == mode;
                                    Button::new(("btn-deint", i))
                                        .xsmall()
                                        .map(|b| if active { b.primary() } else { b.ghost() })
                                        .label(mode.label())
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.status_override = None;
                                            this.emu.send(EmuCommand::SetDeinterlace(mode));
                                            cx.notify();
                                        }))
                                }),
                            ),
                    ),
            )
            .child(
                v_flex()
                    .id("gs-draws-scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scroll()
                    .p_2()
                    .gap_1()
                    .font_family("monospace")
                    .text_xs()
                    .when(draws.is_empty(), |el| {
                        el.child(
                            div()
                                .p_2()
                                .text_color(theme.muted_foreground)
                                .child("No GS draw calls captured yet (waiting for GIF/VIF1 geometry)..."),
                        )
                    })
                    .children(draws.iter().map(|d| {
                        let c = if d.prim == ps2_gs::PrimKind::Sprite {
                            d.vertices[1].rgba
                        } else {
                            d.vertices[0].rgba
                        };
                        let swatch =
                            ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
                        let tex_info = if d.textured {
                            format!(
                                "TEX(0x{:X} psm=0x{:02X} {}x{} tfx={} tcc={})",
                                d.tex0.tbp0_bytes,
                                d.tex0.psm,
                                d.tex0.width,
                                d.tex0.height,
                                d.tex0.tfx,
                                u8::from(d.tex0.tcc),
                            )
                        } else {
                            "FLAT".to_string()
                        };
                        let blend_info = if d.alpha_blend {
                            format!(
                                "ABE({},{},{},{})",
                                d.alpha_1.a, d.alpha_1.b, d.alpha_1.c, d.alpha_1.d
                            )
                        } else {
                            "OPAQUE".to_string()
                        };
                        h_flex()
                            .flex_shrink_0()
                            .px_2()
                            .py_1()
                            .gap_2()
                            .items_center()
                            .rounded_sm()
                            .bg(theme.secondary)
                            .child(
                                div()
                                    .w(px(12.))
                                    .h(px(12.))
                                    .flex_shrink_0()
                                    .rounded_xs()
                                    .bg(rgb(swatch))
                                    .border_1()
                                    .border_color(theme.border),
                            )
                            .child(
                                div()
                                    .w(px(46.))
                                    .flex_shrink_0()
                                    .text_color(theme.muted_foreground)
                                    .child(format!("#{}", d.index)),
                            )
                            .child(
                                div()
                                    .w(px(90.))
                                    .flex_shrink_0()
                                    .font_semibold()
                                    .text_color(rgb(0x38BDF8))
                                    .child(format!(
                                        "{}{}",
                                        d.prim.label(),
                                        if d.gouraud { " [G]" } else { "" }
                                    )),
                            )
                            .child(
                                div()
                                    .text_color(rgb(0x34D399))
                                    .child(format!("fb=0x{:X}", d.fb_base_bytes)),
                            )
                            .child(
                                div()
                                    .text_color(rgb(0xF59E0B))
                                    .child(format!("{tex_info} · {blend_info}")),
                            )
                            .child(div().text_color(theme.foreground).child(format!(
                                "({},{})->({},{}) rgba={:02X}{:02X}{:02X}/{:02X}",
                                d.vertices[0].x,
                                d.vertices[0].y,
                                d.vertices[1].x,
                                d.vertices[1].y,
                                c[0],
                                c[1],
                                c[2],
                                c[3],
                            )))
                    })),
            )
    }

    fn render_spu2_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let t = &self.state.telemetry;
        let diag = self.state.inspect.spu2_diag.clone().unwrap_or_default();
        let peak_l_pct = ((diag.peak_l as f32) / 32767.0).clamp(0.0, 1.0);
        let peak_r_pct = ((diag.peak_r as f32) / 32767.0).clamp(0.0, 1.0);
        let meter_color = |pct: f32| {
            if pct >= 0.9 {
                rgb(0xF43F5E)
            } else if pct >= 0.65 {
                rgb(0xF59E0B)
            } else {
                rgb(0x34D399)
            }
        };
        let drop_color = if t.audio_frames_dropped == 0 {
            rgb(0x34D399)
        } else {
            rgb(0xF43F5E)
        };
        let border_col = theme.border;
        let muted_fg = theme.muted_foreground;
        let fg = theme.foreground;
        let secondary_bg = theme.secondary;

        v_flex()
            .size_full()
            .font_family("monospace")
            .text_xs()
            .child(
                h_flex()
                    .flex_shrink_0()
                    .px_2()
                    .py_1()
                    .gap_3()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(border_col)
                    .bg(theme.sidebar)
                    .child(
                        div()
                            .font_semibold()
                            .text_color(rgb(0x38BDF8))
                            .child(format!(
                                "SPU2 48 kHz · Voices: {}/48 (C0:{} C1:{}) · Samples: {} · ADPCM blk: {}",
                                t.spu2_active_voices,
                                diag.cores[0].active_voices,
                                diag.cores[1].active_voices,
                                diag.samples_generated,
                                diag.adpcm_blocks_decoded,
                            )),
                    )
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(div().text_color(muted_fg).child(format!(
                                "{} ({}) · sent {}",
                                self.state.audio_backend,
                                if self.state.audio_muted { "MUTED" } else { "LIVE" },
                                t.audio_frames_sent,
                            )))
                            .child(
                                div()
                                    .font_semibold()
                                    .text_color(drop_color)
                                    .child(format!("drop {}", t.audio_frames_dropped)),
                            ),
                    ),
            )
            .child(
                h_flex()
                    .flex_shrink_0()
                    .px_2()
                    .py_1p5()
                    .gap_3()
                    .items_center()
                    .border_b_1()
                    .border_color(border_col)
                    .bg(theme.sidebar)
                    .child(
                        v_flex()
                            .flex_shrink_0()
                            .gap_1()
                            .w(px(164.))
                            .child(
                                h_flex()
                                    .gap_1p5()
                                    .items_center()
                                    .child(div().w(px(14.)).text_color(muted_fg).child("L"))
                                    .child(
                                        div()
                                            .flex_1()
                                            .h(px(8.))
                                            .rounded_xs()
                                            .bg(secondary_bg)
                                            .overflow_hidden()
                                            .child(
                                                div()
                                                    .h_full()
                                                    .w(px((peak_l_pct * 100.0).max(1.0)))
                                                    .bg(meter_color(peak_l_pct)),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .w(px(34.))
                                            .text_color(fg)
                                            .child(format!("{:>3}%", (peak_l_pct * 100.0) as u32)),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .gap_1p5()
                                    .items_center()
                                    .child(div().w(px(14.)).text_color(muted_fg).child("R"))
                                    .child(
                                        div()
                                            .flex_1()
                                            .h(px(8.))
                                            .rounded_xs()
                                            .bg(secondary_bg)
                                            .overflow_hidden()
                                            .child(
                                                div()
                                                    .h_full()
                                                    .w(px((peak_r_pct * 100.0).max(1.0)))
                                                    .bg(meter_color(peak_r_pct)),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .w(px(34.))
                                            .text_color(fg)
                                            .child(format!("{:>3}%", (peak_r_pct * 100.0) as u32)),
                                    ),
                            ),
                    )
                    .children([0usize, 1usize].into_iter().map(|c_idx| {
                        let c = &diag.cores[c_idx];
                        let fill = ((c.adma_fifo_len as f32) / (ADMA_FIFO_CAPACITY as f32))
                            .clamp(0.0, 1.0);
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .gap_1()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .justify_between()
                                    .child(
                                        div()
                                            .flex_shrink_0()
                                            .font_semibold()
                                            .text_color(if c.adma_enabled {
                                                rgb(0x34D399).into()
                                            } else {
                                                muted_fg
                                            })
                                            .child(format!(
                                                "C{c_idx} ADMA:{}",
                                                if c.adma_enabled { "ON" } else { "OFF" }
                                            )),
                                    )
                                    .child(div().text_color(muted_fg).child(format!(
                                        "FIFO {}/{} · {:04X}/{:04X}",
                                        c.adma_fifo_len,
                                        ADMA_FIFO_CAPACITY,
                                        c.master_vol_l as u16,
                                        c.master_vol_r as u16,
                                    ))),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .h(px(7.))
                                    .rounded_xs()
                                    .bg(secondary_bg)
                                    .overflow_hidden()
                                    .child(
                                        div()
                                            .h_full()
                                            .w(px((fill * 180.0).max(if c.adma_fifo_len > 0 {
                                                2.0
                                            } else {
                                                0.0
                                            })))
                                            .bg(rgb(0x38BDF8)),
                                    ),
                            )
                    })),
            )
            .child(
                h_flex()
                    .id("spu2-voices-scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scroll()
                    .p_2()
                    .gap_3()
                    .items_start()
                    .children([0usize, 1usize].into_iter().map(|c_idx| {
                        let c = &diag.cores[c_idx];
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .gap_0p5()
                            .child(
                                div()
                                    .pb_1()
                                    .font_semibold()
                                    .text_color(rgb(0x38BDF8))
                                    .child(format!(
                                        "CORE {c_idx} · 24 VOICES ({} active) · ENDX=0x{:06X}",
                                        c.active_voices, c.endx
                                    )),
                            )
                            .children(c.voices.iter().enumerate().map(|(v_idx, v)| {
                                let hz = ((v.pitch as u64) * 48_000) / 4096;
                                let (badge, badge_col, row_bg) = if v.active && v.releasing {
                                    ("REL", rgb(0xF59E0B).into(), rgba(0xF59E0B1A))
                                } else if v.active {
                                    ("ON ", rgb(0x34D399).into(), rgba(0x10B9811E))
                                } else {
                                    ("OFF", muted_fg, rgba(0x00000000))
                                };
                                h_flex()
                                    .px_1p5()
                                    .py_0p5()
                                    .gap_2()
                                    .rounded_xs()
                                    .bg(row_bg)
                                    .justify_between()
                                    .child(
                                        h_flex()
                                            .gap_2()
                                            .child(
                                                div()
                                                    .w(px(26.))
                                                    .text_color(muted_fg)
                                                    .child(format!("V{v_idx:02}")),
                                            )
                                            .child(
                                                div()
                                                    .w(px(26.))
                                                    .font_semibold()
                                                    .text_color(badge_col)
                                                    .child(badge),
                                            )
                                            .child(
                                                div()
                                                    .w(px(62.))
                                                    .text_color(if v.active { fg } else { muted_fg })
                                                    .child(format!("{hz:>5}Hz")),
                                            ),
                                    )
                                    .child(
                                        h_flex()
                                            .gap_2()
                                            .text_color(if v.active { fg } else { muted_fg })
                                            .child(format!(
                                                "V:{:04X}/{:04X}",
                                                v.vol_l as u16, v.vol_r as u16
                                            ))
                                            .child(format!("@{:06X}", v.cur_addr)),
                                    )
                            }))
                    })),
            )
    }

    fn render_right_registers(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let t = &self.state.telemetry;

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
                                    .child(format!("0x{:08X}", t.ee_pc)),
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
                                t.cop0_prid & 0xFFFF,
                                t.cop0_status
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
                            .child(
                                div()
                                    .text_color(theme.foreground)
                                    .child(format!("{} / {}", t.cycles, t.insns_executed)),
                            ),
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .child(
                                div()
                                    .text_color(theme.muted_foreground)
                                    .child("JIT Code / Fused"),
                            )
                            .child(div().text_color(rgb(0x34D399)).child(t.jit_summary.clone())),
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
                                t.tlb_active,
                                t.iop_pc & 0xFFFF,
                                t.sif_words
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
                                t.vu1_xgkick, t.vif1_mscal, t.gpu_triangles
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
                                t.spu2_active_voices,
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
                                match t.cdvd_disc_type {
                                    CdvdDiscType::NoDisc => "NO",
                                    CdvdDiscType::Ps2Cd => "CD",
                                    CdvdDiscType::Ps2Dvd => "DVD",
                                },
                                t.rtc_hour,
                                t.rtc_minute,
                                t.iop_irqs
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
                        let val = t.ee_gpr[idx];
                        let changed = val != t.prev_gpr[idx];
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

impl Ps2Studio {
    fn session_title_bar(&self, cx: &mut Context<Self>) -> TitleBar {
        let (icon, tooltip) = if self.console_mode {
            (LucideIcon::Bug, "Abrir depurador")
        } else {
            (LucideIcon::Gamepad2, "Volver al juego")
        };
        studio_title_bar().child(
            h_flex()
                .flex_1()
                .min_w_0()
                .gap_3()
                .px_3()
                .items_center()
                .justify_between()
                .child(div().font_semibold().text_size(px(15.)).child("PS2 Studio"))
                .when(!self.console_mode, |bar| {
                    bar.child(
                        div()
                            .text_xs()
                            .text_color(cx.theme().muted_foreground)
                            .min_w_0()
                            .truncate()
                            .child(self.status_line().to_string()),
                    )
                })
                .child(
                    h_flex()
                        .gap_1()
                        .flex_shrink_0()
                        .child(
                            Button::new("btn-view-mode")
                                .small()
                                .ghost()
                                .icon(Icon::new(icon))
                                .tooltip(tooltip)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.console_mode = !this.console_mode;
                                    this.sync_inspect_request();
                                    cx.notify();
                                })),
                        )
                        .child(
                            Button::new("btn-fullscreen")
                                .small()
                                .ghost()
                                .icon(Icon::new(LucideIcon::Maximize))
                                .tooltip("Alternar pantalla completa (F11)")
                                .on_click(|_, window, _| window.toggle_fullscreen()),
                        ),
                ),
        )
    }
}

impl Render for Ps2Studio {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bg = cx.theme().background;
        let fg = cx.theme().foreground;
        let muted_fg = cx.theme().muted_foreground;
        let active_tab_idx = self.active_tab as usize;
        let t = &self.state.telemetry;

        let main_body = if self.console_mode {
            let mut vp = window.viewport_size();
            if !window.is_fullscreen() {
                // The Wayland viewport includes the client-side shadow and
                // the one-pixel window border on each untiled edge.
                let padding = gpui_kit::component::window_paddings(window);
                let inset = |p: Pixels| if p > px(0.) { p + px(1.) } else { p };
                vp.width -= inset(padding.left) + inset(padding.right);
                vp.height -= inset(padding.top) + inset(padding.bottom);
            }
            let avail_w = f32::from(vp.width).max(1.0);
            let chrome_h = if window.is_fullscreen() {
                0.0
            } else {
                44.0 + self.live.height()
            };
            let avail_h = (f32::from(vp.height) - chrome_h).max(1.0);
            self.live
                .fit(&self.emu, avail_w, avail_h, window.scale_factor(), cx);
            let (rw, rh) = self.state.upscale_cfg.display_ratio();
            let aspect = rw as f32 / rh as f32;
            let crt_w = (avail_h * aspect).min(avail_w);
            let crt_h = crt_w / aspect;
            // The MangoHud-style resource/GPU/FPS overlay is composited directly onto the
            // framebuffer by the MTGS worker when `show_perf_hud` is active, avoiding double HUDs.
            let console_hud = if self.show_perf_hud && self.frame_image.is_none() {
                Some(self.render_perf_hud_overlay())
            } else {
                None
            };
            div()
                .relative()
                .flex_1()
                .min_h_0()
                .w_full()
                .bg(rgb(0x000000))
                .flex()
                .items_center()
                .justify_center()
                .overflow_hidden()
                .map(|this| {
                    if let Some(frame) = &self.frame_image {
                        this.child(
                            img(frame.clone())
                                .w(px(crt_w))
                                .h(px(crt_h))
                                .object_fit(ObjectFit::Fill),
                        )
                    } else {
                        this.child(
                            div()
                                .text_sm()
                                .text_color(muted_fg)
                                .child("Iniciando PlayStation 2…"),
                        )
                    }
                })
                .when_some(console_hud, |this, overlay| this.child(overlay))
                .into_any_element()
        } else {
            let viewport = self.render_viewport(cx);
            let left_sidebar = self.render_left_sidebar(cx);
            let active_pane = match self.active_tab {
                ReTab::Disasm => self.render_disasm_pane(cx).into_any_element(),
                ReTab::Decompiler => self.render_decompiler_pane(cx).into_any_element(),
                ReTab::Memory => self.render_memory_pane(cx).into_any_element(),
                ReTab::GsDraws => self.render_gs_draws_pane(cx).into_any_element(),
                ReTab::Spu2 => self.render_spu2_pane(cx).into_any_element(),
            };
            let right_registers = self.render_right_registers(cx);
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
                                    this.sync_inspect_request();
                                    cx.notify();
                                }))
                                .child(Tab::new().label("Disassembler (R5900)"))
                                .child(Tab::new().label("Decompiler (C-like)"))
                                .child(Tab::new().label("Memory Hex"))
                                .child(Tab::new().label("GS Draw Calls"))
                                .child(Tab::new().label("SPU2 Audio")),
                        )
                        .child(v_flex().flex_1().min_h_0().w_full().child(active_pane)),
                )
                .child(right_registers)
                .into_any_element()
        };

        v_flex()
            .id("ps2-studio-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                let key = ev.keystroke.key.as_str();
                if this.console_mode && !window.is_fullscreen()
                    && (key.eq_ignore_ascii_case("f2") || (key == "escape" && this.live.open)) {
                    if !ev.is_held {
                        this.live.open = !this.live.open;
                        cx.notify();
                    }
                    return;
                }
                if this.from_library && key == "escape" {
                    cx.emit(ExitToLibrary);
                    return;
                }
                if key.eq_ignore_ascii_case("f3") {
                    this.show_perf_hud = !this.show_perf_hud;
                    this.sync_inspect_request();
                    cx.notify();
                    return;
                }
                if key.eq_ignore_ascii_case("f11") {
                    if !ev.is_held {
                        window.toggle_fullscreen();
                    }
                    return;
                }
                if key.eq_ignore_ascii_case("f5") {
                    this.status_override = None;
                    this.emu.send(EmuCommand::QuickSave);
                    cx.notify();
                    return;
                }
                if key.eq_ignore_ascii_case("f8") {
                    this.status_override = None;
                    this.emu.send(EmuCommand::QuickLoad);
                    cx.notify();
                    return;
                }
                if !ev.is_held {
                    this.set_pad_key(key, true);
                }
            }))
            .on_key_up(cx.listener(|this, ev: &KeyUpEvent, _, cx| {
                this.set_pad_key(ev.keystroke.key.as_str(), false);
                cx.notify();
            }))
            .size_full()
            .bg(bg)
            .text_color(fg)
            .when(!window.is_fullscreen() || !self.console_mode, |root| root.child(self.session_title_bar(cx)))
            .when(!self.console_mode, |root| root.child(self.render_toolbar(cx)))
            .child(main_body)
            .when(self.console_mode && !window.is_fullscreen(), |root| root.child(self.live_bar(cx)))
            .when(!self.console_mode, |root| root.child(
                StatusBar::new()
                    .left(
                        div()
                            .text_xs()
                            .text_color(if self.state.running {
                                rgb(0x34D399)
                            } else {
                                rgb(0xF59E0B)
                            })
                            .child(if self.state.running {
                                "● RUNNING"
                            } else {
                                "❚❚ PAUSED"
                            }),
                    )
                    .left(div().text_xs().text_color(muted_fg).child(format!(
                        "Breakpoints: {} · Patches: {} · MC0: {}R/{}W/{}E · ZTE:{} · Target: 2c / 4GB",
                        t.breakpoints_len,
                        self.state.live_patches.len(),
                        t.mc0_reads,
                        t.mc0_writes,
                        t.mc0_erases,
                        u8::from(t.zte),
                    )))
                    .child(div().text_xs().text_color(muted_fg).child(format!(
                        "{} · Pixels: {}",
                        self.state.gpu_label, t.pixels_rasterized
                    ))),
            ))
    }
}

fn exit_after() -> Option<Duration> {
    std::env::var("PS2_STUDIO_EXIT_AFTER_SECS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .and_then(|s| Duration::try_from_secs_f64(s).ok())
        .filter(|d| !d.is_zero())
}

fn studio_title_bar() -> TitleBar {
    TitleBar::cortana(gpui_kit::component::WindowControlLabels::new(
        "Minimizar",
        "Maximizar",
        "Restaurar",
        "Cerrar PS2 Studio",
    ))
    .on_close_window(|_, _, cx| cx.quit())
}

fn main() -> Result<(), String> {
    #[cfg(target_os = "linux")]
    if std::env::args().any(|a| a == "--direct") {
        return direct::run(StudioLaunch::from_args(
            &std::env::args().skip(1).collect::<Vec<_>>(),
        ));
    }
    let app = gpui_kit::application().with_assets(StudioAssets);

    app.run(move |cx| {
        gpui_kit::init(cx);

        cx.bind_keys([
            #[cfg(target_os = "macos")]
            KeyBinding::new("cmd-q", Quit, None),
            #[cfg(not(target_os = "macos"))]
            KeyBinding::new("alt-f4", Quit, None),
        ]);
        cx.on_action(|_: &Quit, cx: &mut App| cx.quit());

        // Benchmarks and profilers need Studio to end by itself after a fixed window.
        if let Some(duration) = exit_after() {
            // Use the normal shutdown path. Exiting from a timer thread can
            // unload Vulkan layers while the UI is still presenting frames.
            cx.spawn(async move |cx| {
                cx.background_executor().timer(duration).await;
                cx.update(|cx| cx.quit());
            })
            .detach();
        }

        let args: Vec<String> = std::env::args().skip(1).collect();
        let open_library = !StudioLaunch::args_request_session(&args);

        let mut initial = size(px(1440.), px(880.));
        if !args.iter().any(|arg| arg == "--fullscreen") {
            // Wayland doesn't identify a primary output. The compositor can
            // place the window on any screen, so fit the smaller work area.
            let displays = match cx.primary_display() {
                Some(display) => vec![display],
                None => cx.displays(),
            };
            for display in displays {
                let available = display.bounds().size;
                initial.width = initial.width.min(available.width - px(48.));
                initial.height = initial.height.min(available.height - px(48.));
            }
        }
        let window_bounds = WindowBounds::centered(None, initial, cx);
        let window_bounds = if args.iter().any(|a| a == "--fullscreen") {
            WindowBounds::Fullscreen(window_bounds.get_bounds())
        } else {
            window_bounds
        };
        let window_options = WindowOptions {
            window_bounds: Some(window_bounds),
            window_min_size: Some(size(px(860.), px(520.))),
            window_decorations: Some(WindowDecorations::Client),
            app_id: Some("ps2-studio".into()),
            ..TitleBar::window_options()
        };

        gpui_kit::open_window(window_options, cx, |window, cx| {
            window.activate_window();
            window.set_window_title("PS2 Studio");
            Theme::change(ThemeMode::Dark, Some(window), cx);
            gpui_kit::component::desktop_shell::apply_cortana_theme(cx);
            let launch = (!open_library).then(|| StudioLaunch::from_args(&args));
            cx.new(|cx| shell::Shell::new(launch, window, cx))
        })
        .expect("failed to open PCSX2-RS Studio window");
    });
    Ok(())
}
