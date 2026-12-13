//! Dedicated bare-metal 60.00 Hz emulation + Vulkan GS + SPU2 audio OS thread.
//!
//! Decouples EE/IOP JIT execution, Vulkan scene rasterization, and 48 kHz SPU2 PCM
//! streaming completely from the GPUI Wayland UI thread so frame pacing stays locked
//! to exact `60.000 Hz` (`16,666.67 us`) with sub-millisecond jitter and zero UI stalls.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gpui_kit::RenderImage;
use image::{Frame, RgbaImage};
use ps2_core::{CdvdDiscType, Ps2Machine, Spu2Diagnostics, VideoStandard, ee::cop0};
use ps2_gs::{
    AspectRatio, ColorTargetFormat, DeinterlaceMode, DrawCallRecord, GpuPreference, GsState,
    HostResourceMonitor, HudTelemetry, UpscaleConfig, VulkanBackendInfo, VulkanGsRenderer,
    draw_hud_overlay, probe_vulkan,
};
use ps2_jit::BlockCache;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use ps2_jit::NativeJit;
use ps2_re::AnalysisReport;
use smallvec::SmallVec;

use crate::audio::HostAudioOut;

/// Maximum draw calls copied into the RE Studio inspector snapshot per frame.
pub const MAX_INSPECT_DRAWS: usize = 200;

/// Number of recent frames retained for the live `F3` performance HUD sparkline.
pub const HUD_HISTORY_LEN: usize = 120;

/// Spin-yield window before each exact NTSC/PAL deadline for sub-ms pacing precision.
const PACE_SPIN_WINDOW: Duration = Duration::from_millis(2);

/// Resync deadline origin if the thread falls behind by more than ~1.2 frames (20 ms)
/// so JIT compilation spikes never trigger sped-up catch-up frame bursts.
const PACE_RESYNC_THRESHOLD: Duration = Duration::from_millis(20);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReTab {
    Disasm = 0,
    Decompiler = 1,
    Memory = 2,
    GsDraws = 3,
    Spu2 = 4,
}

impl ReTab {
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Disasm,
            1 => Self::Decompiler,
            2 => Self::Memory,
            3 => Self::GsDraws,
            4 => Self::Spu2,
            _ => Self::Disasm,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemViewRegion {
    EeCode,
    GifPacketBuf,
    Scratchpad,
    GsVram,
}

impl MemViewRegion {
    pub const fn label(self) -> &'static str {
        match self {
            Self::EeCode => "EE .text (0x00100000)",
            Self::GifPacketBuf => "GIF Buf (0x00120000)",
            Self::Scratchpad => "Scratchpad (0x70000000)",
            Self::GsVram => "GS VRAM (0x000000)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    Interpreter,
    MicroIrJit,
    NativeX86Jit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacingMode {
    /// Lock to PS2 hardware standard (59.94 Hz NTSC / 50.00 Hz PAL).
    HardwareNative,
    /// Cap display updates at 60 Hz while emulating the active video standard.
    Display60Hz,
    /// Uncapped (run as fast as hardware allows).
    Uncapped,
}

impl PacingMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::HardwareNative => "Sync: Native",
            Self::Display60Hz => "Sync: Display 60 Hz",
            Self::Uncapped => "Sync: Max",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::HardwareNative => Self::Display60Hz,
            Self::Display60Hz => Self::Uncapped,
            Self::Uncapped => Self::HardwareNative,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EmuLaunchConfig {
    pub pad: crate::settings::PadSettings,
    pub volume: u8,
    #[cfg(target_os = "linux")]
    pub direct_window: Option<Arc<winit::window::Window>>,
    pub primary: Option<String>,
    pub iso_mount: Option<String>,
    pub load_state: Option<String>,
    pub save_state: Option<PathBuf>,
    /// Memory Card image for slot 1: loaded at start, written back when the game saves.
    pub memcard: Option<PathBuf>,
    pub nvram: Option<PathBuf>,
    pub fast_boot: bool,
    pub console_mode: bool,
    pub show_perf_hud: bool,
    pub gpu_pref: GpuPreference,
    pub upscale_cfg: UpscaleConfig,
    pub pacing_mode: PacingMode,
}

#[derive(Debug, Clone, Copy)]
pub struct InspectRequest {
    pub console_mode: bool,
    pub show_perf_hud: bool,
    pub active_tab: ReTab,
    pub mem_region: MemViewRegion,
    pub disasm_base: u32,
    pub selected_insn: u32,
}

pub enum PadInput {
    Button { mask: u16, pressed: bool },
    LeftStick { x: u8, y: u8 },
    RightStick { x: u8, y: u8 },
}

pub enum EmuCommand {
    SetRunning(bool),
    StepInsns(usize),
    TickOneFrame,
    Reset,
    LoadFile(PathBuf),
    SetEngine(EngineMode),
    ToggleVulkan,
    CycleGpu,
    CyclePacing,
    CycleResolutionScale,
    CycleInternalScale,
    SetViewport(u32, u32),
    SetAspect(AspectRatio),
    CycleSharpness,
    ToggleFsr,
    ToggleTextureFilter,
    ToggleAudio,
    AdjustVolume(i8),
    SetDeinterlace(DeinterlaceMode),
    Pad(usize, PadInput),
    QuickSave,
    QuickLoad,
    ApplyPatch { addr: u32, word: u32 },
    RevertPatch(u32),
    RevertAllPatches,
    ToggleBreakpoint(u32),
    SetInspect(InspectRequest),
    Shutdown,
}

#[derive(Clone)]
pub struct HudPerfSnapshot {
    pub cpu_ms_last: f32,
    pub cpu_ms_p50: f32,
    pub gfx_ms_last: f32,
    pub tot_ms_p50: f32,
    pub tot_ms_p95: f32,
    pub dt_ms_p50: f32,
    pub dt_ms_p95: f32,
    pub vk_submit_us: u64,
    pub tex_up_per_sec: u64,
    pub audio_frames_dropped: u64,
    pub video_std: VideoStandard,
    pub history_tot_ms: [f32; HUD_HISTORY_LEN],
    pub history_len: usize,
}

impl Default for HudPerfSnapshot {
    fn default() -> Self {
        Self {
            cpu_ms_last: 0.0,
            cpu_ms_p50: 0.0,
            gfx_ms_last: 0.0,
            tot_ms_p50: 0.0,
            tot_ms_p95: 0.0,
            dt_ms_p50: 0.0,
            dt_ms_p95: 0.0,
            vk_submit_us: 0,
            tex_up_per_sec: 0,
            audio_frames_dropped: 0,
            video_std: VideoStandard::Ntsc,
            history_tot_ms: [0.0; HUD_HISTORY_LEN],
            history_len: 0,
        }
    }
}

#[derive(Clone)]
pub struct EmuTelemetry {
    pub fb_width: u32,
    pub fb_height: u32,
    pub frames_presented: u64,
    pub draw_calls: u64,
    pub pixels_rasterized: u64,
    pub fb_base_bytes: usize,
    pub disp_base_bytes: Option<usize>,
    pub presentable_fb_blits: u32,
    pub zte: bool,
    pub dma_transfers: u64,
    pub dma_qwords: u64,
    pub ee_pc: u32,
    pub ee_gpr: [u128; 32],
    pub prev_gpr: [u128; 32],
    pub cop0_prid: u32,
    pub cop0_status: u32,
    pub cycles: u64,
    pub insns_executed: u64,
    pub tlb_active: u8,
    pub iop_pc: u32,
    pub iop_irqs: u64,
    pub sif_words: u64,
    pub vu1_xgkick: u64,
    pub vif1_mscal: u64,
    pub gpu_triangles: u64,
    pub vk_uniq_tex: u32,
    pub vk_cached_tex: u32,
    pub vk_submit_us: u64,
    pub jit_summary: String,
    pub spu2_active_voices: usize,
    pub audio_frames_sent: u64,
    pub audio_frames_dropped: u64,
    pub smode2: u64,
    pub xyoffset_1: (i32, i32),
    pub xyoffset_2: (i32, i32),
    pub video_mode_label: &'static str,
    pub deinterlace_mode: DeinterlaceMode,
    pub field_odd: bool,
    pub video_std: VideoStandard,
    pub pad0_buttons: u16,
    pub cdvd_disc_type: CdvdDiscType,
    pub rtc_hour: u8,
    pub rtc_minute: u8,
    pub breakpoints_len: usize,
    pub mc0_reads: u64,
    pub mc0_writes: u64,
    pub mc0_erases: u64,
    pub ee_stdout_lines: Vec<String>,
    pub bios_header: Option<String>,
}

#[derive(Clone, Default)]
pub struct StudioInspectData {
    pub syscalls_total: usize,
    pub recent_syscalls: Vec<(String, u8, u32)>,
    pub disasm_words: Vec<(u32, u32, bool)>,
    pub selected_insn_word: u32,
    pub mem_base: u32,
    pub mem_bytes: Vec<u8>,
    pub gs_draws_total: usize,
    pub gs_draws: Vec<DrawCallRecord>,
    pub spu2_diag: Option<Spu2Diagnostics>,
}

#[derive(Clone)]
pub struct PublishedState {
    pub frame_image: Option<Arc<RenderImage>>,
    pub pad: crate::settings::PadSettings,
    pub running: bool,
    pub engine_mode: EngineMode,
    pub use_vulkan_submit: bool,
    pub vulkan_available: bool,
    pub gpu_pref: GpuPreference,
    pub pacing_mode: PacingMode,
    pub upscale_cfg: UpscaleConfig,
    pub audio_muted: bool,
    pub volume: u8,
    pub aspect_fallback: bool,
    pub audio_backend: &'static str,
    pub quick_save_present: bool,
    pub status_note: String,
    pub measured_fps: f32,
    pub emu_ms_avg: f32,
    pub gpu_label: String,
    pub report_gen: u64,
    pub report: Arc<AnalysisReport>,
    pub live_patches: BTreeMap<u32, u32>,
    pub telemetry: EmuTelemetry,
    pub hud: HudPerfSnapshot,
    pub inspect: StudioInspectData,
}

pub struct EmuHandle {
    cmd_tx: Sender<EmuCommand>,
    shared: Arc<Mutex<PublishedState>>,
    notify_rx: smol::channel::Receiver<()>,
    display_frames: DisplayFrames,
    worker: Option<JoinHandle<()>>,
}

const DISPLAY_FRAME_CAPACITY: usize = 3;
type DisplayFrames = Arc<Mutex<VecDeque<Arc<RenderImage>>>>;

impl EmuHandle {
    pub fn spawn(config: EmuLaunchConfig) -> Self {
        let vulkan_info_worker = probe_vulkan();
        let (cmd_tx, cmd_rx) = mpsc::channel::<EmuCommand>();
        let (notify_tx, notify_rx) = smol::channel::bounded::<()>(1);
        let (init_tx, init_rx) = mpsc::sync_channel::<Arc<Mutex<PublishedState>>>(1);
        let display_frames = Arc::new(Mutex::new(VecDeque::with_capacity(DISPLAY_FRAME_CAPACITY)));
        let worker_frames = Arc::clone(&display_frames);

        let worker = thread::Builder::new()
            .name("ps2-emu-60hz".to_string())
            .spawn(move || {
                let mut core = EmuWorker::new(config, vulkan_info_worker, worker_frames);
                let initial = core.build_published_state();
                let shared = Arc::new(Mutex::new(initial));
                let _ = init_tx.send(Arc::clone(&shared));
                core.run_loop(cmd_rx, shared, notify_tx);
                core.ensure_mtvu_detached();
                core.flush_memcard(true);
            })
            .expect("failed to spawn ps2-emu-60hz worker thread");

        let shared = init_rx
            .recv()
            .expect("ps2-emu-60hz thread failed during initialization");

        Self {
            cmd_tx,
            shared,
            notify_rx,
            display_frames,
            worker: Some(worker),
        }
    }

    pub fn send(&self, cmd: EmuCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    /// Extra command sender for input sources living on other threads (gamepad).
    pub fn command_sender(&self) -> Sender<EmuCommand> {
        self.cmd_tx.clone()
    }

    pub fn snapshot(&self) -> PublishedState {
        self.shared
            .lock()
            .expect("published state lock poisoned")
            .clone()
    }

    pub fn notify_receiver(&self) -> smol::channel::Receiver<()> {
        self.notify_rx.clone()
    }

    pub fn display_frames_pending(&self) -> bool {
        !self
            .display_frames
            .lock()
            .expect("display frame lock")
            .is_empty()
    }

    pub fn next_display_frame(&self) -> Option<Arc<RenderImage>> {
        self.display_frames
            .lock()
            .expect("display frame lock")
            .pop_front()
    }
}

impl Drop for EmuHandle {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(EmuCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Debug, Clone, Default)]
struct VkStatsSnapshot {
    device_kind: String,
    device_name: String,
    vram_total_mib: u64,
    native_bgra: bool,
    dmabuf_capable: bool,
    last_submit_us: u64,
    last_prep_us: u64,
    last_gpu_us: u64,
    frames_submitted: u64,
    frame_depth_only_draws: u32,
    cached_textures: u32,
    frame_unique_textures: u32,
    texture_uploads: u64,
    gpu_triangles_drawn: u64,
}

impl VkStatsSnapshot {
    fn from_vk(vk: &VulkanGsRenderer) -> Self {
        Self {
            device_kind: vk.stats.device_kind.clone(),
            device_name: vk.stats.device_name.clone(),
            vram_total_mib: vk.stats.vram_total_mib,
            native_bgra: vk.stats.native_bgra,
            dmabuf_capable: vk.stats.dmabuf_capable,
            last_submit_us: vk.stats.last_submit_us,
            last_prep_us: vk.stats.last_prep_us,
            last_gpu_us: vk.stats.last_gpu_us,
            frames_submitted: vk.stats.frames_submitted,
            frame_depth_only_draws: vk.stats.frame_depth_only_draws,
            cached_textures: vk.stats.cached_textures,
            frame_unique_textures: vk.stats.frame_unique_textures,
            texture_uploads: vk.stats.texture_uploads,
            gpu_triangles_drawn: vk.stats.gpu_triangles_drawn,
        }
    }
}

struct MtgsHudInput {
    fps: f32,
    cpu_ms: f32,
    internal_scale: u32,
    internal_w: u32,
    internal_h: u32,
    audio_status: String,
    frametime_history_ms: Vec<f32>,
}

enum MtgsVkJob {
    Render {
        pkt: Box<GsState>,
        hud: Option<MtgsHudInput>,
        /// Return this frame's pixels instead of the pipelined previous frame.
        synchronous: bool,
    },
    SetUpscale(UpscaleConfig),
    ResetHistory,
    SwitchGpu {
        pref: GpuPreference,
        fb_w: u32,
        fb_h: u32,
        upscale: UpscaleConfig,
    },
    Shutdown,
}

struct MtgsVkDone {
    pkt: Option<Box<GsState>>,
    image: Option<Arc<RenderImage>>,
    new_hashes: Vec<u64>,
    stats: Option<VkStatsSnapshot>,
    gfx_ms: f32,
    tris: u32,
    status_note: Option<String>,
    /// Sent by the worker on its own (held pipelined frame), not as a reply to a job.
    unsolicited: bool,
}

struct MtgsVkWorker {
    job_tx: mpsc::SyncSender<MtgsVkJob>,
    done_rx: mpsc::Receiver<MtgsVkDone>,
    handle: Option<JoinHandle<Option<VulkanGsRenderer>>>,
    free_pkt: Option<Box<GsState>>,
    spare_pkt: Option<Box<GsState>>,
    inflight: usize,
}

impl MtgsVkWorker {
    fn spawn(vk: VulkanGsRenderer) -> (Self, VkStatsSnapshot) {
        let initial_stats = VkStatsSnapshot::from_vk(&vk);
        let (job_tx, job_rx) = mpsc::sync_channel::<MtgsVkJob>(2);
        let (done_tx, done_rx) = mpsc::channel::<MtgsVkDone>();
        let handle = thread::Builder::new()
            .name("ps2-mtgs-vk".to_string())
            .spawn(move || {
                let mut host_mon = HostResourceMonitor::new();
                let mut bgra_buf = Vec::new();
                let mut vk_opt = Some(vk);
                // A pipelined frame waits in the renderer until the next one is submitted.
                let mut held_frame = false;
                loop {
                    let job = if held_frame {
                        match job_rx.recv_timeout(Duration::from_millis(30)) {
                            Ok(job) => job,
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                // Emulation paused or stepped: show the newest frame now.
                                // Needs proper testing with pause, frame step and GPU switch.
                                held_frame = false;
                                let mut image = None;
                                if let Some(vk_ref) = vk_opt.as_mut()
                                    && let Ok(true) = vk_ref.flush_pipelined_readback(&mut bgra_buf)
                                {
                                    let (out_w, out_h) =
                                        (vk_ref.output_width(), vk_ref.output_height());
                                    if bgra_buf.len() == (out_w as usize) * (out_h as usize) * 4
                                        && let Some(img_buf) = RgbaImage::from_raw(
                                            out_w,
                                            out_h,
                                            std::mem::take(&mut bgra_buf),
                                        )
                                    {
                                        image =
                                            Some(Arc::new(RenderImage::new(SmallVec::from_buf([
                                                Frame::new(img_buf),
                                            ]))));
                                    }
                                }
                                if image.is_some() {
                                    let _ = done_tx.send(MtgsVkDone {
                                        pkt: None,
                                        image,
                                        new_hashes: Vec::new(),
                                        stats: None,
                                        gfx_ms: 0.0,
                                        tris: 0,
                                        status_note: None,
                                        unsolicited: true,
                                    });
                                }
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    } else {
                        match job_rx.recv() {
                            Ok(job) => job,
                            Err(_) => break,
                        }
                    };
                    match job {
                        MtgsVkJob::Render {
                            pkt,
                            hud,
                            synchronous,
                        } => {
                            let t_g = Instant::now();
                            let mut image = None;
                            let mut new_hashes = Vec::new();
                            let mut tris = 0u32;
                            let mut stats = None;
                            if let Some(vk_ref) = vk_opt.as_mut()
                                && !pkt.presentable_draw_calls().is_empty()
                                && let Ok(t) = if synchronous {
                                    vk_ref.render_scene(&pkt, Some(&mut bgra_buf))
                                } else {
                                    vk_ref.render_scene_pipelined(&pkt, &mut bgra_buf)
                                }
                            {
                                held_frame = !synchronous;
                                let out_w = vk_ref.output_width();
                                let out_h = vk_ref.output_height();
                                tris = t;
                                let _ = vk_ref.collect_resident_hashes(&mut new_hashes);
                                if bgra_buf.len() == (out_w as usize) * (out_h as usize) * 4 {
                                    if let Some(h) = hud {
                                        let is_nv = vk_ref.stats.vendor_id == 0x10DE;
                                        host_mon.sample_if_due(is_nv, false);
                                        let frame_ms = if h.fps > 0.1 {
                                            1000.0 / h.fps
                                        } else {
                                            h.cpu_ms.max(0.1)
                                        };
                                        let hud_data = HudTelemetry {
                                            gpu_kind: vk_ref.stats.device_kind.clone(),
                                            gpu_name: vk_ref.stats.device_name.clone(),
                                            vram_used_mib: host_mon.gpu_vram_used_mib.unwrap_or(
                                                vk_ref.stats.vram_bytes_allocated / (1024 * 1024),
                                            ),
                                            vram_total_mib: vk_ref.stats.vram_total_mib,
                                            gpu_util_pct: host_mon.gpu_util_pct,
                                            gpu_clock_mhz: host_mon.gpu_clock_mhz,
                                            gpu_temp_c: host_mon.gpu_temp_c,
                                            fps: h.fps,
                                            frame_ms,
                                            cpu_ms: h.cpu_ms,
                                            gpu_hw_ms: (vk_ref.stats.last_gpu_us as f32) / 1000.0,
                                            vk_prep_ms: (vk_ref.stats.last_prep_us as f32) / 1000.0,
                                            cpu_util_pct: host_mon.cpu_util_pct,
                                            ram_rss_mib: host_mon.ram_rss_mib,
                                            internal_scale: h.internal_scale,
                                            internal_w: h.internal_w,
                                            internal_h: h.internal_h,
                                            output_w: out_w,
                                            output_h: out_h,
                                            fsr: vk_ref.stats.fsr,
                                            triangles: tris,
                                            audio_status: h.audio_status,
                                            frametime_history_ms: h.frametime_history_ms,
                                        };
                                        draw_hud_overlay(
                                            &mut bgra_buf,
                                            out_w,
                                            out_h,
                                            true,
                                            &hud_data,
                                        );
                                    }
                                    let frame_bytes = std::mem::take(&mut bgra_buf);
                                    if let Some(img_buf) =
                                        RgbaImage::from_raw(out_w, out_h, frame_bytes)
                                    {
                                        image =
                                            Some(Arc::new(RenderImage::new(SmallVec::from_buf([
                                                Frame::new(img_buf),
                                            ]))));
                                    }
                                }
                                stats = Some(VkStatsSnapshot::from_vk(vk_ref));
                            }
                            let gfx_ms = t_g.elapsed().as_secs_f32() * 1000.0;
                            let _ = done_tx.send(MtgsVkDone {
                                pkt: Some(pkt),
                                image,
                                new_hashes,
                                stats,
                                gfx_ms,
                                tris,
                                status_note: None,
                                unsolicited: false,
                            });
                        }
                        MtgsVkJob::ResetHistory => {
                            held_frame = false;
                            if let Some(vk) = vk_opt.as_mut() {
                                vk.reset_upscale_history();
                            }
                        }
                        MtgsVkJob::SetUpscale(cfg) => {
                            if let Some(vk_ref) = vk_opt.as_mut() {
                                vk_ref.set_upscale_config(cfg);
                            }
                        }
                        MtgsVkJob::SwitchGpu {
                            pref,
                            fb_w,
                            fb_h,
                            upscale,
                        } => {
                            // Drop old Vulkan device before creating the new one.
                            vk_opt = None;
                            match VulkanGsRenderer::new_with_gpu(
                                fb_w.max(1),
                                fb_h.max(1),
                                ColorTargetFormat::Bgra8888,
                                pref,
                            ) {
                                Ok(mut new_vk) => {
                                    new_vk.set_upscale_config(upscale);
                                    let snap = VkStatsSnapshot::from_vk(&new_vk);
                                    let note = format!(
                                        "Vulkan GPU switched -> [{}] {} ({} MiB VRAM)",
                                        snap.device_kind, snap.device_name, snap.vram_total_mib
                                    );
                                    vk_opt = Some(new_vk);
                                    let _ = done_tx.send(MtgsVkDone {
                                        pkt: None,
                                        image: None,
                                        new_hashes: Vec::new(),
                                        stats: Some(snap),
                                        gfx_ms: 0.0,
                                        tris: 0,
                                        status_note: Some(note),
                                        unsolicited: false,
                                    });
                                }
                                Err(err) => {
                                    let _ = done_tx.send(MtgsVkDone {
                                        pkt: None,
                                        image: None,
                                        new_hashes: Vec::new(),
                                        stats: None,
                                        gfx_ms: 0.0,
                                        tris: 0,
                                        status_note: Some(format!("GPU switch failed: {err}")),
                                        unsolicited: false,
                                    });
                                }
                            }
                        }
                        MtgsVkJob::Shutdown => break,
                    }
                }
                vk_opt
            })
            .expect("failed to spawn ps2-mtgs-vk worker thread");
        (
            Self {
                job_tx,
                done_rx,
                handle: Some(handle),
                free_pkt: Some(Box::new(GsState::new())),
                spare_pkt: Some(Box::new(GsState::new())),
                inflight: 0,
            },
            initial_stats,
        )
    }

    fn return_pkt(&mut self, pkt: Box<GsState>) {
        if self.free_pkt.is_none() {
            self.free_pkt = Some(pkt);
        } else {
            self.spare_pkt = Some(pkt);
        }
    }

    fn take_pkt(&mut self) -> Option<Box<GsState>> {
        self.free_pkt.take().or_else(|| self.spare_pkt.take())
    }

    fn into_vk(mut self) -> Option<VulkanGsRenderer> {
        let _ = self.job_tx.send(MtgsVkJob::Shutdown);
        self.handle.take().and_then(|h| h.join().ok()).flatten()
    }
}

impl Drop for MtgsVkWorker {
    fn drop(&mut self) {
        let _ = self.job_tx.send(MtgsVkJob::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct EmuWorker {
    machine: Ps2Machine,
    jit_cache: BlockCache,
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    native_jit: Option<NativeJit>,
    mtgs_vk: Option<MtgsVkWorker>,
    mtvu_live: bool,
    mtvu_done_scratch: Vec<ps2_gs::MtgsFrameDone>,
    vk_stats: Option<VkStatsSnapshot>,
    vulkan_info: VulkanBackendInfo,
    gpu_pref: GpuPreference,
    pacing_mode: PacingMode,
    audio_out: HostAudioOut,
    pad: crate::settings::PadSettings,
    audio_scratch: Vec<(i16, i16)>,

    running: bool,
    engine_mode: EngineMode,
    use_vulkan_submit: bool,
    upscale_cfg: UpscaleConfig,
    viewport: Option<(u32, u32)>,
    aspect_fallback: bool,
    status_note: String,
    report: Arc<AnalysisReport>,
    report_gen: u64,
    live_patches: BTreeMap<u32, u32>,
    quick_save_slot: Option<Vec<u8>>,
    quick_save_path: Option<PathBuf>,
    prev_gpr: [u128; 32],
    frame_image: Option<Arc<RenderImage>>,
    display_frames: DisplayFrames,
    inspect_req: InspectRequest,

    last_fps_sample: Instant,
    frames_in_window: u32,
    measured_fps: f32,
    emu_ms_avg: f32,
    perf_log_enabled: bool,
    memcard_path: Option<PathBuf>,
    memcard_flush_at: Option<Instant>,
    memcard_writer: Option<JoinHandle<bool>>,
    nvram_path: Option<PathBuf>,
    perf_window_emu_ms: Vec<f32>,
    perf_window_cpu_ms: Vec<f32>,
    perf_window_gfx_ms: Vec<f32>,
    perf_window_dt_ms: Vec<f32>,
    last_frame_done: Instant,
    last_cpu_ms: f32,
    last_gfx_ms: f32,
    last_rendered_capture_gen: u64,
    prev_tex_uploads: u64,
    hud_tot_ring: [f32; HUD_HISTORY_LEN],
    hud_cpu_ring: [f32; HUD_HISTORY_LEN],
    hud_dt_ring: [f32; HUD_HISTORY_LEN],
    hud_cursor: usize,
    hud_count: usize,
    hud_tex_window_start: Instant,
    hud_tex_window_base: u64,
    hud_tex_per_sec: u64,
    host_mon: HostResourceMonitor,
    last_frame_tris: u32,
}

impl EmuWorker {
    fn new(
        mut config: EmuLaunchConfig,
        vulkan_info: VulkanBackendInfo,
        display_frames: DisplayFrames,
    ) -> Self {
        let mut machine = Ps2Machine::new();
        let mut status_note = match config.primary {
            Some(path) => Self::load_bytes_into_machine(&mut machine, Path::new(&path)),
            None => {
                let _ = machine.load_builtin_demo();
                "Built-in Bare-Metal PS2 R5900 ELF Demo".to_string()
            }
        };
        if let Some(iso_path) = config.iso_mount {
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
                    let boot = if config.fast_boot {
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
        let mut aspect_fallback = false;
        if config.upscale_cfg.aspect_ratio == Some(AspectRatio::Widescreen) {
            if let Some(crc) = machine.enable_widescreen() {
                eprintln!("[ps2-aspect] 16:9 {} {crc:08X}", machine.cdvd.disc_serial);
            } else {
                config.upscale_cfg.aspect_ratio = Some(AspectRatio::Standard);
                aspect_fallback = true;
                eprintln!("[ps2-aspect] 4:3 (no widescreen profile)");
            }
        }
        let nvram_path = config.nvram.or_else(|| {
            config.memcard.as_deref().and_then(|mc| {
                let dir = mc.parent()?;
                let root = if dir.file_name().and_then(|s| s.to_str()) == Some("memcards") {
                    dir.parent().unwrap_or(dir)
                } else {
                    dir
                };
                Some(root.join("nvram.nvm"))
            })
        });
        if let Some(nvm) = nvram_path.as_deref()
            && nvm.exists()
            && let Err(e) = machine.cdvd.load_nvram_file(nvm)
        {
            status_note = format!("{status_note} · {e}");
        }
        let mut memcard_path = config.memcard;
        if let Some(mc) = memcard_path.as_deref()
            && mc.exists()
            && let Err(e) = machine.sio2.memcard0.load_from_file(mc)
        {
            // A card we could not load must never be replaced by a blank one.
            memcard_path = None;
            status_note = format!("{status_note} · {e}");
        }
        let mut restored = false;
        if let Some(state_path) = config.load_state {
            match std::fs::read(&state_path)
                .map_err(|e| e.to_string())
                .and_then(|bytes| machine.load_state_bytes(&bytes).map_err(|e| e.to_string()))
            {
                Ok(()) => {
                    restored = true;
                    let name = Path::new(&state_path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&state_path);
                    status_note = format!("{status_note} · Loaded {name}");
                }
                Err(e) => status_note = format!("State load error ({e})"),
            }
        }

        if config.pad.second {
            machine.sio2.pad1.get_or_insert_default();
        }
        if machine.loaded_elf.is_none() && machine.loaded_bios.is_none() {
            let _ = machine.load_builtin_demo();
        }

        if machine.loaded_bios.is_none() {
            machine.run_frame();
        }

        let report = Arc::new(Self::build_report(&machine));
        let selected_fn_idx = report
            .functions
            .iter()
            .position(|f| f.name == "render_frame")
            .unwrap_or(0);
        let initial_addr = report
            .functions
            .get(selected_fn_idx)
            .map(|f| f.start_addr)
            .unwrap_or(machine.ee.pc & !3);

        let prev_gpr = machine.ee.gpr;
        let create_renderer = || {
            #[cfg(target_os = "linux")]
            if let Some(window) = config.direct_window {
                let target =
                    ps2_gs::vulkan_renderer::WaylandTarget::new(window, |w| w.inner_size().into());
                return VulkanGsRenderer::new_wayland(
                    machine.gs.fb_width,
                    machine.gs.fb_height,
                    config.gpu_pref.clone(),
                    target,
                );
            }
            VulkanGsRenderer::new_with_gpu(
                machine.gs.fb_width,
                machine.gs.fb_height,
                ColorTargetFormat::Bgra8888,
                config.gpu_pref.clone(),
            )
        };
        let mut vulkan_renderer = create_renderer()
            .inspect_err(|e| eprintln!("Vulkan GS: {e}"))
            .ok();
        if let Some(vk) = &mut vulkan_renderer {
            vk.set_upscale_config(config.upscale_cfg);
        }
        let (mtgs_vk, vk_stats) = match vulkan_renderer {
            Some(vk) => {
                let (w, snap) = MtgsVkWorker::spawn(vk);
                (Some(w), Some(snap))
            }
            None => (None, None),
        };
        let use_vulkan_submit = mtgs_vk.is_some();
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let native_jit = NativeJit::new(128 * 1024 * 1024).ok();
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if native_jit.is_some()
            && let Ok(vu1_jit) = ps2_jit::Vu1NativeJit::new(4 * 1024 * 1024)
        {
            machine.vu1.set_jit_executor(Some(Box::new(vu1_jit)));
        }
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let initial_engine = if native_jit.is_some() {
            EngineMode::NativeX86Jit
        } else {
            EngineMode::MicroIrJit
        };
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        let initial_engine = EngineMode::MicroIrJit;

        let perf_log_enabled = std::env::var_os("PS2_STUDIO_PERF_LOG").is_some();
        let now = Instant::now();
        let mut worker = Self {
            machine,
            jit_cache: BlockCache::new(),
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            native_jit,
            mtgs_vk,
            mtvu_live: false,
            mtvu_done_scratch: Vec::with_capacity(4),
            vk_stats,
            vulkan_info,
            gpu_pref: config.gpu_pref,
            pacing_mode: config.pacing_mode,
            audio_out: HostAudioOut::new(config.volume),
            pad: config.pad,
            audio_scratch: Vec::with_capacity(1024),
            running: true,
            engine_mode: initial_engine,
            use_vulkan_submit,
            upscale_cfg: config.upscale_cfg,
            viewport: None,
            aspect_fallback,
            status_note,
            report,
            report_gen: 1,
            live_patches: BTreeMap::new(),
            quick_save_slot: None,
            quick_save_path: config.save_state,
            prev_gpr,
            frame_image: None,
            display_frames,
            inspect_req: InspectRequest {
                console_mode: config.console_mode,
                show_perf_hud: config.show_perf_hud,
                active_tab: ReTab::Disasm,
                mem_region: MemViewRegion::EeCode,
                disasm_base: initial_addr,
                selected_insn: initial_addr,
            },
            last_fps_sample: now,
            frames_in_window: 0,
            measured_fps: 59.94,
            emu_ms_avg: 0.0,
            perf_log_enabled,
            memcard_path,
            memcard_writer: None,
            memcard_flush_at: None,
            nvram_path,
            perf_window_emu_ms: Vec::with_capacity(120),
            perf_window_cpu_ms: Vec::with_capacity(120),
            perf_window_gfx_ms: Vec::with_capacity(120),
            perf_window_dt_ms: Vec::with_capacity(120),
            last_frame_done: now,
            last_cpu_ms: 0.0,
            last_gfx_ms: 0.0,
            last_rendered_capture_gen: u64::MAX,
            prev_tex_uploads: 0,
            hud_tot_ring: [0.0; HUD_HISTORY_LEN],
            hud_cpu_ring: [0.0; HUD_HISTORY_LEN],
            hud_dt_ring: [0.0; HUD_HISTORY_LEN],
            hud_cursor: 0,
            hud_count: 0,
            hud_tex_window_start: now,
            hud_tex_window_base: 0,
            hud_tex_per_sec: 0,
            host_mon: HostResourceMonitor::new(),
            last_frame_tris: 0,
        };
        if restored {
            worker.restore_framebuffer();
        } else {
            worker.refresh_framebuffer_image();
        }
        worker
    }

    fn run_loop(
        &mut self,
        cmd_rx: mpsc::Receiver<EmuCommand>,
        shared: Arc<Mutex<PublishedState>>,
        notify_tx: smol::channel::Sender<()>,
    ) {
        let mut pacing_origin = Instant::now();
        let mut paced_frames = 0u64;
        let mut active_video_std = self.machine.video_standard();

        loop {
            // Drain queued UI/input commands non-blockingly before every frame.
            let mut dirty = false;
            while let Ok(cmd) = cmd_rx.try_recv() {
                if matches!(cmd, EmuCommand::Shutdown) {
                    return;
                }
                let was_running = self.running;
                self.handle_command(cmd);
                if !was_running && self.running {
                    pacing_origin = Instant::now();
                    paced_frames = 0;
                    active_video_std = self.machine.video_standard();
                }
                dirty = true;
            }

            if !self.running {
                if dirty {
                    self.publish(&shared, &notify_tx);
                }
                // Sleep at 0% CPU while paused until the UI sends a command.
                match cmd_rx.recv() {
                    Ok(EmuCommand::Shutdown) | Err(_) => return,
                    Ok(cmd) => {
                        let was_running = self.running;
                        self.handle_command(cmd);
                        if !was_running && self.running {
                            pacing_origin = Instant::now();
                            paced_frames = 0;
                            active_video_std = self.machine.video_standard();
                        }
                        self.publish(&shared, &notify_tx);
                    }
                }
                continue;
            }

            let t0 = Instant::now();
            self.tick_frame();
            let emu_ms = t0.elapsed().as_secs_f32() * 1000.0;

            if self.emu_ms_avg == 0.0 {
                self.emu_ms_avg = emu_ms;
            } else {
                self.emu_ms_avg = self.emu_ms_avg * 0.9 + emu_ms * 0.1;
            }

            // Keep guest fields and SPU2 samples running at the active video standard.
            let current_video_std = self.machine.video_standard();
            if current_video_std != active_video_std {
                active_video_std = current_video_std;
                pacing_origin = Instant::now();
                paced_frames = 0;
            }

            if self.pacing_mode != PacingMode::Uncapped {
                paced_frames += 1;
                let target_ns = active_video_std.elapsed_ns_for_frames(paced_frames);
                let next_deadline = pacing_origin + Duration::from_nanos(target_ns);
                let mut now = Instant::now();

                if next_deadline > now {
                    while let Some(rem) = next_deadline.checked_duration_since(now) {
                        if rem <= PACE_SPIN_WINDOW {
                            break;
                        }
                        match cmd_rx.recv_timeout(rem - PACE_SPIN_WINDOW) {
                            Ok(EmuCommand::Shutdown) => return,
                            Ok(cmd) => {
                                self.handle_command(cmd);
                                if !self.running {
                                    self.publish(&shared, &notify_tx);
                                    break;
                                }
                            }
                            Err(RecvTimeoutError::Timeout) => break,
                            Err(RecvTimeoutError::Disconnected) => return,
                        }
                        now = Instant::now();
                    }

                    if !self.running {
                        continue;
                    }

                    while Instant::now() < next_deadline {
                        while let Ok(cmd) = cmd_rx.try_recv() {
                            if matches!(cmd, EmuCommand::Shutdown) {
                                return;
                            }
                            self.handle_command(cmd);
                            if !self.running {
                                self.publish(&shared, &notify_tx);
                                break;
                            }
                        }
                        if !self.running {
                            break;
                        }
                        thread::yield_now();
                    }
                    if !self.running {
                        continue;
                    }
                } else if now.duration_since(next_deadline) > PACE_RESYNC_THRESHOLD {
                    // Clean resync after JIT compile stall or file load instead of bursting catch-up frames.
                    pacing_origin = now;
                    paced_frames = 0;
                }
            }

            // Reap any newly completed MTGS Vulkan frame before publishing so UI gets fresh pixels.
            self.reap_mtgs_done(false);

            let frame_done = Instant::now();
            let dt_ms = frame_done
                .duration_since(self.last_frame_done)
                .as_secs_f32()
                * 1000.0;
            self.last_frame_done = frame_done;

            // Record into lock-free fixed ring buffer for the F3 live HUD (zero heap allocation).
            let slot = self.hud_cursor;
            self.hud_tot_ring[slot] = emu_ms;
            self.hud_cpu_ring[slot] = self.last_cpu_ms;
            self.hud_dt_ring[slot] = dt_ms;
            self.hud_cursor = (slot + 1) % HUD_HISTORY_LEN;
            if self.hud_count < HUD_HISTORY_LEN {
                self.hud_count += 1;
            }
            if frame_done.duration_since(self.hud_tex_window_start) >= Duration::from_secs(1) {
                let total = self
                    .vk_stats
                    .as_ref()
                    .map(|v| v.texture_uploads)
                    .unwrap_or(0);
                self.hud_tex_per_sec = total.saturating_sub(self.hud_tex_window_base);
                self.hud_tex_window_base = total;
                self.hud_tex_window_start = frame_done;
            }

            if self.perf_log_enabled {
                self.perf_window_emu_ms.push(emu_ms);
                self.perf_window_cpu_ms.push(self.last_cpu_ms);
                self.perf_window_gfx_ms.push(self.last_gfx_ms);
                self.perf_window_dt_ms.push(dt_ms);
                if self.perf_window_emu_ms.len() >= 60 {
                    self.log_perf_window();
                }
            }

            self.flush_memcard(false);
            self.publish(&shared, &notify_tx);
        }
    }

    /// Writes the Memory Card back once it has been quiet for a moment (games
    /// write many pages per save), or immediately when `now` is set. The file is
    /// written off the emulation thread via a snapshot to avoid a frame hitch.
    fn flush_memcard(&mut self, now: bool) {
        if self.machine.cdvd.nvram_dirty
            && let Some(nvm_path) = self.nvram_path.clone()
            && let Err(e) = self.machine.cdvd.save_nvram_file(&nvm_path)
        {
            eprintln!("[nvram] failed to write {}: {e}", nvm_path.display());
        }
        const SETTLE: Duration = Duration::from_secs(2);
        let card = &mut self.machine.sio2.memcard0;
        // Serialize writes, including a final write on return to the library.
        if let Some(writer) = &self.memcard_writer {
            if !now && !writer.is_finished() {
                return;
            }
            if let Some(writer) = self.memcard_writer.take()
                && !writer.join().unwrap_or(false)
            {
                card.dirty = true;
            }
        }
        if !card.dirty || self.memcard_path.is_none() {
            return;
        }
        let t = Instant::now();
        let due = *self.memcard_flush_at.get_or_insert(t + SETTLE);
        if !now && t < due {
            return;
        }
        self.memcard_flush_at = None;
        let Some(path) = self.memcard_path.clone() else {
            return;
        };
        card.dirty = false;
        let Some(bytes) = card.raw_bytes().map(<[u8]>::to_vec) else {
            return;
        };
        let write = move || {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            use std::io::Write;
            let tmp = path.with_extension(format!("ps2.{}.tmp", std::process::id()));
            let result = std::fs::File::create_new(&tmp).and_then(|mut file| {
                let result = file
                    .write_all(&bytes)
                    .and_then(|()| file.sync_all())
                    .and_then(|()| std::fs::rename(&tmp, &path));
                if result.is_err() {
                    let _ = std::fs::remove_file(tmp);
                }
                result
            });
            if let Err(e) = result {
                eprintln!("[memcard] failed to write {}: {e}", path.display());
                return false;
            }
            true
        };
        if now {
            card.dirty = !write();
        } else {
            self.memcard_writer = thread::Builder::new()
                .name("memcard-write".into())
                .spawn(write)
                .ok();
            card.dirty = self.memcard_writer.is_none();
        }
    }

    fn log_perf_window(&mut self) {
        let mut emus = std::mem::take(&mut self.perf_window_emu_ms);
        let mut cpus = std::mem::take(&mut self.perf_window_cpu_ms);
        let mut gfxs = std::mem::take(&mut self.perf_window_gfx_ms);
        let mut dts = std::mem::take(&mut self.perf_window_dt_ms);
        emus.sort_by(f32::total_cmp);
        cpus.sort_by(f32::total_cmp);
        gfxs.sort_by(f32::total_cmp);
        dts.sort_by(f32::total_cmp);
        let n = emus.len();
        if n == 0 {
            return;
        }
        let p50_e = emus[n / 2];
        let p95_e = emus[(n * 95) / 100];
        let max_e = emus[n - 1];
        let p50_c = cpus[n / 2];
        let max_c = cpus[n - 1];
        let p50_g = gfxs[n / 2];
        let max_g = gfxs[n - 1];
        let p50_d = dts[n / 2];
        let p95_d = dts[(n * 95) / 100];
        let (vk_us, vk_prep_us, vk_gpu_us, vk_frames, tex_up_total, depth_only_draws, dev) = self
            .vk_stats
            .as_ref()
            .map(|v| {
                (
                    v.last_submit_us,
                    v.last_prep_us,
                    v.last_gpu_us,
                    v.frames_submitted,
                    v.texture_uploads,
                    v.frame_depth_only_draws,
                    v.device_name.as_str(),
                )
            })
            .unwrap_or((0, 0, 0, 0, 0, 0, "SW"));
        let tex_up_delta = tex_up_total.saturating_sub(self.prev_tex_uploads);
        self.prev_tex_uploads = tex_up_total;
        eprintln!(
            "[ps2-emu-60hz] fps={:.2} frame={} draws={} blits={} cpu(p50={:.2} max={:.2}) gfx(p50={:.2} max={:.2}) tot(p50={:.2} p95={:.2} max={:.2}) dt(p50={:.2} p95={:.2}) gs_capture={} vk_frames={} vk_us={} vk_prep_us={} vk_gpu_us={} tex_up={} depth_only={} audio_drop={} dev={}",
            self.measured_fps,
            self.machine.gs.stats.frames_presented,
            self.machine.gs.presentable_draw_calls().len(),
            self.machine.gs.presentable_fb_blits(),
            p50_c,
            max_c,
            p50_g,
            max_g,
            p50_e,
            p95_e,
            max_e,
            p50_d,
            p95_d,
            self.machine.gs.frame_capture_gen(),
            vk_frames,
            vk_us,
            vk_prep_us,
            vk_gpu_us,
            tex_up_delta,
            depth_only_draws,
            self.audio_out.frames_dropped,
            dev,
        );

        emus.clear();
        cpus.clear();
        gfxs.clear();
        dts.clear();
        self.perf_window_emu_ms = emus;
        self.perf_window_cpu_ms = cpus;
        self.perf_window_gfx_ms = gfxs;
        self.perf_window_dt_ms = dts;
    }

    fn publish(&self, shared: &Arc<Mutex<PublishedState>>, notify_tx: &smol::channel::Sender<()>) {
        let next_state = self.build_published_state();
        {
            let mut guard = shared.lock().expect("published state lock poisoned");
            *guard = next_state;
        }
        let _ = notify_tx.try_send(());
    }

    fn ensure_mtvu_attached(&mut self) {
        if self.mtvu_live
            || !self.use_vulkan_submit
            || !self.running
            || !self.inspect_req.console_mode
            || self.machine.loaded_bios.is_none()
        {
            return;
        }
        // Drain any pending MtgsVkWorker jobs before transferring `VulkanGsRenderer` to MTVU+MTGS.
        while self.mtgs_vk.as_ref().is_some_and(|m| m.inflight > 0) {
            self.reap_mtgs_done(true);
        }
        let Some(worker) = self.mtgs_vk.take() else {
            return;
        };
        let Some(vk) = worker.into_vk() else {
            return;
        };
        self.machine.gs.skip_main_fb_sw_raster = true;
        let mode = if self.pacing_mode == PacingMode::Uncapped {
            ps2_gs::MtgsRenderMode::LiveUncapped
        } else {
            ps2_gs::MtgsRenderMode::LiveDisplay
        };
        if let Err(e) = self.machine.attach_mtvu_mtgs_mode(vk, mode) {
            self.status_note = format!("MTVU attach fallback: {e}");
            return;
        }
        self.mtvu_live = true;
    }

    fn ensure_mtvu_detached(&mut self) {
        if !self.mtvu_live {
            return;
        }
        self.mtvu_live = false;
        match self.machine.detach_mtvu_mtgs() {
            Ok((vk, remaining)) => {
                self.consume_mtvu_completions(remaining);
                let (w, snap) = MtgsVkWorker::spawn(vk);
                self.mtgs_vk = Some(w);
                self.vk_stats = Some(snap);
            }
            Err(e) => {
                self.status_note = format!("MTVU detach error: {e}");
            }
        }
    }

    fn consume_mtvu_completions(&mut self, items: Vec<ps2_gs::MtgsFrameDone>) {
        for done in items {
            if !done.rendered {
                continue;
            }
            if done.gpu_tot_ms > 0.0 {
                self.last_gfx_ms = done.gpu_tot_ms as f32;
            }
            if done.tris > 0 {
                self.last_frame_tris = done.tris;
            }
            if let Some(stats) = &mut self.vk_stats
                && done.vk_frames_submitted > 0
            {
                stats.last_submit_us = done.vk_submit_us;
                stats.last_prep_us = done.vk_prep_us;
                stats.last_gpu_us = done.vk_gpu_us;
                stats.frame_unique_textures = done.vk_uniq_tex;
                stats.cached_textures = done.vk_cached_tex;
                stats.texture_uploads = done.vk_tex_uploads;
                stats.frames_submitted = done.vk_frames_submitted;
                stats.frame_depth_only_draws = done.vk_depth_only_draws;
                stats.gpu_triangles_drawn += done.tris as u64;
            }
            if let Some(mut bgra_buf) = done.rgba {
                let out_w = done.width.max(1);
                let out_h = done.height.max(1);
                if self.inspect_req.show_perf_hud
                    && bgra_buf.len() == (out_w as usize) * (out_h as usize) * 4
                {
                    let is_nv = self
                        .vk_stats
                        .as_ref()
                        .is_some_and(|v| v.device_name.contains("NVIDIA"));
                    self.host_mon.sample_if_due(is_nv, false);
                    let frame_ms = (self.last_cpu_ms + self.last_gfx_ms).max(0.1);
                    self.host_mon.push_frametime_ms(frame_ms);
                    let hud_data = HudTelemetry {
                        gpu_kind: self
                            .vk_stats
                            .as_ref()
                            .map_or_else(|| "VK".to_string(), |v| v.device_kind.clone()),
                        gpu_name: self
                            .vk_stats
                            .as_ref()
                            .map_or_else(|| "Vulkan".to_string(), |v| v.device_name.clone()),
                        vram_used_mib: self.host_mon.gpu_vram_used_mib.unwrap_or(0),
                        vram_total_mib: self.vk_stats.as_ref().map_or(0, |v| v.vram_total_mib),
                        gpu_util_pct: self.host_mon.gpu_util_pct,
                        gpu_clock_mhz: self.host_mon.gpu_clock_mhz,
                        gpu_temp_c: self.host_mon.gpu_temp_c,
                        fps: self.measured_fps,
                        frame_ms: if self.measured_fps > 0.1 {
                            1000.0 / self.measured_fps
                        } else {
                            frame_ms
                        },
                        cpu_ms: self.last_cpu_ms,
                        gpu_hw_ms: done.hw_gpu_ms as f32,
                        vk_prep_ms: done.prep_ms as f32,
                        cpu_util_pct: self.host_mon.cpu_util_pct,
                        ram_rss_mib: self.host_mon.ram_rss_mib,
                        internal_scale: self.upscale_cfg.internal_scale,
                        internal_w: self.machine.gs.fb_width.max(1)
                            * self.upscale_cfg.internal_scale,
                        internal_h: self.machine.gs.fb_height.max(1)
                            * self.upscale_cfg.internal_scale,
                        output_w: out_w,
                        output_h: out_h,
                        fsr: done.fsr,
                        triangles: done.tris,
                        audio_status: if self.audio_out.muted {
                            "SPU2 MUTED".to_string()
                        } else if self.audio_out.frames_dropped > 0 {
                            format!("SPU2 48kHz drop={}", self.audio_out.frames_dropped)
                        } else {
                            "SPU2 48kHz OK".to_string()
                        },
                        frametime_history_ms: self.host_mon.history(),
                    };
                    draw_hud_overlay(&mut bgra_buf, out_w, out_h, true, &hud_data);
                }
                if let Some(img_buf) = RgbaImage::from_raw(out_w, out_h, bgra_buf) {
                    self.set_frame_image(Arc::new(RenderImage::new(SmallVec::from_buf([
                        Frame::new(img_buf),
                    ]))));
                }
            }
        }
    }

    fn reap_mtvu_done(&mut self) {
        if !self.mtvu_live {
            return;
        }
        self.mtvu_done_scratch.clear();
        if let Err(e) = self
            .machine
            .gs
            .mtgs_pump_completions(&mut self.mtvu_done_scratch)
        {
            self.status_note = format!("MTVU error: {e}");
            self.ensure_mtvu_detached();
            return;
        }
        if !self.mtvu_done_scratch.is_empty() {
            let items = std::mem::take(&mut self.mtvu_done_scratch);
            self.consume_mtvu_completions(items);
        }
    }

    // Resolve supersampling before GPU readback and the second upload to GPUI.
    // Keep the user's explicit output and FSR independent of the window size.
    fn render_config(&self) -> UpscaleConfig {
        let mut cfg = self.upscale_cfg;
        if let Some((w, h)) = self.viewport
            && cfg.output_resolution.is_none()
            && !cfg.fsr.enabled()
            && cfg.internal_scale > 1
        {
            let (rw, rh) = cfg.display_ratio();
            let unit = (w / rw).min(h / rh);
            let target = (rw * unit, rh * unit);
            if (256..=512 * cfg.internal_scale).contains(&target.0) {
                cfg.output_resolution = Some(target);
            }
        }
        cfg
    }

    fn update_video(&mut self) {
        let cfg = self.render_config();
        if let Some(mtgs) = &self.mtgs_vk {
            let _ = mtgs.job_tx.send(MtgsVkJob::SetUpscale(cfg));
        }
        self.display_frames
            .lock()
            .expect("display frame lock")
            .clear();
        // Do not replay the last GS packet: it may blend against its own output.
        self.last_rendered_capture_gen = u64::MAX;
        if self.perf_log_enabled {
            if let Some((w, h)) = cfg.output_resolution {
                eprintln!("[ps2-display-size] {w}x{h} scale={}x", cfg.internal_scale);
            }
            eprintln!(
                "[ps2-video] scale={} aspect={:?} fsr={:?} filter={} sharpness={:.1}",
                cfg.internal_scale,
                cfg.aspect_ratio,
                cfg.fsr,
                cfg.smooth_3d_textures,
                cfg.fsr_sharpness
            );
        }
    }

    fn handle_command(&mut self, cmd: EmuCommand) {
        if let EmuCommand::SetViewport(w, h) = cmd {
            let old = self.render_config();
            self.viewport = Some((w, h));
            if self.render_config() == old {
                return;
            }
        }
        let needs_sync = !matches!(
            cmd,
            EmuCommand::Pad(..) | EmuCommand::ToggleAudio | EmuCommand::AdjustVolume(_)
        );
        if needs_sync {
            self.ensure_mtvu_detached();
        }
        match cmd {
            EmuCommand::SetRunning(run) => {
                self.running = run;
                if self.perf_log_enabled {
                    eprintln!("[ps2-live] running={run}");
                }
                if !run {
                    self.display_frames
                        .lock()
                        .expect("display frame lock")
                        .clear();
                }
            }
            EmuCommand::StepInsns(count) => {
                self.running = false;
                self.prev_gpr = self.machine.ee.gpr;
                for _ in 0..count {
                    self.machine.step();
                }
                self.refresh_framebuffer_image();
            }
            EmuCommand::TickOneFrame => {
                self.running = false;
                self.tick_frame();
            }
            EmuCommand::Reset => {
                self.prev_gpr = [0; 32];
                self.machine.reset();
                self.invalidate_jit_caches();
                if self.machine.loaded_bios.is_none() {
                    self.machine.run_frame();
                }
                self.refresh_framebuffer_image();
            }
            EmuCommand::LoadFile(path) => {
                self.status_note = Self::load_bytes_into_machine(&mut self.machine, &path);
                self.live_patches.clear();
                self.invalidate_jit_caches();
                if self.machine.loaded_bios.is_none() {
                    self.machine.run_frame();
                }
                self.refresh_report();
                self.refresh_framebuffer_image();
            }
            EmuCommand::SetEngine(mode) => self.engine_mode = mode,
            EmuCommand::ToggleVulkan => {
                if self.mtgs_vk.is_some() {
                    self.use_vulkan_submit = !self.use_vulkan_submit;
                }
            }
            EmuCommand::CycleGpu => {
                let next_pref = match self.gpu_pref {
                    GpuPreference::Auto => GpuPreference::Integrated,
                    GpuPreference::Integrated => GpuPreference::Discrete,
                    _ => GpuPreference::Auto,
                };
                self.gpu_pref = next_pref.clone();
                while self.mtgs_vk.as_ref().is_some_and(|m| m.inflight > 0) {
                    self.reap_mtgs_done(true);
                }
                let upscale = self.render_config();
                let sent = if let Some(mtgs) = &mut self.mtgs_vk {
                    let ok = mtgs
                        .job_tx
                        .send(MtgsVkJob::SwitchGpu {
                            pref: next_pref,
                            fb_w: self.machine.gs.fb_width,
                            fb_h: self.machine.gs.fb_height,
                            upscale,
                        })
                        .is_ok();
                    if ok {
                        mtgs.inflight += 1;
                    }
                    ok
                } else {
                    false
                };
                if sent {
                    self.reap_mtgs_done(true);
                    self.machine.gs.clear_gpu_tex_hashes();
                    self.last_rendered_capture_gen = u64::MAX;
                    self.restore_framebuffer();
                }
            }
            EmuCommand::CyclePacing => {
                self.pacing_mode = self.pacing_mode.next();
                self.display_frames
                    .lock()
                    .expect("display frame lock")
                    .clear();
                self.status_note = format!("Frame Pacing: {}", self.pacing_mode.label());
            }
            EmuCommand::SetViewport(..) => self.update_video(),
            EmuCommand::SetAspect(aspect) => {
                self.aspect_fallback = false;
                let ratio = if aspect == AspectRatio::Widescreen {
                    if self.machine.enable_widescreen().is_some() {
                        aspect
                    } else {
                        self.aspect_fallback = true;
                        AspectRatio::Standard
                    }
                } else {
                    self.machine.disable_widescreen();
                    aspect
                };
                self.upscale_cfg.aspect_ratio = Some(ratio);
                self.update_video();
            }
            EmuCommand::CycleInternalScale => {
                self.upscale_cfg.internal_scale = self.upscale_cfg.internal_scale % 4 + 1;
                self.update_video();
            }
            EmuCommand::CycleSharpness => {
                let level = (self.upscale_cfg.fsr_sharpness * 10.).round() as u32;
                self.upscale_cfg.fsr_sharpness = ((level + 1) % 11) as f32 / 10.;
                self.update_video();
            }
            EmuCommand::CycleResolutionScale => {
                // Cycle resolution independently from the user's FSR selection.
                let next = match (
                    self.upscale_cfg.internal_scale,
                    self.upscale_cfg.output_resolution,
                ) {
                    (1, None) => UpscaleConfig {
                        internal_scale: 2,
                        output_resolution: None,
                        ..self.upscale_cfg
                    },
                    (2, None) => UpscaleConfig {
                        internal_scale: 3,
                        output_resolution: None,
                        ..self.upscale_cfg
                    },
                    (3, None) => UpscaleConfig {
                        internal_scale: 1,
                        output_resolution: Some((1920, 1080)),
                        ..self.upscale_cfg
                    },
                    (1, Some((1920, 1080))) => UpscaleConfig {
                        internal_scale: 2,
                        output_resolution: Some((1920, 1080)),
                        ..self.upscale_cfg
                    },
                    _ => UpscaleConfig {
                        internal_scale: 1,
                        output_resolution: None,
                        ..self.upscale_cfg
                    },
                };
                self.upscale_cfg = next;
                self.update_video();
                self.status_note = if let Some((ow, oh)) = next.output_resolution {
                    format!("Resolution: {ow}x{oh} ({}x internal)", next.internal_scale)
                } else {
                    format!("Internal Resolution Scale: {}x", next.internal_scale)
                };
            }
            EmuCommand::ToggleFsr => {
                self.upscale_cfg.fsr = self.upscale_cfg.fsr.cycle(true);
                self.update_video();
                self.status_note =
                    format!("Reescalado solicitado · {}", self.upscale_cfg.fsr.label());
            }
            EmuCommand::ToggleTextureFilter => {
                self.upscale_cfg.smooth_3d_textures = !self.upscale_cfg.smooth_3d_textures;
                self.update_video();
            }
            EmuCommand::ToggleAudio | EmuCommand::AdjustVolume(_) => {
                if let EmuCommand::AdjustVolume(delta) = cmd {
                    self.audio_out.adjust_volume(delta);
                } else {
                    self.audio_out.toggle_mute();
                }
                if self.perf_log_enabled {
                    eprintln!(
                        "[ps2-audio] volume={} muted={}",
                        self.audio_out.volume(),
                        self.audio_out.muted
                    );
                }
            }
            EmuCommand::SetDeinterlace(mode) => {
                self.machine.gs.deinterlace_mode = mode;
                self.status_note = format!("GS Deinterlace: {}", mode.label());
            }
            EmuCommand::Pad(port, input) => {
                use ps2_core::pad_button::*;
                let pad = match port {
                    0 => &mut self.machine.sio2.pad0,
                    1 => match self.machine.sio2.pad1.as_mut() {
                        Some(pad) => pad,
                        None => return,
                    },
                    _ => return,
                };
                let vertical = |y| {
                    if self.pad.invert_y && y != 128 {
                        255 - y
                    } else {
                        y
                    }
                };
                match input {
                    PadInput::Button { mask, pressed } => {
                        let mask = match mask {
                            CROSS if self.pad.swap_cross => CIRCLE,
                            CIRCLE if self.pad.swap_cross => CROSS,
                            SQUARE if self.pad.swap_square => TRIANGLE,
                            TRIANGLE if self.pad.swap_square => SQUARE,
                            other => other,
                        };
                        pad.set_button(mask, pressed);
                        if self.perf_log_enabled {
                            eprintln!("[ps2-pad{port}] mask={mask:#06x} pressed={pressed}");
                        }
                    }
                    PadInput::LeftStick { x, y } => {
                        pad.lx = x;
                        pad.ly = vertical(y);
                        if self.perf_log_enabled {
                            eprintln!("[ps2-pad{port}] lx={x} ly={}", pad.ly);
                        }
                    }
                    PadInput::RightStick { x, y } => {
                        pad.rx = x;
                        pad.ry = vertical(y);
                    }
                }
            }
            EmuCommand::QuickSave => {
                let blob = self.machine.save_state_bytes();
                let kib = (blob.len() as f64) / 1024.0;
                let frame = self.machine.gs.stats.frames_presented;
                let pc = self.machine.ee.pc;
                self.status_note =
                    format!("Quick Save [Slot 0] · {kib:.1} KiB · Frame {frame} · PC 0x{pc:08X}");
                if let Some(path) = &self.quick_save_path {
                    let result = (|| {
                        let mut file = std::fs::File::create_new(path)?;
                        file.write_all(&blob).inspect_err(|_| {
                            drop(file);
                            let _ = std::fs::remove_file(path);
                        })
                    })();
                    match result {
                        Ok(()) => self
                            .status_note
                            .push_str(&format!(" · Saved {}", path.display())),
                        Err(err) => self
                            .status_note
                            .push_str(&format!(" · Export error: {err}")),
                    }
                    eprintln!("{}", self.status_note);
                }
                self.quick_save_slot = Some(blob);
            }
            EmuCommand::QuickLoad => {
                let Some(blob) = self.quick_save_slot.clone() else {
                    self.status_note = "Quick Load: Slot 0 empty (press F5 to save)".to_string();
                    return;
                };
                match self.machine.load_state_bytes(&blob) {
                    Ok(()) => {
                        self.invalidate_jit_caches();
                        self.prev_gpr = self.machine.ee.gpr;
                        self.restore_framebuffer();
                        self.refresh_report();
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
            EmuCommand::ApplyPatch { addr, word } => {
                let aligned = addr & !3;
                if let Some(prev) = self.machine.mem.patch_u32(aligned, word) {
                    self.live_patches.entry(aligned).or_insert(prev);
                    self.invalidate_jit_caches();
                    self.refresh_report();
                    self.status_note =
                        format!("Patched 0x{aligned:08X} -> 0x{word:08X} (JIT invalidated)");
                } else {
                    self.status_note = format!("0x{aligned:08X} is read-only (BIOS/MMIO)");
                }
            }
            EmuCommand::RevertPatch(addr) => {
                let aligned = addr & !3;
                if let Some(orig) = self.live_patches.remove(&aligned) {
                    let _ = self.machine.mem.patch_u32(aligned, orig);
                    self.invalidate_jit_caches();
                    self.refresh_report();
                    self.status_note = format!("Reverted patch at 0x{aligned:08X} -> 0x{orig:08X}");
                }
            }
            EmuCommand::RevertAllPatches => {
                if self.live_patches.is_empty() {
                    return;
                }
                let patches: Vec<(u32, u32)> =
                    self.live_patches.iter().map(|(&a, &w)| (a, w)).collect();
                self.live_patches.clear();
                for (addr, orig) in patches {
                    let _ = self.machine.mem.patch_u32(addr, orig);
                }
                self.invalidate_jit_caches();
                self.refresh_report();
                self.status_note = "Reverted all live RAM patches (JIT invalidated)".to_string();
            }
            EmuCommand::ToggleBreakpoint(addr) => {
                self.machine.toggle_breakpoint(addr);
            }
            EmuCommand::SetInspect(req) => {
                self.inspect_req = req;
            }
            EmuCommand::Shutdown => {}
        }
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

    fn refresh_report(&mut self) {
        self.report = Arc::new(Self::build_report(&self.machine));
        self.report_gen += 1;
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
        if let Some(worker) = &self.mtgs_vk {
            let _ = worker.job_tx.send(MtgsVkJob::ResetHistory);
        }
        self.jit_cache.clear();
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if let Some(native) = &mut self.native_jit {
            native.clear();
        }
    }

    fn reap_mtgs_done(&mut self, block_for_one: bool) {
        if self.mtvu_live {
            self.reap_mtvu_done();
            return;
        }
        let mut waited = false;
        loop {
            let msg = {
                let Some(mtgs) = self.mtgs_vk.as_mut() else {
                    return;
                };
                if mtgs.inflight == 0 {
                    return;
                }
                if block_for_one && !waited {
                    waited = true;
                    mtgs.done_rx.recv().ok()
                } else {
                    mtgs.done_rx.try_recv().ok()
                }
            };
            let Some(done) = msg else {
                return;
            };
            if let Some(mtgs) = self.mtgs_vk.as_mut() {
                if !done.unsolicited {
                    mtgs.inflight = mtgs.inflight.saturating_sub(1);
                }
                if let Some(pkt) = done.pkt {
                    mtgs.return_pkt(pkt);
                }
            }
            if !done.new_hashes.is_empty() {
                self.machine.gs.clear_gpu_tex_hashes();
                for h in done.new_hashes {
                    self.machine.gs.register_gpu_tex_hash(h);
                }
            }
            if let Some(stats) = done.stats {
                self.vk_stats = Some(stats);
            }
            if done.gfx_ms > 0.0 {
                self.last_gfx_ms = done.gfx_ms;
            }
            if done.tris > 0 {
                self.last_frame_tris = done.tris;
            }
            if let Some(img) = done.image {
                self.set_frame_image(img);
            }
            if let Some(note) = done.status_note {
                self.status_note = note;
            }
        }
    }

    fn build_mtgs_hud_input(&self) -> Option<MtgsHudInput> {
        if !self.inspect_req.show_perf_hud {
            return None;
        }
        let audio_status = if self.audio_out.muted {
            "SPU2 MUTED".to_string()
        } else if self.audio_out.frames_dropped > 0 {
            format!("SPU2 48kHz drop={}", self.audio_out.frames_dropped)
        } else {
            "SPU2 48kHz OK".to_string()
        };
        let n = self.hud_count.min(60);
        let mut hist = Vec::with_capacity(n);
        let start = if self.hud_count >= n {
            (self.hud_cursor + HUD_HISTORY_LEN - n) % HUD_HISTORY_LEN
        } else {
            0
        };
        for i in 0..n {
            hist.push(self.hud_tot_ring[(start + i) % HUD_HISTORY_LEN].clamp(0.1, 100.0));
        }
        Some(MtgsHudInput {
            fps: self.measured_fps,
            cpu_ms: self.last_cpu_ms,
            internal_scale: self.upscale_cfg.internal_scale,
            internal_w: self.machine.gs.fb_width.max(1) * self.upscale_cfg.internal_scale,
            internal_h: self.machine.gs.fb_height.max(1) * self.upscale_cfg.internal_scale,
            audio_status,
            frametime_history_ms: hist,
        })
    }

    fn submit_frame_mtgs(&mut self, synchronous: bool) {
        self.reap_mtgs_done(false);
        let prefer_sw_blit = self.machine.gs.presentable_fb_blits() > 0
            && self.machine.gs.presentable_draw_calls().len() <= 2;
        let cur_cap_gen = self.machine.gs.frame_capture_gen();

        if self.use_vulkan_submit
            && !prefer_sw_blit
            && self.mtgs_vk.is_some()
            && !self.machine.gs.presentable_draw_calls().is_empty()
        {
            if self.frame_image.is_some()
                && cur_cap_gen != 0
                && cur_cap_gen == self.last_rendered_capture_gen
            {
                // Duplicate VBlank on a 25/30 FPS title: reuse last rendered GPU frame at 0.00 ms!
                return;
            }
            // Ensure a free recycled shadow GsState slot (back-pressure at 1 frame in flight).
            if self
                .mtgs_vk
                .as_ref()
                .is_some_and(|m| m.free_pkt.is_none() && m.spare_pkt.is_none())
            {
                self.reap_mtgs_done(true);
            }
            let pkt_opt = self.mtgs_vk.as_mut().and_then(MtgsVkWorker::take_pkt);
            if let Some(mut pkt) = pkt_opt {
                self.machine.gs.take_completed_frame_into(&mut pkt);
                self.machine.gs.mark_frame_presented();
                self.last_rendered_capture_gen = cur_cap_gen;
                let hud = self.build_mtgs_hud_input();
                if let Some(mtgs) = self.mtgs_vk.as_mut()
                    && mtgs
                        .job_tx
                        .send(MtgsVkJob::Render {
                            pkt,
                            hud,
                            synchronous,
                        })
                        .is_ok()
                {
                    mtgs.inflight += 1;
                }
                if synchronous {
                    while self.mtgs_vk.as_ref().is_some_and(|m| m.inflight > 0) {
                        self.reap_mtgs_done(true);
                    }
                }
                return;
            }
        }

        // Software SIMD scanout fallback (or 2D framebuffer blit scenes).
        self.last_rendered_capture_gen = u64::MAX;
        let out_w = self.machine.gs.fb_width.max(1);
        let out_h = self.machine.gs.fb_height.max(1);
        let mut bgra_buf = Vec::new();
        self.machine.gs.scanout_bgra(&mut bgra_buf);
        if self.inspect_req.show_perf_hud && !bgra_buf.is_empty() {
            self.host_mon.sample_if_due(false, false);
            let frame_ms = (self.last_cpu_ms + self.last_gfx_ms).max(0.1);
            self.host_mon.push_frametime_ms(frame_ms);
            let hud_data = HudTelemetry {
                gpu_kind: "SW".to_string(),
                gpu_name: "GS Software SIMD".to_string(),
                vram_used_mib: 0,
                vram_total_mib: 0,
                gpu_util_pct: None,
                gpu_clock_mhz: None,
                gpu_temp_c: self.host_mon.gpu_temp_c,
                fps: self.measured_fps,
                frame_ms: if self.measured_fps > 0.1 {
                    1000.0 / self.measured_fps
                } else {
                    frame_ms
                },
                cpu_ms: self.last_cpu_ms,
                gpu_hw_ms: 0.0,
                vk_prep_ms: 0.0,
                cpu_util_pct: self.host_mon.cpu_util_pct,
                ram_rss_mib: self.host_mon.ram_rss_mib,
                internal_scale: 1,
                internal_w: out_w,
                internal_h: out_h,
                output_w: out_w,
                output_h: out_h,
                fsr: ps2_gs::FsrMode::Off,
                triangles: 0,
                audio_status: if self.audio_out.muted {
                    "SPU2 MUTED".to_string()
                } else {
                    "SPU2 48kHz OK".to_string()
                },
                frametime_history_ms: self.host_mon.history(),
            };
            draw_hud_overlay(&mut bgra_buf, out_w, out_h, true, &hud_data);
        }
        if let Some(img_buf) = RgbaImage::from_raw(out_w, out_h, bgra_buf) {
            self.set_frame_image(Arc::new(RenderImage::new(SmallVec::from_buf([
                Frame::new(img_buf),
            ]))));
        }
    }

    fn set_frame_image(&mut self, image: Arc<RenderImage>) {
        if self.running && self.pacing_mode == PacingMode::Display60Hz {
            let mut frames = self.display_frames.lock().expect("display frame lock");
            // Bound the delay when the window cannot consume frames in real time.
            if frames.len() == DISPLAY_FRAME_CAPACITY {
                frames.pop_front();
            }
            frames.push_back(Arc::clone(&image));
        }
        self.frame_image = Some(image);
    }

    fn restore_framebuffer(&mut self) {
        if self.use_vulkan_submit
            && self.inspect_req.console_mode
            && self.machine.gs.prepare_live_restore()
        {
            self.display_frames
                .lock()
                .expect("display frame lock")
                .clear();
            return;
        }
        self.refresh_framebuffer_image();
    }

    fn refresh_framebuffer_image(&mut self) {
        self.submit_frame_mtgs(true);
        let mut frames = self.display_frames.lock().expect("display frame lock");
        while frames.len() > 1 {
            frames.pop_front();
        }
    }

    fn tick_frame(&mut self) {
        self.ensure_mtvu_attached();
        let t_cpu = Instant::now();
        self.prev_gpr = self.machine.ee.gpr;
        if !self.mtvu_live {
            let prefer_sw_blit = self.machine.gs.presentable_fb_blits() > 0
                && self.machine.gs.presentable_draw_calls().len() <= 2;
            self.machine.gs.skip_main_fb_sw_raster =
                self.use_vulkan_submit && self.mtgs_vk.is_some() && !prefer_sw_blit;
        }
        self.machine.spu2.audio_stream_enabled = !self.audio_out.muted;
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
                        let max_cycles = self.machine.video_standard().frame_cycles() + 300_000;
                        let mut ran = 0u64;
                        while ran < max_cycles
                            && !self.machine.ee.halted
                            && self.machine.gs.stats.frames_presented == start_frame
                        {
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
        self.last_cpu_ms = t_cpu.elapsed().as_secs_f32() * 1000.0;
        if self.mtvu_live {
            // 3-stage EE → MTVU → MTGS already dispatched the VBlank frame asynchronously!
            self.reap_mtvu_done();
        } else {
            // 2-Core MTGS fallback (debugger/inspector mode): dispatch completed frame to Vulkan worker.
            self.submit_frame_mtgs(false);
        }
        if !self.audio_out.muted {
            self.machine
                .spu2
                .drain_audio_stream(&mut self.audio_scratch);
            // Only the IOP clock advances the SPU2, even during short frames.
            self.audio_out.push_stereo(
                &self.audio_scratch,
                self.pacing_mode == PacingMode::Uncapped,
            );
        }
        self.frames_in_window += 1;
        let dt = self.last_fps_sample.elapsed().as_secs_f32();
        if dt >= 0.5 {
            self.measured_fps = (self.frames_in_window as f32) / dt;
            self.frames_in_window = 0;
            self.last_fps_sample = Instant::now();
        }
    }

    fn primary_gpu_label(&self) -> String {
        if self.use_vulkan_submit
            && let Some(vk) = &self.vk_stats
        {
            let mode = match (vk.native_bgra, vk.dmabuf_capable) {
                (true, true) => "MTGS Vulkan BGRA · DMA-BUF",
                (true, false) => "MTGS Vulkan BGRA",
                (false, true) => "MTGS Vulkan · DMA-BUF",
                (false, false) => "MTGS Vulkan (ash)",
            };
            format!(
                "{mode} · [{}] {} ({} us · {} tex)",
                vk.device_kind, vk.device_name, vk.last_submit_us, vk.cached_textures
            )
        } else if let Some(dev) = self.vulkan_info.devices.first() {
            format!("SW SIMD · GPU: {}", dev.name)
        } else {
            "GS Software SIMD".to_string()
        }
    }

    fn build_published_state(&self) -> PublishedState {
        let gs = &self.machine.gs;
        let ee = &self.machine.ee;
        let (uniq_tex, cached_tex, sub_us, gpu_triangles) = self
            .vk_stats
            .as_ref()
            .map(|v| {
                (
                    v.frame_unique_textures,
                    v.cached_textures,
                    v.last_submit_us,
                    v.gpu_triangles_drawn,
                )
            })
            .unwrap_or((0, 0, 0, 0));

        let jit_summary = {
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
                    self.jit_cache.stats.blocks_compiled, self.jit_cache.stats.total_fused_consts
                )
            }
            #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
            {
                format!(
                    "{} blk / {} const",
                    self.jit_cache.stats.blocks_compiled, self.jit_cache.stats.total_fused_consts
                )
            }
        };

        // MTGS produces images without updating the EE's GS draw counter.
        let (ee_stdout_lines, bios_header) = if self.frame_image.is_none()
            && gs.stats.draw_calls == 0
            && !self.machine.hw.ee_stdout.is_empty()
        {
            let lines: Vec<String> = self
                .machine
                .hw
                .ee_stdout
                .lines()
                .map(|l| l.trim_end_matches('\r').to_string())
                .filter(|l| !l.is_empty())
                .collect();
            let hdr = self.machine.loaded_bios.as_ref().map(|b| {
                format!(
                    "PS2 BIOS {} ({}) · {} ROMDIR modules · IOP POST2: {:?}",
                    b.version_str,
                    b.region,
                    b.modules.len(),
                    self.machine.iop.post_codes
                )
            });
            (lines, hdr)
        } else {
            (Vec::new(), None)
        };

        let inspect = if self.inspect_req.console_mode {
            StudioInspectData::default()
        } else {
            self.build_studio_inspect()
        };
        let video_std = self.machine.video_standard();
        let hud = if self.inspect_req.show_perf_hud {
            self.build_hud_snapshot(video_std, sub_us)
        } else {
            HudPerfSnapshot {
                video_std,
                vk_submit_us: sub_us,
                audio_frames_dropped: self.audio_out.frames_dropped,
                ..HudPerfSnapshot::default()
            }
        };

        PublishedState {
            frame_image: self.frame_image.clone(),
            pad: crate::settings::PadSettings {
                second: self.machine.sio2.pad1.is_some(),
                ..self.pad
            },
            running: self.running,
            engine_mode: self.engine_mode,
            use_vulkan_submit: self.use_vulkan_submit,
            vulkan_available: self.mtgs_vk.is_some(),
            gpu_pref: self.gpu_pref.clone(),
            pacing_mode: self.pacing_mode,
            upscale_cfg: self.upscale_cfg,
            audio_muted: self.audio_out.muted,
            volume: self.audio_out.volume(),
            aspect_fallback: self.aspect_fallback,
            audio_backend: self.audio_out.backend_name,
            quick_save_present: self.quick_save_slot.is_some(),
            status_note: self.status_note.clone(),
            measured_fps: self.measured_fps,
            emu_ms_avg: self.emu_ms_avg,
            gpu_label: self.primary_gpu_label(),
            report_gen: self.report_gen,
            report: Arc::clone(&self.report),
            live_patches: self.live_patches.clone(),
            telemetry: EmuTelemetry {
                fb_width: gs.fb_width,
                fb_height: gs.fb_height,
                frames_presented: gs.stats.frames_presented,
                draw_calls: gs.stats.draw_calls,
                pixels_rasterized: gs.stats.pixels_rasterized,
                fb_base_bytes: gs.fb_base_bytes,
                disp_base_bytes: gs.disp_base_bytes,
                presentable_fb_blits: gs.presentable_fb_blits(),
                zte: gs.test_1.zte,
                dma_transfers: self.machine.dmac.total_transfers,
                dma_qwords: self.machine.dmac.total_qwords,
                ee_pc: ee.pc,
                ee_gpr: ee.gpr,
                prev_gpr: self.prev_gpr,
                cop0_prid: ee.cop0[cop0::PRID],
                cop0_status: ee.cop0[cop0::STATUS],
                cycles: self.machine.scheduler.cycle(),
                insns_executed: ee.insns_executed,
                tlb_active: ee.tlb.active_count(),
                iop_pc: self.machine.iop.pc,
                iop_irqs: self.machine.iop.irqs_delivered,
                sif_words: self.machine.hw.sif.ee_to_iop_words
                    + self.machine.hw.sif.iop_to_ee_words,
                vu1_xgkick: self.machine.vu1.xgkick_count,
                vif1_mscal: self.machine.vif1.mscal_launches,
                gpu_triangles,
                vk_uniq_tex: uniq_tex,
                vk_cached_tex: cached_tex,
                vk_submit_us: sub_us,
                jit_summary,
                spu2_active_voices: self.machine.spu2.active_voice_count(),
                audio_frames_sent: self.audio_out.frames_sent,
                audio_frames_dropped: self.audio_out.frames_dropped,
                smode2: gs.priv_regs.smode2,
                xyoffset_1: gs.xy_offset,
                xyoffset_2: gs.xy_offset_2(),
                video_mode_label: gs.video_mode_label(),
                deinterlace_mode: gs.deinterlace_mode,
                field_odd: gs.field_odd(),
                video_std,
                pad0_buttons: self.machine.sio2.pad0.buttons,
                cdvd_disc_type: self.machine.cdvd.disc_type,
                rtc_hour: self.machine.cdvd.rtc.hour,
                rtc_minute: self.machine.cdvd.rtc.minute,
                breakpoints_len: self.machine.breakpoints.len(),
                mc0_reads: self.machine.sio2.memcard0.reads,
                mc0_writes: self.machine.sio2.memcard0.writes,
                mc0_erases: self.machine.sio2.memcard0.erases,
                ee_stdout_lines,
                bios_header,
            },
            hud,
            inspect,
        }
    }

    fn build_hud_snapshot(&self, video_std: VideoStandard, vk_submit_us: u64) -> HudPerfSnapshot {
        let n = self.hud_count;
        let mut history_tot_ms = [0.0f32; HUD_HISTORY_LEN];
        let mut sorted_tot = [0.0f32; HUD_HISTORY_LEN];
        let mut sorted_cpu = [0.0f32; HUD_HISTORY_LEN];
        let mut sorted_dt = [0.0f32; HUD_HISTORY_LEN];

        let start = if n == HUD_HISTORY_LEN {
            self.hud_cursor
        } else {
            0
        };
        for i in 0..n {
            let idx = (start + i) % HUD_HISTORY_LEN;
            history_tot_ms[i] = self.hud_tot_ring[idx];
            sorted_tot[i] = self.hud_tot_ring[idx];
            sorted_cpu[i] = self.hud_cpu_ring[idx];
            sorted_dt[i] = self.hud_dt_ring[idx];
        }

        let (tot_p50, tot_p95, cpu_p50, dt_p50, dt_p95) = if n > 0 {
            sorted_tot[..n].sort_by(f32::total_cmp);
            sorted_cpu[..n].sort_by(f32::total_cmp);
            sorted_dt[..n].sort_by(f32::total_cmp);
            let p50 = n / 2;
            let p95 = ((n * 95) / 100).min(n - 1);
            (
                sorted_tot[p50],
                sorted_tot[p95],
                sorted_cpu[p50],
                sorted_dt[p50],
                sorted_dt[p95],
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };

        HudPerfSnapshot {
            cpu_ms_last: self.last_cpu_ms,
            cpu_ms_p50: cpu_p50,
            gfx_ms_last: self.last_gfx_ms,
            tot_ms_p50: tot_p50,
            tot_ms_p95: tot_p95,
            dt_ms_p50: dt_p50,
            dt_ms_p95: dt_p95,
            vk_submit_us,
            tex_up_per_sec: self.hud_tex_per_sec,
            audio_frames_dropped: self.audio_out.frames_dropped,
            video_std,
            history_tot_ms,
            history_len: n,
        }
    }

    fn build_studio_inspect(&self) -> StudioInspectData {
        let syscalls = self.machine.syscall_log();
        let recent_syscalls = syscalls
            .iter()
            .rev()
            .take(6)
            .map(|ev| (ev.name.to_string(), ev.code, ev.pc))
            .collect();

        let (disasm_words, selected_insn_word) = if self.inspect_req.active_tab == ReTab::Disasm {
            let base = self.inspect_req.disasm_base;
            let words = (0..40u32)
                .map(|i| {
                    let pc = base.wrapping_add(i * 4);
                    let w = self.machine.mem.fetch_u32(pc);
                    let bp = self.machine.breakpoints.contains(&pc);
                    (pc, w, bp)
                })
                .collect();
            let sel_w = self.machine.mem.fetch_u32(self.inspect_req.selected_insn);
            (words, sel_w)
        } else {
            (Vec::new(), 0)
        };

        let (mem_base, mem_bytes) = if self.inspect_req.active_tab == ReTab::Memory {
            match self.inspect_req.mem_region {
                MemViewRegion::EeCode => (
                    0x0010_0000,
                    self.machine
                        .mem
                        .read_slice(0x0010_0000, 512)
                        .unwrap_or(&[])
                        .to_vec(),
                ),
                MemViewRegion::GifPacketBuf => (
                    0x0012_0000,
                    self.machine
                        .mem
                        .read_slice(0x0012_0000, 512)
                        .unwrap_or(&[])
                        .to_vec(),
                ),
                MemViewRegion::Scratchpad => {
                    (0x7000_0000, self.machine.mem.scratchpad()[..512].to_vec())
                }
                MemViewRegion::GsVram => (0x0000_0000, self.machine.gs.vram()[..512].to_vec()),
            }
        } else {
            (0, Vec::new())
        };

        let (gs_draws_total, gs_draws) = if self.inspect_req.active_tab == ReTab::GsDraws {
            let draws = self.machine.gs.presentable_draw_calls();
            let cap = draws.len().min(MAX_INSPECT_DRAWS);
            (draws.len(), draws[..cap].to_vec())
        } else {
            (0, Vec::new())
        };

        let spu2_diag = if self.inspect_req.active_tab == ReTab::Spu2 {
            Some(self.machine.spu2.diagnostics())
        } else {
            None
        };

        StudioInspectData {
            syscalls_total: syscalls.len(),
            recent_syscalls,
            disasm_words,
            selected_insn_word,
            mem_base,
            mem_bytes,
            gs_draws_total,
            gs_draws,
            spu2_diag,
        }
    }
}
