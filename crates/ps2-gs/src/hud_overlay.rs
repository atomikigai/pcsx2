//! Lightweight built-in MangoHud-style performance & resource overlay renderer.
//!
//! Renders exact Vulkan GPU identity (`iGPU`/`dGPU`, model name, VRAM), live FPS,
//! CPU/GPU frame time split, 60-frame sparkline with 16.67 ms (60 FPS) guide line,
//! host CPU/RAM/GPU utilization, resolution/FSR mode, and SPU2 audio health directly
//! onto any RGBA8 or BGRA8 framebuffer in < 0.1 ms with zero external dependencies.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Live telemetry snapshot drawn by [`draw_hud_overlay`].
#[derive(Debug, Clone)]
pub struct HudTelemetry {
    pub gpu_kind: String,
    pub gpu_name: String,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub gpu_util_pct: Option<f32>,
    pub gpu_clock_mhz: Option<u32>,
    pub gpu_temp_c: Option<u32>,
    pub fps: f32,
    pub frame_ms: f32,
    pub cpu_ms: f32,
    pub gpu_hw_ms: f32,
    pub vk_prep_ms: f32,
    pub cpu_util_pct: f32,
    pub ram_rss_mib: u64,
    pub internal_scale: u32,
    pub internal_w: u32,
    pub internal_h: u32,
    pub output_w: u32,
    pub output_h: u32,
    pub fsr: crate::FsrMode,
    pub triangles: u32,
    pub audio_status: String,
    pub frametime_history_ms: Vec<f32>,
}

impl Default for HudTelemetry {
    fn default() -> Self {
        Self {
            gpu_kind: "GPU".to_string(),
            gpu_name: "Unknown GPU".to_string(),
            vram_used_mib: 0,
            vram_total_mib: 0,
            gpu_util_pct: None,
            gpu_clock_mhz: None,
            gpu_temp_c: None,
            fps: 0.0,
            frame_ms: 0.0,
            cpu_ms: 0.0,
            gpu_hw_ms: 0.0,
            vk_prep_ms: 0.0,
            cpu_util_pct: 0.0,
            ram_rss_mib: 0,
            internal_scale: 1,
            internal_w: 512,
            internal_h: 508,
            output_w: 1920,
            output_h: 1080,
            fsr: crate::FsrMode::Off,
            triangles: 0,
            audio_status: "SPU2 48kHz OK".to_string(),
            frametime_history_ms: Vec::new(),
        }
    }
}

#[derive(Debug, Default)]
struct AsyncNvidiaCache {
    in_flight: AtomicBool,
    latest: Mutex<Option<(f32, u32, u32, u64)>>,
}

/// Low-overhead Linux process & GPU resource sampler (refreshes at most every 400 ms).
#[derive(Debug)]
pub struct HostResourceMonitor {
    last_sample: Instant,
    prev_proc_ticks: u64,
    prev_wall: Instant,
    prev_drm_engine_ns: Option<u64>,
    nvidia_async: Arc<AsyncNvidiaCache>,
    pub cpu_util_pct: f32,
    pub ram_rss_mib: u64,
    pub gpu_util_pct: Option<f32>,
    pub gpu_clock_mhz: Option<u32>,
    pub gpu_temp_c: Option<u32>,
    pub gpu_vram_used_mib: Option<u64>,
    history: VecDeque<f32>,
}

impl Default for HostResourceMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl HostResourceMonitor {
    pub fn new() -> Self {
        let now = Instant::now();
        let mut m = Self {
            last_sample: now - Duration::from_secs(1),
            prev_proc_ticks: read_proc_cpu_ticks().unwrap_or(0),
            prev_wall: now,
            prev_drm_engine_ns: read_self_drm_engine_ns(),
            nvidia_async: Arc::new(AsyncNvidiaCache::default()),
            cpu_util_pct: 0.0,
            ram_rss_mib: read_proc_rss_mib().unwrap_or(0),
            gpu_util_pct: None,
            gpu_clock_mhz: None,
            gpu_temp_c: None,
            gpu_vram_used_mib: None,
            history: VecDeque::with_capacity(64),
        };
        m.sample_if_due(false, true);
        m
    }

    pub fn push_frametime_ms(&mut self, ms: f32) {
        if self.history.len() >= 60 {
            self.history.pop_front();
        }
        self.history.push_back(ms.clamp(0.1, 100.0));
    }

    pub fn history(&self) -> Vec<f32> {
        self.history.iter().copied().collect()
    }

    /// Refreshes CPU %, RSS MiB, and iGPU/dGPU telemetry at most once per 400 ms (or when `force`).
    pub fn sample_if_due(&mut self, is_discrete_nvidia: bool, force: bool) {
        let now = Instant::now();
        let dt_s = now.duration_since(self.last_sample).as_secs_f64();
        if !force && dt_s < 0.40 {
            return;
        }
        self.last_sample = now;

        if let Some(rss) = read_proc_rss_mib() {
            self.ram_rss_mib = rss;
        }
        let wall_s = now.duration_since(self.prev_wall).as_secs_f64();
        if wall_s >= 0.05
            && let Some(ticks) = read_proc_cpu_ticks()
        {
            let delta_ticks = ticks.saturating_sub(self.prev_proc_ticks) as f64;
            // Linux USER_HZ is 100 ticks/sec on x86_64
            let cpu_secs = delta_ticks / 100.0;
            self.cpu_util_pct = ((cpu_secs / wall_s) * 100.0).clamp(0.0, 400.0) as f32;
            self.prev_proc_ticks = ticks;
            self.prev_wall = now;
        }

        if is_discrete_nvidia {
            if force {
                if let Some(sample) = query_nvidia_smi_brief() {
                    self.apply_nvidia_sample(sample);
                    if let Ok(mut guard) = self.nvidia_async.latest.lock() {
                        *guard = Some(sample);
                    }
                }
            } else {
                // Non-blocking read of cached NVIDIA telemetry + background refresh so Core 0 never stalls.
                let cached = self.nvidia_async.latest.try_lock().ok().and_then(|g| *g);
                if let Some(sample) = cached {
                    self.apply_nvidia_sample(sample);
                }
                if !self.nvidia_async.in_flight.swap(true, Ordering::AcqRel) {
                    let cache = Arc::clone(&self.nvidia_async);
                    let _ = std::thread::Builder::new()
                        .name("ps2-nv-telemetry".to_string())
                        .spawn(move || {
                            if let Some(sample) = query_nvidia_smi_brief()
                                && let Ok(mut guard) = cache.latest.lock()
                            {
                                *guard = Some(sample);
                            }
                            cache.in_flight.store(false, Ordering::Release);
                        });
                }
            }
        } else {
            // Intel i915/xe or AMD DRM telemetry directly from kernel sysfs + proc fdinfo
            if let Some(cur_ns) = read_self_drm_engine_ns() {
                if let Some(prev_ns) = self.prev_drm_engine_ns
                    && wall_s >= 0.05
                    && cur_ns >= prev_ns
                {
                    let busy_s = (cur_ns - prev_ns) as f64 / 1e9;
                    self.gpu_util_pct = Some(((busy_s / wall_s) * 100.0).clamp(0.0, 100.0) as f32);
                }
                self.prev_drm_engine_ns = Some(cur_ns);
            }
            if let Some(mhz) = read_intel_drm_clock_mhz() {
                self.gpu_clock_mhz = Some(mhz);
            }
            if let Some(temp) = read_intel_pkg_temp_c() {
                self.gpu_temp_c = Some(temp);
            }
        }
    }

    #[inline]
    fn apply_nvidia_sample(&mut self, (util, clk, temp, vram_mib): (f32, u32, u32, u64)) {
        self.gpu_util_pct = Some(util);
        self.gpu_clock_mhz = Some(clk);
        self.gpu_temp_c = Some(temp);
        self.gpu_vram_used_mib = Some(vram_mib);
    }
}

fn read_proc_rss_mib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib / 1024);
        }
    }
    None
}

fn read_proc_cpu_ticks() -> Option<u64> {
    let stat = fs::read_to_string("/proc/self/stat").ok()?;
    let rparen = stat.rfind(')')?;
    let fields: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
    // fields[11] = utime, fields[12] = stime (0-indexed after comm)
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    Some(utime.saturating_add(stime))
}

fn read_self_drm_engine_ns() -> Option<u64> {
    let entries = fs::read_dir("/proc/self/fdinfo").ok()?;
    let mut best: Option<u64> = None;
    for entry in entries.flatten() {
        let Ok(text) = fs::read_to_string(entry.path()) else {
            continue;
        };
        if !text.contains("drm-client-id:") {
            continue;
        }
        let mut sum = 0u64;
        let mut found = false;
        for line in text.lines() {
            if line.starts_with("drm-engine-")
                && let Some((_, rest)) = line.split_once(':')
            {
                let mut it = rest.split_whitespace();
                if let (Some(num), Some("ns")) = (it.next(), it.next())
                    && let Ok(ns) = num.parse::<u64>()
                {
                    sum = sum.saturating_add(ns);
                    found = true;
                }
            }
        }
        if found {
            best = Some(best.map_or(sum, |p| p.max(sum)));
        }
    }
    best
}

fn read_intel_drm_clock_mhz() -> Option<u32> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if !s.starts_with("card") || s.contains('-') {
            continue;
        }
        let p = entry.path();
        for rel in [
            "gt_act_freq_mhz",
            "gt/gt0/rps_act_freq_mhz",
            "gt_cur_freq_mhz",
        ] {
            if let Ok(txt) = fs::read_to_string(p.join(rel))
                && let Ok(v) = txt.trim().parse::<u32>()
                && v > 0
            {
                return Some(v);
            }
        }
    }
    None
}

fn read_intel_pkg_temp_c() -> Option<u32> {
    let entries = fs::read_dir("/sys/class/hwmon").ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(name) = fs::read_to_string(p.join("name")) else {
            continue;
        };
        if name.trim() == "coretemp"
            && let Ok(mc) = fs::read_to_string(p.join("temp1_input"))
            && let Ok(v) = mc.trim().parse::<u32>()
        {
            return Some(v / 1000);
        }
    }
    None
}

fn query_nvidia_smi_brief() -> Option<(f32, u32, u32, u64)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,clocks.current.graphics,temperature.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout);
    let first = line.lines().next()?;
    let cols: Vec<&str> = first.split(',').map(str::trim).collect();
    if cols.len() < 4 {
        return None;
    }
    let util: f32 = cols[0].parse().ok()?;
    let clk: u32 = cols[1].parse().ok()?;
    let temp: u32 = cols[2].parse().ok()?;
    let mem: u64 = cols[3].parse().ok()?;
    Some((util, clk, temp, mem))
}

/// Composites the MangoHud-style performance & resource HUD onto `buf` (`width * height * 4`).
///
/// Supports both `RGBA8` (`is_bgra = false`) and `BGRA8` (`is_bgra = true`).
pub fn draw_hud_overlay(buf: &mut [u8], width: u32, height: u32, is_bgra: bool, t: &HudTelemetry) {
    let w = width as usize;
    let h = height as usize;
    if w < 220 || h < 120 || buf.len() < w * h * 4 {
        return;
    }

    let scale: usize = if width >= 1200 { 2 } else { 1 };
    let char_w = 6 * scale;
    let line_h = 10 * scale;
    let pad_x = 8 * scale;
    let pad_y = 6 * scale;

    // Build clean, concise lines
    let gpu_badge = format!("[{}]", t.gpu_kind);
    let vram_gb_hint = if t.gpu_kind == "dGPU" && t.vram_total_mib >= 1024 {
        format!(" ({} GB VRAM)", (t.vram_total_mib + 512) / 1024)
    } else {
        String::new()
    };
    let line_gpu = format!("PCSX2-RS  {gpu_badge} {}{vram_gb_hint}", t.gpu_name);

    let line_fps = format!(
        "FPS {:>5.1}  {:>5.1} ms  (CPU {:>4.1} | GPU {:>4.1} ms)",
        t.fps, t.frame_ms, t.cpu_ms, t.gpu_hw_ms
    );

    let mut gpu_parts = Vec::new();
    if let Some(u) = t.gpu_util_pct {
        gpu_parts.push(format!("GPU {:>4.0}%", u));
    } else {
        gpu_parts.push("GPU  --%".to_string());
    }
    if let Some(c) = t.gpu_clock_mhz {
        gpu_parts.push(format!("{c} MHz"));
    }
    if t.vram_total_mib > 0 {
        gpu_parts.push(format!("VRAM {}/{} MiB", t.vram_used_mib, t.vram_total_mib));
    }
    if let Some(temp) = t.gpu_temp_c {
        gpu_parts.push(format!("{temp}C"));
    }
    let line_hw = gpu_parts.join(" | ");

    let line_sys = format!(
        "CPU {:>4.0}% | RAM {:>4} MiB | {:.1}k tris | prep {:.1}ms",
        t.cpu_util_pct,
        t.ram_rss_mib,
        (t.triangles as f32) / 1000.0,
        t.vk_prep_ms
    );

    let fsr_tag = if t.fsr.enabled() {
        t.fsr.label()
    } else {
        "Bilinear"
    };
    let line_render = format!(
        "{}x{} ({}x IR + {fsr_tag}) | {}",
        t.output_w, t.output_h, t.internal_scale, t.audio_status
    );

    let lines = [&line_gpu, &line_fps, &line_hw, &line_sys, &line_render];
    let max_chars = lines.iter().map(|s| s.len()).max().unwrap_or(40).max(46);

    let has_graph = !t.frametime_history_ms.is_empty();
    let graph_h = if has_graph { 20 * scale } else { 0 };
    let graph_gap = if has_graph { 4 * scale } else { 0 };

    let margin = 10 * scale;
    let panel_w = (pad_x * 2 + max_chars * char_w).min(w.saturating_sub(margin * 2));
    let panel_h =
        (pad_y * 2 + lines.len() * line_h + graph_h + graph_gap).min(h.saturating_sub(margin * 2));

    let x0 = margin;
    let y0 = margin;

    // 1. Dark glass background + crisp border + left accent bar
    fill_rect_alpha(
        buf,
        w,
        h,
        is_bgra,
        x0,
        y0,
        panel_w,
        panel_h,
        [10, 14, 20, 208],
    );
    let accent = if t.fps >= 58.0 {
        [64, 224, 128, 245] // emerald green >= 58 FPS
    } else if t.fps >= 35.0 {
        [250, 196, 56, 245] // amber 35..58 FPS
    } else {
        [244, 88, 88, 245] // red < 35 FPS
    };
    fill_rect_alpha(buf, w, h, is_bgra, x0, y0, 3 * scale, panel_h, accent);
    // Top/bottom/right thin 1px border
    let border = [72, 92, 118, 190];
    fill_rect_alpha(buf, w, h, is_bgra, x0, y0, panel_w, scale, border);
    fill_rect_alpha(
        buf,
        w,
        h,
        is_bgra,
        x0,
        y0 + panel_h.saturating_sub(scale),
        panel_w,
        scale,
        border,
    );
    fill_rect_alpha(
        buf,
        w,
        h,
        is_bgra,
        x0 + panel_w.saturating_sub(scale),
        y0,
        scale,
        panel_h,
        border,
    );

    let text_x = x0 + pad_x + 2 * scale;
    let mut cur_y = y0 + pad_y;

    let fps_color = if t.fps >= 58.0 {
        [96, 248, 148]
    } else if t.fps >= 35.0 {
        [255, 214, 84]
    } else {
        [255, 110, 110]
    };
    let gpu_color = if t.gpu_kind == "iGPU" {
        [104, 208, 255]
    } else {
        [144, 244, 108]
    };

    // Row 0: GPU header
    draw_text(
        buf, w, h, is_bgra, text_x, cur_y, scale, &line_gpu, gpu_color,
    );
    cur_y += line_h;

    // Row 1: FPS + frame time
    draw_text(
        buf, w, h, is_bgra, text_x, cur_y, scale, &line_fps, fps_color,
    );
    cur_y += line_h;

    // Optional frametime sparkline right under FPS
    if has_graph {
        let gx = text_x;
        let gy = cur_y + scale;
        let gw = panel_w.saturating_sub(pad_x * 2 + 4 * scale);
        fill_rect_alpha(buf, w, h, is_bgra, gx, gy, gw, graph_h, [20, 26, 36, 220]);

        // 16.67 ms (60 FPS) horizontal guide line (graph range 0..35 ms)
        let max_ms = 35.0f32;
        let y_60 = gy + graph_h - ((16.67 / max_ms) * (graph_h as f32)) as usize;
        for dx in (0..gw).step_by(4 * scale) {
            let seg = (2 * scale).min(gw - dx);
            fill_rect_alpha(
                buf,
                w,
                h,
                is_bgra,
                gx + dx,
                y_60,
                seg,
                scale,
                [64, 210, 120, 140],
            );
        }

        let hist = &t.frametime_history_ms;
        let n = hist.len().max(1);
        let bar_w = (gw / n).max(scale);
        let start_x = gx + gw.saturating_sub(bar_w * n);
        for (i, &ms) in hist.iter().enumerate() {
            let norm = (ms / max_ms).clamp(0.05, 1.0);
            let bh = ((norm * (graph_h as f32)) as usize).max(scale);
            let bx = start_x + i * bar_w;
            let by = gy + graph_h.saturating_sub(bh);
            let col = if ms <= 16.9 {
                [80, 232, 136, 235]
            } else if ms <= 25.0 {
                [250, 198, 66, 235]
            } else {
                [244, 92, 92, 235]
            };
            let draw_w = bar_w
                .saturating_sub(scale.min(bar_w.saturating_sub(1)))
                .max(1);
            fill_rect_alpha(buf, w, h, is_bgra, bx, by, draw_w, bh, col);
        }
        cur_y += graph_h + graph_gap;
    }

    // Row 2: GPU hardware metrics
    draw_text(
        buf,
        w,
        h,
        is_bgra,
        text_x,
        cur_y,
        scale,
        &line_hw,
        [222, 232, 244],
    );
    cur_y += line_h;

    // Row 3: CPU / RAM / Geometry
    draw_text(
        buf,
        w,
        h,
        is_bgra,
        text_x,
        cur_y,
        scale,
        &line_sys,
        [206, 218, 232],
    );
    cur_y += line_h;

    // Row 4: Resolution / FSR / SPU2 Audio
    draw_text(
        buf,
        w,
        h,
        is_bgra,
        text_x,
        cur_y,
        scale,
        &line_render,
        [178, 224, 212],
    );
}

#[allow(clippy::too_many_arguments)]
fn fill_rect_alpha(
    buf: &mut [u8],
    w: usize,
    h: usize,
    is_bgra: bool,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    rgba: [u8; 4],
) {
    let x1 = (x0 + rw).min(w);
    let y1 = (y0 + rh).min(h);
    let a = u32::from(rgba[3]);
    let inv_a = 255 - a;
    let (c0, c1, c2) = if is_bgra {
        (u32::from(rgba[2]), u32::from(rgba[1]), u32::from(rgba[0]))
    } else {
        (u32::from(rgba[0]), u32::from(rgba[1]), u32::from(rgba[2]))
    };
    for y in y0..y1 {
        let row = y * w * 4;
        for x in x0..x1 {
            let idx = row + x * 4;
            buf[idx] = ((u32::from(buf[idx]) * inv_a + c0 * a) / 255) as u8;
            buf[idx + 1] = ((u32::from(buf[idx + 1]) * inv_a + c1 * a) / 255) as u8;
            buf[idx + 2] = ((u32::from(buf[idx + 2]) * inv_a + c2 * a) / 255) as u8;
            buf[idx + 3] = 255;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_text(
    buf: &mut [u8],
    w: usize,
    h: usize,
    is_bgra: bool,
    x: usize,
    y: usize,
    scale: usize,
    text: &str,
    rgb: [u8; 3],
) {
    let mut cx = x;
    for b in text.bytes() {
        let glyph = glyph_5x7(b);
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    let px = cx + col * scale;
                    let py = y + row * scale;
                    // Subtle 1-unit drop shadow for legibility
                    put_scaled_px(buf, w, h, is_bgra, px + scale, py + scale, scale, [0, 0, 0]);
                    put_scaled_px(buf, w, h, is_bgra, px, py, scale, rgb);
                }
            }
        }
        cx += 6 * scale;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn put_scaled_px(
    buf: &mut [u8],
    w: usize,
    h: usize,
    is_bgra: bool,
    x0: usize,
    y0: usize,
    scale: usize,
    rgb: [u8; 3],
) {
    let (c0, c1, c2) = if is_bgra {
        (rgb[2], rgb[1], rgb[0])
    } else {
        (rgb[0], rgb[1], rgb[2])
    };
    let x1 = (x0 + scale).min(w);
    let y1 = (y0 + scale).min(h);
    for y in y0..y1 {
        let row = y * w * 4;
        for x in x0..x1 {
            let idx = row + x * 4;
            buf[idx] = c0;
            buf[idx + 1] = c1;
            buf[idx + 2] = c2;
            buf[idx + 3] = 255;
        }
    }
}

/// Compact 5×7 bitmap font for printable ASCII (uppercase, lowercase, digits, punctuation).
fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch {
        b' ' => [0, 0, 0, 0, 0, 0, 0],
        b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06],
        b'/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        b':' => [0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00],
        b'<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        b'>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        b'|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        b'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        b'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        b'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        b'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        b'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        b'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        b'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        b'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        b'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        b'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        b'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15],
        b'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        b'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        b'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        b'q' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
        b'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        b's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        b't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        b'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        b'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        b'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        b'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        b'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        _ => [0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00],
    }
}
