//! Deterministic off-thread GS packet processing + Vulkan rendering (MTGS Phase 1)
//! and extensible `GsCommandSink` trait supporting 3-stage `EE → MTVU → MTGS` pipelining.
//!
//! Moves all `GsState` GIF decoding, VRAM swizzling, texture hashing/snapshotting,
//! draw-call capture, and Vulkan scene rendering onto a dedicated `ps2-mtgs-vk` thread
//! while the EE thread (or MTVU thread) streams raw command batches through a
//! zero-allocation recycled buffer pool.
//!
//! When detached (`detach_mtgs`), the worker drains every queued batch in exact FIFO
//! order and returns the authoritative `GsState` back so `WAV`, `PPM`, and `PS2S`
//! savestates remain bit-for-bit identical to synchronous execution.

#![forbid(unsafe_code)]

use std::any::Any;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::software::{GifStreamState, GsState};
use crate::vulkan_renderer::VulkanGsRenderer;

/// Mid-frame flush threshold (bytes) so the GS/Vulkan thread processes packets in
/// parallel while the producer is still running the same frame.
const BATCH_FLUSH_THRESHOLD: usize = 2048 * 1024;
/// Initial capacity of each recycled command batch buffer.
const BATCH_INIT_CAP: usize = 4096 * 1024;
/// Number of pre-allocated recycled batch buffers in flight.
const BATCH_POOL_SIZE: usize = 4;
/// Queue depth for the two-stage pipeline and for paced interactive play.
pub const MAX_FRAMES_IN_FLIGHT: usize = 2;

const OP_GIF_SLICE: u8 = 1;
const OP_PATH1_BEGIN: u8 = 2;
const OP_PATH1_END: u8 = 3;
const OP_WRITE_PRIV: u8 = 4;
const OP_HBLANK: u8 = 5;
const OP_VBLANK: u8 = 6;

enum WorkerMsg {
    Batch(Vec<u8>),
    Shutdown,
}

/// Selects whether `ps2-mtgs-vk` runs headless (CLI benchmarks) or produces live
/// pipelined BGRA display frames for PS2 Studio on every unique VBlank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MtgsRenderMode {
    #[default]
    Headless,
    LiveDisplay,
    /// Live output with an extra CPU-side slot in the three-stage pipeline.
    LiveUncapped,
}

/// Telemetry returned by the `ps2-mtgs-vk` thread after each rendered VBlank frame.
#[derive(Debug, Default)]
pub struct MtgsFrameDone {
    pub fsr: crate::FsrMode,
    pub rendered: bool,
    pub prep_ms: f64,
    pub hw_gpu_ms: f64,
    pub gpu_tot_ms: f64,
    pub tris: u32,
    pub width: u32,
    pub height: u32,
    pub vk_submit_us: u64,
    pub vk_prep_us: u64,
    pub vk_gpu_us: u64,
    pub vk_uniq_tex: u32,
    pub vk_cached_tex: u32,
    pub vk_tex_uploads: u64,
    pub vk_frames_submitted: u64,
    pub vk_depth_only_draws: u32,
    pub rgba: Option<Vec<u8>>,
}

/// Ordered off-thread command sink attached to a shadow `GsState`.
///
/// Implemented by `MtgsProducer` (2-stage `EE → MTGS`) and `MtvuProducer`
/// (3-stage `EE → MTVU → MTGS` in `ps2-core`) so both `GIF` and `VIF1` streams
/// share a single FIFO queue with zero mutex overhead.
pub trait GsCommandSink: Send {
    fn push_gif_slice(&mut self, bytes: &[u8]);
    fn push_path1_begin(&mut self);
    fn push_path1_end(&mut self);
    fn push_path1_packet(&mut self, tag_raw: u128, s1: &[u8], s2: &[u8]);
    fn push_write_priv(&mut self, offset: u32, value: u64);
    fn push_hblank(&mut self);
    fn push_vblank(&mut self);
    fn request_next_vblank_readback(&mut self);
    fn pump_completions(&mut self) -> Result<(), String>;
    fn drain_completed(&mut self, out: &mut Vec<MtgsFrameDone>);

    /// Returns `true` when this sink also offloads `VIF1 + VU1` (3-stage MTVU).
    #[inline]
    fn is_mtvu(&self) -> bool {
        false
    }

    #[inline]
    fn push_vif1_slice(&mut self, _bytes: &[u8]) {}

    #[inline]
    fn push_vif1_word(&mut self, _word: u32) {}

    #[inline]
    fn push_vif1_write32(&mut self, _offset: usize, _val: u32) {}

    fn into_any(self: Box<Self>) -> Box<dyn Any>;
}

/// Producer handle stored inside the shadow `GsState` when MTGS is active.
pub struct MtgsProducer {
    msg_tx: SyncSender<WorkerMsg>,
    recycle_rx: Receiver<Vec<u8>>,
    done_rx: Option<Receiver<Result<MtgsFrameDone, String>>>,
    batch: Vec<u8>,
    next_vblank_readback: bool,
    frames_in_flight: usize,
    completed: Vec<MtgsFrameDone>,
    worker_error: Option<String>,
    handle: Option<JoinHandle<(Box<GsState>, VulkanGsRenderer)>>,
}

impl MtgsProducer {
    /// Spawns the `ps2-mtgs-vk` thread owning `worker_gs` and `vk`.
    pub fn spawn(worker_gs: Box<GsState>, vk: VulkanGsRenderer) -> Result<Self, String> {
        let (mut producer, done_rx) = Self::spawn_split(worker_gs, vk)?;
        producer.done_rx = Some(done_rx);
        Ok(producer)
    }

    /// Spawns `ps2-mtgs-vk` in headless mode and returns the completion receiver separately.
    pub fn spawn_split(
        worker_gs: Box<GsState>,
        vk: VulkanGsRenderer,
    ) -> Result<(Self, Receiver<Result<MtgsFrameDone, String>>), String> {
        Self::spawn_split_with_mode(worker_gs, vk, MtgsRenderMode::Headless)
    }

    /// Spawns `ps2-mtgs-vk` with explicit `mode` (`Headless` or `LiveDisplay`) and returns
    /// the completion receiver separately so EE can track end-to-end backpressure directly.
    pub fn spawn_split_with_mode(
        worker_gs: Box<GsState>,
        mut vk: VulkanGsRenderer,
        mode: MtgsRenderMode,
    ) -> Result<(Self, Receiver<Result<MtgsFrameDone, String>>), String> {
        // Unbounded done_tx + non-blocking try_send on recycle_tx guarantees the worker
        // thread NEVER blocks on any output channel, making the SPSC pipeline deadlock-free.
        let (msg_tx, msg_rx) = mpsc::sync_channel::<WorkerMsg>(32);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(BATCH_POOL_SIZE + 2);
        let (done_tx, done_rx) = mpsc::channel::<Result<MtgsFrameDone, String>>();

        for _ in 0..BATCH_POOL_SIZE {
            let _ = recycle_tx.send(Vec::with_capacity(BATCH_INIT_CAP));
        }

        let handle = thread::Builder::new()
            .name("ps2-mtgs-vk".to_string())
            .spawn(move || -> (Box<GsState>, VulkanGsRenderer) {
                let mut gs = worker_gs;
                let mut last_rendered_gen = gs.frame_capture_gen();
                let mut hashes_scratch = Vec::<u64>::with_capacity(512);
                let mut path1_saved_gif: Option<GifStreamState> = None;
                let mut live_bgra_buf = Vec::<u8>::new();

                while let Ok(msg) = msg_rx.recv() {
                    match msg {
                        WorkerMsg::Batch(mut buf) => {
                            let err = replay_batch(
                                &buf,
                                &mut gs,
                                &mut vk,
                                mode,
                                &mut last_rendered_gen,
                                &mut hashes_scratch,
                                &mut path1_saved_gif,
                                &mut live_bgra_buf,
                                &done_tx,
                            );
                            buf.clear();
                            if buf.capacity() > 4 * 1024 * 1024 {
                                buf.shrink_to(BATCH_INIT_CAP);
                            }
                            let _ = recycle_tx.try_send(buf);
                            if let Err(e) = err {
                                let _ = done_tx.send(Err(e));
                                break;
                            }
                        }
                        WorkerMsg::Shutdown => break,
                    }
                }
                (gs, vk)
            })
            .map_err(|e| format!("failed to spawn ps2-mtgs-vk thread: {e}"))?;

        let batch = recycle_rx
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(BATCH_INIT_CAP));

        Ok((
            Self {
                msg_tx,
                recycle_rx,
                done_rx: None,
                batch,
                next_vblank_readback: false,
                frames_in_flight: 0,
                completed: Vec::with_capacity(8),
                worker_error: None,
                handle: Some(handle),
            },
            done_rx,
        ))
    }

    fn flush_batch(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        let next = self
            .recycle_rx
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(BATCH_INIT_CAP));
        let send_buf = std::mem::replace(&mut self.batch, next);
        if self.msg_tx.send(WorkerMsg::Batch(send_buf)).is_err() {
            self.worker_error = Some("MTGS worker send failed".to_string());
        }
    }

    /// Flushes all pending commands, waits for the worker to finish, and returns the
    /// synchronized `(GsState, VulkanGsRenderer, remaining_completed_frames)`.
    pub fn shutdown(
        mut self,
    ) -> Result<(Box<GsState>, VulkanGsRenderer, Vec<MtgsFrameDone>), String> {
        self.flush_batch();
        let _ = self.msg_tx.send(WorkerMsg::Shutdown);
        if let Some(done_rx) = self.done_rx.as_ref() {
            while self.frames_in_flight > 0 {
                match done_rx.recv() {
                    Ok(Ok(done)) => {
                        self.frames_in_flight -= 1;
                        self.completed.push(done);
                    }
                    Ok(Err(e)) => {
                        self.worker_error = Some(e);
                        break;
                    }
                    Err(_) => break,
                }
            }
            while let Ok(res) = done_rx.try_recv() {
                match res {
                    Ok(done) => self.completed.push(done),
                    Err(e) => self.worker_error = Some(e),
                }
            }
        }
        let (gs, vk) = self
            .handle
            .take()
            .expect("MTGS worker handle present")
            .join()
            .map_err(|_| "MTGS worker thread panicked".to_string())?;
        if let Some(err) = self.worker_error.take() {
            return Err(err);
        }
        Ok((gs, vk, self.completed))
    }
}

impl GsCommandSink for MtgsProducer {
    #[inline]
    fn request_next_vblank_readback(&mut self) {
        self.next_vblank_readback = true;
    }

    #[inline]
    fn push_gif_slice(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let len = bytes.len() as u32;
        self.batch.reserve(5 + bytes.len());
        self.batch.push(OP_GIF_SLICE);
        self.batch.extend_from_slice(&len.to_le_bytes());
        self.batch.extend_from_slice(bytes);
        if self.batch.len() >= BATCH_FLUSH_THRESHOLD {
            self.flush_batch();
        }
    }

    #[inline]
    fn push_path1_begin(&mut self) {
        self.batch.push(OP_PATH1_BEGIN);
    }

    #[inline]
    fn push_path1_end(&mut self) {
        self.batch.push(OP_PATH1_END);
        if self.batch.len() >= BATCH_FLUSH_THRESHOLD {
            self.flush_batch();
        }
    }

    #[inline]
    fn push_path1_packet(&mut self, tag_raw: u128, s1: &[u8], s2: &[u8]) {
        let total = (16 + s1.len() + s2.len()) as u32;
        self.batch.reserve(5 + total as usize);
        self.batch.push(OP_GIF_SLICE);
        self.batch.extend_from_slice(&total.to_le_bytes());
        self.batch.extend_from_slice(&tag_raw.to_le_bytes());
        if !s1.is_empty() {
            self.batch.extend_from_slice(s1);
        }
        if !s2.is_empty() {
            self.batch.extend_from_slice(s2);
        }
    }

    #[inline]
    fn push_write_priv(&mut self, offset: u32, value: u64) {
        self.batch.reserve(13);
        self.batch.push(OP_WRITE_PRIV);
        self.batch.extend_from_slice(&offset.to_le_bytes());
        self.batch.extend_from_slice(&value.to_le_bytes());
    }

    #[inline]
    fn push_hblank(&mut self) {
        self.batch.push(OP_HBLANK);
    }

    fn push_vblank(&mut self) {
        let rb = u8::from(std::mem::take(&mut self.next_vblank_readback));
        self.batch.push(OP_VBLANK);
        self.batch.push(rb);
        self.flush_batch();
        self.frames_in_flight += 1;
    }

    fn pump_completions(&mut self) -> Result<(), String> {
        if let Some(err) = self.worker_error.take() {
            return Err(err);
        }
        let Some(done_rx) = self.done_rx.as_ref() else {
            return Ok(());
        };
        loop {
            match done_rx.try_recv() {
                Ok(Ok(done)) => {
                    self.frames_in_flight = self.frames_in_flight.saturating_sub(1);
                    self.completed.push(done);
                }
                Ok(Err(e)) => return Err(e),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err("MTGS worker channel closed unexpectedly".to_string());
                }
            }
        }
        while self.frames_in_flight >= MAX_FRAMES_IN_FLIGHT {
            match done_rx.recv() {
                Ok(Ok(done)) => {
                    self.frames_in_flight = self.frames_in_flight.saturating_sub(1);
                    self.completed.push(done);
                }
                Ok(Err(e)) => return Err(e),
                Err(_) => return Err("MTGS worker channel closed unexpectedly".to_string()),
            }
        }
        Ok(())
    }

    fn drain_completed(&mut self, out: &mut Vec<MtgsFrameDone>) {
        out.append(&mut self.completed);
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

#[allow(clippy::too_many_arguments)]
fn replay_batch(
    buf: &[u8],
    gs: &mut GsState,
    vk: &mut VulkanGsRenderer,
    mode: MtgsRenderMode,
    last_rendered_gen: &mut u64,
    hashes_scratch: &mut Vec<u64>,
    path1_saved_gif: &mut Option<GifStreamState>,
    live_bgra_buf: &mut Vec<u8>,
    done_tx: &mpsc::Sender<Result<MtgsFrameDone, String>>,
) -> Result<(), String> {
    let mut pos = 0usize;
    let len = buf.len();

    while pos < len {
        let op = buf[pos];
        pos += 1;
        match op {
            OP_GIF_SLICE => {
                if pos + 4 > len {
                    break;
                }
                let n = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                    as usize;
                pos += 4;
                let end = (pos + n).min(len);
                gs.push_gif_qwords_slice(&buf[pos..end]);
                pos = end;
            }
            OP_PATH1_BEGIN => {
                *path1_saved_gif = Some(gs.take_gif_stream_state());
            }
            OP_PATH1_END => {
                if let Some(saved) = path1_saved_gif.take() {
                    gs.restore_gif_stream_state(saved);
                }
            }
            OP_WRITE_PRIV => {
                if pos + 12 > len {
                    break;
                }
                let off = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                let val = u64::from_le_bytes([
                    buf[pos + 4],
                    buf[pos + 5],
                    buf[pos + 6],
                    buf[pos + 7],
                    buf[pos + 8],
                    buf[pos + 9],
                    buf[pos + 10],
                    buf[pos + 11],
                ]);
                pos += 12;
                gs.write_priv(off, val);
            }
            OP_HBLANK => {
                gs.begin_hblank();
            }
            OP_VBLANK => {
                if pos >= len {
                    break;
                }
                let readback = buf[pos] != 0;
                pos += 1;
                gs.begin_vblank();
                let cur_gen = gs.frame_capture_gen();
                match mode {
                    MtgsRenderMode::Headless => {
                        if cur_gen != *last_rendered_gen || readback {
                            let t_g = Instant::now();
                            let mut rb_buf = readback.then(Vec::new);
                            let prev_gen = gs.frame_capture_gen;
                            if readback && cur_gen == *last_rendered_gen {
                                gs.frame_capture_gen = u64::MAX;
                            }
                            let tris = vk.render_scene(gs, rb_buf.as_mut())?;
                            if readback && cur_gen == *last_rendered_gen {
                                gs.frame_capture_gen = prev_gen;
                            }
                            let gpu_tot_ms = t_g.elapsed().as_secs_f64() * 1000.0;
                            *last_rendered_gen = cur_gen;

                            hashes_scratch.clear();
                            if vk.collect_resident_hashes(hashes_scratch)
                                && !hashes_scratch.is_empty()
                            {
                                gs.clear_gpu_tex_hashes();
                                for &h in hashes_scratch.iter() {
                                    gs.register_gpu_tex_hash(h);
                                }
                            }

                            let _ = done_tx.send(Ok(MtgsFrameDone {
                                rendered: true,
                                fsr: vk.stats.fsr,
                                prep_ms: (vk.stats.last_prep_us as f64) / 1000.0,
                                hw_gpu_ms: (vk.stats.last_gpu_us as f64) / 1000.0,
                                gpu_tot_ms,
                                tris,
                                width: vk.output_width(),
                                height: vk.output_height(),
                                vk_submit_us: vk.stats.last_submit_us,
                                vk_prep_us: vk.stats.last_prep_us,
                                vk_gpu_us: vk.stats.last_gpu_us,
                                vk_uniq_tex: vk.stats.frame_unique_textures,
                                vk_cached_tex: vk.stats.cached_textures,
                                vk_tex_uploads: vk.stats.texture_uploads,
                                vk_frames_submitted: vk.stats.frames_submitted,
                                vk_depth_only_draws: vk.stats.frame_depth_only_draws,
                                rgba: rb_buf,
                            }));
                        } else {
                            let _ = done_tx.send(Ok(MtgsFrameDone {
                                rendered: false,
                                fsr: crate::FsrMode::Off,
                                prep_ms: 0.0,
                                hw_gpu_ms: 0.0,
                                gpu_tot_ms: 0.0,
                                tris: 0,
                                width: 0,
                                height: 0,
                                vk_submit_us: 0,
                                vk_prep_us: 0,
                                vk_gpu_us: 0,
                                vk_uniq_tex: 0,
                                vk_cached_tex: 0,
                                vk_tex_uploads: 0,
                                vk_frames_submitted: 0,
                                vk_depth_only_draws: 0,
                                rgba: None,
                            }));
                        }
                    }
                    MtgsRenderMode::LiveDisplay | MtgsRenderMode::LiveUncapped => {
                        if gs.restore_fields > 0 {
                            gs.restore_fields -= 1;
                            live_bgra_buf.clear();
                            vk.restore_targets(gs)?;
                            let _ = done_tx.send(Ok(MtgsFrameDone::default()));
                            continue;
                        }
                        let prefer_sw_blit =
                            gs.presentable_fb_blits() > 0 && gs.presentable_draw_calls().len() <= 2;
                        if !prefer_sw_blit && !gs.presentable_draw_calls().is_empty() {
                            if cur_gen != *last_rendered_gen {
                                let t_g = Instant::now();
                                let tris = if vk.presents_directly() {
                                    vk.render_scene(gs, None)?
                                } else {
                                    vk.render_scene_pipelined(gs, live_bgra_buf)?
                                };
                                let gpu_tot_ms = t_g.elapsed().as_secs_f64() * 1000.0;
                                *last_rendered_gen = cur_gen;

                                hashes_scratch.clear();
                                if vk.collect_resident_hashes(hashes_scratch)
                                    && !hashes_scratch.is_empty()
                                {
                                    gs.clear_gpu_tex_hashes();
                                    for &h in hashes_scratch.iter() {
                                        gs.register_gpu_tex_hash(h);
                                    }
                                }

                                let out_w = vk.output_width();
                                let out_h = vk.output_height();
                                let expected = (out_w as usize) * (out_h as usize) * 4;
                                let frame = (live_bgra_buf.len() == expected)
                                    .then(|| std::mem::take(live_bgra_buf));
                                let _ = done_tx.send(Ok(MtgsFrameDone {
                                    rendered: true,
                                    fsr: vk.stats.fsr,
                                    prep_ms: (vk.stats.last_prep_us as f64) / 1000.0,
                                    hw_gpu_ms: (vk.stats.last_gpu_us as f64) / 1000.0,
                                    gpu_tot_ms,
                                    tris,
                                    width: out_w,
                                    height: out_h,
                                    vk_submit_us: vk.stats.last_submit_us,
                                    vk_prep_us: vk.stats.last_prep_us,
                                    vk_gpu_us: vk.stats.last_gpu_us,
                                    vk_uniq_tex: vk.stats.frame_unique_textures,
                                    vk_cached_tex: vk.stats.cached_textures,
                                    vk_tex_uploads: vk.stats.texture_uploads,
                                    vk_frames_submitted: vk.stats.frames_submitted,
                                    vk_depth_only_draws: vk.stats.frame_depth_only_draws,
                                    rgba: frame,
                                }));
                            } else {
                                let _ = done_tx.send(Ok(MtgsFrameDone {
                                    rendered: false,
                                    fsr: crate::FsrMode::Off,
                                    prep_ms: 0.0,
                                    hw_gpu_ms: 0.0,
                                    gpu_tot_ms: 0.0,
                                    tris: 0,
                                    width: 0,
                                    height: 0,
                                    vk_submit_us: 0,
                                    vk_prep_us: 0,
                                    vk_gpu_us: 0,
                                    vk_uniq_tex: 0,
                                    vk_cached_tex: 0,
                                    vk_tex_uploads: 0,
                                    vk_frames_submitted: 0,
                                    vk_depth_only_draws: 0,
                                    rgba: None,
                                }));
                            }
                        } else {
                            let out_w = gs.fb_width.max(1);
                            let out_h = gs.fb_height.max(1);
                            gs.scanout_bgra(live_bgra_buf);
                            let expected = (out_w as usize) * (out_h as usize) * 4;
                            let rendered = live_bgra_buf.len() == expected;
                            let frame = if rendered && vk.presents_directly() {
                                vk.resize(out_w, out_h)?;
                                vk.submit_frame(live_bgra_buf, None)?;
                                live_bgra_buf.clear();
                                None
                            } else {
                                rendered.then(|| std::mem::take(live_bgra_buf))
                            };
                            let _ = done_tx.send(Ok(MtgsFrameDone {
                                rendered,
                                fsr: crate::FsrMode::Off,
                                prep_ms: 0.0,
                                hw_gpu_ms: 0.0,
                                gpu_tot_ms: 0.0,
                                tris: 0,
                                width: out_w,
                                height: out_h,
                                vk_submit_us: 0,
                                vk_prep_us: 0,
                                vk_gpu_us: 0,
                                vk_uniq_tex: 0,
                                vk_cached_tex: 0,
                                vk_tex_uploads: 0,
                                vk_frames_submitted: 0,
                                vk_depth_only_draws: 0,
                                rgba: frame,
                            }));
                        }
                    }
                }
            }
            _ => break,
        }
    }
    Ok(())
}
