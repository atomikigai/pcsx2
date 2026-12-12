//! Deterministic 3-stage `EE → MTVU (VIF1 + VU1) → MTGS (GsState + Vulkan)` pipeline (T-0005 Phase 2).
//!
//! Offloads `VIF1` unpacking and `VU1` native JIT microprogram execution onto a dedicated
//! `ps2-mtvu` thread while preserving exact FIFO ordering with `GIF` Path 3, GS privileged
//! register writes, `HBlank`, and `VBlank` by routing the entire ordered command stream
//! `EE → ps2-mtvu → ps2-mtgs-vk`.
//!
//! The EE bounds outstanding frames end-to-end. Workers recycle buffers with
//! `try_send` and report completions over an unbounded channel.

#![forbid(unsafe_code)]

use std::any::Any;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::thread::{self, JoinHandle};

use ps2_gs::{
    GsCommandSink, GsState, MAX_FRAMES_IN_FLIGHT, MtgsFrameDone, MtgsProducer, MtgsRenderMode,
    VulkanGsRenderer,
};

use crate::vif::VifUnit;
use crate::vu::VuUnit;

const MTVU_FLUSH_THRESHOLD: usize = 1024 * 1024;
const MTVU_INIT_CAP: usize = 2048 * 1024;
const MTVU_POOL_SIZE: usize = 4;

const OP_VIF1_SLICE: u8 = 1;
const OP_VIF1_WORD: u8 = 2;
const OP_VIF1_WRITE32: u8 = 3;
const OP_GIF_SLICE: u8 = 4;
const OP_PATH1_BEGIN: u8 = 5;
const OP_PATH1_END: u8 = 6;
const OP_PATH1_PACKET: u8 = 7;
const OP_WRITE_PRIV: u8 = 8;
const OP_HBLANK: u8 = 9;
const OP_VBLANK: u8 = 10;

pub type MtvuShutdownState = (
    VifUnit,
    VuUnit,
    Box<GsState>,
    VulkanGsRenderer,
    Vec<MtgsFrameDone>,
);

enum MtvuMsg {
    Batch(Vec<u8>),
    Shutdown,
}

type MtvuWorkerOutput = Result<(VifUnit, VuUnit, Box<GsState>, VulkanGsRenderer), String>;

/// EE-side producer implementing `GsCommandSink` for 3-stage `EE → MTVU → MTGS`.
pub struct MtvuProducer {
    msg_tx: SyncSender<MtvuMsg>,
    recycle_rx: Receiver<Vec<u8>>,
    done_rx: Receiver<Result<MtgsFrameDone, String>>,
    batch: Vec<u8>,
    next_vblank_readback: bool,
    frames_in_flight: usize,
    frame_limit: usize,
    completed: Vec<MtgsFrameDone>,
    worker_error: Option<String>,
    handle: Option<JoinHandle<MtvuWorkerOutput>>,
}

impl MtvuProducer {
    /// Spawns Thread 3 (`ps2-mtgs-vk`) in headless mode and Thread 2 (`ps2-mtvu`).
    pub fn spawn(
        worker_vif1: VifUnit,
        worker_vu1: VuUnit,
        worker_gs: Box<GsState>,
        vk: VulkanGsRenderer,
    ) -> Result<Self, String> {
        Self::spawn_with_mode(
            worker_vif1,
            worker_vu1,
            worker_gs,
            vk,
            MtgsRenderMode::Headless,
        )
    }

    /// Spawns Thread 3 (`ps2-mtgs-vk`) with `mode` and
    /// Thread 2 (`ps2-mtvu`), returning the EE-side `MtvuProducer`.
    pub fn spawn_with_mode(
        mut worker_vif1: VifUnit,
        mut worker_vu1: VuUnit,
        worker_gs: Box<GsState>,
        vk: VulkanGsRenderer,
        mode: MtgsRenderMode,
    ) -> Result<Self, String> {
        // Build Thread-2 zero-VRAM shadow GsState mirroring `worker_gs`, then move
        // authoritative `worker_gs` (with 4 MiB VRAM) + `vk` into Thread 3 (`ps2-mtgs-vk`).
        let mut thread2_gs = worker_gs.new_shadow_from();
        let (mtgs_producer, done_rx) = MtgsProducer::spawn_split_with_mode(worker_gs, vk, mode)?;
        thread2_gs.set_sink(Box::new(mtgs_producer));

        let (msg_tx, msg_rx) = mpsc::sync_channel::<MtvuMsg>(32);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(MTVU_POOL_SIZE + 2);
        for _ in 0..MTVU_POOL_SIZE {
            let _ = recycle_tx.send(Vec::with_capacity(MTVU_INIT_CAP));
        }

        let handle = thread::Builder::new()
            .name("ps2-mtvu".to_string())
            .spawn(move || -> MtvuWorkerOutput {
                while let Ok(msg) = msg_rx.recv() {
                    match msg {
                        MtvuMsg::Batch(mut buf) => {
                            replay_mtvu_batch(
                                &buf,
                                &mut worker_vif1,
                                &mut worker_vu1,
                                &mut thread2_gs,
                            );
                            buf.clear();
                            if buf.capacity() > 4 * 1024 * 1024 {
                                buf.shrink_to(MTVU_INIT_CAP);
                            }
                            let _ = recycle_tx.try_send(buf);
                        }
                        MtvuMsg::Shutdown => break,
                    }
                }
                // Shut down Thread 3 (ps2-mtgs-vk) and recover authoritative GsState + Vulkan.
                let sink = thread2_gs.detach_sink()?;
                let mtgs = sink
                    .into_any()
                    .downcast::<MtgsProducer>()
                    .map_err(|_| "MTVU downstream sink is not MtgsProducer".to_string())?;
                let (auth_gs, vk_out, _unused) = mtgs.shutdown()?;
                Ok((worker_vif1, worker_vu1, auth_gs, vk_out))
            })
            .map_err(|e| format!("failed to spawn ps2-mtvu thread: {e}"))?;

        let batch = recycle_rx
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(MTVU_INIT_CAP));

        Ok(Self {
            msg_tx,
            recycle_rx,
            done_rx,
            batch,
            next_vblank_readback: false,
            frames_in_flight: 0,
            // Let EE, VU1 and GS each work on a field in throughput runs. Keep
            // the shorter queue for input latency during paced play.
            frame_limit: match mode {
                MtgsRenderMode::LiveDisplay => MAX_FRAMES_IN_FLIGHT,
                MtgsRenderMode::Headless | MtgsRenderMode::LiveUncapped => MAX_FRAMES_IN_FLIGHT + 1,
            },
            completed: Vec::with_capacity(8),
            worker_error: None,
            handle: Some(handle),
        })
    }

    fn flush_batch(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        let next = self
            .recycle_rx
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(MTVU_INIT_CAP));
        let send_buf = std::mem::replace(&mut self.batch, next);
        if self.msg_tx.send(MtvuMsg::Batch(send_buf)).is_err() {
            self.worker_error = Some("MTVU worker send failed".to_string());
        }
    }

    /// Flushes and shuts down `ps2-mtvu` and `ps2-mtgs-vk` in order, returning the
    /// authoritative `(VifUnit, VuUnit, Box<GsState>, VulkanGsRenderer, remaining_frames)`.
    pub fn shutdown(mut self) -> Result<MtvuShutdownState, String> {
        self.flush_batch();
        let _ = self.msg_tx.send(MtvuMsg::Shutdown);
        while self.frames_in_flight > 0 {
            match self.done_rx.recv() {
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
        while let Ok(res) = self.done_rx.try_recv() {
            match res {
                Ok(done) => self.completed.push(done),
                Err(e) => self.worker_error = Some(e),
            }
        }
        let (vif1, vu1, gs, vk) = self
            .handle
            .take()
            .expect("MTVU worker handle present")
            .join()
            .map_err(|_| "MTVU worker thread panicked".to_string())??;
        if let Some(err) = self.worker_error.take() {
            return Err(err);
        }
        Ok((vif1, vu1, gs, vk, self.completed))
    }
}

impl GsCommandSink for MtvuProducer {
    #[inline]
    fn is_mtvu(&self) -> bool {
        true
    }

    #[inline]
    fn push_vif1_slice(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let len = bytes.len() as u32;
        self.batch.reserve(5 + bytes.len());
        self.batch.push(OP_VIF1_SLICE);
        self.batch.extend_from_slice(&len.to_le_bytes());
        self.batch.extend_from_slice(bytes);
        if self.batch.len() >= MTVU_FLUSH_THRESHOLD {
            self.flush_batch();
        }
    }

    #[inline]
    fn push_vif1_word(&mut self, word: u32) {
        self.batch.reserve(5);
        self.batch.push(OP_VIF1_WORD);
        self.batch.extend_from_slice(&word.to_le_bytes());
    }

    #[inline]
    fn push_vif1_write32(&mut self, offset: usize, val: u32) {
        self.batch.reserve(9);
        self.batch.push(OP_VIF1_WRITE32);
        self.batch.extend_from_slice(&(offset as u32).to_le_bytes());
        self.batch.extend_from_slice(&val.to_le_bytes());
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
        if self.batch.len() >= MTVU_FLUSH_THRESHOLD {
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
    }

    #[inline]
    fn push_path1_packet(&mut self, tag_raw: u128, s1: &[u8], s2: &[u8]) {
        let total = (16 + s1.len() + s2.len()) as u32;
        self.batch.reserve(5 + total as usize);
        self.batch.push(OP_PATH1_PACKET);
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

    #[inline]
    fn request_next_vblank_readback(&mut self) {
        self.next_vblank_readback = true;
    }

    fn pump_completions(&mut self) -> Result<(), String> {
        if let Some(err) = self.worker_error.take() {
            return Err(err);
        }
        loop {
            match self.done_rx.try_recv() {
                Ok(Ok(done)) => {
                    self.frames_in_flight = self.frames_in_flight.saturating_sub(1);
                    self.completed.push(done);
                }
                Ok(Err(e)) => return Err(e),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err("MTVU/MTGS worker channel closed unexpectedly".to_string());
                }
            }
        }
        while self.frames_in_flight >= self.frame_limit {
            match self.done_rx.recv() {
                Ok(Ok(done)) => {
                    self.frames_in_flight = self.frames_in_flight.saturating_sub(1);
                    self.completed.push(done);
                }
                Ok(Err(e)) => return Err(e),
                Err(_) => return Err("MTVU/MTGS worker channel closed unexpectedly".to_string()),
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

fn replay_mtvu_batch(buf: &[u8], vif1: &mut VifUnit, vu1: &mut VuUnit, gs: &mut GsState) {
    let mut pos = 0usize;
    let len = buf.len();

    while pos < len {
        let op = buf[pos];
        pos += 1;
        match op {
            OP_VIF1_SLICE => {
                if pos + 4 > len {
                    break;
                }
                let n = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                    as usize;
                pos += 4;
                let end = (pos + n).min(len);
                let slice = &buf[pos..end];
                let mut off = 0usize;
                while off < slice.len() {
                    let (consumed, _) = vif1.push_bytes_slice(&slice[off..], vu1, Some(gs));
                    if consumed == 0 {
                        break;
                    }
                    off += consumed;
                }
                pos = end;
            }
            OP_VIF1_WORD => {
                if pos + 4 > len {
                    break;
                }
                let w = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                pos += 4;
                vif1.push_word(w, vu1, Some(gs));
                let _ = vif1.take_path3_unmask_event();
            }
            OP_VIF1_WRITE32 => {
                if pos + 8 > len {
                    break;
                }
                let off = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                    as usize;
                let val =
                    u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]]);
                pos += 8;
                vif1.write32(off, val);
            }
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
            OP_PATH1_BEGIN | OP_PATH1_END => {}
            OP_PATH1_PACKET => {
                if pos + 4 > len {
                    break;
                }
                let n = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                    as usize;
                pos += 4;
                let end = (pos + n).min(len);
                gs.with_gif_path1(|g| g.push_gif_qwords_slice(&buf[pos..end]));
                pos = end;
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
            OP_HBLANK => gs.begin_hblank(),
            OP_VBLANK => {
                if pos >= len {
                    break;
                }
                if buf[pos] != 0 {
                    gs.mtgs_request_next_vblank_readback();
                }
                pos += 1;
                gs.begin_vblank();
            }
            _ => break,
        }
    }
}
