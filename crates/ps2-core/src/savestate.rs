//! Deterministic binary Save State codec (`PS2S` v1–v5).
//!
//! Serializes full PlayStation 2 VM state (EE, IOP, VU0/1, DMAC, HW/Timers/INTC/SIF,
//! SPU2, SIO2/DualShock2/MemoryCard, CDVD/RTC, GS VRAM + registers, 32 MiB EE RAM,
//! 2 MiB IOP RAM, 16 KiB Scratchpad, Scheduler) with 3-tag zero/0xFF RLE compression
//! and FNV-1a 64-bit integrity verification before mutating live machine state.

#![forbid(unsafe_code)]

use crate::error::{CoreError, CoreResult};
use crate::machine::Ps2Machine;
use crate::scheduler::{EventKind, ScheduledEvent};
use crate::sio2::{DualShock2, MEMCARD_RAW_SIZE, McTransferMode};
use crate::tlb::{TLB_ENTRY_COUNT, TlbEntry};

pub const SAVESTATE_MAGIC: [u8; 4] = *b"PS2S";
pub const SAVESTATE_VERSION: u32 = 5;
mod streams;
const HEADER_LEN: usize = 16; // magic(4) + version(4) + fnv64(8)

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Binary encoder with fast 3-tag RLE (`0x00` zero run, `0x02` `0xFF` run, `0x01` literal).
pub(crate) struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub(crate) fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub(crate) fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    pub(crate) fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u128(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    fn opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.u32(x);
            }
            None => self.u8(0),
        }
    }

    fn bytes_raw(&mut self, data: &[u8]) {
        self.u32(data.len() as u32);
        self.buf.extend_from_slice(data);
    }

    /// Compresses large RAM/VRAM/MemCard buffers by collapsing runs of `>= 8` zeros or `0xFF` bytes.
    fn bytes_rle(&mut self, data: &[u8]) {
        self.u32(data.len() as u32);
        self.rle_chunk(data);
    }

    fn rle_chunk(&mut self, data: &[u8]) {
        let len = data.len();
        let mut i = 0usize;
        let mut lit_start = 0usize;

        while i < len {
            let b = data[i];
            if b == 0x00 || b == 0xFF {
                let mut j = i + 1;
                while j < len && data[j] == b {
                    j += 1;
                }
                let run = j - i;
                if run >= 8 {
                    if i > lit_start {
                        self.u8(0x01);
                        self.u32((i - lit_start) as u32);
                        self.buf.extend_from_slice(&data[lit_start..i]);
                    }
                    self.u8(if b == 0x00 { 0x00 } else { 0x02 });
                    self.u32(run as u32);
                    i = j;
                    lit_start = j;
                    continue;
                }
                i = j;
            } else {
                i += 1;
            }
        }
        if len > lit_start {
            self.u8(0x01);
            self.u32((len - lit_start) as u32);
            self.buf.extend_from_slice(&data[lit_start..len]);
        }
    }
}

pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> CoreResult<&'a [u8]> {
        if self.pos.saturating_add(n) > self.data.len() {
            return Err(CoreError::InvalidSaveState("unexpected EOF in save state"));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub(crate) fn u8(&mut self) -> CoreResult<u8> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn bool(&mut self) -> CoreResult<bool> {
        Ok(self.u8()? != 0)
    }

    pub(crate) fn u16(&mut self) -> CoreResult<u16> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    pub(crate) fn i16(&mut self) -> CoreResult<i16> {
        let s = self.take(2)?;
        Ok(i16::from_le_bytes([s[0], s[1]]))
    }

    pub(crate) fn u32(&mut self) -> CoreResult<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn i32(&mut self) -> CoreResult<i32> {
        let s = self.take(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub(crate) fn u64(&mut self) -> CoreResult<u64> {
        let s = self.take(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(s);
        Ok(u64::from_le_bytes(arr))
    }

    fn u128(&mut self) -> CoreResult<u128> {
        let s = self.take(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(s);
        Ok(u128::from_le_bytes(arr))
    }

    fn f32(&mut self) -> CoreResult<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn opt_u32(&mut self) -> CoreResult<Option<u32>> {
        if self.u8()? != 0 {
            Ok(Some(self.u32()?))
        } else {
            Ok(None)
        }
    }

    fn bytes_raw(&mut self) -> CoreResult<Vec<u8>> {
        let len = self.u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    fn bytes_rle_into(&mut self, dst: &mut [u8]) -> CoreResult<()> {
        let expected = self.u32()? as usize;
        if expected != dst.len() {
            return Err(CoreError::InvalidSaveState("RLE buffer length mismatch"));
        }
        let mut written = 0usize;
        while written < expected {
            let tag = self.u8()?;
            let count = self.u32()? as usize;
            if written.saturating_add(count) > expected {
                return Err(CoreError::InvalidSaveState("RLE decode overflow"));
            }
            match tag {
                0x00 => {
                    dst[written..written + count].fill(0x00);
                    written += count;
                }
                0x02 => {
                    dst[written..written + count].fill(0xFF);
                    written += count;
                }
                0x01 => {
                    let src = self.take(count)?;
                    dst[written..written + count].copy_from_slice(src);
                    written += count;
                }
                _ => return Err(CoreError::InvalidSaveState("unknown RLE tag")),
            }
        }
        Ok(())
    }
}

fn encode_event_kind(kind: EventKind) -> (u8, u8) {
    match kind {
        EventKind::HBlank => (0, 0),
        EventKind::VBlankStart => (1, 0),
        EventKind::VBlankEnd => (2, 0),
        EventKind::TimerCompare(id) => (3, id),
        EventKind::DmaComplete(id) => (4, id),
        EventKind::IopSync => (5, 0),
    }
}

fn decode_event_kind(tag: u8, arg: u8) -> CoreResult<EventKind> {
    match tag {
        0 => Ok(EventKind::HBlank),
        1 => Ok(EventKind::VBlankStart),
        2 => Ok(EventKind::VBlankEnd),
        3 => Ok(EventKind::TimerCompare(arg)),
        4 => Ok(EventKind::DmaComplete(arg)),
        5 => Ok(EventKind::IopSync),
        _ => Err(CoreError::InvalidSaveState("unknown scheduler event tag")),
    }
}

fn write_pad(w: &mut Writer, pad: &DualShock2) {
    w.u16(pad.buttons);
    w.u8(pad.rx);
    w.u8(pad.ry);
    w.u8(pad.lx);
    w.u8(pad.ly);
    w.bool(pad.analog_mode);
    w.bool(pad.pressure_mode);
    w.bool(pad.config_mode);
    for &b in &pad.vibration_map {
        w.u8(b);
    }
    w.u8(pad.small_motor);
    w.u8(pad.large_motor);
    w.u64(pad.poll_count);
}

fn read_pad(r: &mut Reader<'_>) -> CoreResult<DualShock2> {
    let mut pad = DualShock2::new();
    pad.buttons = r.u16()?;
    pad.rx = r.u8()?;
    pad.ry = r.u8()?;
    pad.lx = r.u8()?;
    pad.ly = r.u8()?;
    pad.analog_mode = r.bool()?;
    pad.pressure_mode = r.bool()?;
    pad.config_mode = r.bool()?;
    for b in &mut pad.vibration_map {
        *b = r.u8()?;
    }
    pad.small_motor = r.u8()?;
    pad.large_motor = r.u8()?;
    pad.poll_count = r.u64()?;
    Ok(pad)
}

/// Serializes the full mutable state of `machine` into a compact, checksummed `PS2S` binary blob.
pub fn encode_machine(machine: &Ps2Machine) -> Vec<u8> {
    let mut w = Writer::with_capacity(256 * 1024);

    // 1. EE CPU
    for &r in &machine.ee.gpr {
        w.u128(r);
    }
    w.u32(machine.ee.pc);
    w.opt_u32(machine.ee.delay_slot_target);
    w.u64(machine.ee.hi);
    w.u64(machine.ee.lo);
    w.u64(machine.ee.hi1);
    w.u64(machine.ee.lo1);
    w.u32(machine.ee.sa);
    for &c in &machine.ee.cop0 {
        w.u32(c);
    }
    for e in machine.ee.tlb.entries() {
        w.u32(e.page_mask);
        w.u32(e.entry_hi);
        w.u32(e.entry_lo0);
        w.u32(e.entry_lo1);
        w.bool(e.valid_slot);
    }
    for &f in &machine.ee.fpr {
        w.f32(f);
    }
    w.f32(machine.ee.fpu_acc);
    w.u32(machine.ee.fcr31);
    w.u64(machine.ee.insns_executed);
    w.u64(machine.ee.exceptions_taken);
    w.opt_u32(machine.ee.pending_exception_pc);
    w.bool(machine.ee.halted);

    // 2. IOP CPU
    for &r in &machine.iop.gpr {
        w.u32(r);
    }
    w.u32(machine.iop.pc);
    w.opt_u32(machine.iop.delay_slot_target);
    w.u32(machine.iop.hi);
    w.u32(machine.iop.lo);
    for &c in &machine.iop.cop0 {
        w.u32(c);
    }
    w.bytes_rle(&machine.iop.scratchpad);
    w.u32(machine.iop.i_stat);
    w.u32(machine.iop.i_mask);
    w.u32(machine.iop.i_ctrl);
    for t in &machine.iop.timers {
        w.u32(t.count);
        w.u32(t.mode);
        w.u32(t.target);
        w.bool(t.is_32bit);
        w.u32(t.sub_cycles);
    }
    w.u32(machine.iop.dpcr);
    w.u32(machine.iop.dicr);
    w.u32(machine.iop.dpcr2);
    w.u32(machine.iop.dicr2);
    w.u32(machine.iop.dmacen);
    for ch in [
        &machine.iop.dma_cdvd,
        &machine.iop.dma_spu0,
        &machine.iop.dma_spu1,
        &machine.iop.dma_sif0,
        &machine.iop.dma_sif1,
        &machine.iop.dma_sio2_in,
        &machine.iop.dma_sio2_out,
    ] {
        w.u32(ch.madr);
        w.u32(ch.bcr);
        w.u32(ch.chcr);
        w.u32(ch.tadr);
    }
    w.u32(machine.iop.sif1_rem_words);
    w.bool(machine.iop.sif1_end);
    w.u32(machine.iop.spu_dma_irq_delay[0]);
    w.u32(machine.iop.spu_dma_irq_delay[1]);
    w.bool(machine.iop.enabled);
    w.bool(machine.iop.halted);
    w.u64(machine.iop.insns_executed);
    w.u64(machine.iop.dma_transfers);
    w.u64(machine.iop.irqs_delivered);
    w.u64(machine.iop.cycle_accum);

    // 3. VU0 & VU1
    for vu in [&machine.vu0, &machine.vu1] {
        for v in &vu.vf {
            for &lane in v {
                w.f32(lane);
            }
        }
        for &vi in &vu.vi {
            w.u16(vi);
        }
        for &a in &vu.acc {
            w.f32(a);
        }
        w.f32(vu.q);
        w.f32(vu.p);
        w.f32(vu.i_reg);
        w.u32(vu.r_reg);
        w.u32(vu.clip_flags);
        w.u16(vu.mac_flags);
        w.u16(vu.status_flags);
        w.u16(vu.pc);
        w.bool(vu.running);
        w.u64(vu.insns_executed);
        w.u64(vu.xgkick_count);
        w.bytes_rle(vu.code_mem());
        w.bytes_rle(vu.data_mem());
    }

    // 4. EE Memory (32 MiB Main RAM + 16 KiB Scratchpad + 2 MiB IOP RAM)
    w.u32(machine.mem.ram().len() as u32);
    machine.snapshot_ram(|chunk| w.rle_chunk(chunk));
    w.bytes_rle(machine.mem.scratchpad());
    w.bytes_rle(machine.mem.iop_ram());

    // 5. DMAC
    for ch in &machine.dmac.channels {
        w.u32(ch.chcr);
        w.u32(ch.madr);
        w.u32(ch.qwc);
        w.u32(ch.tadr);
        w.u32(ch.asr0);
        w.u32(ch.asr1);
        w.u32(ch.sadr);
    }
    w.u32(machine.dmac.d_ctrl);
    w.u32(machine.dmac.d_stat);
    w.u32(machine.dmac.d_pcr);
    w.u32(machine.dmac.d_sqwc);
    w.u32(machine.dmac.d_rbsr);
    w.u32(machine.dmac.d_rbor);
    w.u32(machine.dmac.d_stadr);
    w.u64(machine.dmac.total_transfers);
    w.u64(machine.dmac.total_qwords);

    // 6. EE HW (Timers, INTC, SIF)
    for t in &machine.hw.timers {
        w.u32(t.count);
        w.u32(t.mode);
        w.u32(t.comp);
        w.u32(t.hold);
        w.u32(t.sub_cycles);
    }
    w.u32(machine.hw.intc.stat);
    w.u32(machine.hw.intc.mask);
    w.u32(machine.hw.sif.mscom);
    w.u32(machine.hw.sif.smcom);
    w.u32(machine.hw.sif.msflg);
    w.u32(machine.hw.sif.smflg);
    w.u32(machine.hw.sif.ctrl);
    w.u32(machine.hw.sif.bd6);

    // 7. GS VRAM + privileged & internal registers + stats
    w.bytes_rle(machine.gs.vram());
    w.u64(machine.gs.priv_regs.pmode);
    w.u64(machine.gs.priv_regs.smode2);
    w.u64(machine.gs.priv_regs.dispfb1);
    w.u64(machine.gs.priv_regs.display1);
    w.u64(machine.gs.priv_regs.dispfb2);
    w.u64(machine.gs.priv_regs.display2);
    w.u64(machine.gs.priv_regs.extbuf);
    w.u64(machine.gs.priv_regs.extdata);
    w.u64(machine.gs.priv_regs.extwrite);
    w.u64(machine.gs.priv_regs.bgcolor);
    w.u64(machine.gs.priv_regs.csr);
    w.u64(machine.gs.priv_regs.imr);
    w.u64(machine.gs.priv_regs.busdir);
    w.u64(machine.gs.priv_regs.siglblid);
    w.u32(machine.gs.fb_base_bytes as u32);
    w.u32(machine.gs.fb_width);
    w.u32(machine.gs.fb_height);
    w.u16(machine.gs.prim_raw);
    for &c in &machine.gs.current_rgba {
        w.u8(c);
    }
    w.f32(machine.gs.current_uv.0);
    w.f32(machine.gs.current_uv.1);
    w.i32(machine.gs.xy_offset.0);
    w.i32(machine.gs.xy_offset.1);
    w.i32(machine.gs.scissor.0);
    w.i32(machine.gs.scissor.1);
    w.i32(machine.gs.scissor.2);
    w.i32(machine.gs.scissor.3);
    w.u64(machine.gs.test_1.encode());
    w.u64(machine.gs.zbuf_1.encode());
    w.u64(machine.gs.stats.frames_presented);
    w.u64(machine.gs.stats.draw_calls);
    w.u64(machine.gs.stats.pixels_rasterized);
    w.u64(machine.gs.stats.gif_tags_processed);
    w.u64(machine.gs.stats.qwords_received);
    w.u64(machine.gs.stats.vram_uploads);

    // 8. SPU2 (Sound RAM + voice state)
    w.bytes_rle(machine.spu2.ram());
    for core in &machine.spu2.cores {
        w.i16(core.master_vol_l);
        w.i16(core.master_vol_r);
        w.u16(core.attr);
        w.u16(core.adma_ctrl);
        w.u32(core.transfer_addr);
        for v in &core.voices {
            w.i16(v.vol_l);
            w.i16(v.vol_r);
            w.u16(v.pitch);
            w.u32(v.start_addr);
            w.u32(v.loop_addr);
            w.u32(v.cur_addr);
            w.u16(v.adsr1);
            w.u16(v.adsr2);
            w.bool(v.active);
        }
    }

    machine.spu2.write_playback(&mut w);

    // 9. SIO2 (DualShock 2 + Memory Card)
    // v2 and v3 imply the number of controllers. v4 carries that bit separately
    // and also preserves the in-flight movie decoder and disc transfers.
    write_pad(&mut w, &machine.sio2.pad0);
    let version = if machine.gs.most_wanted {
        w.bool(machine.sio2.pad1.is_some());
        SAVESTATE_VERSION
    } else if machine.sio2.pad1.is_some() {
        3
    } else {
        2
    };
    if let Some(pad) = &machine.sio2.pad1 {
        write_pad(&mut w, pad);
    }

    w.bool(machine.sio2.memcard0.inserted);
    w.u64(machine.sio2.memcard0.reads);
    w.u64(machine.sio2.memcard0.writes);
    w.u64(machine.sio2.memcard0.erases);
    w.bool(machine.sio2.memcard0.dirty);
    w.u8(machine.sio2.memcard0.terminator);
    w.u8(machine.sio2.memcard0.flag);
    w.u32(machine.sio2.memcard0.active_page);
    w.u32(machine.sio2.memcard0.transfer_offset as u32);
    let mc_mode = match machine.sio2.memcard0.mode {
        McTransferMode::Idle => 0u8,
        McTransferMode::Read => 1,
        McTransferMode::Write => 2,
        McTransferMode::Erase => 3,
    };
    w.u8(mc_mode);
    match machine.sio2.memcard0.raw_bytes() {
        Some(raw) => {
            w.u8(1);
            w.bytes_rle(raw);
        }
        None => w.u8(0),
    }

    for &x in &machine.sio2.send3 {
        w.u32(x);
    }
    for &x in &machine.sio2.send1 {
        w.u32(x);
    }
    for &x in &machine.sio2.send2 {
        w.u32(x);
    }
    w.u32(machine.sio2.ctrl);
    w.u32(machine.sio2.recv1);
    w.u32(machine.sio2.recv2);
    w.u32(machine.sio2.recv3);
    w.u32(machine.sio2.istat);
    w.bytes_raw(machine.sio2.fifo_in_slice());
    w.bytes_raw(&machine.sio2.fifo_out_vec());
    w.u64(machine.sio2.packets_processed);

    // 10. Scheduler
    let (cycle, events) = machine.scheduler.snapshot();
    w.u64(cycle);
    w.u32(events.len() as u32);
    for ev in events {
        w.u64(ev.cycle);
        let (tag, arg) = encode_event_kind(ev.kind);
        w.u8(tag);
        w.u8(arg);
    }

    if version >= 4 {
        streams::write(machine, &mut w);
    }
    if version >= 5 {
        machine.vif0.write_snapshot(&mut w);
        machine.vif1.write_snapshot(&mut w);
        if let Some(pixels) = &machine.reflection {
            w.bytes_raw(pixels);
        }
    }

    // Wrap with header + FNV-1a checksum
    let checksum = fnv1a_64(&w.buf);
    let mut out = Vec::with_capacity(HEADER_LEN + w.buf.len());
    out.extend_from_slice(&SAVESTATE_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&w.buf);
    out
}

/// Validates and restores a `PS2S` binary snapshot into `machine` atomically.
pub fn decode_machine(machine: &mut Ps2Machine, bytes: &[u8]) -> CoreResult<()> {
    if bytes.len() < HEADER_LEN {
        return Err(CoreError::InvalidSaveState(
            "save state shorter than header",
        ));
    }
    if bytes[0..4] != SAVESTATE_MAGIC {
        return Err(CoreError::InvalidSaveState("bad PS2S magic header"));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if !(1..=SAVESTATE_VERSION).contains(&version) {
        return Err(CoreError::InvalidSaveState(
            "unsupported save state version",
        ));
    }
    let expected_hash = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let payload = &bytes[HEADER_LEN..];
    if fnv1a_64(payload) != expected_hash {
        return Err(CoreError::InvalidSaveState("save state checksum mismatch"));
    }

    let mut r = Reader::new(payload);

    // 1. EE CPU
    for reg in &mut machine.ee.gpr {
        *reg = r.u128()?;
    }
    machine.ee.pc = r.u32()?;
    machine.ee.delay_slot_target = r.opt_u32()?;
    machine.ee.hi = r.u64()?;
    machine.ee.lo = r.u64()?;
    machine.ee.hi1 = r.u64()?;
    machine.ee.lo1 = r.u64()?;
    machine.ee.sa = r.u32()?;
    for c in &mut machine.ee.cop0 {
        *c = r.u32()?;
    }
    let mut tlb_entries = [TlbEntry::default(); TLB_ENTRY_COUNT];
    for e in &mut tlb_entries {
        e.page_mask = r.u32()?;
        e.entry_hi = r.u32()?;
        e.entry_lo0 = r.u32()?;
        e.entry_lo1 = r.u32()?;
        e.valid_slot = r.bool()?;
    }
    machine.ee.tlb.restore_entries(tlb_entries);
    for f in &mut machine.ee.fpr {
        *f = r.f32()?;
    }
    machine.ee.fpu_acc = r.f32()?;
    machine.ee.fcr31 = r.u32()?;
    machine.ee.insns_executed = r.u64()?;
    machine.ee.exceptions_taken = r.u64()?;
    machine.ee.pending_exception_pc = r.opt_u32()?;
    machine.ee.halted = r.bool()?;

    // 2. IOP CPU
    for reg in &mut machine.iop.gpr {
        *reg = r.u32()?;
    }
    machine.iop.pc = r.u32()?;
    machine.iop.delay_slot_target = r.opt_u32()?;
    machine.iop.hi = r.u32()?;
    machine.iop.lo = r.u32()?;
    for c in &mut machine.iop.cop0 {
        *c = r.u32()?;
    }
    r.bytes_rle_into(&mut machine.iop.scratchpad)?;
    machine.iop.i_stat = r.u32()?;
    machine.iop.i_mask = r.u32()?;
    machine.iop.i_ctrl = r.u32()?;
    for t in &mut machine.iop.timers {
        t.count = r.u32()?;
        t.mode = r.u32()?;
        t.target = r.u32()?;
        t.is_32bit = r.bool()?;
        t.sub_cycles = r.u32()?;
    }
    machine.iop.dpcr = r.u32()?;
    machine.iop.dicr = r.u32()?;
    machine.iop.dpcr2 = r.u32()?;
    machine.iop.dicr2 = r.u32()?;
    machine.iop.dmacen = r.u32()?;
    for ch in [
        &mut machine.iop.dma_cdvd,
        &mut machine.iop.dma_spu0,
        &mut machine.iop.dma_spu1,
        &mut machine.iop.dma_sif0,
        &mut machine.iop.dma_sif1,
        &mut machine.iop.dma_sio2_in,
        &mut machine.iop.dma_sio2_out,
    ] {
        ch.madr = r.u32()?;
        ch.bcr = r.u32()?;
        ch.chcr = r.u32()?;
        ch.tadr = r.u32()?;
    }
    machine.iop.sif1_rem_words = r.u32()?;
    machine.iop.sif1_end = r.bool()?;
    machine.iop.spu_dma_irq_delay[0] = r.u32()?;
    machine.iop.spu_dma_irq_delay[1] = r.u32()?;
    machine.iop.enabled = r.bool()?;
    machine.iop.halted = r.bool()?;
    machine.iop.insns_executed = r.u64()?;
    machine.iop.dma_transfers = r.u64()?;
    machine.iop.irqs_delivered = r.u64()?;
    machine.iop.cycle_accum = r.u64()?;

    // 3. VU0 & VU1
    for vu in [&mut machine.vu0, &mut machine.vu1] {
        for v in &mut vu.vf {
            for lane in v {
                *lane = r.f32()?;
            }
        }
        for vi in &mut vu.vi {
            *vi = r.u16()?;
        }
        for a in &mut vu.acc {
            *a = r.f32()?;
        }
        vu.q = r.f32()?;
        vu.p = r.f32()?;
        vu.i_reg = r.f32()?;
        vu.r_reg = r.u32()?;
        vu.clip_flags = r.u32()?;
        vu.mac_flags = r.u16()?;
        vu.status_flags = r.u16()?;
        vu.pc = r.u16()?;
        vu.running = r.bool()?;
        vu.insns_executed = r.u64()?;
        vu.xgkick_count = r.u64()?;
        r.bytes_rle_into(vu.code_mem_mut())?;
        r.bytes_rle_into(vu.data_mem_mut())?;
    }

    // 4. EE Memory
    r.bytes_rle_into(machine.mem.ram_mut())?;
    r.bytes_rle_into(machine.mem.scratchpad_mut())?;
    r.bytes_rle_into(machine.mem.iop_ram_mut())?;

    // 5. DMAC
    for ch in &mut machine.dmac.channels {
        ch.chcr = r.u32()?;
        ch.madr = r.u32()?;
        ch.qwc = r.u32()?;
        ch.tadr = r.u32()?;
        ch.asr0 = r.u32()?;
        ch.asr1 = r.u32()?;
        ch.sadr = r.u32()?;
    }
    machine.dmac.d_ctrl = r.u32()?;
    machine.dmac.d_stat = r.u32()?;
    machine.dmac.d_pcr = r.u32()?;
    machine.dmac.d_sqwc = r.u32()?;
    machine.dmac.d_rbsr = r.u32()?;
    machine.dmac.d_rbor = r.u32()?;
    machine.dmac.d_stadr = r.u32()?;
    machine.dmac.total_transfers = r.u64()?;
    machine.dmac.total_qwords = r.u64()?;

    // 6. EE HW
    for t in &mut machine.hw.timers {
        t.count = r.u32()?;
        t.mode = r.u32()?;
        t.comp = r.u32()?;
        t.hold = r.u32()?;
        t.sub_cycles = r.u32()?;
    }
    machine.hw.intc.stat = r.u32()?;
    machine.hw.intc.mask = r.u32()?;
    machine.hw.sif.mscom = r.u32()?;
    machine.hw.sif.smcom = r.u32()?;
    machine.hw.sif.msflg = r.u32()?;
    machine.hw.sif.smflg = r.u32()?;
    machine.hw.sif.ctrl = r.u32()?;
    machine.hw.sif.bd6 = r.u32()?;

    // 7. GS
    r.bytes_rle_into(machine.gs.vram_mut())?;
    machine.gs.priv_regs.pmode = r.u64()?;
    machine.gs.priv_regs.smode2 = r.u64()?;
    machine.gs.priv_regs.dispfb1 = r.u64()?;
    machine.gs.priv_regs.display1 = r.u64()?;
    machine.gs.priv_regs.dispfb2 = r.u64()?;
    machine.gs.priv_regs.display2 = r.u64()?;
    machine.gs.priv_regs.extbuf = r.u64()?;
    machine.gs.priv_regs.extdata = r.u64()?;
    machine.gs.priv_regs.extwrite = r.u64()?;
    machine.gs.priv_regs.bgcolor = r.u64()?;
    machine.gs.priv_regs.csr = r.u64()?;
    machine.gs.priv_regs.imr = r.u64()?;
    machine.gs.priv_regs.busdir = r.u64()?;
    machine.gs.priv_regs.siglblid = r.u64()?;
    machine.gs.fb_base_bytes = r.u32()? as usize;
    machine.gs.fb_width = r.u32()?;
    machine.gs.fb_height = r.u32()?;
    machine.gs.prim_raw = r.u16()?;
    for c in &mut machine.gs.current_rgba {
        *c = r.u8()?;
    }
    machine.gs.current_uv = (r.f32()?, r.f32()?);
    machine.gs.current_st = (
        machine.gs.current_uv.0 * machine.gs.current_q,
        machine.gs.current_uv.1 * machine.gs.current_q,
    );
    machine.gs.xy_offset = (r.i32()?, r.i32()?);
    machine.gs.scissor = (r.i32()?, r.i32()?, r.i32()?, r.i32()?);
    machine.gs.test_1 = ps2_gs::Test1State::decode(r.u64()?);
    machine.gs.zbuf_1 = ps2_gs::ZBuf1State::decode(r.u64()?);
    machine.gs.stats.frames_presented = r.u64()?;
    machine.gs.stats.draw_calls = r.u64()?;
    machine.gs.stats.pixels_rasterized = r.u64()?;
    machine.gs.stats.gif_tags_processed = r.u64()?;
    machine.gs.stats.qwords_received = r.u64()?;
    machine.gs.stats.vram_uploads = r.u64()?;

    // 8. SPU2
    // Legacy states omit pending DMA, mixer history and partial sample time.
    // None of those may leak from the game running before this load.
    machine.spu2.reset();
    r.bytes_rle_into(machine.spu2.ram_mut())?;
    for core in &mut machine.spu2.cores {
        core.master_vol_l = r.i16()?;
        core.master_vol_r = r.i16()?;
        core.attr = r.u16()?;
        core.adma_ctrl = r.u16()?;
        core.transfer_addr = r.u32()?;
        for v in &mut core.voices {
            v.vol_l = r.i16()?;
            v.vol_r = r.i16()?;
            v.pitch = r.u16()?;
            v.start_addr = r.u32()?;
            v.loop_addr = r.u32()?;
            v.cur_addr = r.u32()?;
            v.adsr1 = r.u16()?;
            v.adsr2 = r.u16()?;
            v.active = r.bool()?;
        }
    }
    if version == 1 {
        machine.spu2.restore_active_voices_after_load();
    } else {
        machine.spu2.read_playback(&mut r)?;
    }

    // 9. SIO2
    machine.sio2.pad0 = read_pad(&mut r)?;
    let second_pad = if version >= 4 {
        r.bool()?
    } else {
        version == 3
    };
    machine.sio2.pad1 = second_pad.then(|| read_pad(&mut r)).transpose()?;

    machine.sio2.memcard0.inserted = r.bool()?;
    machine.sio2.memcard0.reads = r.u64()?;
    machine.sio2.memcard0.writes = r.u64()?;
    machine.sio2.memcard0.erases = r.u64()?;
    machine.sio2.memcard0.dirty = r.bool()?;
    machine.sio2.memcard0.terminator = r.u8()?;
    machine.sio2.memcard0.flag = r.u8()?;
    machine.sio2.memcard0.active_page = r.u32()?;
    machine.sio2.memcard0.transfer_offset = r.u32()? as usize;
    machine.sio2.memcard0.mode = match r.u8()? {
        0 => McTransferMode::Idle,
        1 => McTransferMode::Read,
        2 => McTransferMode::Write,
        3 => McTransferMode::Erase,
        _ => return Err(CoreError::InvalidSaveState("invalid memcard transfer mode")),
    };
    if r.u8()? != 0 {
        let mut raw = vec![0xFFu8; MEMCARD_RAW_SIZE];
        r.bytes_rle_into(&mut raw)?;
        machine.sio2.memcard0.ensure_storage().copy_from_slice(&raw);
    }

    for x in &mut machine.sio2.send3 {
        *x = r.u32()?;
    }
    for x in &mut machine.sio2.send1 {
        *x = r.u32()?;
    }
    for x in &mut machine.sio2.send2 {
        *x = r.u32()?;
    }
    machine.sio2.ctrl = r.u32()?;
    machine.sio2.recv1 = r.u32()?;
    machine.sio2.recv2 = r.u32()?;
    machine.sio2.recv3 = r.u32()?;
    machine.sio2.istat = r.u32()?;
    let fifo_in = r.bytes_raw()?;
    let fifo_out = r.bytes_raw()?;
    machine.sio2.restore_fifos(fifo_in, fifo_out, false);
    machine.sio2.packets_processed = r.u64()?;

    // 10. Scheduler
    let cycle = r.u64()?;
    let event_count = r.u32()? as usize;
    let mut events = Vec::with_capacity(event_count.min(32));
    for _ in 0..event_count {
        let ev_cycle = r.u64()?;
        let tag = r.u8()?;
        let arg = r.u8()?;
        events.push(ScheduledEvent {
            cycle: ev_cycle,
            kind: decode_event_kind(tag, arg)?,
        });
    }
    machine.scheduler.restore(cycle, &events);
    if version >= 4 {
        streams::read(machine, &mut r)?;
    } else if machine.hw.ipu.limited_range_csc {
        // Older snapshots have no decoder state. A warm load must not feed
        // a previous scene's bitstream into the restored game.
        machine.hw.ipu = crate::ipu::IpuState {
            limited_range_csc: true,
            ..Default::default()
        };
        machine.dmac.to_ipu_end = false;
        machine.dmac.sif0_end = false;
        machine.hw.sif.sif0_fifo.clear();
        machine.hw.sif.sif1_fifo.clear();
    }
    machine.reflection = None;
    if version >= 5 {
        machine.vif0.read_snapshot(&mut r)?;
        machine.vif1.read_snapshot(&mut r)?;
        if r.pos < r.data.len() {
            let len = r.u32()? as usize;
            if len != ps2_gs::VulkanGsRenderer::REFLECTION_BYTES {
                return Err(CoreError::InvalidSaveState("invalid reflection size"));
            }
            let pixels = r.take(len)?;
            if machine.gs.most_wanted {
                machine.reflection = Some(pixels.to_vec());
            }
        }
    } else if machine.gs.most_wanted {
        machine.vif0.reset();
        machine.vif1.reset();
    }

    Ok(())
}
