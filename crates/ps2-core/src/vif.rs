//! PlayStation 2 VIF0 / VIF1 (VPU Interface) packet parser and unpacker.
//!
//! Decodes 32-bit `VIFcode` streams from EE DMAC channels (`VIF0`/`VIF1`), uploads
//! microcode (`MPG`), unpacks geometry/matrices (`UNPACK` with `USN` sign/unsigned,
//! `STCYCL` skip strides, `STROW`/`STCOL` `MODE` offset/diff decompression, and
//! `BASE`/`OFFSET`/`TOP`/`TOPS` double-buffering) into VU Data RAM, forwards
//! `DIRECT` GIF Path 2 packets, and launches VU microprograms (`MSCAL`/`MSCNT`).

#![forbid(unsafe_code)]

use ps2_gs::GsState;

use crate::vu::VuUnit;

#[derive(Debug, Clone, Copy)]
enum VifTransfer {
    Idle,
    Mpg {
        dest_byte: usize,
        words_remaining: usize,
    },
    Direct {
        qwords_remaining: usize,
        word_acc: [u32; 4],
        word_idx: usize,
    },
    StRow {
        idx: usize,
    },
    StCol {
        idx: usize,
    },
    StMask,
    Unpack {
        dest_qword: u16,
        format: u8,
        usn: bool,
        masked: bool,
        qwords_remaining: usize,
        cycle_written: u16,
        byte_acc: [u8; 16],
        byte_len: usize,
        bytes_per_vec: usize,
    },
    /// MTVU EE-side shadow skip: consumes `words_remaining` 32-bit payload words in O(1).
    ShadowSkip {
        words_remaining: usize,
    },
}

/// VIF0 or VIF1 streaming command processor.
#[derive(Debug, Clone)]
pub struct VifUnit {
    pub stat: u32,
    pub fbrst: u32,
    pub err: u32,
    pub mark: u32,
    pub last_code: u32,
    pub cycle: u32,
    pub mode: u32,
    pub base: u16,
    pub offset: u16,
    pub itop: u16,
    /// Latched buffer qword address currently read by VU1 (`XTOP`).
    pub top: u16,
    /// Active unpack double-buffer target qword address (`TOPS`, flipped on `MSCAL`/`MSCNT`).
    pub tops: u16,
    pub mask: u32,
    pub row: [u32; 4],
    pub col: [u32; 4],
    pub packets_processed: u64,
    pub mscal_launches: u64,
    pub unpack_qwords: u64,
    pub path3_masked: bool,
    pub path3_unmask_event: bool,
    pub mskpath3_mask_count: u64,
    pub mskpath3_unmask_count: u64,
    pub flusha_count: u64,
    pub irq_pending: bool,
    pending_irq_on_idle: bool,
    transfer: VifTransfer,
}

impl Default for VifUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl VifUnit {
    pub fn new() -> Self {
        Self {
            stat: 0,
            fbrst: 0,
            err: 0,
            mark: 0,
            last_code: 0,
            cycle: 0x0101,
            mode: 0,
            base: 0,
            offset: 0,
            itop: 0,
            top: 0,
            tops: 0,
            mask: 0,
            row: [0; 4],
            col: [0; 4],
            packets_processed: 0,
            mscal_launches: 0,
            unpack_qwords: 0,
            path3_masked: false,
            path3_unmask_event: false,
            mskpath3_mask_count: 0,
            mskpath3_unmask_count: 0,
            flusha_count: 0,
            irq_pending: false,
            pending_irq_on_idle: false,
            transfer: VifTransfer::Idle,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Consumes and returns any pending VIF interrupt triggered by a `VIFcode` with bit 31 (`i=1`).
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        let pending = self.irq_pending;
        self.irq_pending = false;
        pending
    }

    #[inline]
    pub fn take_path3_unmask_event(&mut self) -> bool {
        let ev = self.path3_unmask_event;
        self.path3_unmask_event = false;
        ev
    }

    /// Reads a 32-bit VIF0/VIF1 MMIO register (`offset` relative to `0x1000_3800` or `0x1000_3C00`).
    pub fn read32(&self, offset: usize) -> u32 {
        match offset & 0x1F0 {
            0x000 => self.stat,
            0x020 => self.err,
            0x030 => self.mark,
            0x040 => self.cycle,
            0x050 => self.mode,
            0x070 => self.mask,
            0x080 => self.last_code,
            0x090 | 0x0D0 => self.itop as u32,
            0x0A0 => self.base as u32,
            0x0B0 => self.offset as u32,
            0x0C0 => self.tops as u32,
            0x0E0 => self.top as u32,
            0x100 => self.row[0],
            0x110 => self.row[1],
            0x120 => self.row[2],
            0x130 => self.row[3],
            0x140 => self.col[0],
            0x150 => self.col[1],
            0x160 => self.col[2],
            0x170 => self.col[3],
            _ => 0,
        }
    }

    /// Writes a 32-bit VIF0/VIF1 MMIO register (`offset` relative to `0x1000_3800` or `0x1000_3C00`).
    pub fn write32(&mut self, offset: usize, val: u32) {
        match offset & 0x1F0 {
            0x010 => {
                // FBRST: bit 0 = RST, bit 1 = FBK, bit 2 = STP, bit 3 = STC (clear INT/MRK/stall)
                self.fbrst = val;
                if (val & 1) != 0 {
                    self.stat = 0;
                    self.transfer = VifTransfer::Idle;
                    self.irq_pending = false;
                    self.pending_irq_on_idle = false;
                    self.path3_masked = false;
                    self.path3_unmask_event = false;
                }
                if (val & 8) != 0 {
                    self.stat &= !((1 << 6) | (1 << 11) | (1 << 12) | (1 << 13));
                }
            }
            0x020 => self.err = val,
            0x030 => {
                self.mark = val & 0xFFFF;
                self.stat &= !(1 << 6); // Clear MRK flag
            }
            _ => {}
        }
    }

    #[inline]
    fn finish_transfer(&mut self) {
        self.transfer = VifTransfer::Idle;
        if self.pending_irq_on_idle {
            self.pending_irq_on_idle = false;
            self.stat |= 1 << 11; // INT
            self.irq_pending = true;
        }
    }

    /// Writes a 32-bit VIF0/VIF1 MMIO register, forwarding to MTVU when active on VIF1.
    pub fn write32_with_gs(&mut self, offset: usize, val: u32, gs: Option<&mut GsState>) {
        self.write32(offset, val);
        if let Some(gs_ref) = gs
            && gs_ref.is_mtvu_active()
        {
            gs_ref.mtvu_push_vif1_write32(offset, val);
        }
    }

    /// Converts an in-progress `Unpack` transfer into `ShadowSkip` when attaching MTVU mid-stream.
    pub(crate) fn prepare_for_mtvu_shadow(&mut self) {
        if let VifTransfer::Unpack {
            qwords_remaining,
            byte_len,
            bytes_per_vec,
            ..
        } = self.transfer
        {
            let rem_bytes = (qwords_remaining * bytes_per_vec).saturating_sub(byte_len);
            let words_remaining = rem_bytes.div_ceil(4);
            self.transfer = if words_remaining == 0 {
                VifTransfer::Idle
            } else {
                VifTransfer::ShadowSkip { words_remaining }
            };
        }
    }

    /// O(1)-per-VIFcode EE shadow scanner for MTVU mode. Tracks `MSKPATH3`, `IRQ`, `MARK`,
    /// `STCYCL`, `BASE`/`OFFSET`/`TOPS`/`TOP`, and `DIRECT` `SIGNAL`/`FINISH`/`LABEL` without
    /// unpacking data or running VU1.
    fn shadow_scan_word(&mut self, word: u32, gs: &mut GsState) {
        match &mut self.transfer {
            VifTransfer::Idle => {
                let irq_bit = (word & 0x8000_0000) != 0;
                let cmd = ((word >> 24) & 0x7F) as u8;
                let num = ((word >> 16) & 0xFF) as usize;
                let imm = (word & 0xFFFF) as u16;
                self.last_code = word;
                self.packets_processed += 1;
                match cmd {
                    0x00 | 0x10 | 0x11 => {}
                    0x01 => self.cycle = imm as u32,
                    0x02 => self.offset = imm & 0x3FF,
                    0x03 => {
                        self.base = imm & 0x3FF;
                        self.tops = self.base;
                    }
                    0x04 => self.itop = imm & 0x3FF,
                    0x05 => self.mode = (imm & 3) as u32,
                    0x06 => {
                        let mask = (imm & 0x8000) != 0;
                        self.path3_masked = mask;
                        if mask {
                            self.mskpath3_mask_count += 1;
                        } else {
                            self.mskpath3_unmask_count += 1;
                            self.path3_unmask_event = true;
                        }
                    }
                    0x07 => {
                        self.mark = imm as u32;
                        self.stat |= 1 << 6;
                    }
                    0x13 => self.flusha_count += 1,
                    0x14 | 0x15 | 0x17 => {
                        self.mscal_launches += 1;
                        self.top = self.tops;
                        if self.offset != 0 {
                            self.tops = if self.tops == self.base {
                                self.base.wrapping_add(self.offset) & 0x3FF
                            } else {
                                self.base
                            };
                        }
                    }
                    0x20 => self.transfer = VifTransfer::StMask,
                    0x30 => self.transfer = VifTransfer::StRow { idx: 0 },
                    0x31 => self.transfer = VifTransfer::StCol { idx: 0 },
                    0x4A => {
                        let insns = if num == 0 { 256 } else { num };
                        self.transfer = VifTransfer::ShadowSkip {
                            words_remaining: insns * 2,
                        };
                    }
                    0x50 | 0x51 => {
                        let qwc = if imm == 0 { 65536 } else { imm as usize };
                        self.transfer = VifTransfer::Direct {
                            qwords_remaining: qwc,
                            word_acc: [0; 4],
                            word_idx: 0,
                        };
                    }
                    0x60..=0x7F => {
                        let format = cmd & 0xF;
                        let count = if num == 0 { 256 } else { num };
                        let bytes_per_vec = match format {
                            0x0 => 4,
                            0x1 => 2,
                            0x2 => 1,
                            0x4 => 8,
                            0x5 => 4,
                            0x6 => 2,
                            0x8 => 12,
                            0x9 => 6,
                            0xA => 3,
                            0xC => 16,
                            0xD => 8,
                            0xE => 4,
                            0xF => 2,
                            _ => 16,
                        };
                        let words_remaining = (count * bytes_per_vec).div_ceil(4);
                        self.transfer = VifTransfer::ShadowSkip { words_remaining };
                    }
                    _ => {}
                }
                if irq_bit {
                    if matches!(self.transfer, VifTransfer::Idle) {
                        self.stat |= 1 << 11;
                        self.irq_pending = true;
                    } else {
                        self.pending_irq_on_idle = true;
                    }
                }
            }
            VifTransfer::ShadowSkip { words_remaining }
            | VifTransfer::Mpg {
                words_remaining, ..
            } => {
                *words_remaining = words_remaining.saturating_sub(1);
                if *words_remaining == 0 {
                    self.finish_transfer();
                }
            }
            VifTransfer::StMask => {
                self.mask = word;
                self.finish_transfer();
            }
            VifTransfer::StRow { idx } => {
                self.row[*idx] = word;
                *idx += 1;
                if *idx >= 4 {
                    self.finish_transfer();
                }
            }
            VifTransfer::StCol { idx } => {
                self.col[*idx] = word;
                *idx += 1;
                if *idx >= 4 {
                    self.finish_transfer();
                }
            }
            VifTransfer::Direct {
                qwords_remaining,
                word_acc,
                word_idx,
            } => {
                word_acc[*word_idx] = word;
                *word_idx += 1;
                if *word_idx == 4 {
                    let mut qw_bytes = [0u8; 16];
                    qw_bytes[0..4].copy_from_slice(&word_acc[0].to_le_bytes());
                    qw_bytes[4..8].copy_from_slice(&word_acc[1].to_le_bytes());
                    qw_bytes[8..12].copy_from_slice(&word_acc[2].to_le_bytes());
                    qw_bytes[12..16].copy_from_slice(&word_acc[3].to_le_bytes());
                    gs.shadow_scan_direct_gif(&qw_bytes);
                    *word_idx = 0;
                    *qwords_remaining = qwords_remaining.saturating_sub(1);
                    if *qwords_remaining == 0 {
                        self.finish_transfer();
                    }
                }
            }
            VifTransfer::Unpack { .. } => {
                self.prepare_for_mtvu_shadow();
                self.shadow_scan_word(word, gs);
            }
        }
    }

    fn shadow_scan_bytes_slice(&mut self, data: &[u8], gs: &mut GsState) -> (usize, bool) {
        let len = data.len() & !3;
        let mut pos = 0usize;
        while pos < len {
            match &mut self.transfer {
                VifTransfer::ShadowSkip { words_remaining }
                | VifTransfer::Mpg {
                    words_remaining, ..
                } => {
                    let avail_words = (len - pos) >> 2;
                    let take = (*words_remaining).min(avail_words);
                    pos += take << 2;
                    *words_remaining -= take;
                    if *words_remaining == 0 {
                        self.finish_transfer();
                    }
                }
                VifTransfer::Direct {
                    qwords_remaining,
                    word_idx,
                    ..
                } if *word_idx == 0 && pos + 16 <= len => {
                    let count = (*qwords_remaining).min((len - pos) >> 4);
                    gs.shadow_scan_direct_gif(&data[pos..pos + count * 16]);
                    pos += count * 16;
                    *qwords_remaining -= count;
                    if *qwords_remaining == 0 {
                        self.finish_transfer();
                    }
                }
                _ => {
                    let word = u32::from_le_bytes([
                        data[pos],
                        data[pos + 1],
                        data[pos + 2],
                        data[pos + 3],
                    ]);
                    pos += 4;
                    self.shadow_scan_word(word, gs);
                    if self.take_path3_unmask_event() {
                        return (pos, true);
                    }
                }
            }
        }
        (pos, false)
    }

    /// Feeds one 128-bit qword (4 × 32-bit VIF words) from EE DMAC into the VIF unit.
    pub fn push_qword(&mut self, qw: u128, vu: &mut VuUnit, mut gs: Option<&mut GsState>) {
        let bytes = qw.to_le_bytes();
        if let Some(gs_ref) = gs.as_deref_mut()
            && gs_ref.is_mtvu_active()
        {
            let mut off = 0usize;
            while off < 16 {
                let (consumed, _) = self.shadow_scan_bytes_slice(&bytes[off..], gs_ref);
                if consumed == 0 {
                    break;
                }
                gs_ref.mtvu_push_vif1_slice(&bytes[off..off + consumed]);
                off += consumed;
            }
            return;
        }
        for chunk in bytes.as_chunks::<4>().0 {
            let word = u32::from_le_bytes(*chunk);
            self.push_word(word, vu, gs.as_deref_mut());
        }
    }

    /// High-throughput bulk VIF stream consumer for contiguous 32-bit-aligned DMA buffers.
    ///
    /// Returns `(bytes_consumed, hit_path3_unmask)` where `bytes_consumed` is always a multiple
    /// of 4. Fast-paths common unmasked `MODE=0` unpacks (`V4-32`, `V3-32`, `V2-32`, `V4-16`,
    /// `V4-8`, `V2-16`, `S-32`) and `DIRECT` GIF Path 2 transfers directly into `vu.data_mem` / `gs`.
    pub fn push_bytes_slice(
        &mut self,
        data: &[u8],
        vu: &mut VuUnit,
        mut gs: Option<&mut GsState>,
    ) -> (usize, bool) {
        if let Some(gs_ref) = gs.as_deref_mut()
            && gs_ref.is_mtvu_active()
        {
            let (consumed, hit_unmask) = self.shadow_scan_bytes_slice(data, gs_ref);
            if consumed > 0 {
                gs_ref.mtvu_push_vif1_slice(&data[..consumed]);
            }
            return (consumed, hit_unmask);
        }
        let len = data.len() & !3;
        let mut pos = 0usize;
        let dmem_qwords = vu.data_mem().len() >> 4;
        let dmem_qmask = (dmem_qwords - 1) as u16;

        while pos < len {
            match &mut self.transfer {
                VifTransfer::Direct {
                    qwords_remaining,
                    word_idx,
                    ..
                } if *word_idx == 0 && pos + 16 <= len => {
                    let count = (*qwords_remaining).min((len - pos) >> 4);
                    if let Some(gs_ref) = gs.as_deref_mut() {
                        gs_ref.push_gif_qwords_slice(&data[pos..pos + count * 16]);
                    }
                    pos += count * 16;
                    *qwords_remaining -= count;
                    if *qwords_remaining == 0 {
                        self.finish_transfer();
                    }
                    continue;
                }
                VifTransfer::Unpack {
                    dest_qword,
                    format,
                    usn,
                    masked,
                    qwords_remaining,
                    cycle_written,
                    byte_len,
                    ..
                } if !*masked && *byte_len == 0 && self.mode == 0 => {
                    let cl = (self.cycle & 0xFF) as u16;
                    let wl = ((self.cycle >> 8) & 0xFF) as u16;
                    let skip_active = wl > 0 && wl < cl;
                    let fmt = *format;
                    let is_usn = *usn;
                    let dmem = vu.data_mem_mut();

                    match fmt {
                        0xC if pos + 16 <= len => {
                            // V4-32: 16 bytes -> 16 bytes
                            if !skip_active {
                                let avail = (*qwords_remaining).min((len - pos) >> 4);
                                let mut rem = avail;
                                let mut dq = (*dest_qword) & dmem_qmask;
                                while rem > 0 {
                                    let run = rem.min(dmem_qwords - (dq as usize));
                                    let dst_b = (dq as usize) << 4;
                                    let bytes = run << 4;
                                    dmem[dst_b..dst_b + bytes]
                                        .copy_from_slice(&data[pos..pos + bytes]);
                                    pos += bytes;
                                    dq = dq.wrapping_add(run as u16) & dmem_qmask;
                                    rem -= run;
                                }
                                *dest_qword = dest_qword.wrapping_add(avail as u16);
                                *cycle_written = cycle_written.wrapping_add(avail as u16);
                                *qwords_remaining -= avail;
                                self.unpack_qwords += avail as u64;
                            } else {
                                let avail = (*qwords_remaining).min((len - pos) >> 4);
                                let skip = cl - wl;
                                for _ in 0..avail {
                                    let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                    dmem[dst_b..dst_b + 16].copy_from_slice(&data[pos..pos + 16]);
                                    pos += 16;
                                    *dest_qword = dest_qword.wrapping_add(1);
                                    *cycle_written += 1;
                                    if *cycle_written >= wl {
                                        *dest_qword = dest_qword.wrapping_add(skip);
                                        *cycle_written = 0;
                                    }
                                }
                                *qwords_remaining -= avail;
                                self.unpack_qwords += avail as u64;
                            }
                            if *qwords_remaining == 0 {
                                self.finish_transfer();
                            }
                            continue;
                        }
                        0x8 if pos + 12 <= len => {
                            // V3-32: 12 bytes -> [x, y, z, 0]
                            let avail = (*qwords_remaining).min((len - pos) / 12);
                            if !skip_active {
                                let mut rem = avail;
                                let mut dq = (*dest_qword) & dmem_qmask;
                                while rem > 0 {
                                    let run = rem.min(dmem_qwords - (dq as usize));
                                    let dst_b = (dq as usize) << 4;
                                    let dst_slice = &mut dmem[dst_b..dst_b + (run << 4)];
                                    let src_slice = &data[pos..pos + run * 12];
                                    if !crate::vif_asm::unpack_v3_32(dst_slice, src_slice, run) {
                                        for (d, s) in dst_slice
                                            .as_chunks_mut::<16>()
                                            .0
                                            .iter_mut()
                                            .zip(src_slice.as_chunks::<12>().0.iter())
                                        {
                                            d[0..12].copy_from_slice(s);
                                            d[12..16].fill(0);
                                        }
                                    }
                                    pos += run * 12;
                                    dq = dq.wrapping_add(run as u16) & dmem_qmask;
                                    rem -= run;
                                }
                                *dest_qword = dest_qword.wrapping_add(avail as u16);
                                *cycle_written = cycle_written.wrapping_add(avail as u16);
                            } else {
                                let skip = cl - wl;
                                for _ in 0..avail {
                                    let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                    dmem[dst_b..dst_b + 12].copy_from_slice(&data[pos..pos + 12]);
                                    dmem[dst_b + 12..dst_b + 16].fill(0);
                                    pos += 12;
                                    *dest_qword = dest_qword.wrapping_add(1);
                                    *cycle_written += 1;
                                    if *cycle_written >= wl {
                                        *dest_qword = dest_qword.wrapping_add(skip);
                                        *cycle_written = 0;
                                    }
                                }
                            }
                            *qwords_remaining -= avail;
                            self.unpack_qwords += avail as u64;
                            if *qwords_remaining == 0 {
                                self.finish_transfer();
                            }
                            continue;
                        }
                        0x4 if pos + 8 <= len => {
                            // V2-32: 8 bytes -> [x, y, 0, 0]
                            let avail = (*qwords_remaining).min((len - pos) >> 3);
                            if !skip_active {
                                let mut rem = avail;
                                let mut dq = (*dest_qword) & dmem_qmask;
                                while rem > 0 {
                                    let run = rem.min(dmem_qwords - (dq as usize));
                                    let dst_b = (dq as usize) << 4;
                                    for (d, s) in dmem[dst_b..dst_b + (run << 4)]
                                        .as_chunks_mut::<16>()
                                        .0
                                        .iter_mut()
                                        .zip(data[pos..pos + (run << 3)].as_chunks::<8>().0.iter())
                                    {
                                        d[0..8].copy_from_slice(s);
                                        d[8..16].fill(0);
                                    }
                                    pos += run << 3;
                                    dq = dq.wrapping_add(run as u16) & dmem_qmask;
                                    rem -= run;
                                }
                                *dest_qword = dest_qword.wrapping_add(avail as u16);
                                *cycle_written = cycle_written.wrapping_add(avail as u16);
                            } else {
                                let skip = cl - wl;
                                for _ in 0..avail {
                                    let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                    dmem[dst_b..dst_b + 8].copy_from_slice(&data[pos..pos + 8]);
                                    dmem[dst_b + 8..dst_b + 16].fill(0);
                                    pos += 8;
                                    *dest_qword = dest_qword.wrapping_add(1);
                                    *cycle_written += 1;
                                    if *cycle_written >= wl {
                                        *dest_qword = dest_qword.wrapping_add(skip);
                                        *cycle_written = 0;
                                    }
                                }
                            }
                            *qwords_remaining -= avail;
                            self.unpack_qwords += avail as u64;
                            if *qwords_remaining == 0 {
                                self.finish_transfer();
                            }
                            continue;
                        }
                        0xD if pos + 8 <= len => {
                            // V4-16: 8 bytes -> 4 × 32-bit sign/zero-extended lanes
                            let avail = (*qwords_remaining).min((len - pos) >> 3);
                            if !skip_active {
                                let mut rem = avail;
                                let mut dq = (*dest_qword) & dmem_qmask;
                                while rem > 0 {
                                    let run = rem.min(dmem_qwords - (dq as usize));
                                    let dst_b = (dq as usize) << 4;
                                    let dst_slice = &mut dmem[dst_b..dst_b + (run << 4)];
                                    let src_slice = &data[pos..pos + (run << 3)];
                                    if !crate::vif_asm::unpack_v4_16(
                                        dst_slice, src_slice, run, is_usn,
                                    ) {
                                        if is_usn {
                                            for (d, s) in dst_slice
                                                .as_chunks_mut::<16>()
                                                .0
                                                .iter_mut()
                                                .zip(src_slice.as_chunks::<8>().0.iter())
                                            {
                                                let w0 = u16::from_le_bytes([s[0], s[1]]) as u32;
                                                let w1 = u16::from_le_bytes([s[2], s[3]]) as u32;
                                                let w2 = u16::from_le_bytes([s[4], s[5]]) as u32;
                                                let w3 = u16::from_le_bytes([s[6], s[7]]) as u32;
                                                d[0..4].copy_from_slice(&w0.to_le_bytes());
                                                d[4..8].copy_from_slice(&w1.to_le_bytes());
                                                d[8..12].copy_from_slice(&w2.to_le_bytes());
                                                d[12..16].copy_from_slice(&w3.to_le_bytes());
                                            }
                                        } else {
                                            for (d, s) in dst_slice
                                                .as_chunks_mut::<16>()
                                                .0
                                                .iter_mut()
                                                .zip(src_slice.as_chunks::<8>().0.iter())
                                            {
                                                let w0 =
                                                    i16::from_le_bytes([s[0], s[1]]) as i32 as u32;
                                                let w1 =
                                                    i16::from_le_bytes([s[2], s[3]]) as i32 as u32;
                                                let w2 =
                                                    i16::from_le_bytes([s[4], s[5]]) as i32 as u32;
                                                let w3 =
                                                    i16::from_le_bytes([s[6], s[7]]) as i32 as u32;
                                                d[0..4].copy_from_slice(&w0.to_le_bytes());
                                                d[4..8].copy_from_slice(&w1.to_le_bytes());
                                                d[8..12].copy_from_slice(&w2.to_le_bytes());
                                                d[12..16].copy_from_slice(&w3.to_le_bytes());
                                            }
                                        }
                                    }
                                    pos += run << 3;
                                    dq = dq.wrapping_add(run as u16) & dmem_qmask;
                                    rem -= run;
                                }
                                *dest_qword = dest_qword.wrapping_add(avail as u16);
                                *cycle_written = cycle_written.wrapping_add(avail as u16);
                            } else {
                                let skip = cl - wl;
                                for _ in 0..avail {
                                    let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                    let s = &data[pos..pos + 8];
                                    let d = &mut dmem[dst_b..dst_b + 16];
                                    let (w0, w1, w2, w3) = if is_usn {
                                        (
                                            u16::from_le_bytes([s[0], s[1]]) as u32,
                                            u16::from_le_bytes([s[2], s[3]]) as u32,
                                            u16::from_le_bytes([s[4], s[5]]) as u32,
                                            u16::from_le_bytes([s[6], s[7]]) as u32,
                                        )
                                    } else {
                                        (
                                            i16::from_le_bytes([s[0], s[1]]) as i32 as u32,
                                            i16::from_le_bytes([s[2], s[3]]) as i32 as u32,
                                            i16::from_le_bytes([s[4], s[5]]) as i32 as u32,
                                            i16::from_le_bytes([s[6], s[7]]) as i32 as u32,
                                        )
                                    };
                                    d[0..4].copy_from_slice(&w0.to_le_bytes());
                                    d[4..8].copy_from_slice(&w1.to_le_bytes());
                                    d[8..12].copy_from_slice(&w2.to_le_bytes());
                                    d[12..16].copy_from_slice(&w3.to_le_bytes());
                                    pos += 8;
                                    *dest_qword = dest_qword.wrapping_add(1);
                                    *cycle_written += 1;
                                    if *cycle_written >= wl {
                                        *dest_qword = dest_qword.wrapping_add(skip);
                                        *cycle_written = 0;
                                    }
                                }
                            }
                            *qwords_remaining -= avail;
                            self.unpack_qwords += avail as u64;
                            if *qwords_remaining == 0 {
                                self.finish_transfer();
                            }
                            continue;
                        }
                        0xE => {
                            // V4-8: 4 bytes -> 4 × 32-bit sign/zero-extended lanes
                            let avail = (*qwords_remaining).min((len - pos) >> 2);
                            if !skip_active {
                                let mut rem = avail;
                                let mut dq = (*dest_qword) & dmem_qmask;
                                while rem > 0 {
                                    let run = rem.min(dmem_qwords - (dq as usize));
                                    let dst_b = (dq as usize) << 4;
                                    let dst_slice = &mut dmem[dst_b..dst_b + (run << 4)];
                                    let src_slice = &data[pos..pos + (run << 2)];
                                    if !crate::vif_asm::unpack_v4_8(
                                        dst_slice, src_slice, run, is_usn,
                                    ) {
                                        if is_usn {
                                            for (d, s) in dst_slice
                                                .as_chunks_mut::<16>()
                                                .0
                                                .iter_mut()
                                                .zip(src_slice.as_chunks::<4>().0.iter())
                                            {
                                                d[0..4]
                                                    .copy_from_slice(&(s[0] as u32).to_le_bytes());
                                                d[4..8]
                                                    .copy_from_slice(&(s[1] as u32).to_le_bytes());
                                                d[8..12]
                                                    .copy_from_slice(&(s[2] as u32).to_le_bytes());
                                                d[12..16]
                                                    .copy_from_slice(&(s[3] as u32).to_le_bytes());
                                            }
                                        } else {
                                            for (d, s) in dst_slice
                                                .as_chunks_mut::<16>()
                                                .0
                                                .iter_mut()
                                                .zip(src_slice.as_chunks::<4>().0.iter())
                                            {
                                                d[0..4].copy_from_slice(
                                                    &((s[0] as i8) as i32 as u32).to_le_bytes(),
                                                );
                                                d[4..8].copy_from_slice(
                                                    &((s[1] as i8) as i32 as u32).to_le_bytes(),
                                                );
                                                d[8..12].copy_from_slice(
                                                    &((s[2] as i8) as i32 as u32).to_le_bytes(),
                                                );
                                                d[12..16].copy_from_slice(
                                                    &((s[3] as i8) as i32 as u32).to_le_bytes(),
                                                );
                                            }
                                        }
                                    }
                                    pos += run << 2;
                                    dq = dq.wrapping_add(run as u16) & dmem_qmask;
                                    rem -= run;
                                }
                                *dest_qword = dest_qword.wrapping_add(avail as u16);
                                *cycle_written = cycle_written.wrapping_add(avail as u16);
                            } else {
                                let skip = cl - wl;
                                for _ in 0..avail {
                                    let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                    let s = &data[pos..pos + 4];
                                    let d = &mut dmem[dst_b..dst_b + 16];
                                    if is_usn {
                                        d[0..4].copy_from_slice(&(s[0] as u32).to_le_bytes());
                                        d[4..8].copy_from_slice(&(s[1] as u32).to_le_bytes());
                                        d[8..12].copy_from_slice(&(s[2] as u32).to_le_bytes());
                                        d[12..16].copy_from_slice(&(s[3] as u32).to_le_bytes());
                                    } else {
                                        d[0..4].copy_from_slice(
                                            &((s[0] as i8) as i32 as u32).to_le_bytes(),
                                        );
                                        d[4..8].copy_from_slice(
                                            &((s[1] as i8) as i32 as u32).to_le_bytes(),
                                        );
                                        d[8..12].copy_from_slice(
                                            &((s[2] as i8) as i32 as u32).to_le_bytes(),
                                        );
                                        d[12..16].copy_from_slice(
                                            &((s[3] as i8) as i32 as u32).to_le_bytes(),
                                        );
                                    }
                                    pos += 4;
                                    *dest_qword = dest_qword.wrapping_add(1);
                                    *cycle_written += 1;
                                    if *cycle_written >= wl {
                                        *dest_qword = dest_qword.wrapping_add(skip);
                                        *cycle_written = 0;
                                    }
                                }
                            }
                            *qwords_remaining -= avail;
                            self.unpack_qwords += avail as u64;
                            if *qwords_remaining == 0 {
                                self.finish_transfer();
                            }
                            continue;
                        }
                        0x9 if pos + 6 <= len => {
                            // V3-16: 6 bytes -> [x, y, z, 0]
                            let avail = (*qwords_remaining).min((len - pos) / 6);
                            let take = if avail == *qwords_remaining {
                                avail
                            } else {
                                avail & !1
                            };
                            if take > 0 {
                                if !skip_active {
                                    let mut rem = take;
                                    let mut dq = (*dest_qword) & dmem_qmask;
                                    while rem > 0 {
                                        let run = rem.min(dmem_qwords - (dq as usize));
                                        let dst_b = (dq as usize) << 4;
                                        let dst_slice = &mut dmem[dst_b..dst_b + (run << 4)];
                                        let src_slice = &data[pos..pos + run * 6];
                                        if !crate::vif_asm::unpack_v3_16(
                                            dst_slice, src_slice, run, is_usn,
                                        ) {
                                            if is_usn {
                                                for (d, s) in dst_slice
                                                    .as_chunks_mut::<16>()
                                                    .0
                                                    .iter_mut()
                                                    .zip(src_slice.as_chunks::<6>().0.iter())
                                                {
                                                    d[0..4].copy_from_slice(
                                                        &(u16::from_le_bytes([s[0], s[1]]) as u32)
                                                            .to_le_bytes(),
                                                    );
                                                    d[4..8].copy_from_slice(
                                                        &(u16::from_le_bytes([s[2], s[3]]) as u32)
                                                            .to_le_bytes(),
                                                    );
                                                    d[8..12].copy_from_slice(
                                                        &(u16::from_le_bytes([s[4], s[5]]) as u32)
                                                            .to_le_bytes(),
                                                    );
                                                    d[12..16].fill(0);
                                                }
                                            } else {
                                                for (d, s) in dst_slice
                                                    .as_chunks_mut::<16>()
                                                    .0
                                                    .iter_mut()
                                                    .zip(src_slice.as_chunks::<6>().0.iter())
                                                {
                                                    d[0..4].copy_from_slice(
                                                        &(i16::from_le_bytes([s[0], s[1]]) as i32
                                                            as u32)
                                                            .to_le_bytes(),
                                                    );
                                                    d[4..8].copy_from_slice(
                                                        &(i16::from_le_bytes([s[2], s[3]]) as i32
                                                            as u32)
                                                            .to_le_bytes(),
                                                    );
                                                    d[8..12].copy_from_slice(
                                                        &(i16::from_le_bytes([s[4], s[5]]) as i32
                                                            as u32)
                                                            .to_le_bytes(),
                                                    );
                                                    d[12..16].fill(0);
                                                }
                                            }
                                        }
                                        pos += run * 6;
                                        dq = dq.wrapping_add(run as u16) & dmem_qmask;
                                        rem -= run;
                                    }
                                    *dest_qword = dest_qword.wrapping_add(take as u16);
                                    *cycle_written = cycle_written.wrapping_add(take as u16);
                                } else {
                                    let skip = cl - wl;
                                    for _ in 0..take {
                                        let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                        let s = &data[pos..pos + 6];
                                        let d = &mut dmem[dst_b..dst_b + 16];
                                        let (e0, e1, e2) = if is_usn {
                                            (
                                                u16::from_le_bytes([s[0], s[1]]) as u32,
                                                u16::from_le_bytes([s[2], s[3]]) as u32,
                                                u16::from_le_bytes([s[4], s[5]]) as u32,
                                            )
                                        } else {
                                            (
                                                i16::from_le_bytes([s[0], s[1]]) as i32 as u32,
                                                i16::from_le_bytes([s[2], s[3]]) as i32 as u32,
                                                i16::from_le_bytes([s[4], s[5]]) as i32 as u32,
                                            )
                                        };
                                        d[0..4].copy_from_slice(&e0.to_le_bytes());
                                        d[4..8].copy_from_slice(&e1.to_le_bytes());
                                        d[8..12].copy_from_slice(&e2.to_le_bytes());
                                        d[12..16].fill(0);
                                        pos += 6;
                                        *dest_qword = dest_qword.wrapping_add(1);
                                        *cycle_written += 1;
                                        if *cycle_written >= wl {
                                            *dest_qword = dest_qword.wrapping_add(skip);
                                            *cycle_written = 0;
                                        }
                                    }
                                }
                                *qwords_remaining -= take;
                                self.unpack_qwords += take as u64;
                                if *qwords_remaining == 0 {
                                    pos = (pos + 3) & !3;
                                    self.finish_transfer();
                                }
                                continue;
                            }
                        }
                        0xA if pos + 3 <= len => {
                            // V3-8: 3 bytes -> [x, y, z, 0]
                            let avail = (*qwords_remaining).min((len - pos) / 3);
                            let skip = if skip_active { cl - wl } else { 0 };
                            let take = if avail == *qwords_remaining {
                                avail
                            } else {
                                avail & !3
                            };
                            if take > 0 {
                                for _ in 0..take {
                                    let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                    let s = &data[pos..pos + 3];
                                    let d = &mut dmem[dst_b..dst_b + 16];
                                    let (e0, e1, e2) = if is_usn {
                                        (s[0] as u32, s[1] as u32, s[2] as u32)
                                    } else {
                                        (
                                            (s[0] as i8) as i32 as u32,
                                            (s[1] as i8) as i32 as u32,
                                            (s[2] as i8) as i32 as u32,
                                        )
                                    };
                                    d[0..4].copy_from_slice(&e0.to_le_bytes());
                                    d[4..8].copy_from_slice(&e1.to_le_bytes());
                                    d[8..12].copy_from_slice(&e2.to_le_bytes());
                                    d[12..16].fill(0);
                                    pos += 3;
                                    *dest_qword = dest_qword.wrapping_add(1);
                                    *cycle_written += 1;
                                    if skip_active && *cycle_written >= wl {
                                        *dest_qword = dest_qword.wrapping_add(skip);
                                        *cycle_written = 0;
                                    }
                                }
                                *qwords_remaining -= take;
                                self.unpack_qwords += take as u64;
                                if *qwords_remaining == 0 {
                                    pos = (pos + 3) & !3;
                                    self.finish_transfer();
                                }
                                continue;
                            }
                        }
                        0x5 => {
                            // V2-16: 4 bytes -> [x, y, 0, 0]
                            let avail = (*qwords_remaining).min((len - pos) >> 2);
                            if !skip_active {
                                let mut rem = avail;
                                let mut dq = (*dest_qword) & dmem_qmask;
                                while rem > 0 {
                                    let run = rem.min(dmem_qwords - (dq as usize));
                                    let dst_b = (dq as usize) << 4;
                                    if is_usn {
                                        for (d, s) in dmem[dst_b..dst_b + (run << 4)]
                                            .as_chunks_mut::<16>()
                                            .0
                                            .iter_mut()
                                            .zip(
                                                data[pos..pos + (run << 2)]
                                                    .as_chunks::<4>()
                                                    .0
                                                    .iter(),
                                            )
                                        {
                                            d[0..4].copy_from_slice(
                                                &(u16::from_le_bytes([s[0], s[1]]) as u32)
                                                    .to_le_bytes(),
                                            );
                                            d[4..8].copy_from_slice(
                                                &(u16::from_le_bytes([s[2], s[3]]) as u32)
                                                    .to_le_bytes(),
                                            );
                                            d[8..16].fill(0);
                                        }
                                    } else {
                                        for (d, s) in dmem[dst_b..dst_b + (run << 4)]
                                            .as_chunks_mut::<16>()
                                            .0
                                            .iter_mut()
                                            .zip(
                                                data[pos..pos + (run << 2)]
                                                    .as_chunks::<4>()
                                                    .0
                                                    .iter(),
                                            )
                                        {
                                            d[0..4].copy_from_slice(
                                                &(i16::from_le_bytes([s[0], s[1]]) as i32 as u32)
                                                    .to_le_bytes(),
                                            );
                                            d[4..8].copy_from_slice(
                                                &(i16::from_le_bytes([s[2], s[3]]) as i32 as u32)
                                                    .to_le_bytes(),
                                            );
                                            d[8..16].fill(0);
                                        }
                                    }
                                    pos += run << 2;
                                    dq = dq.wrapping_add(run as u16) & dmem_qmask;
                                    rem -= run;
                                }
                                *dest_qword = dest_qword.wrapping_add(avail as u16);
                                *cycle_written = cycle_written.wrapping_add(avail as u16);
                            } else {
                                let skip = cl - wl;
                                for _ in 0..avail {
                                    let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                    let r0 = u16::from_le_bytes([data[pos], data[pos + 1]]);
                                    let r1 = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
                                    let e0 = if is_usn {
                                        r0 as u32
                                    } else {
                                        (r0 as i16) as i32 as u32
                                    };
                                    let e1 = if is_usn {
                                        r1 as u32
                                    } else {
                                        (r1 as i16) as i32 as u32
                                    };
                                    dmem[dst_b..dst_b + 4].copy_from_slice(&e0.to_le_bytes());
                                    dmem[dst_b + 4..dst_b + 8].copy_from_slice(&e1.to_le_bytes());
                                    dmem[dst_b + 8..dst_b + 16].fill(0);
                                    pos += 4;
                                    *dest_qword = dest_qword.wrapping_add(1);
                                    *cycle_written += 1;
                                    if *cycle_written >= wl {
                                        *dest_qword = dest_qword.wrapping_add(skip);
                                        *cycle_written = 0;
                                    }
                                }
                            }
                            *qwords_remaining -= avail;
                            self.unpack_qwords += avail as u64;
                            if *qwords_remaining == 0 {
                                self.finish_transfer();
                            }
                            continue;
                        }
                        0x0 => {
                            // S-32: 4 bytes -> [w, w, w, w]
                            let avail = (*qwords_remaining).min((len - pos) >> 2);
                            let skip = if skip_active { cl - wl } else { 0 };
                            for _ in 0..avail {
                                let dst_b = ((*dest_qword & dmem_qmask) as usize) << 4;
                                let b = &data[pos..pos + 4];
                                dmem[dst_b..dst_b + 4].copy_from_slice(b);
                                dmem[dst_b + 4..dst_b + 8].copy_from_slice(b);
                                dmem[dst_b + 8..dst_b + 12].copy_from_slice(b);
                                dmem[dst_b + 12..dst_b + 16].copy_from_slice(b);
                                pos += 4;
                                *dest_qword = dest_qword.wrapping_add(1);
                                *cycle_written += 1;
                                if skip_active && *cycle_written >= wl {
                                    *dest_qword = dest_qword.wrapping_add(skip);
                                    *cycle_written = 0;
                                }
                            }
                            *qwords_remaining -= avail;
                            self.unpack_qwords += avail as u64;
                            if *qwords_remaining == 0 {
                                self.finish_transfer();
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }

            let word = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
            pos += 4;
            self.push_word(word, vu, gs.as_deref_mut());
            if self.take_path3_unmask_event() {
                return (pos, true);
            }
        }
        (pos, false)
    }

    /// Feeds one 32-bit word into the VIF command/data state machine.
    pub fn push_word(&mut self, word: u32, vu: &mut VuUnit, mut gs: Option<&mut GsState>) {
        if let Some(gs_ref) = gs.as_deref_mut()
            && gs_ref.is_mtvu_active()
        {
            self.shadow_scan_word(word, gs_ref);
            gs_ref.mtvu_push_vif1_word(word);
            return;
        }
        match &mut self.transfer {
            VifTransfer::Idle => self.decode_vifcode(word, vu, gs),
            VifTransfer::Mpg {
                dest_byte,
                words_remaining,
            } => {
                vu.write_code_word(*dest_byte, word);
                *dest_byte = dest_byte.wrapping_add(4);
                *words_remaining = words_remaining.saturating_sub(1);
                if *words_remaining == 0 {
                    self.finish_transfer();
                }
            }
            VifTransfer::StRow { idx } => {
                self.row[*idx] = word;
                *idx += 1;
                if *idx >= 4 {
                    self.finish_transfer();
                }
            }
            VifTransfer::StCol { idx } => {
                self.col[*idx] = word;
                *idx += 1;
                if *idx >= 4 {
                    self.finish_transfer();
                }
            }
            VifTransfer::StMask => {
                self.mask = word;
                self.finish_transfer();
            }
            VifTransfer::Direct {
                qwords_remaining,
                word_acc,
                word_idx,
            } => {
                word_acc[*word_idx] = word;
                *word_idx += 1;
                if *word_idx == 4 {
                    let qw = (word_acc[0] as u128)
                        | ((word_acc[1] as u128) << 32)
                        | ((word_acc[2] as u128) << 64)
                        | ((word_acc[3] as u128) << 96);
                    if let Some(gs) = gs {
                        gs.push_gif_qword(qw);
                    }
                    *word_idx = 0;
                    *qwords_remaining = qwords_remaining.saturating_sub(1);
                    if *qwords_remaining == 0 {
                        self.finish_transfer();
                    }
                }
            }
            VifTransfer::Unpack { .. } => self.feed_unpack_word(word, vu),
            VifTransfer::ShadowSkip { words_remaining } => {
                *words_remaining = words_remaining.saturating_sub(1);
                if *words_remaining == 0 {
                    self.finish_transfer();
                }
            }
        }
    }

    fn feed_unpack_word(&mut self, word: u32, vu: &mut VuUnit) {
        let word_bytes = word.to_le_bytes();
        let mut cursor = 0usize;
        let cl = (self.cycle & 0xFF) as u16;
        let wl = ((self.cycle >> 8) & 0xFF) as u16;
        let mode = self.mode;
        let mask_reg = self.mask;

        while cursor < 4 {
            let VifTransfer::Unpack {
                dest_qword,
                format,
                usn,
                masked,
                qwords_remaining,
                cycle_written,
                byte_acc,
                byte_len,
                bytes_per_vec,
            } = &mut self.transfer
            else {
                break;
            };

            let need = (*bytes_per_vec).saturating_sub(*byte_len);
            let take = need.min(4 - cursor);
            byte_acc[*byte_len..*byte_len + take]
                .copy_from_slice(&word_bytes[cursor..cursor + take]);
            *byte_len += take;
            cursor += take;

            if *byte_len < *bytes_per_vec {
                continue;
            }

            let mut lanes = unpack_vector_lanes(*format, *usn, byte_acc);
            let cycle_idx = (*cycle_written).min(3) as u32;
            let existing = if *masked {
                let b = vu.read_data_qword(*dest_qword).to_le_bytes();
                [
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                ]
            } else {
                [0; 4]
            };

            for i in 0..4usize {
                let m = if *masked {
                    (mask_reg >> (cycle_idx * 8 + (i as u32) * 2)) & 3
                } else {
                    0
                };
                match m {
                    0 => {
                        if mode == 1 {
                            lanes[i] = lanes[i].wrapping_add(self.row[i]);
                        } else if mode == 2 {
                            lanes[i] = lanes[i].wrapping_add(self.row[i]);
                            self.row[i] = lanes[i];
                        }
                    }
                    1 => lanes[i] = self.row[i],
                    2 => lanes[i] = self.col[cycle_idx as usize],
                    _ => lanes[i] = existing[i],
                }
            }

            let qw = (lanes[0] as u128)
                | ((lanes[1] as u128) << 32)
                | ((lanes[2] as u128) << 64)
                | ((lanes[3] as u128) << 96);
            vu.write_data_qword(*dest_qword, qw);
            self.unpack_qwords += 1;

            *dest_qword = dest_qword.wrapping_add(1);
            *cycle_written += 1;
            if wl > 0 && wl < cl && *cycle_written >= wl {
                *dest_qword = dest_qword.wrapping_add(cl - wl);
                *cycle_written = 0;
            }

            *byte_len = 0;
            *qwords_remaining = qwords_remaining.saturating_sub(1);
            if *qwords_remaining == 0 {
                self.finish_transfer();
                break;
            }
        }
    }

    fn launch_vu(&mut self, entry_pc: u16, vu: &mut VuUnit, gs: Option<&mut GsState>) {
        self.mscal_launches += 1;
        // Latch current double-buffer TOPS -> TOP and ITOP -> VU1 XTOP/XITOP, then flip TOPS!
        self.top = self.tops;
        vu.xtop = self.top;
        vu.xitop = self.itop;
        if self.offset != 0 {
            self.tops = if self.tops == self.base {
                self.base.wrapping_add(self.offset) & 0x3FF
            } else {
                self.base
            };
        }
        vu.run_microprogram(entry_pc, gs, 65_536);
    }

    fn decode_vifcode(&mut self, word: u32, vu: &mut VuUnit, gs: Option<&mut GsState>) {
        let irq_bit = (word & 0x8000_0000) != 0;
        let cmd = ((word >> 24) & 0x7F) as u8;
        let num = ((word >> 16) & 0xFF) as usize;
        let imm = (word & 0xFFFF) as u16;
        self.last_code = word;
        self.packets_processed += 1;

        match cmd {
            0x00 => {} // NOP
            0x01 => self.cycle = imm as u32,
            0x02 => self.offset = imm & 0x3FF,
            0x03 => {
                self.base = imm & 0x3FF;
                self.tops = self.base;
            }
            0x04 => self.itop = imm & 0x3FF,
            0x05 => self.mode = (imm & 3) as u32,
            0x06 => {
                // MSKPATH3: bit 15 of imm masks/unmasks GIF Path 3!
                let mask = (imm & 0x8000) != 0;
                self.path3_masked = mask;
                if mask {
                    self.mskpath3_mask_count += 1;
                } else {
                    self.mskpath3_unmask_count += 1;
                    self.path3_unmask_event = true;
                }
            }
            0x07 => {
                self.mark = imm as u32;
                self.stat |= 1 << 6; // MRK
            }
            0x10 | 0x11 => {} // FLUSHE / FLUSH
            0x13 => {
                self.flusha_count += 1; // FLUSHA
            }
            0x14 | 0x15 => self.launch_vu(imm, vu, gs), // MSCAL / MSCALF
            0x17 => {
                // MSCNT: continue VU microprogram from current PC
                let pc = vu.pc;
                self.launch_vu(pc, vu, gs);
            }
            0x20 => self.transfer = VifTransfer::StMask,
            0x30 => self.transfer = VifTransfer::StRow { idx: 0 },
            0x31 => self.transfer = VifTransfer::StCol { idx: 0 },
            0x4A => {
                // MPG: upload `num` 64-bit VLIW instructions (0 = 256) to VU code memory at `imm * 8`
                let insns = if num == 0 { 256 } else { num };
                self.transfer = VifTransfer::Mpg {
                    dest_byte: (imm as usize) * 8,
                    words_remaining: insns * 2,
                };
            }
            0x50 | 0x51 => {
                // DIRECT / DIRECTHL: forward `imm` qwords (0 = 65536) directly to GIF Path 2
                let qwc = if imm == 0 { 65536 } else { imm as usize };
                self.transfer = VifTransfer::Direct {
                    qwords_remaining: qwc,
                    word_acc: [0; 4],
                    word_idx: 0,
                };
            }
            0x60..=0x7F => {
                // UNPACK: vn/vl in low 4 bits (`cmd & 0xF`), `num` vectors (0 = 256)
                // imm bit 15 = FLG (add TOPS), bit 14 = USN (1=unsigned, 0=signed)
                let format = cmd & 0xF;
                let masked = (cmd & 0x10) != 0;
                let count = if num == 0 { 256 } else { num };
                let flg = (imm & 0x8000) != 0;
                let usn = (imm & 0x4000) != 0;
                let addr = (imm & 0x3FF).wrapping_add(if flg { self.tops } else { 0 }) & 0x3FF;
                let bytes_per_vec = match format {
                    0x0 => 4,  // S-32
                    0x1 => 2,  // S-16
                    0x2 => 1,  // S-8
                    0x4 => 8,  // V2-32
                    0x5 => 4,  // V2-16
                    0x6 => 2,  // V2-8
                    0x8 => 12, // V3-32
                    0x9 => 6,  // V3-16
                    0xA => 3,  // V3-8
                    0xC => 16, // V4-32
                    0xD => 8,  // V4-16
                    0xE => 4,  // V4-8
                    0xF => 2,  // V4-5 (RGBA5551)
                    _ => 16,
                };
                self.transfer = VifTransfer::Unpack {
                    dest_qword: addr,
                    format,
                    usn,
                    masked,
                    qwords_remaining: count,
                    cycle_written: 0,
                    byte_acc: [0; 16],
                    byte_len: 0,
                    bytes_per_vec,
                };
            }
            _ => {}
        }

        if irq_bit {
            if matches!(self.transfer, VifTransfer::Idle) {
                self.stat |= 1 << 11; // INT
                self.irq_pending = true;
            } else {
                self.pending_irq_on_idle = true;
            }
        }
    }
}

#[inline]
fn ext16(raw: u16, usn: bool) -> u32 {
    if usn {
        raw as u32
    } else {
        (raw as i16) as i32 as u32
    }
}

#[inline]
fn ext8(raw: u8, usn: bool) -> u32 {
    if usn {
        raw as u32
    } else {
        (raw as i8) as i32 as u32
    }
}

fn unpack_vector_lanes(format: u8, usn: bool, b: &[u8; 16]) -> [u32; 4] {
    let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    match format {
        0x0 => [u32_at(0); 4],                                       // S-32
        0x1 => [ext16(u16_at(0), usn); 4],                           // S-16
        0x2 => [ext8(b[0], usn); 4],                                 // S-8
        0x4 => [u32_at(0), u32_at(4), 0, 0],                         // V2-32
        0x5 => [ext16(u16_at(0), usn), ext16(u16_at(2), usn), 0, 0], // V2-16
        0x6 => [ext8(b[0], usn), ext8(b[1], usn), 0, 0],             // V2-8
        0x8 => [u32_at(0), u32_at(4), u32_at(8), 0],                 // V3-32
        0x9 => [
            ext16(u16_at(0), usn),
            ext16(u16_at(2), usn),
            ext16(u16_at(4), usn),
            0,
        ], // V3-16
        0xA => [ext8(b[0], usn), ext8(b[1], usn), ext8(b[2], usn), 0], // V3-8
        0xC => [u32_at(0), u32_at(4), u32_at(8), u32_at(12)],        // V4-32
        0xD => [
            ext16(u16_at(0), usn),
            ext16(u16_at(2), usn),
            ext16(u16_at(4), usn),
            ext16(u16_at(6), usn),
        ], // V4-16
        0xE => [
            ext8(b[0], usn),
            ext8(b[1], usn),
            ext8(b[2], usn),
            ext8(b[3], usn),
        ], // V4-8
        0xF => {
            // V4-5: RGBA5551 -> [R<<3, G<<3, B<<3, A<<7]
            let p = u16_at(0);
            let r = ((p & 0x1F) as u32) << 3;
            let g = (((p >> 5) & 0x1F) as u32) << 3;
            let b_ch = (((p >> 10) & 0x1F) as u32) << 3;
            let a = (((p >> 15) & 1) as u32) << 7;
            [r, g, b_ch, a]
        }
        _ => [u32_at(0), u32_at(4), u32_at(8), u32_at(12)],
    }
}
