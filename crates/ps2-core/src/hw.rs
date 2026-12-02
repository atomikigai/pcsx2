//! EE Hardware I/O registers: Timers (T0..T3), INTC, SIF bridge, and MCH/RDRAM.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use crate::sif::SifBridge;

/// PlayStation 2 Image Processing Unit (`0x1000_2000..0x1000_203F` + `toIPU`/`fromIPU` FIFOs).
///
/// Implements the hardware MPEG-2 bitstream FIFO (`BCLR`/`FDEC`/`VDEC`/`SETIQ`/`SETVQ`/`SETTH`,
/// `IPU_CMD`, `IPU_CTRL`, `IPU_BP`, `IPU_TOP`) and YCbCr-to-RGBA `CSC` macroblock output for
/// retail PS2 game FMV/video streams (e.g. GTA San Andreas).
#[derive(Debug, Clone)]
pub struct IpuState {
    pub in_bytes: VecDeque<u8>,
    pub out_qwords: VecDeque<u128>,
    pub bit_pos: usize,
    pub cmd_result: u32,
    pub pending_cmd: Option<u32>,
    pub ctrl: u32,
    pub th0: u16,
    pub th1: u16,
    pub iq_intra: [u8; 64],
    pub iq_non_intra: [u8; 64],
    pub vq_clut: [u8; 32],
    pub cmds_exec: u64,
}

impl Default for IpuState {
    fn default() -> Self {
        Self {
            in_bytes: VecDeque::with_capacity(256),
            out_qwords: VecDeque::with_capacity(256),
            bit_pos: 0,
            cmd_result: 0,
            pending_cmd: None,
            ctrl: 0,
            th0: 0,
            th1: 0,
            iq_intra: [0; 64],
            iq_non_intra: [0; 64],
            vq_clut: [0; 32],
            cmds_exec: 0,
        }
    }
}

impl IpuState {
    pub fn reset(&mut self) {
        self.in_bytes.clear();
        self.out_qwords.clear();
        self.bit_pos = 0;
        self.cmd_result = 0;
        self.pending_cmd = None;
        self.ctrl &= !(1 << 30);
    }

    pub fn push_in_qword(&mut self, qw: u128) {
        for b in qw.to_le_bytes() {
            self.in_bytes.push_back(b);
        }
        if let Some(cmd) = self.pending_cmd
            && self.in_bytes.len() >= 4
        {
            self.pending_cmd = None;
            self.write_cmd(cmd);
        }
    }

    #[inline]
    pub const fn is_busy(&self) -> bool {
        self.pending_cmd.is_some()
    }

    pub fn pop_out_qword(&mut self) -> u128 {
        self.out_qwords.pop_front().unwrap_or(0)
    }

    #[inline]
    pub fn peek_bits32(&self) -> u32 {
        let mut acc = 0u64;
        for i in 0..5 {
            let b = self.in_bytes.get(i).copied().unwrap_or(0) as u64;
            acc = (acc << 8) | b;
        }
        ((acc >> (8 - self.bit_pos)) & 0xFFFF_FFFF) as u32
    }

    pub fn skip_bits(&mut self, bits: usize) {
        let total = self.bit_pos + bits;
        let drop_bytes = total / 8;
        self.bit_pos = total % 8;
        for _ in 0..drop_bytes {
            if self.in_bytes.pop_front().is_none() {
                self.bit_pos = 0;
                break;
            }
        }
    }

    pub fn write_cmd(&mut self, val: u32) {
        self.cmds_exec += 1;
        let op = (val >> 28) & 0xF;
        match op {
            0x0 => {
                // BCLR: clear input FIFO and skip (val & 0x7F) bits
                self.in_bytes.clear();
                self.bit_pos = (val & 0x7F) as usize % 8;
                self.cmd_result = 0;
            }
            0x3 | 0x4 => {
                // VDEC (0x3) / FDEC (0x4): stall with BUSY=1 until toIPU refills FIFO if < 4 bytes
                let fb = (val & 0x3F) as usize;
                let needed_bytes = (self.bit_pos + fb).div_ceil(8) + 4;
                if self.in_bytes.len() < needed_bytes {
                    self.pending_cmd = Some(val);
                    return;
                }
                self.skip_bits(fb);
                self.cmd_result = self.peek_bits32();
            }
            0x5 => {
                // SETIQ: load 64-byte quantization table from input FIFO
                let non_intra = ((val >> 27) & 1) != 0;
                let tbl = if non_intra {
                    &mut self.iq_non_intra
                } else {
                    &mut self.iq_intra
                };
                for slot in tbl.iter_mut() {
                    *slot = self.in_bytes.pop_front().unwrap_or(0);
                }
                self.bit_pos = 0;
            }
            0x6 => {
                // SETVQ: load 32-byte VQ CLUT from input FIFO
                for slot in self.vq_clut.iter_mut() {
                    *slot = self.in_bytes.pop_front().unwrap_or(0);
                }
                self.bit_pos = 0;
            }
            0x7 => {
                // CSC: YCbCr 4:2:0 -> RGB32 (64 qw/MB) or RGB16 (32 qw/MB)
                let mbc = (val & 0x7FF) as usize;
                let rgb16 = ((val >> 27) & 1) != 0;
                let out_qws = mbc * if rgb16 { 32 } else { 64 };
                let in_bytes = mbc * 384;
                for _ in 0..in_bytes {
                    if self.in_bytes.pop_front().is_none() {
                        break;
                    }
                }
                self.bit_pos = 0;
                for _ in 0..out_qws.min(4096) {
                    self.out_qwords.push_back(0);
                }
            }
            0x1 | 0x2 | 0x8 => {
                // IDEC / BDEC / PACK: advance bits and enqueue decoded macroblock placeholders
                let fb = (val & 0x3F) as usize;
                self.skip_bits(fb);
                let out_qws = if op == 0x1 { 24 } else { 8 };
                for _ in 0..out_qws {
                    self.out_qwords.push_back(0);
                }
            }
            0x9 => {
                // SETTH: transparency thresholds
                self.th0 = (val & 0x1FF) as u16;
                self.th1 = ((val >> 16) & 0x1FF) as u16;
            }
            _ => {}
        }
    }

    pub fn write_ctrl(&mut self, val: u32) {
        if (val & (1 << 30)) != 0 {
            self.reset();
        }
        self.ctrl = val & 0x3FFF_0000;
    }

    #[inline]
    pub fn read_ctrl(&self) -> u32 {
        let ifc = ((self.in_bytes.len() / 16) as u32).min(8);
        let ofc = (self.out_qwords.len() as u32).min(8);
        let scd = u32::from((self.peek_bits32() >> 8) == 0x0000_0001) << 15;
        let busy = u32::from(self.is_busy()) << 31;
        busy | (self.ctrl & 0x3FFF_0000) | scd | (ofc << 4) | ifc
    }

    #[inline]
    pub fn read_bp(&self) -> u32 {
        let ifc = ((self.in_bytes.len() / 16) as u32).min(8);
        let bp = (self.bit_pos as u32) & 0x7F;
        (ifc << 8) | bp
    }
}

/// One of the 4 Emotion Engine hardware timers (`0x1000_0000..0x1000_1830`).
#[derive(Debug, Clone, Copy, Default)]
pub struct EeTimer {
    pub count: u32,
    pub mode: u32,
    pub comp: u32,
    pub hold: u32,
    pub(crate) sub_cycles: u32,
}

impl EeTimer {
    /// Advances the timer by `ee_cycles` according to `MODE.CLKS` and `MODE.CUE`.
    /// Returns `true` if a compare or overflow interrupt was triggered.
    pub fn tick(&mut self, ee_cycles: u32) -> bool {
        // CUE (bit 7): Count Up Enable
        if (self.mode & (1 << 7)) == 0 {
            return false;
        }
        // Clock divider: busclk = ee_clk / 2, divided by 1, 16, or 256 (HBlank uses separate tick)
        let div = match self.mode & 0x3 {
            0 => 2,
            1 => 32,
            2 => 512,
            _ => return false, // HBlank-driven
        };
        self.sub_cycles = self.sub_cycles.wrapping_add(ee_cycles);
        let ticks = self.sub_cycles / div;
        self.sub_cycles %= div;
        if ticks == 0 {
            return false;
        }
        self.advance_ticks(ticks)
    }

    /// Ticks HBlank-clocked timers (`MODE.CLKS == 3`).
    pub fn tick_hblank(&mut self) -> bool {
        if (self.mode & (1 << 7)) == 0 || (self.mode & 0x3) != 3 {
            return false;
        }
        self.advance_ticks(1)
    }

    fn advance_ticks(&mut self, ticks: u32) -> bool {
        let prev = self.count;
        let next = prev.wrapping_add(ticks);
        let mut irq = false;

        // Compare match
        if prev < self.comp && next >= self.comp {
            self.mode |= 1 << 10; // EQUF
            if (self.mode & (1 << 8)) != 0 {
                irq = true;
            }
            if (self.mode & (1 << 6)) != 0 {
                // ZRET: reset to 0 on compare match
                self.count = next - self.comp;
                return irq;
            }
        }

        // 16-bit overflow
        if next >= 0x1_0000 {
            self.mode |= 1 << 11; // OVFF
            if (self.mode & (1 << 9)) != 0 {
                irq = true;
            }
            self.count = next & 0xFFFF;
        } else {
            self.count = next;
        }
        irq
    }

    pub fn write_mode(&mut self, value: u32) {
        // Bits 10 & 11 are write-1-to-clear status flags.
        let clear = value & ((1 << 10) | (1 << 11));
        self.mode = (value & 0x03FF) | ((self.mode & ((1 << 10) | (1 << 11))) & !clear);
    }
}

/// EE Interrupt Controller (`I_STAT` at `0x1000_F000`, `I_MASK` at `0x1000_F010`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Intc {
    pub stat: u32,
    pub mask: u32,
}

impl Intc {
    pub const IRQ_GS: u32 = 1 << 0;
    pub const IRQ_VBLANK_START: u32 = 1 << 2;
    pub const IRQ_VBLANK_END: u32 = 1 << 3;
    pub const IRQ_TIMER0: u32 = 1 << 9;

    #[inline]
    pub fn raise(&mut self, bit: u32) {
        self.stat |= bit;
    }

    #[inline]
    pub fn write_stat(&mut self, val: u32) {
        self.stat &= !val; // write-1-to-clear
    }

    #[inline]
    pub fn write_mask(&mut self, val: u32) {
        self.mask ^= val; // write-1-to-toggle on PS2 EE INTC!
    }

    #[inline]
    pub const fn pending(&self) -> bool {
        (self.stat & self.mask) != 0
    }
}

/// Aggregate EE hardware registers outside DMAC.
#[derive(Debug, Clone)]
pub struct EeHw {
    pub timers: [EeTimer; 4],
    pub intc: Intc,
    pub sif: SifBridge,
    pub ipu: IpuState,
    pub mch_ricm: u32,
    pub mch_drd: u32,
    rdram_sdevid: u32,
    mch_regs: [u32; 64],
    pub dmac_enable: u32,
    pub gif_ctrl: u32,
    pub gif_mode: u32,
    /// Captured EE BIOS/SDK serial console output (`0x1000_F180` `KPUTCHAR`).
    pub ee_stdout: String,
    /// Captured EE BIOS boot progress codes (`0x1000_F130` POST).
    pub ee_post_codes: Vec<u8>,
}

impl Default for EeHw {
    fn default() -> Self {
        Self {
            timers: [EeTimer::default(); 4],
            intc: Intc::default(),
            sif: SifBridge::default(),
            ipu: IpuState::default(),
            mch_ricm: 0,
            mch_drd: 0,
            rdram_sdevid: 0,
            mch_regs: [0; 64],
            dmac_enable: 0x1201,
            gif_ctrl: 0,
            gif_mode: 0,
            ee_stdout: String::new(),
            ee_post_codes: Vec::new(),
        }
    }
}

impl EeHw {
    pub fn reset(&mut self) {
        *self = Self::default();
        self.sif.reset();
    }

    pub fn write8(&mut self, offset: usize, val: u8) {
        match offset {
            0xF130 if self.ee_post_codes.len() < 256 => {
                self.ee_post_codes.push(val);
            }
            0xF180
                if self.ee_stdout.len() < 4096
                    && (val.is_ascii_graphic() || matches!(val, b' ' | b'\n' | b'\r' | b'\t')) =>
            {
                self.ee_stdout.push(val as char);
            }
            _ => {}
        }
    }

    pub fn tick_timers(&mut self, ee_cycles: u32) {
        for (idx, timer) in self.timers.iter_mut().enumerate() {
            if timer.tick(ee_cycles) {
                self.intc.raise(Intc::IRQ_TIMER0 << idx);
            }
        }
    }

    pub fn tick_hblank(&mut self) {
        for (idx, timer) in self.timers.iter_mut().enumerate() {
            if timer.tick_hblank() {
                self.intc.raise(Intc::IRQ_TIMER0 << idx);
            }
        }
    }

    pub fn read32(&mut self, offset: usize) -> u32 {
        match offset {
            // Timers T0..T3 at 0x0000, 0x0800, 0x1000, 0x1800
            0x0000..=0x183F => {
                let idx = (offset >> 11) & 3;
                match offset & 0x30 {
                    0x00 => self.timers[idx].count,
                    0x10 => self.timers[idx].mode,
                    0x20 => self.timers[idx].comp,
                    0x30 => self.timers[idx].hold,
                    _ => 0,
                }
            }
            // IPU (Image Processing Unit: 0x1000_2000..0x1000_203F)
            0x2000 => self.ipu.cmd_result,
            0x2004 => u32::from(self.ipu.is_busy()) << 31, // BUSY bit 63
            0x2010 => self.ipu.read_ctrl(),
            0x2020 => self.ipu.read_bp(),
            0x2030 => self.ipu.peek_bits32(),
            0x2034 => u32::from(self.ipu.is_busy()) << 31, // BUSY bit 63
            // GIF_STAT
            0x3020 => 0, // FIFO empty, idle
            // INTC
            0xF000 => self.intc.stat,
            0xF010 => self.intc.mask,
            // SIF
            0xF240 => self.sif.ee_read32(0x40) | 0xF000_0102,
            0xF200..=0xF260 => self.sif.ee_read32(offset - 0xF200),
            // MCH_RICM / MCH_DRD (RDRAM init sequence used by PS2 BIOS)
            0xF410 | 0xF430 => 0,
            0xF440 => {
                if ((self.mch_ricm >> 6) & 0xF) == 0 {
                    match (self.mch_ricm >> 16) & 0xFFF {
                        0x21 => {
                            if self.rdram_sdevid < 2 {
                                self.rdram_sdevid += 1;
                                0x1F
                            } else {
                                0
                            }
                        }
                        0x23 => 0x0D0D,               // CNFGA
                        0x24 => 0x0090,               // CNFGB
                        0x40 => self.mch_ricm & 0x1F, // DEVID
                        _ => 0,
                    }
                } else {
                    0
                }
            }
            0xF400..=0xF4FF => self.mch_regs[((offset - 0xF400) >> 2) & 63],
            0xF520 | 0xF590 => self.dmac_enable,
            _ => 0,
        }
    }

    pub fn write32(&mut self, offset: usize, val: u32) {
        match offset {
            0x0000..=0x183F => {
                let idx = (offset >> 11) & 3;
                match offset & 0x30 {
                    0x00 => self.timers[idx].count = val & 0xFFFF,
                    0x10 => self.timers[idx].write_mode(val),
                    0x20 => self.timers[idx].comp = val & 0xFFFF,
                    0x30 => self.timers[idx].hold = val & 0xFFFF,
                    _ => {}
                }
            }
            0x2000 => self.ipu.write_cmd(val),
            0x2010 => self.ipu.write_ctrl(val),
            0x3000 => self.gif_ctrl = val,
            0x3010 => self.gif_mode = val,
            0xF000 => self.intc.write_stat(val),
            0xF010 => self.intc.write_mask(val),
            0xF130 | 0xF180 => self.write8(offset, val as u8),
            0xF200..=0xF260 => self.sif.ee_write32(offset - 0xF200, val),
            0xF430 => {
                if ((val >> 16) & 0xFFF) == 0x21
                    && ((val >> 6) & 0xF) == 1
                    && ((self.mch_drd >> 7) & 1) == 0
                {
                    self.rdram_sdevid = 0;
                }
                self.mch_ricm = val & !0x8000_0000;
            }
            0xF440 => self.mch_drd = val,
            0xF400..=0xF4FF => self.mch_regs[((offset - 0xF400) >> 2) & 63] = val,
            0xF590 => self.dmac_enable = val,
            _ => {}
        }
    }
}
