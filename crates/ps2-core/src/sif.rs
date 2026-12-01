//! Bidirectional SIF (Sub-bus Interface) FIFO and control bridge connecting
//! the Emotion Engine (EE) and the I/O Processor (IOP).

#![forbid(unsafe_code)]

use std::collections::VecDeque;

const SIF_FIFO_CAP: usize = 256;

/// Shared SIF registers and bidirectional word FIFOs (`SIF0`: IOP→EE, `SIF1`: EE→IOP).
#[derive(Debug, Clone)]
pub struct SifBridge {
    pub mscom: u32,
    pub smcom: u32,
    pub msflg: u32,
    pub smflg: u32,
    pub ctrl: u32,
    pub bd6: u32,

    /// SIF0 FIFO: IOP → EE transfers (32-bit words).
    pub sif0_fifo: VecDeque<u32>,
    /// SIF1 FIFO: EE → IOP transfers (32-bit words).
    pub sif1_fifo: VecDeque<u32>,

    pub ee_to_iop_words: u64,
    pub iop_to_ee_words: u64,
    pub sif0_transfers: u64,
    pub sif1_transfers: u64,
}

impl Default for SifBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl SifBridge {
    pub fn new() -> Self {
        Self {
            mscom: 0,
            smcom: 0,
            msflg: 0,
            smflg: 0x0002_0000, // IOP boot-ready status bit expected by EE BIOS/SDK
            ctrl: 0xF000_0000,
            bd6: 0,
            sif0_fifo: VecDeque::with_capacity(SIF_FIFO_CAP),
            sif1_fifo: VecDeque::with_capacity(SIF_FIFO_CAP),
            ee_to_iop_words: 0,
            iop_to_ee_words: 0,
            sif0_transfers: 0,
            sif1_transfers: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Pushes a 128-bit qword (4 words) from EE into the `SIF1` (EE→IOP) FIFO.
    pub fn push_sif1_qword(&mut self, qw: u128) {
        let bytes = qw.to_le_bytes();
        for chunk in bytes.as_chunks::<4>().0 {
            self.sif1_fifo.push_back(u32::from_le_bytes(*chunk));
            self.ee_to_iop_words += 1;
        }
    }

    /// Pops one 32-bit word from `SIF1` (EE→IOP) for IOP DMA ch10.
    #[inline]
    pub fn pop_sif1_word(&mut self) -> Option<u32> {
        self.sif1_fifo.pop_front()
    }

    /// Pushes one 32-bit word from IOP into `SIF0` (IOP→EE) for EE DMA ch5.
    #[inline]
    pub fn push_sif0_word(&mut self, word: u32) {
        self.sif0_fifo.push_back(word);
        self.iop_to_ee_words += 1;
    }

    /// Pops a 128-bit qword (4 words) from `SIF0` (IOP→EE) for EE DMA ch5.
    pub fn pop_sif0_qword(&mut self) -> Option<u128> {
        if self.sif0_fifo.len() < 4 {
            return None;
        }
        let w0 = self.sif0_fifo.pop_front().unwrap_or(0) as u128;
        let w1 = self.sif0_fifo.pop_front().unwrap_or(0) as u128;
        let w2 = self.sif0_fifo.pop_front().unwrap_or(0) as u128;
        let w3 = self.sif0_fifo.pop_front().unwrap_or(0) as u128;
        Some(w0 | (w1 << 32) | (w2 << 64) | (w3 << 96))
    }

    /// Reads an EE-side SIF register (`offset` relative to `0x1000_F200`).
    pub fn ee_read32(&self, offset: usize) -> u32 {
        match offset {
            0x00 => self.mscom,
            0x10 => self.smcom,
            0x20 => self.msflg,
            0x30 => self.smflg,
            0x40 => self.ctrl,
            0x60 => self.bd6,
            _ => 0,
        }
    }

    /// Writes an EE-side SIF register (`offset` relative to `0x1000_F200`).
    pub fn ee_write32(&mut self, offset: usize, val: u32) {
        match offset {
            0x00 => self.mscom = val,
            0x10 => self.smcom = val,
            0x20 => self.msflg |= val,
            0x30 => self.smflg &= !val,
            0x40 => self.ctrl = (self.ctrl & 0xF000_0000) | (val & 0x0FFF_FFFF),
            0x60 => self.bd6 = val,
            _ => {}
        }
    }

    /// Reads an IOP-side SIF register (`offset` relative to `0x1D00_0000`).
    pub fn iop_read32(&self, offset: usize) -> u32 {
        match offset {
            0x00 => self.mscom,
            0x10 => self.smcom,
            0x20 => self.msflg,
            0x30 => self.smflg,
            0x40 => self.ctrl,
            0x60 => self.bd6,
            _ => 0,
        }
    }

    /// Writes an IOP-side SIF register (`offset` relative to `0x1D00_0000`).
    pub fn iop_write32(&mut self, offset: usize, val: u32) {
        match offset {
            0x00 => self.mscom = val,
            0x10 => self.smcom = val,
            0x20 => self.msflg &= !val, // IOP clears MSFLG bits
            0x30 => self.smflg |= val,  // IOP sets SMFLG bits
            0x40 => self.ctrl = (self.ctrl & 0xF000_0000) | (val & 0x0FFF_FFFF),
            0x60 => self.bd6 = val,
            _ => {}
        }
    }
}
