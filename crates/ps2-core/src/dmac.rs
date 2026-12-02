//! EE DMAC (Direct Memory Access Controller) with real GIF Path 3 Normal & Chain
//! transfers plus Scratchpad DMA and live RE transfer telemetry.

#![forbid(unsafe_code)]

use ps2_gs::GsState;

use crate::hw::IpuState;
use crate::memory::{MemRegion, MemoryMap, resolve_ee_addr};
use crate::sif::SifBridge;
use crate::vif::VifUnit;
use crate::vu::VuUnit;

/// Maximum DMA transfer events retained for live RE inspection.
const MAX_DMA_LOG: usize = 128;

/// Named EE DMAC channel IDs (mapped at `0x1000_8000..0x1000_D400`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaChannelId {
    Vif0 = 0,
    Vif1 = 1,
    Gif = 2,
    FromIpu = 3,
    ToIpu = 4,
    Sif0 = 5,
    Sif1 = 6,
    Sif2 = 7,
    FromSpr = 8,
    ToSpr = 9,
}

impl DmaChannelId {
    pub const fn from_io_offset(offset: usize) -> Option<Self> {
        match offset & 0xFC00 {
            0x8000 => Some(Self::Vif0),
            0x9000 => Some(Self::Vif1),
            0xA000 => Some(Self::Gif),
            0xB000 => Some(Self::FromIpu),
            0xB400 => Some(Self::ToIpu),
            0xC000 => Some(Self::Sif0),
            0xC400 => Some(Self::Sif1),
            0xC800 => Some(Self::Sif2),
            0xD000 => Some(Self::FromSpr),
            0xD400 => Some(Self::ToSpr),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Vif0 => "VIF0",
            Self::Vif1 => "VIF1",
            Self::Gif => "GIF",
            Self::FromIpu => "fromIPU",
            Self::ToIpu => "toIPU",
            Self::Sif0 => "SIF0",
            Self::Sif1 => "SIF1",
            Self::Sif2 => "SIF2",
            Self::FromSpr => "fromSPR",
            Self::ToSpr => "toSPR",
        }
    }
}

/// Registers for a single DMAC channel.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmaChannel {
    pub chcr: u32,
    pub madr: u32,
    pub qwc: u32,
    pub tadr: u32,
    pub asr0: u32,
    pub asr1: u32,
    pub sadr: u32,
}

/// Recorded DMA transfer event for reverse engineering and performance analysis.
#[derive(Debug, Clone, Copy)]
pub struct DmaTransferEvent {
    pub channel: DmaChannelId,
    pub mode: u8,
    pub start_addr: u32,
    pub qwords_transferred: u32,
}

/// EE DMAC state (10 channels + global control registers).
#[derive(Debug, Clone)]
pub struct Dmac {
    pub channels: [DmaChannel; 10],
    pub d_ctrl: u32,
    pub d_stat: u32,
    pub d_pcr: u32,
    pub d_sqwc: u32,
    pub d_rbsr: u32,
    pub d_rbor: u32,
    pub d_stadr: u32,
    pub total_transfers: u64,
    pub total_qwords: u64,
    pub ram_code_dirty: bool,
    pub prof_enabled: bool,
    pub prof_vif1_ns: u64,
    pub prof_gif_ns: u64,
    sif0_end: bool,
    to_ipu_end: bool,
    // Streaming state for VIF1 <-> GIF Path 3 interleaved texture streaming (`MSKPATH3`).
    vif1_end: bool,
    vif1_mode: u8,
    vif1_start_addr: u32,
    vif1_total_qwc: u32,
    vif1_word_buf: [u32; 4],
    vif1_word_idx: u8,
    vif1_word_len: u8,
    gif_end: bool,
    gif_mode: u8,
    gif_start_addr: u32,
    gif_total_qwc: u32,
    log: Vec<DmaTransferEvent>,
}

impl Default for Dmac {
    fn default() -> Self {
        Self::new()
    }
}

impl Dmac {
    pub fn new() -> Self {
        Self {
            channels: [DmaChannel::default(); 10],
            d_ctrl: 1, // DMAE enabled by default for bare ELF execution
            d_stat: 0,
            d_pcr: 0,
            d_sqwc: 0,
            d_rbsr: 0,
            d_rbor: 0,
            d_stadr: 0,
            total_transfers: 0,
            total_qwords: 0,
            ram_code_dirty: false,
            prof_enabled: false,
            prof_vif1_ns: 0,
            prof_gif_ns: 0,
            sif0_end: false,
            to_ipu_end: false,
            vif1_end: false,
            vif1_mode: 0,
            vif1_start_addr: 0,
            vif1_total_qwc: 0,
            vif1_word_buf: [0; 4],
            vif1_word_idx: 0,
            vif1_word_len: 0,
            gif_end: false,
            gif_mode: 0,
            gif_start_addr: 0,
            gif_total_qwc: 0,
            log: Vec::with_capacity(MAX_DMA_LOG),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn recent_transfers(&self) -> &[DmaTransferEvent] {
        &self.log
    }

    pub fn read32(&self, offset: usize) -> u32 {
        if let Some(ch_id) = DmaChannelId::from_io_offset(offset) {
            let ch = &self.channels[ch_id as usize];
            return match offset & 0xFF {
                0x00 => ch.chcr,
                0x10 => ch.madr,
                0x20 => ch.qwc,
                0x30 => ch.tadr,
                0x40 => ch.asr0,
                0x50 => ch.asr1,
                0x80 => ch.sadr,
                _ => 0,
            };
        }
        match offset {
            0xE000 => self.d_ctrl,
            0xE010 => self.d_stat,
            0xE020 => self.d_pcr,
            0xE030 => self.d_sqwc,
            0xE040 => self.d_rbsr,
            0xE050 => self.d_rbor,
            0xE060 => self.d_stadr,
            _ => 0,
        }
    }

    /// Writes a 32-bit DMAC register, immediately executing a channel transfer if `CHCR.STR` is set.
    #[allow(clippy::too_many_arguments)]
    pub fn write32(
        &mut self,
        offset: usize,
        val: u32,
        mem: &mut MemoryMap,
        gs: &mut GsState,
        sif: &mut SifBridge,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
    ) {
        self.write32_with_ipu(offset, val, mem, gs, sif, None, vif0, vif1, vu0, vu1);
    }

    /// Writes a 32-bit DMAC register with optional IPU FIFO wiring (`fromIPU` ch3 / `toIPU` ch4).
    #[allow(clippy::too_many_arguments)]
    pub fn write32_with_ipu(
        &mut self,
        offset: usize,
        val: u32,
        mem: &mut MemoryMap,
        gs: &mut GsState,
        sif: &mut SifBridge,
        ipu: Option<&mut IpuState>,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
    ) {
        if let Some(ch_id) = DmaChannelId::from_io_offset(offset) {
            let idx = ch_id as usize;
            match offset & 0xFF {
                0x00 => {
                    self.channels[idx].chcr = val;
                    if (val & (1 << 8)) != 0 {
                        self.execute_channel(ch_id, mem, gs, sif, ipu, vif0, vif1, vu0, vu1);
                    }
                }
                0x10 => self.channels[idx].madr = val & 0xFFFF_FFF0,
                0x20 => self.channels[idx].qwc = val & 0xFFFF,
                0x30 => self.channels[idx].tadr = val & 0xFFFF_FFF0,
                0x40 => self.channels[idx].asr0 = val & 0xFFFF_FFF0,
                0x50 => self.channels[idx].asr1 = val & 0xFFFF_FFF0,
                0x80 => self.channels[idx].sadr = val & 0x3FF0,
                _ => {}
            }
            return;
        }
        match offset {
            0xE000 => self.d_ctrl = val,
            0xE010 => {
                // Lower 16 bits: write-1-to-clear CIS; upper 16 bits: write-1-to-toggle CIM.
                let cis_clear = val & 0xFFFF;
                let cim_toggle = val & 0xFFFF_0000;
                self.d_stat = (self.d_stat & !cis_clear) ^ cim_toggle;
            }
            0xE020 => self.d_pcr = val,
            0xE030 => self.d_sqwc = val,
            0xE040 => self.d_rbsr = val,
            0xE050 => self.d_rbor = val,
            0xE060 => self.d_stadr = val,
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_channel(
        &mut self,
        ch_id: DmaChannelId,
        mem: &mut MemoryMap,
        gs: &mut GsState,
        sif: &mut SifBridge,
        ipu: Option<&mut IpuState>,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
    ) {
        let idx = ch_id as usize;
        let chcr = self.channels[idx].chcr;
        let mode = ((chcr >> 2) & 0x3) as u8;
        let start_addr = if mode == 1 {
            self.channels[idx].tadr
        } else {
            self.channels[idx].madr
        };

        if ch_id == DmaChannelId::Sif0 && mode == 1 {
            // SIF0 Chain mode stays armed (`STR = 1`) until IOP pushes an end-tagged packet.
            self.sif0_end = false;
            self.pump_sif0_dma(mem, sif);
            return;
        }
        if ch_id == DmaChannelId::ToIpu {
            // Hardware-paced 8-qword (128-byte) IPU input FIFO streaming: stays armed until QWC/chain finishes.
            self.to_ipu_end = false;
            self.pump_to_ipu_dma(mem, ipu);
            return;
        }
        if ch_id == DmaChannelId::FromIpu {
            self.pump_from_ipu_dma(mem, ipu);
            return;
        }
        if ch_id == DmaChannelId::Vif1 {
            self.vif1_end = false;
            self.vif1_mode = mode;
            self.vif1_start_addr = start_addr;
            self.vif1_total_qwc = 0;
            self.vif1_word_idx = 0;
            self.vif1_word_len = 0;
            self.pump_vif1_gif_interleaved(mem, gs, vif1, vu1);
            return;
        }
        if ch_id == DmaChannelId::Gif {
            self.gif_end = false;
            self.gif_mode = mode;
            self.gif_start_addr = start_addr;
            self.gif_total_qwc = 0;
            self.pump_vif1_gif_interleaved(mem, gs, vif1, vu1);
            return;
        }

        let t0 = self.prof_enabled.then(std::time::Instant::now);
        let transferred = match ch_id {
            DmaChannelId::Vif0 => self.run_vif_dma(DmaChannelId::Vif0, mode, mem, vif0, vu0, None),
            DmaChannelId::Vif1 => {
                self.run_vif_dma(DmaChannelId::Vif1, mode, mem, vif1, vu1, Some(gs))
            }
            DmaChannelId::Gif => self.run_gif_dma(mode, mem, gs),
            DmaChannelId::Sif0 => self.run_sif0_dma(mem, sif),
            DmaChannelId::Sif1 => self.run_sif1_dma(mode, mem, sif),
            DmaChannelId::ToSpr => self.run_spr_dma(true, mode, mem),
            DmaChannelId::FromSpr => self.run_spr_dma(false, mode, mem),
            _ => {
                let qwc = self.channels[idx].qwc;
                self.channels[idx].qwc = 0;
                qwc
            }
        };
        if let Some(t) = t0 {
            let dt = t.elapsed().as_nanos() as u64;
            match ch_id {
                DmaChannelId::Vif1 => self.prof_vif1_ns = self.prof_vif1_ns.wrapping_add(dt),
                DmaChannelId::Gif => self.prof_gif_ns = self.prof_gif_ns.wrapping_add(dt),
                _ => {}
            }
        }

        // Mark channel complete: clear STR (bit 8), raise channel interrupt status bit.
        self.channels[idx].chcr &= !(1 << 8);
        self.d_stat |= 1 << idx;

        self.total_transfers += 1;
        self.total_qwords += transferred as u64;
        if self.log.len() >= MAX_DMA_LOG {
            self.log.remove(0);
        }
        self.log.push(DmaTransferEvent {
            channel: ch_id,
            mode,
            start_addr,
            qwords_transferred: transferred,
        });
    }

    fn dma_addr_to_vaddr(addr: u32) -> u32 {
        // Bit 31 selects Scratchpad (0x7000_0000 + offset)
        if (addr & 0x8000_0000) != 0 {
            0x7000_0000 | (addr & 0x3FF0)
        } else {
            addr & 0x01FF_FFF0
        }
    }

    fn run_gif_dma(&mut self, mode: u8, mem: &MemoryMap, gs: &mut GsState) -> u32 {
        let ch = &mut self.channels[DmaChannelId::Gif as usize];
        let mut total_qwc = 0u32;

        if mode == 0 {
            // Normal mode: linear burst of `QWC` 128-bit qwords from `MADR`.
            let mut addr = Self::dma_addr_to_vaddr(ch.madr);
            let count = ch.qwc;
            for _ in 0..count {
                let qw = mem.read_u128_raw(resolve_ee_addr(addr));
                gs.push_gif_qword(qw);
                addr = addr.wrapping_add(16);
                total_qwc += 1;
            }
            ch.madr = ch.madr.wrapping_add(count * 16);
            ch.qwc = 0;
            return total_qwc;
        }

        // Chain mode (`MOD == 1`): follow 128-bit DMAtags with a safety step budget.
        let mut steps = 0u32;
        let tte = ((ch.chcr >> 6) & 1) != 0;
        let mut asp = ((ch.chcr >> 4) & 3) as u8;

        while steps < 4096 {
            steps += 1;
            let tag_vaddr = Self::dma_addr_to_vaddr(ch.tadr);
            let tag_qw = mem.read_u128_raw(resolve_ee_addr(tag_vaddr));
            let tag_lo = tag_qw as u64;
            let qwc = (tag_lo & 0xFFFF) as u32;
            let id = ((tag_lo >> 28) & 0x7) as u8;
            let irq = ((tag_lo >> 31) & 1) != 0;
            let next_addr = ((tag_lo >> 32) & 0xFFFF_FFF0) as u32;

            // Update upper 16 bits of CHCR with tag bits 16..32
            ch.chcr = (ch.chcr & 0xFFFF) | (((tag_lo >> 16) as u32) << 16);

            let (data_src, next_tadr, end_chain) = match id {
                0 => (next_addr, ch.tadr.wrapping_add(16), true), // REFE
                1 => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    false,
                ), // CNT
                2 => (ch.tadr.wrapping_add(16), next_addr, false), // NEXT
                3 | 4 => (next_addr, ch.tadr.wrapping_add(16), false), // REF / REFS
                5 => {
                    // CALL
                    let ret = ch.tadr.wrapping_add(16 + qwc * 16);
                    if asp == 0 {
                        ch.asr0 = ret;
                        asp = 1;
                    } else if asp == 1 {
                        ch.asr1 = ret;
                        asp = 2;
                    }
                    (ch.tadr.wrapping_add(16), next_addr, false)
                }
                6 => {
                    // RET
                    let (ret_addr, done) = match asp {
                        2 => {
                            asp = 1;
                            (ch.asr1, false)
                        }
                        1 => {
                            asp = 0;
                            (ch.asr0, false)
                        }
                        _ => (ch.tadr.wrapping_add(16 + qwc * 16), true),
                    };
                    (ch.tadr.wrapping_add(16), ret_addr, done)
                }
                _ => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    true,
                ), // END (7)
            };

            // If TTE is set, transfer upper 64 bits of the tag (rare for GIF, common for VIF).
            if tte && matches!(id, 1 | 2 | 5 | 6 | 7) {
                let _ = tag_qw >> 64;
            }

            let mut src = Self::dma_addr_to_vaddr(data_src);
            for _ in 0..qwc {
                let qw = mem.read_u128_raw(resolve_ee_addr(src));
                gs.push_gif_qword(qw);
                src = src.wrapping_add(16);
                total_qwc += 1;
            }

            ch.madr = data_src.wrapping_add(qwc * 16);
            ch.tadr = next_tadr;
            ch.qwc = 0;

            let tie = ((ch.chcr >> 7) & 1) != 0;
            if end_chain || (tie && irq) {
                break;
            }
        }
        ch.chcr = (ch.chcr & !(3 << 4)) | ((asp as u32) << 4);
        total_qwc
    }

    /// EE DMAC ch8 (`fromSPR`) and ch9 (`toSPR`): Normal (`mode 0`), Chain (`mode 1`),
    /// and Interleave (`mode 2` via `D_SQWC`).
    fn run_spr_dma(&mut self, to_spr: bool, mode: u8, mem: &mut MemoryMap) -> u32 {
        let ch_id = if to_spr {
            DmaChannelId::ToSpr
        } else {
            DmaChannelId::FromSpr
        };
        let d_sqwc = self.d_sqwc;
        let ch = &mut self.channels[ch_id as usize];
        let mut sadr = ch.sadr & 0x3FF0;
        let mut total_qwc = 0u32;

        let copy_block = |madr: &mut u32, sadr: &mut u32, qwc: u32, mem: &mut MemoryMap| {
            for _ in 0..qwc {
                if to_spr {
                    let qw = mem.read_u128_raw(resolve_ee_addr(*madr));
                    mem.write_u128_raw(resolve_ee_addr(0x7000_0000 | *sadr), qw);
                } else {
                    let qw = mem.read_u128_raw(resolve_ee_addr(0x7000_0000 | *sadr));
                    mem.write_u128_raw(resolve_ee_addr(*madr), qw);
                }
                *madr = (*madr + 16) & 0x01FF_FFF0;
                *sadr = (*sadr + 16) & 0x3FF0;
            }
        };

        if mode == 0 {
            let mut madr = ch.madr & 0x01FF_FFF0;
            let count = ch.qwc;
            copy_block(&mut madr, &mut sadr, count, mem);
            ch.madr = madr;
            ch.sadr = sadr;
            ch.qwc = 0;
            return count;
        }

        if mode == 2 {
            // Interleave mode: transfer `tqwc` contiguous qwords, then skip `sqwc` qwords in Main RAM.
            let sqwc = d_sqwc & 0xFF;
            let tqwc = (d_sqwc >> 16) & 0xFF;
            let mut madr = ch.madr & 0x01FF_FFF0;
            let mut rem = ch.qwc;
            if tqwc == 0 {
                copy_block(&mut madr, &mut sadr, rem, mem);
                total_qwc = rem;
            } else {
                while rem > 0 {
                    let chunk = rem.min(tqwc);
                    copy_block(&mut madr, &mut sadr, chunk, mem);
                    total_qwc += chunk;
                    rem -= chunk;
                    if rem > 0 {
                        madr = (madr + sqwc * 16) & 0x01FF_FFF0;
                    }
                }
            }
            ch.madr = madr;
            ch.sadr = sadr;
            ch.qwc = 0;
            return total_qwc;
        }

        // Chain mode (`mode == 1`): Source Chain for `toSPR`, Dest Chain for `fromSPR`.
        let tie = (ch.chcr & (1 << 7)) != 0;
        let mut asp = ((ch.chcr >> 4) & 3) as u8;

        for _ in 0..4096 {
            if to_spr {
                let tag_vaddr = Self::dma_addr_to_vaddr(ch.tadr);
                let tag = mem.read_u128_raw(resolve_ee_addr(tag_vaddr));
                let tag_lo = tag as u64;
                let qwc = (tag_lo & 0xFFFF) as u32;
                let id = ((tag_lo >> 28) & 0x7) as u8;
                let irq = ((tag_lo >> 31) & 1) != 0;
                let tag_addr = ((tag_lo >> 32) as u32) & 0x01FF_FFF0;
                ch.chcr = (ch.chcr & 0x0000_FFFF) | ((tag_lo as u32) & 0xFFFF_0000);

                let (mut src, next_tadr, stop) = match id {
                    0 => (tag_addr, tag_vaddr.wrapping_add(16), true), // REFE
                    1 => {
                        let s = tag_vaddr.wrapping_add(16);
                        (s, s.wrapping_add(qwc * 16), false) // CNT
                    }
                    2 => (tag_vaddr.wrapping_add(16), tag_addr, false), // NEXT
                    3 | 4 => (tag_addr, tag_vaddr.wrapping_add(16), false), // REF / REFS
                    5 => {
                        let s = tag_vaddr.wrapping_add(16);
                        let ret_addr = s.wrapping_add(qwc * 16);
                        if asp == 0 {
                            ch.asr0 = ret_addr;
                            asp = 1;
                        } else if asp == 1 {
                            ch.asr1 = ret_addr;
                            asp = 2;
                        }
                        (s, tag_addr, false) // CALL
                    }
                    6 => {
                        let s = tag_vaddr.wrapping_add(16);
                        if asp == 2 {
                            asp = 1;
                            (s, ch.asr1, false)
                        } else if asp == 1 {
                            asp = 0;
                            (s, ch.asr0, false)
                        } else {
                            (s, s.wrapping_add(qwc * 16), true)
                        }
                    }
                    _ => {
                        let s = tag_vaddr.wrapping_add(16);
                        (s, s.wrapping_add(qwc * 16), true) // END
                    }
                };

                copy_block(&mut src, &mut sadr, qwc, mem);
                total_qwc += qwc;
                ch.madr = src;
                ch.tadr = next_tadr;
                ch.qwc = 0;
                ch.chcr = (ch.chcr & !(3 << 4)) | ((asp as u32) << 4);
                if stop || (tie && irq) {
                    break;
                }
            } else {
                // `fromSPR` Dest Chain: DMAtag sits in Scratchpad at `sadr`.
                let tag = mem.read_u128_raw(resolve_ee_addr(0x7000_0000 | sadr));
                sadr = (sadr + 16) & 0x3FF0;
                let tag_lo = tag as u64;
                let qwc = (tag_lo & 0xFFFF) as u32;
                let id = ((tag_lo >> 28) & 0x7) as u8;
                let irq = ((tag_lo >> 31) & 1) != 0;
                let mut dst = ((tag_lo >> 32) as u32) & 0x01FF_FFF0;
                ch.chcr = (ch.chcr & 0x0000_FFFF) | ((tag_lo as u32) & 0xFFFF_0000);

                copy_block(&mut dst, &mut sadr, qwc, mem);
                total_qwc += qwc;
                ch.madr = dst;
                ch.qwc = 0;
                if id == 7 || (tie && irq) {
                    break;
                }
            }
        }
        ch.sadr = sadr;
        total_qwc
    }

    /// EE DMAC ch0/ch1 (`VIF0`/`VIF1`): streams Normal or Chain DMA qwords into VIF0/VIF1.
    fn run_vif_dma(
        &mut self,
        ch_id: DmaChannelId,
        mode: u8,
        mem: &MemoryMap,
        vif: &mut VifUnit,
        vu: &mut VuUnit,
        mut gs: Option<&mut GsState>,
    ) -> u32 {
        let ch = &mut self.channels[ch_id as usize];
        let mut total_qwc = 0u32;

        if mode == 0 {
            let mut addr = Self::dma_addr_to_vaddr(ch.madr);
            let count = ch.qwc;
            for _ in 0..count {
                let qw = mem.read_u128_raw(resolve_ee_addr(addr));
                vif.push_qword(qw, vu, gs.as_deref_mut());
                addr = addr.wrapping_add(16);
                total_qwc += 1;
            }
            ch.madr = ch.madr.wrapping_add(count * 16);
            ch.qwc = 0;
            return total_qwc;
        }

        // Chain mode (`MOD == 1`) with full CALL/RET/TIE and optional TTE (upper 64 bits carry 2 VIFcodes).
        let tte = ((ch.chcr >> 6) & 1) != 0;
        let mut asp = ((ch.chcr >> 4) & 3) as u8;
        let mut steps = 0u32;
        while steps < 16_384 {
            steps += 1;
            let tag_qw = mem.read_u128_raw(resolve_ee_addr(Self::dma_addr_to_vaddr(ch.tadr)));
            let tag_lo = tag_qw as u64;
            let qwc = (tag_lo & 0xFFFF) as u32;
            let id = ((tag_lo >> 28) & 0x7) as u8;
            let irq = ((tag_lo >> 31) & 1) != 0;
            let next_addr = ((tag_lo >> 32) & 0xFFFF_FFF0) as u32;

            ch.chcr = (ch.chcr & 0xFFFF) | (((tag_lo >> 16) as u32) << 16);

            let (data_src, next_tadr, end_chain) = match id {
                0 => (next_addr, ch.tadr.wrapping_add(16), true), // REFE
                1 => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    false,
                ), // CNT
                2 => (ch.tadr.wrapping_add(16), next_addr, false), // NEXT
                3 | 4 => (next_addr, ch.tadr.wrapping_add(16), false), // REF / REFS
                5 => {
                    // CALL
                    let ret = ch.tadr.wrapping_add(16 + qwc * 16);
                    if asp == 0 {
                        ch.asr0 = ret;
                        asp = 1;
                    } else if asp == 1 {
                        ch.asr1 = ret;
                        asp = 2;
                    }
                    (ch.tadr.wrapping_add(16), next_addr, false)
                }
                6 => {
                    // RET
                    let (ret_addr, done) = match asp {
                        2 => {
                            asp = 1;
                            (ch.asr1, false)
                        }
                        1 => {
                            asp = 0;
                            (ch.asr0, false)
                        }
                        _ => (ch.tadr.wrapping_add(16 + qwc * 16), true),
                    };
                    (ch.tadr.wrapping_add(16), ret_addr, done)
                }
                _ => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    true,
                ), // END (7)
            };

            // When TTE=1, the upper 64 bits of EVERY DMAtag (including REF/REFE/REFS!) carry 2 VIFcodes.
            if tte {
                let hi = (tag_qw >> 64) as u64;
                vif.push_word(hi as u32, vu, gs.as_deref_mut());
                vif.push_word((hi >> 32) as u32, vu, gs.as_deref_mut());
            }

            let mut src = Self::dma_addr_to_vaddr(data_src);
            for _ in 0..qwc {
                let qw = mem.read_u128_raw(resolve_ee_addr(src));
                vif.push_qword(qw, vu, gs.as_deref_mut());
                src = src.wrapping_add(16);
                total_qwc += 1;
            }
            ch.madr = data_src.wrapping_add(qwc * 16);
            ch.tadr = next_tadr;
            ch.qwc = 0;
            let tie = ((ch.chcr >> 7) & 1) != 0;
            if end_chain || (tie && irq) {
                break;
            }
        }
        ch.chcr = (ch.chcr & !(3 << 4)) | ((asp as u32) << 4);
        total_qwc
    }

    /// Arbitrates concurrent `VIF1` (Path 1/2) and `GIF` (Path 3) DMA channels using PS2
    /// `VIF1 MSKPATH3(0/1)` lockstep streaming so games like *NFS Most Wanted* stream multi-MiB
    /// textures & CLUTs through a small scratch VRAM region without overwriting active textures.
    fn pump_vif1_gif_interleaved(
        &mut self,
        mem: &MemoryMap,
        gs: &mut GsState,
        vif1: &mut VifUnit,
        vu1: &mut VuUnit,
    ) {
        let mut guard = 0u32;
        while guard < 16_384 {
            guard += 1;
            let vif1_active = (self.channels[DmaChannelId::Vif1 as usize].chcr & (1 << 8)) != 0;
            let gif_active = (self.channels[DmaChannelId::Gif as usize].chcr & (1 << 8)) != 0;
            if !vif1_active && !gif_active {
                break;
            }
            if gif_active && !vif1.path3_masked {
                let t0 = self.prof_enabled.then(std::time::Instant::now);
                self.pump_gif_one_eop_packet(mem, gs);
                if let Some(t) = t0 {
                    self.prof_gif_ns = self.prof_gif_ns.wrapping_add(t.elapsed().as_nanos() as u64);
                }
                if !vif1_active {
                    continue;
                }
            }
            if !vif1_active {
                // GIF is armed while VIF1 left Path 3 masked: wait for next VIF1 kick.
                break;
            }
            let t0 = self.prof_enabled.then(std::time::Instant::now);
            let _hit_unmask = self.pump_vif1_until_path3_unmask(mem, vif1, vu1, gs);
            if let Some(t) = t0 {
                self.prof_vif1_ns = self
                    .prof_vif1_ns
                    .wrapping_add(t.elapsed().as_nanos() as u64);
            }
        }
    }

    /// Pulls qwords from `ch=GIF` (Path 3) into `gs` until a `GIFtag` with `EOP=1` completes
    /// or the GIF DMA transfer ends.
    fn pump_gif_one_eop_packet(&mut self, mem: &MemoryMap, gs: &mut GsState) {
        let idx = DmaChannelId::Gif as usize;
        loop {
            // Bulk Main-RAM fast path for active GIF qword runs
            let ch_qwc = self.channels[idx].qwc;
            if ch_qwc > 0 && (self.channels[idx].chcr & (1 << 8)) != 0 {
                let vaddr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
                let resolved = resolve_ee_addr(vaddr);
                let paddr = resolved.offset;
                let byte_len = (ch_qwc as usize) * 16;
                let ram = mem.ram();
                if resolved.region == MemRegion::MainRam && paddr + byte_len <= ram.len() {
                    let slice = &ram[paddr..paddr + byte_len];
                    let (consumed_qw, hit_eop) = gs.push_gif_qwords_slice_is_eop(slice);
                    self.channels[idx].madr =
                        self.channels[idx].madr.wrapping_add(consumed_qw * 16);
                    self.channels[idx].qwc -= consumed_qw;
                    self.gif_total_qwc += consumed_qw;
                    self.total_qwords += consumed_qw as u64;
                    if self.channels[idx].qwc == 0 && (self.gif_mode == 0 || self.gif_end) {
                        self.gif_end = false;
                        let total = self.gif_total_qwc;
                        let mode = self.gif_mode;
                        self.finish_streaming_channel(
                            DmaChannelId::Gif,
                            mode,
                            self.gif_start_addr,
                            total,
                        );
                    }
                    if hit_eop {
                        break;
                    }
                    continue;
                }
            }
            let Some(qw) = self.pull_one_gif_qword(mem) else {
                break;
            };
            if gs.push_gif_qword_is_eop(qw) {
                break;
            }
        }
    }

    fn pull_one_gif_qword(&mut self, mem: &MemoryMap) -> Option<u128> {
        let idx = DmaChannelId::Gif as usize;
        if (self.channels[idx].chcr & (1 << 8)) == 0 {
            return None;
        }
        let mode = self.gif_mode;
        if mode == 0 {
            if self.channels[idx].qwc == 0 {
                let qwc = self.gif_total_qwc;
                self.finish_streaming_channel(DmaChannelId::Gif, mode, self.gif_start_addr, qwc);
                return None;
            }
            let addr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
            let qw = mem.read_u128_raw(resolve_ee_addr(addr));
            self.channels[idx].madr = self.channels[idx].madr.wrapping_add(16);
            self.channels[idx].qwc -= 1;
            self.gif_total_qwc += 1;
            self.total_qwords += 1;
            if self.channels[idx].qwc == 0 {
                let qwc = self.gif_total_qwc;
                self.finish_streaming_channel(DmaChannelId::Gif, mode, self.gif_start_addr, qwc);
            }
            return Some(qw);
        }

        // Chain mode (`MOD == 1`)
        let mut tag_steps = 0u32;
        while self.channels[idx].qwc == 0 && tag_steps < 4096 {
            tag_steps += 1;
            if self.gif_end {
                self.gif_end = false;
                let qwc = self.gif_total_qwc;
                self.finish_streaming_channel(DmaChannelId::Gif, mode, self.gif_start_addr, qwc);
                return None;
            }
            let ch = &mut self.channels[idx];
            let mut asp = ((ch.chcr >> 4) & 3) as u8;
            let tag_vaddr = Self::dma_addr_to_vaddr(ch.tadr);
            let tag_qw = mem.read_u128_raw(resolve_ee_addr(tag_vaddr));
            let tag_lo = tag_qw as u64;
            let qwc = (tag_lo & 0xFFFF) as u32;
            let id = ((tag_lo >> 28) & 0x7) as u8;
            let irq = ((tag_lo >> 31) & 1) != 0;
            let next_addr = ((tag_lo >> 32) & 0xFFFF_FFF0) as u32;
            ch.chcr = (ch.chcr & 0xFFFF) | (((tag_lo >> 16) as u32) << 16);

            let (data_src, next_tadr, end_chain) = match id {
                0 => (next_addr, ch.tadr.wrapping_add(16), true), // REFE
                1 => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    false,
                ), // CNT
                2 => (ch.tadr.wrapping_add(16), next_addr, false), // NEXT
                3 | 4 => (next_addr, ch.tadr.wrapping_add(16), false), // REF / REFS
                5 => {
                    let ret = ch.tadr.wrapping_add(16 + qwc * 16);
                    if asp == 0 {
                        ch.asr0 = ret;
                        asp = 1;
                    } else if asp == 1 {
                        ch.asr1 = ret;
                        asp = 2;
                    }
                    (ch.tadr.wrapping_add(16), next_addr, false)
                }
                6 => {
                    let (ret_addr, done) = match asp {
                        2 => {
                            asp = 1;
                            (ch.asr1, false)
                        }
                        1 => {
                            asp = 0;
                            (ch.asr0, false)
                        }
                        _ => (ch.tadr.wrapping_add(16 + qwc * 16), true),
                    };
                    (ch.tadr.wrapping_add(16), ret_addr, done)
                }
                _ => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    true,
                ), // END
            };
            ch.chcr = (ch.chcr & !(3 << 4)) | ((asp as u32) << 4);
            ch.madr = data_src;
            ch.tadr = next_tadr;
            ch.qwc = qwc;
            let tie = ((ch.chcr >> 7) & 1) != 0;
            self.gif_end = end_chain || (tie && irq);
            if qwc == 0 && self.gif_end {
                self.gif_end = false;
                let total = self.gif_total_qwc;
                self.finish_streaming_channel(DmaChannelId::Gif, mode, self.gif_start_addr, total);
                return None;
            }
        }
        if self.channels[idx].qwc == 0 {
            let total = self.gif_total_qwc;
            self.finish_streaming_channel(DmaChannelId::Gif, mode, self.gif_start_addr, total);
            return None;
        }
        let addr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
        let qw = mem.read_u128_raw(resolve_ee_addr(addr));
        self.channels[idx].madr = self.channels[idx].madr.wrapping_add(16);
        self.channels[idx].qwc -= 1;
        self.gif_total_qwc += 1;
        self.total_qwords += 1;
        if self.channels[idx].qwc == 0 && self.gif_end {
            self.gif_end = false;
            let total = self.gif_total_qwc;
            self.finish_streaming_channel(DmaChannelId::Gif, mode, self.gif_start_addr, total);
        }
        Some(qw)
    }

    /// Streams `ch=VIF1` words into `vif1` until it executes `MSKPATH3(0)` (returns `true`)
    /// or finishes the VIF1 DMA transfer (returns `false`).
    fn pump_vif1_until_path3_unmask(
        &mut self,
        mem: &MemoryMap,
        vif1: &mut VifUnit,
        vu1: &mut VuUnit,
        gs: &mut GsState,
    ) -> bool {
        let idx = DmaChannelId::Vif1 as usize;
        loop {
            // Fast bulk Main-RAM slice streaming when buffered words are drained and `qwc > 0`.
            let ch_qwc = self.channels[idx].qwc;
            if self.vif1_word_idx >= self.vif1_word_len
                && ch_qwc > 0
                && (self.channels[idx].chcr & (1 << 8)) != 0
            {
                let vaddr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
                let resolved = resolve_ee_addr(vaddr);
                let paddr = resolved.offset;
                let byte_len = (ch_qwc as usize) * 16;
                let ram = mem.ram();
                if resolved.region == MemRegion::MainRam && paddr + byte_len <= ram.len() {
                    let slice = &ram[paddr..paddr + byte_len];
                    let (consumed_bytes, hit_unmask) =
                        vif1.push_bytes_slice(slice, vu1, Some(gs));
                    let full_qw = (consumed_bytes >> 4) as u32;
                    let rem_bytes = consumed_bytes & 15;
                    let qwords_advanced = full_qw + u32::from(rem_bytes != 0);
                    self.channels[idx].madr =
                        self.channels[idx].madr.wrapping_add(qwords_advanced * 16);
                    self.channels[idx].qwc -= qwords_advanced;
                    self.vif1_total_qwc += qwords_advanced;
                    self.total_qwords += qwords_advanced as u64;
                    if rem_bytes != 0 {
                        // Buffer remaining words of the partially consumed qword for next resume.
                        let qw_base = (full_qw as usize) * 16;
                        let qw_slice = &slice[qw_base..qw_base + 16];
                        for w in 0..4 {
                            self.vif1_word_buf[w] = u32::from_le_bytes(
                                qw_slice[w * 4..w * 4 + 4].try_into().unwrap(),
                            );
                        }
                        self.vif1_word_idx = (rem_bytes >> 2) as u8;
                        self.vif1_word_len = 4;
                    }
                    if hit_unmask {
                        return true;
                    }
                    continue;
                }
            }
            let Some(word) = self.pull_one_vif1_word(mem) else {
                return false;
            };
            vif1.push_word(word, vu1, Some(gs));
            if vif1.take_path3_unmask_event() {
                return true;
            }
        }
    }

    fn pull_one_vif1_word(&mut self, mem: &MemoryMap) -> Option<u32> {
        if self.vif1_word_idx < self.vif1_word_len {
            let w = self.vif1_word_buf[self.vif1_word_idx as usize];
            self.vif1_word_idx += 1;
            return Some(w);
        }
        let idx = DmaChannelId::Vif1 as usize;
        if (self.channels[idx].chcr & (1 << 8)) == 0 {
            return None;
        }
        let mode = self.vif1_mode;
        if mode == 0 {
            if self.channels[idx].qwc == 0 {
                let total = self.vif1_total_qwc;
                self.finish_streaming_channel(
                    DmaChannelId::Vif1,
                    mode,
                    self.vif1_start_addr,
                    total,
                );
                return None;
            }
            let addr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
            let qw = mem.read_u128_raw(resolve_ee_addr(addr));
            self.channels[idx].madr = self.channels[idx].madr.wrapping_add(16);
            self.channels[idx].qwc -= 1;
            self.vif1_total_qwc += 1;
            self.total_qwords += 1;
            self.vif1_word_buf = [
                qw as u32,
                (qw >> 32) as u32,
                (qw >> 64) as u32,
                (qw >> 96) as u32,
            ];
            self.vif1_word_idx = 1;
            self.vif1_word_len = 4;
            return Some(self.vif1_word_buf[0]);
        }

        // Chain mode (`MOD == 1`) with optional TTE (2 upper tag words pushed before data qwords)
        let mut tag_steps = 0u32;
        while self.channels[idx].qwc == 0 && tag_steps < 16_384 {
            tag_steps += 1;
            if self.vif1_end {
                self.vif1_end = false;
                let total = self.vif1_total_qwc;
                self.finish_streaming_channel(
                    DmaChannelId::Vif1,
                    mode,
                    self.vif1_start_addr,
                    total,
                );
                return None;
            }
            let ch = &mut self.channels[idx];
            let tte = ((ch.chcr >> 6) & 1) != 0;
            let mut asp = ((ch.chcr >> 4) & 3) as u8;
            let tag_qw = mem.read_u128_raw(resolve_ee_addr(Self::dma_addr_to_vaddr(ch.tadr)));
            let tag_lo = tag_qw as u64;
            let qwc = (tag_lo & 0xFFFF) as u32;
            let id = ((tag_lo >> 28) & 0x7) as u8;
            let irq = ((tag_lo >> 31) & 1) != 0;
            let next_addr = ((tag_lo >> 32) & 0xFFFF_FFF0) as u32;
            ch.chcr = (ch.chcr & 0xFFFF) | (((tag_lo >> 16) as u32) << 16);

            let (data_src, next_tadr, end_chain) = match id {
                0 => (next_addr, ch.tadr.wrapping_add(16), true), // REFE
                1 => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    false,
                ), // CNT
                2 => (ch.tadr.wrapping_add(16), next_addr, false), // NEXT
                3 | 4 => (next_addr, ch.tadr.wrapping_add(16), false), // REF / REFS
                5 => {
                    let ret = ch.tadr.wrapping_add(16 + qwc * 16);
                    if asp == 0 {
                        ch.asr0 = ret;
                        asp = 1;
                    } else if asp == 1 {
                        ch.asr1 = ret;
                        asp = 2;
                    }
                    (ch.tadr.wrapping_add(16), next_addr, false)
                }
                6 => {
                    let (ret_addr, done) = match asp {
                        2 => {
                            asp = 1;
                            (ch.asr1, false)
                        }
                        1 => {
                            asp = 0;
                            (ch.asr0, false)
                        }
                        _ => (ch.tadr.wrapping_add(16 + qwc * 16), true),
                    };
                    (ch.tadr.wrapping_add(16), ret_addr, done)
                }
                _ => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    true,
                ), // END
            };
            ch.chcr = (ch.chcr & !(3 << 4)) | ((asp as u32) << 4);
            ch.madr = data_src;
            ch.tadr = next_tadr;
            ch.qwc = qwc;
            let tie = ((ch.chcr >> 7) & 1) != 0;
            self.vif1_end = end_chain || (tie && irq);
            if tte {
                let hi = (tag_qw >> 64) as u64;
                self.vif1_word_buf[0] = hi as u32;
                self.vif1_word_buf[1] = (hi >> 32) as u32;
                self.vif1_word_idx = 1;
                self.vif1_word_len = 2;
                return Some(self.vif1_word_buf[0]);
            }
            if qwc == 0 && self.vif1_end {
                self.vif1_end = false;
                let total = self.vif1_total_qwc;
                self.finish_streaming_channel(
                    DmaChannelId::Vif1,
                    mode,
                    self.vif1_start_addr,
                    total,
                );
                return None;
            }
        }
        if self.channels[idx].qwc == 0 {
            let total = self.vif1_total_qwc;
            self.finish_streaming_channel(DmaChannelId::Vif1, mode, self.vif1_start_addr, total);
            return None;
        }
        let addr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
        let qw = mem.read_u128_raw(resolve_ee_addr(addr));
        self.channels[idx].madr = self.channels[idx].madr.wrapping_add(16);
        self.channels[idx].qwc -= 1;
        self.vif1_total_qwc += 1;
        self.total_qwords += 1;
        self.vif1_word_buf = [
            qw as u32,
            (qw >> 32) as u32,
            (qw >> 64) as u32,
            (qw >> 96) as u32,
        ];
        self.vif1_word_idx = 1;
        self.vif1_word_len = 4;
        Some(self.vif1_word_buf[0])
    }

    fn finish_streaming_channel(
        &mut self,
        ch_id: DmaChannelId,
        mode: u8,
        start_addr: u32,
        transferred: u32,
    ) {
        let idx = ch_id as usize;
        self.channels[idx].chcr &= !(1 << 8);
        self.d_stat |= 1 << idx;
        self.total_transfers += 1;
        if self.log.len() >= MAX_DMA_LOG {
            self.log.remove(0);
        }
        self.log.push(DmaTransferEvent {
            channel: ch_id,
            mode,
            start_addr,
            qwords_transferred: transferred,
        });
    }

    /// Pulls a single 128-bit qword from an armed `toIPU` DMA channel into `ipu.in_bytes`.
    /// Returns `true` if a qword was delivered, or `false` if `toIPU` is inactive/empty.
    pub fn pull_one_to_ipu_qword(&mut self, mem: &MemoryMap, ipu_dev: &mut IpuState) -> bool {
        let idx = DmaChannelId::ToIpu as usize;
        let chcr = self.channels[idx].chcr;
        if (chcr & (1 << 8)) == 0 {
            return false;
        }
        let mode = ((chcr >> 2) & 0x3) as u8;
        let start_addr = if mode == 1 {
            self.channels[idx].tadr
        } else {
            self.channels[idx].madr
        };
        if mode == 0 {
            if self.channels[idx].qwc == 0 {
                self.finish_streaming_channel(DmaChannelId::ToIpu, mode, start_addr, 0);
                return false;
            }
            let addr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
            let qw = mem.read_u128_raw(resolve_ee_addr(addr));
            self.channels[idx].madr = self.channels[idx].madr.wrapping_add(16);
            self.channels[idx].qwc -= 1;
            self.total_qwords += 1;
            ipu_dev.push_in_qword(qw);
            if self.channels[idx].qwc == 0 {
                self.finish_streaming_channel(DmaChannelId::ToIpu, mode, start_addr, 1);
            }
            return true;
        }
        // Chain mode: resolve next tag if current QWC is 0
        let mut tag_steps = 0u32;
        while self.channels[idx].qwc == 0 && tag_steps < 128 {
            tag_steps += 1;
            if self.to_ipu_end {
                self.to_ipu_end = false;
                self.finish_streaming_channel(DmaChannelId::ToIpu, mode, start_addr, 0);
                return false;
            }
            let tadr = self.channels[idx].tadr;
            let tag_qw = mem.read_u128_raw(resolve_ee_addr(Self::dma_addr_to_vaddr(tadr)));
            let tag_lo = tag_qw as u64;
            let qwc = (tag_lo & 0xFFFF) as u32;
            let id = ((tag_lo >> 28) & 0x7) as u8;
            let irq = ((tag_lo >> 31) & 1) != 0;
            let next_addr = ((tag_lo >> 32) & 0xFFFF_FFF0) as u32;
            let (data_src, next_tadr, end_chain) = match id {
                0 => (next_addr, tadr.wrapping_add(16), true),
                1 => (
                    tadr.wrapping_add(16),
                    tadr.wrapping_add(16 + qwc * 16),
                    false,
                ),
                2 => (tadr.wrapping_add(16), next_addr, false),
                3 | 4 => (next_addr, tadr.wrapping_add(16), false),
                _ => (
                    tadr.wrapping_add(16),
                    tadr.wrapping_add(16 + qwc * 16),
                    true,
                ),
            };
            self.channels[idx].madr = data_src;
            self.channels[idx].qwc = qwc;
            self.channels[idx].tadr = next_tadr;
            let tie = ((chcr >> 7) & 1) != 0;
            self.to_ipu_end = end_chain || (tie && irq);
            if qwc == 0 && self.to_ipu_end {
                self.to_ipu_end = false;
                self.finish_streaming_channel(DmaChannelId::ToIpu, mode, start_addr, 0);
                return false;
            }
        }
        if self.channels[idx].qwc == 0 {
            return false;
        }
        let addr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
        let qw = mem.read_u128_raw(resolve_ee_addr(addr));
        self.channels[idx].madr = self.channels[idx].madr.wrapping_add(16);
        self.channels[idx].qwc -= 1;
        self.total_qwords += 1;
        ipu_dev.push_in_qword(qw);
        if self.channels[idx].qwc == 0 && self.to_ipu_end {
            self.to_ipu_end = false;
            self.finish_streaming_channel(DmaChannelId::ToIpu, mode, start_addr, 1);
        }
        true
    }

    /// EE DMAC ch4 (`toIPU`): feeds up to 8 qwords (128 bytes) into `IpuState::in_bytes`,
    /// resumes any stalled IPU command, and keeps `CHCR.STR = 1` + exact `MADR`/`QWC` when full.
    pub fn pump_to_ipu_dma(&mut self, mem: &MemoryMap, ipu: Option<&mut IpuState>) {
        let Some(ipu_dev) = ipu else {
            return;
        };
        if ipu_dev.is_busy() {
            ipu_dev.try_resume_pending(&mut |dev| self.pull_one_to_ipu_qword(mem, dev));
        }
        let mut guard = 0u32;
        while ipu_dev.has_in_fifo_space() && guard < 16 {
            guard += 1;
            if !self.pull_one_to_ipu_qword(mem, ipu_dev) {
                break;
            }
        }
    }

    /// EE DMAC ch3 (`fromIPU`): drains decoded 128-bit qwords from `IpuState::out_qwords` into EE RAM.
    pub fn pump_from_ipu_dma(&mut self, mem: &mut MemoryMap, ipu: Option<&mut IpuState>) {
        let idx = DmaChannelId::FromIpu as usize;
        let chcr = self.channels[idx].chcr;
        if (chcr & (1 << 8)) == 0 {
            return;
        }
        let Some(ipu_dev) = ipu else {
            return;
        };
        let mode = ((chcr >> 2) & 0x3) as u8;
        let start_addr = self.channels[idx].madr;
        let mut transferred = 0u32;
        while self.channels[idx].qwc > 0 {
            let Some(qw) = ipu_dev.out_qwords.pop_front() else {
                break;
            };
            let addr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
            mem.write_u128_raw(resolve_ee_addr(addr), qw);
            self.channels[idx].madr = self.channels[idx].madr.wrapping_add(16);
            self.channels[idx].qwc -= 1;
            self.total_qwords += 1;
            transferred += 1;
        }
        if self.channels[idx].qwc == 0 {
            self.finish_streaming_channel(DmaChannelId::FromIpu, mode, start_addr, transferred);
        }
    }

    /// EE DMAC ch5 (`SIF0`): pulls 128-bit qwords from IOP→EE SIF0 FIFO into EE RAM (Normal mode).
    fn run_sif0_dma(&mut self, mem: &mut MemoryMap, sif: &mut SifBridge) -> u32 {
        let ch = &mut self.channels[DmaChannelId::Sif0 as usize];
        let count = ch.qwc;
        let mut addr = Self::dma_addr_to_vaddr(ch.madr);
        let mut transferred = 0u32;

        for _ in 0..count {
            let Some(qw) = sif.pop_sif0_qword() else {
                break;
            };
            mem.write_u128_raw(resolve_ee_addr(addr), qw);
            addr = addr.wrapping_add(16);
            transferred += 1;
        }
        ch.madr = ch.madr.wrapping_add(transferred * 16);
        ch.qwc = ch.qwc.saturating_sub(transferred);
        if transferred > 0 {
            self.ram_code_dirty = true;
        }
        transferred
    }

    /// Pumps an armed EE DMAC ch5 (`SIF0`) destination-chain receiver whenever IOP writes to `sif0_fifo`.
    /// Fast inline check whether `SIF0` DMA has queued words or an end-tag completion pending.
    #[inline(always)]
    pub fn needs_sif0_pump(&self, sif: &SifBridge) -> bool {
        !sif.sif0_fifo.is_empty() || self.sif0_end
    }

    pub fn pump_sif0_dma(&mut self, mem: &mut MemoryMap, sif: &mut SifBridge) {
        let idx = DmaChannelId::Sif0 as usize;
        if (self.channels[idx].chcr & (1 << 8)) == 0 || ((self.channels[idx].chcr >> 2) & 3) != 1 {
            return;
        }

        let start_madr = self.channels[idx].madr;
        let mut transferred = 0u32;
        let mut steps = 0u32;

        while steps < 4096 {
            steps += 1;
            if self.channels[idx].qwc == 0 {
                if self.sif0_end {
                    self.sif0_end = false;
                    self.channels[idx].chcr &= !(1 << 8);
                    self.d_stat |= 1 << idx;
                    self.total_transfers += 1;
                    self.total_qwords += transferred as u64;
                    if self.log.len() >= MAX_DMA_LOG {
                        self.log.remove(0);
                    }
                    self.log.push(DmaTransferEvent {
                        channel: DmaChannelId::Sif0,
                        mode: 1,
                        start_addr: start_madr,
                        qwords_transferred: transferred,
                    });
                    return;
                }
                let Some(tag_qw) = sif.pop_sif0_qword() else {
                    break;
                };
                let tag_lo = tag_qw as u64;
                let qwc = (tag_lo & 0xFFFF) as u32;
                let id = ((tag_lo >> 28) & 0x7) as u8;
                let irq = ((tag_lo >> 31) & 1) != 0;
                let madr = (tag_lo >> 32) as u32;

                let ch = &mut self.channels[idx];
                ch.chcr = (ch.chcr & 0xFFFF) | (((tag_lo >> 16) as u32) << 16);
                ch.madr = madr;
                ch.qwc = qwc;

                let tie = ((ch.chcr >> 7) & 1) != 0;
                if id == 7 || (tie && irq) {
                    self.sif0_end = true;
                }
                if id == 1 && ((self.d_ctrl >> 4) & 3) == 1 {
                    self.d_stadr = madr;
                }
                if ch.qwc == 0 && self.sif0_end {
                    continue;
                }
            }

            let mut addr = Self::dma_addr_to_vaddr(self.channels[idx].madr);
            while self.channels[idx].qwc > 0 {
                let Some(qw) = sif.pop_sif0_qword() else {
                    if transferred > 0 {
                        self.total_qwords += transferred as u64;
                        self.ram_code_dirty = true;
                    }
                    return;
                };
                mem.write_u128_raw(resolve_ee_addr(addr), qw);
                addr = addr.wrapping_add(16);
                self.channels[idx].madr = self.channels[idx].madr.wrapping_add(16);
                self.channels[idx].qwc -= 1;
                transferred += 1;
                self.ram_code_dirty = true;
            }
        }

        if transferred > 0 {
            self.total_qwords += transferred as u64;
        }
    }

    /// EE DMAC ch6 (`SIF1`): pushes 128-bit qwords from EE RAM into EE→IOP SIF1 FIFO (Normal or Chain).
    fn run_sif1_dma(&mut self, mode: u8, mem: &MemoryMap, sif: &mut SifBridge) -> u32 {
        let ch = &mut self.channels[DmaChannelId::Sif1 as usize];
        if mode == 0 {
            let count = ch.qwc;
            let mut addr = Self::dma_addr_to_vaddr(ch.madr);
            for _ in 0..count {
                let qw = mem.read_u128_raw(resolve_ee_addr(addr));
                sif.push_sif1_qword(qw);
                addr = addr.wrapping_add(16);
            }
            ch.madr = ch.madr.wrapping_add(count * 16);
            ch.qwc = 0;
            return count;
        }

        let mut total_qwc = 0u32;
        let tte = ((ch.chcr >> 6) & 1) != 0;
        let mut asp = ((ch.chcr >> 4) & 3) as u8;
        let mut steps = 0u32;

        while steps < 4096 {
            steps += 1;
            let tag_qw = mem.read_u128_raw(resolve_ee_addr(Self::dma_addr_to_vaddr(ch.tadr)));
            let tag_lo = tag_qw as u64;
            let qwc = (tag_lo & 0xFFFF) as u32;
            let id = ((tag_lo >> 28) & 0x7) as u8;
            let irq = ((tag_lo >> 31) & 1) != 0;
            let next_addr = ((tag_lo >> 32) & 0xFFFF_FFF0) as u32;

            ch.chcr = (ch.chcr & 0xFFFF) | (((tag_lo >> 16) as u32) << 16);

            let (data_src, next_tadr, end_chain) = match id {
                0 => (next_addr, ch.tadr.wrapping_add(16), true), // REFE
                1 => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    false,
                ), // CNT
                2 => (ch.tadr.wrapping_add(16), next_addr, false), // NEXT
                3 | 4 => (next_addr, ch.tadr.wrapping_add(16), false), // REF / REFS
                5 => {
                    let ret = ch.tadr.wrapping_add(16 + qwc * 16);
                    if asp == 0 {
                        ch.asr0 = ret;
                        asp = 1;
                    } else if asp == 1 {
                        ch.asr1 = ret;
                        asp = 2;
                    }
                    (ch.tadr.wrapping_add(16), next_addr, false)
                }
                6 => {
                    let (ret_addr, done) = match asp {
                        2 => {
                            asp = 1;
                            (ch.asr1, false)
                        }
                        1 => {
                            asp = 0;
                            (ch.asr0, false)
                        }
                        _ => (ch.tadr.wrapping_add(16 + qwc * 16), true),
                    };
                    (ch.tadr.wrapping_add(16), ret_addr, done)
                }
                _ => (
                    ch.tadr.wrapping_add(16),
                    ch.tadr.wrapping_add(16 + qwc * 16),
                    true,
                ), // END
            };

            if tte {
                let hi = (tag_qw >> 64) as u64;
                sif.sif1_fifo.push_back(hi as u32);
                sif.sif1_fifo.push_back((hi >> 32) as u32);
                sif.ee_to_iop_words += 2;
            }

            let mut src = Self::dma_addr_to_vaddr(data_src);
            for _ in 0..qwc {
                let qw = mem.read_u128_raw(resolve_ee_addr(src));
                sif.push_sif1_qword(qw);
                src = src.wrapping_add(16);
                total_qwc += 1;
            }

            ch.madr = data_src.wrapping_add(qwc * 16);
            ch.tadr = next_tadr;
            ch.qwc = 0;

            let tie = ((ch.chcr >> 7) & 1) != 0;
            if end_chain || (tie && irq) {
                break;
            }
        }
        ch.chcr = (ch.chcr & !(3 << 4)) | ((asp as u32) << 4);
        total_qwc
    }
}
