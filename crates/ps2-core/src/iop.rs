//! PlayStation 2 I/O Processor (IOP): MIPS I R3000A 32-bit CPU (36.864 MHz),
//! IOP INTC, IOP Scratchpad, and SIF0/SIF1 DMA channels bridging to the EE.

#![forbid(unsafe_code)]

use crate::memory::{IOP_RAM_SIZE, MemoryMap};
use crate::sif::SifBridge;
use crate::sio2::Sio2;
use crate::spu2::Spu2;

/// IOP DMA channel state (ch9 = SIF0 IOP→EE, ch10 = SIF1 EE→IOP).
#[derive(Debug, Clone, Copy, Default)]
pub struct IopDmaChannel {
    pub madr: u32,
    pub bcr: u32,
    pub chcr: u32,
    pub tadr: u32,
}

/// PS2 IOP R3000A processor and local peripheral state.
#[derive(Debug, Clone)]
pub struct IopCpu {
    pub gpr: [u32; 32],
    pub pc: u32,
    pub delay_slot_target: Option<u32>,
    pub hi: u32,
    pub lo: u32,
    pub cop0: [u32; 32],
    pub scratchpad: [u8; 1024],

    // IOP Interrupt controller
    pub i_stat: u32,
    pub i_mask: u32,
    pub i_ctrl: u32,

    // IOP SIF DMA channels
    pub dma_sif0: IopDmaChannel,
    pub dma_sif1: IopDmaChannel,

    pub enabled: bool,
    pub halted: bool,
    pub insns_executed: u64,
    pub dma_transfers: u64,
    cycle_accum: u64,
}

impl Default for IopCpu {
    fn default() -> Self {
        Self::new()
    }
}

impl IopCpu {
    pub fn new() -> Self {
        let mut cpu = Self {
            gpr: [0; 32],
            pc: 0xBFC0_0000,
            delay_slot_target: None,
            hi: 0,
            lo: 0,
            cop0: [0; 32],
            scratchpad: [0; 1024],
            i_stat: 0,
            i_mask: 0,
            i_ctrl: 0,
            dma_sif0: IopDmaChannel::default(),
            dma_sif1: IopDmaChannel::default(),
            enabled: false,
            halted: false,
            insns_executed: 0,
            dma_transfers: 0,
            cycle_accum: 0,
        };
        cpu.reset();
        cpu
    }

    pub fn reset(&mut self) {
        self.gpr = [0; 32];
        self.pc = 0xBFC0_0000;
        self.delay_slot_target = None;
        self.hi = 0;
        self.lo = 0;
        self.cop0 = [0; 32];
        self.cop0[12] = 0x0040_0000; // BEV = 1
        self.cop0[15] = 0x0000_001F; // PS2 IOP R3000A PRId
        self.scratchpad.fill(0);
        self.i_stat = 0;
        self.i_mask = 0;
        self.i_ctrl = 0;
        self.dma_sif0 = IopDmaChannel::default();
        self.dma_sif1 = IopDmaChannel::default();
        self.halted = false;
        self.insns_executed = 0;
        self.dma_transfers = 0;
        self.cycle_accum = 0;
    }

    /// Loads a raw MIPS I binary directly into IOP RAM at `base_addr` and activates the IOP.
    pub fn load_program(&mut self, mem: &mut MemoryMap, base_addr: u32, code_words: &[u32]) {
        self.reset();
        let off = (base_addr & 0x001F_FFFF) as usize;
        let iop_ram = mem.iop_ram_mut();
        for (i, &w) in code_words.iter().enumerate() {
            let pos = off + i * 4;
            if pos + 4 <= iop_ram.len() {
                iop_ram[pos..pos + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        self.pc = base_addr;
        self.gpr[29] = 0x001F_FFE0; // $sp near top of 2 MiB IOP RAM
        self.enabled = true;
    }

    /// Advances IOP at the exact 1:8 EE-to-IOP clock ratio (`36.864 MHz` vs `294.912 MHz`).
    pub fn sync_ee_cycles(
        &mut self,
        ee_cycles: u64,
        mem: &mut MemoryMap,
        sif: &mut SifBridge,
        spu2: &mut Spu2,
        sio2: &mut Sio2,
    ) {
        if !self.enabled || self.halted {
            return;
        }
        self.cycle_accum = self.cycle_accum.saturating_add(ee_cycles);
        let iop_steps = self.cycle_accum / 8;
        self.cycle_accum %= 8;
        for _ in 0..iop_steps {
            if self.halted {
                break;
            }
            self.step(mem, sif, spu2, sio2);
        }
    }

    #[inline]
    fn set_gpr(&mut self, idx: usize, val: u32) {
        if idx != 0 {
            self.gpr[idx] = val;
        }
    }

    /// Executes one R3000A MIPS I instruction.
    pub fn step(
        &mut self,
        mem: &mut MemoryMap,
        sif: &mut SifBridge,
        spu2: &mut Spu2,
        sio2: &mut Sio2,
    ) {
        if self.halted {
            return;
        }

        let pc = self.pc;
        let word = self.read32(pc & !3, mem, sif, spu2, sio2);
        let next_seq = pc.wrapping_add(4);
        let pending_branch = self.delay_slot_target.take();
        self.insns_executed += 1;

        let mut next_pc = pending_branch.unwrap_or(next_seq);
        let mut new_delay: Option<u32> = None;

        let op = (word >> 26) & 0x3F;
        let rs = ((word >> 21) & 0x1F) as usize;
        let rt = ((word >> 16) & 0x1F) as usize;
        let rd = ((word >> 11) & 0x1F) as usize;
        let sa = (word >> 6) & 0x1F;
        let funct = word & 0x3F;
        let imm16 = (word & 0xFFFF) as u16;
        let simm16 = imm16 as i16 as i32;
        let btarget = next_seq.wrapping_add((simm16 << 2) as u32);

        match op {
            0x00 => match funct {
                0x00 => self.set_gpr(rd, self.gpr[rt].wrapping_shl(sa)),
                0x02 => self.set_gpr(rd, self.gpr[rt].wrapping_shr(sa)),
                0x03 => self.set_gpr(rd, ((self.gpr[rt] as i32).wrapping_shr(sa)) as u32),
                0x04 => self.set_gpr(rd, self.gpr[rt].wrapping_shl(self.gpr[rs] & 31)),
                0x06 => self.set_gpr(rd, self.gpr[rt].wrapping_shr(self.gpr[rs] & 31)),
                0x07 => self.set_gpr(
                    rd,
                    ((self.gpr[rt] as i32).wrapping_shr(self.gpr[rs] & 31)) as u32,
                ),
                0x08 => new_delay = Some(self.gpr[rs]),
                0x09 => {
                    let tgt = self.gpr[rs];
                    self.set_gpr(rd, pc.wrapping_add(8));
                    new_delay = Some(tgt);
                }
                0x0C => {
                    // SYSCALL exception
                    self.cop0[14] = pc;
                    self.cop0[13] = 8 << 2;
                    next_pc = if (self.cop0[12] & (1 << 22)) != 0 {
                        0xBFC0_0180
                    } else {
                        0x8000_0080
                    };
                }
                0x0D => self.halted = true, // BREAK
                0x10 => self.set_gpr(rd, self.hi),
                0x11 => self.hi = self.gpr[rs],
                0x12 => self.set_gpr(rd, self.lo),
                0x13 => self.lo = self.gpr[rs],
                0x18 => {
                    let prod =
                        (self.gpr[rs] as i32 as i64).wrapping_mul(self.gpr[rt] as i32 as i64);
                    self.lo = prod as u32;
                    self.hi = (prod >> 32) as u32;
                }
                0x19 => {
                    let prod = (self.gpr[rs] as u64).wrapping_mul(self.gpr[rt] as u64);
                    self.lo = prod as u32;
                    self.hi = (prod >> 32) as u32;
                }
                0x1A => {
                    let num = self.gpr[rs] as i32;
                    let den = self.gpr[rt] as i32;
                    if den == 0 {
                        self.lo = if num >= 0 { u32::MAX } else { 1 };
                        self.hi = num as u32;
                    } else if num == i32::MIN && den == -1 {
                        self.lo = i32::MIN as u32;
                        self.hi = 0;
                    } else {
                        self.lo = (num / den) as u32;
                        self.hi = (num % den) as u32;
                    }
                }
                0x1B => {
                    let num = self.gpr[rs];
                    let den = self.gpr[rt];
                    if let Some(q) = num.checked_div(den) {
                        self.lo = q;
                        self.hi = num % den;
                    } else {
                        self.lo = u32::MAX;
                        self.hi = num;
                    }
                }
                0x20 | 0x21 => self.set_gpr(rd, self.gpr[rs].wrapping_add(self.gpr[rt])),
                0x22 | 0x23 => self.set_gpr(rd, self.gpr[rs].wrapping_sub(self.gpr[rt])),
                0x24 => self.set_gpr(rd, self.gpr[rs] & self.gpr[rt]),
                0x25 => self.set_gpr(rd, self.gpr[rs] | self.gpr[rt]),
                0x26 => self.set_gpr(rd, self.gpr[rs] ^ self.gpr[rt]),
                0x27 => self.set_gpr(rd, !(self.gpr[rs] | self.gpr[rt])),
                0x2A => self.set_gpr(rd, u32::from((self.gpr[rs] as i32) < (self.gpr[rt] as i32))),
                0x2B => self.set_gpr(rd, u32::from(self.gpr[rs] < self.gpr[rt])),
                _ => {}
            },
            0x01 => {
                let val = self.gpr[rs] as i32;
                let link = (rt & 0x10) != 0;
                if link {
                    self.set_gpr(31, pc.wrapping_add(8));
                }
                let take = if (rt & 1) != 0 { val >= 0 } else { val < 0 };
                if take {
                    new_delay = Some(btarget);
                }
            }
            0x02 => new_delay = Some((next_seq & 0xF000_0000) | ((word & 0x03FF_FFFF) << 2)),
            0x03 => {
                self.set_gpr(31, pc.wrapping_add(8));
                new_delay = Some((next_seq & 0xF000_0000) | ((word & 0x03FF_FFFF) << 2));
            }
            0x04 => {
                if self.gpr[rs] == self.gpr[rt] {
                    new_delay = Some(btarget);
                }
            }
            0x05 => {
                if self.gpr[rs] != self.gpr[rt] {
                    new_delay = Some(btarget);
                }
            }
            0x06 => {
                if (self.gpr[rs] as i32) <= 0 {
                    new_delay = Some(btarget);
                }
            }
            0x07 => {
                if (self.gpr[rs] as i32) > 0 {
                    new_delay = Some(btarget);
                }
            }
            0x08 | 0x09 => self.set_gpr(rt, self.gpr[rs].wrapping_add(simm16 as u32)),
            0x0A => self.set_gpr(rt, u32::from((self.gpr[rs] as i32) < simm16)),
            0x0B => self.set_gpr(rt, u32::from(self.gpr[rs] < simm16 as u32)),
            0x0C => self.set_gpr(rt, self.gpr[rs] & (imm16 as u32)),
            0x0D => self.set_gpr(rt, self.gpr[rs] | (imm16 as u32)),
            0x0E => self.set_gpr(rt, self.gpr[rs] ^ (imm16 as u32)),
            0x0F => self.set_gpr(rt, (imm16 as u32) << 16),
            0x10 => match rs {
                0x00 => self.set_gpr(rt, self.cop0[rd]),
                0x04 => self.cop0[rd] = self.gpr[rt],
                0x10 if funct == 0x10 => {
                    // RFE: shift status mode bits right by 2
                    let sr = self.cop0[12];
                    self.cop0[12] = (sr & !0xF) | ((sr >> 2) & 0xF);
                }
                _ => {}
            },
            0x20 => {
                let addr = self.gpr[rs].wrapping_add(simm16 as u32);
                let v = self.read8(addr, mem, sif, spu2, sio2) as i8 as i32 as u32;
                self.set_gpr(rt, v);
            }
            0x21 => {
                let addr = self.gpr[rs].wrapping_add(simm16 as u32);
                let v = self.read16(addr, mem, sif, spu2, sio2) as i16 as i32 as u32;
                self.set_gpr(rt, v);
            }
            0x23 => {
                let addr = self.gpr[rs].wrapping_add(simm16 as u32);
                let val = self.read32(addr, mem, sif, spu2, sio2);
                self.set_gpr(rt, val);
            }
            0x24 => {
                let addr = self.gpr[rs].wrapping_add(simm16 as u32);
                let v = self.read8(addr, mem, sif, spu2, sio2) as u32;
                self.set_gpr(rt, v);
            }
            0x25 => {
                let addr = self.gpr[rs].wrapping_add(simm16 as u32);
                let v = self.read16(addr, mem, sif, spu2, sio2) as u32;
                self.set_gpr(rt, v);
            }
            0x28 => {
                let addr = self.gpr[rs].wrapping_add(simm16 as u32);
                self.write8(addr, self.gpr[rt] as u8, mem, sif, spu2, sio2);
            }
            0x29 => {
                let addr = self.gpr[rs].wrapping_add(simm16 as u32);
                self.write16(addr, self.gpr[rt] as u16, mem, sif, spu2, sio2);
            }
            0x2B => {
                let addr = self.gpr[rs].wrapping_add(simm16 as u32);
                self.write32(addr, self.gpr[rt], mem, sif, spu2, sio2);
            }
            _ => {}
        }

        self.pc = next_pc;
        self.delay_slot_target = new_delay;
    }

    fn read8(
        &self,
        vaddr: u32,
        mem: &MemoryMap,
        sif: &SifBridge,
        spu2: &Spu2,
        sio2: &mut Sio2,
    ) -> u8 {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < IOP_RAM_SIZE as u32 {
            mem.iop_ram()[paddr as usize]
        } else if (0x1FC0_0000..0x2000_0000).contains(&paddr) {
            mem.bios()[(paddr - 0x1FC0_0000) as usize]
        } else if (0x1F80_0000..0x1F80_0400).contains(&paddr) {
            self.scratchpad[(paddr - 0x1F80_0000) as usize]
        } else if (0x1F80_8200..=0x1F80_8283).contains(&paddr) {
            sio2.read8(paddr - 0x1F80_8200)
        } else {
            (self.read32(vaddr & !3, mem, sif, spu2, sio2) >> ((vaddr & 3) * 8)) as u8
        }
    }

    fn read16(
        &self,
        vaddr: u32,
        mem: &MemoryMap,
        sif: &SifBridge,
        spu2: &Spu2,
        sio2: &mut Sio2,
    ) -> u16 {
        let paddr = vaddr & 0x1FFF_FFFF;
        if (0x1F90_0000..0x1F90_0800).contains(&paddr) {
            return spu2.read16(paddr - 0x1F90_0000);
        }
        let lo = self.read8(vaddr, mem, sif, spu2, sio2) as u16;
        let hi = self.read8(vaddr.wrapping_add(1), mem, sif, spu2, sio2) as u16;
        lo | (hi << 8)
    }

    pub fn read32(
        &self,
        vaddr: u32,
        mem: &MemoryMap,
        sif: &SifBridge,
        spu2: &Spu2,
        sio2: &mut Sio2,
    ) -> u32 {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr + 4 <= IOP_RAM_SIZE as u32 {
            let off = paddr as usize;
            let b = &mem.iop_ram()[off..off + 4];
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else if (0x1FC0_0000..0x2000_0000).contains(&paddr) {
            let off = (paddr - 0x1FC0_0000) as usize;
            let b = &mem.bios()[off..off + 4];
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else if (0x1F80_0000..0x1F80_03FC).contains(&paddr) {
            let off = (paddr - 0x1F80_0000) as usize;
            let b = &self.scratchpad[off..off + 4];
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else if (0x1D00_0000..0x1D00_0070).contains(&paddr) {
            sif.iop_read32((paddr - 0x1D00_0000) as usize)
        } else if (0x1F80_8200..=0x1F80_8283).contains(&paddr) {
            sio2.read32(paddr - 0x1F80_8200)
        } else if (0x1F90_0000..0x1F90_0800).contains(&paddr) {
            let off = paddr - 0x1F90_0000;
            (spu2.read16(off) as u32) | ((spu2.read16(off + 2) as u32) << 16)
        } else {
            match paddr {
                0x1F80_1070 => self.i_stat,
                0x1F80_1074 => self.i_mask,
                0x1F80_1078 => self.i_ctrl,
                0x1F80_1520 => self.dma_sif0.madr,
                0x1F80_1524 => self.dma_sif0.bcr,
                0x1F80_1528 => self.dma_sif0.chcr,
                0x1F80_152C => self.dma_sif0.tadr,
                0x1F80_1530 => self.dma_sif1.madr,
                0x1F80_1534 => self.dma_sif1.bcr,
                0x1F80_1538 => self.dma_sif1.chcr,
                0x1F80_153C => self.dma_sif1.tadr,
                _ => 0,
            }
        }
    }

    fn write8(
        &mut self,
        vaddr: u32,
        val: u8,
        mem: &mut MemoryMap,
        _sif: &mut SifBridge,
        _spu2: &mut Spu2,
        sio2: &mut Sio2,
    ) {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr < IOP_RAM_SIZE as u32 {
            mem.iop_ram_mut()[paddr as usize] = val;
        } else if (0x1F80_0000..0x1F80_0400).contains(&paddr) {
            self.scratchpad[(paddr - 0x1F80_0000) as usize] = val;
        } else if (0x1F80_8200..=0x1F80_8283).contains(&paddr) {
            sio2.write8(paddr - 0x1F80_8200, val);
        }
    }

    fn write16(
        &mut self,
        vaddr: u32,
        val: u16,
        mem: &mut MemoryMap,
        sif: &mut SifBridge,
        spu2: &mut Spu2,
        sio2: &mut Sio2,
    ) {
        let paddr = vaddr & 0x1FFF_FFFF;
        if (0x1F90_0000..0x1F90_0800).contains(&paddr) {
            spu2.write16(paddr - 0x1F90_0000, val);
            return;
        }
        self.write8(vaddr, val as u8, mem, sif, spu2, sio2);
        self.write8(
            vaddr.wrapping_add(1),
            (val >> 8) as u8,
            mem,
            sif,
            spu2,
            sio2,
        );
    }

    pub fn write32(
        &mut self,
        vaddr: u32,
        val: u32,
        mem: &mut MemoryMap,
        sif: &mut SifBridge,
        spu2: &mut Spu2,
        sio2: &mut Sio2,
    ) {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr + 4 <= IOP_RAM_SIZE as u32 {
            let off = paddr as usize;
            mem.iop_ram_mut()[off..off + 4].copy_from_slice(&val.to_le_bytes());
        } else if (0x1F80_0000..0x1F80_03FC).contains(&paddr) {
            let off = (paddr - 0x1F80_0000) as usize;
            self.scratchpad[off..off + 4].copy_from_slice(&val.to_le_bytes());
        } else if (0x1D00_0000..0x1D00_0070).contains(&paddr) {
            sif.iop_write32((paddr - 0x1D00_0000) as usize, val);
        } else if (0x1F80_8200..=0x1F80_8283).contains(&paddr) {
            sio2.write32(paddr - 0x1F80_8200, val);
        } else if (0x1F90_0000..0x1F90_0800).contains(&paddr) {
            let off = paddr - 0x1F90_0000;
            spu2.write16(off, val as u16);
            spu2.write16(off + 2, (val >> 16) as u16);
        } else {
            match paddr {
                0x1F80_1070 => self.i_stat &= val,
                0x1F80_1074 => self.i_mask = val,
                0x1F80_1078 => self.i_ctrl = val & 1,
                0x1F80_1520 => self.dma_sif0.madr = val & 0x001F_FFFC,
                0x1F80_1524 => self.dma_sif0.bcr = val,
                0x1F80_1528 => {
                    self.dma_sif0.chcr = val;
                    if (val & (1 << 24)) != 0 {
                        self.exec_sif0_dma(mem, sif);
                    }
                }
                0x1F80_152C => self.dma_sif0.tadr = val & 0x001F_FFFC,
                0x1F80_1530 => self.dma_sif1.madr = val & 0x001F_FFFC,
                0x1F80_1534 => self.dma_sif1.bcr = val,
                0x1F80_1538 => {
                    self.dma_sif1.chcr = val;
                    if (val & (1 << 24)) != 0 {
                        self.exec_sif1_dma(mem, sif);
                    }
                }
                0x1F80_153C => self.dma_sif1.tadr = val & 0x001F_FFFC,
                _ => {}
            }
        }
    }

    /// Executes IOP DMA ch9 (`SIF0`: IOP RAM → SIF0 FIFO → EE).
    fn exec_sif0_dma(&mut self, mem: &MemoryMap, sif: &mut SifBridge) {
        let bs = (self.dma_sif0.bcr & 0xFFFF).max(1);
        let ba = ((self.dma_sif0.bcr >> 16) & 0xFFFF).max(1);
        let words = bs.saturating_mul(ba);
        let mut addr = self.dma_sif0.madr & 0x001F_FFFC;

        for _ in 0..words {
            let off = addr as usize;
            let w = if off + 4 <= mem.iop_ram().len() {
                let b = &mem.iop_ram()[off..off + 4];
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            } else {
                0
            };
            sif.push_sif0_word(w);
            addr = (addr + 4) & 0x001F_FFFC;
        }
        self.dma_sif0.madr = addr;
        self.dma_sif0.chcr &= !(1 << 24);
        sif.sif0_transfers += 1;
        self.dma_transfers += 1;
    }

    /// Executes IOP DMA ch10 (`SIF1`: EE → SIF1 FIFO → IOP RAM).
    fn exec_sif1_dma(&mut self, mem: &mut MemoryMap, sif: &mut SifBridge) {
        let bs = (self.dma_sif1.bcr & 0xFFFF).max(1);
        let ba = ((self.dma_sif1.bcr >> 16) & 0xFFFF).max(1);
        let words = bs.saturating_mul(ba);
        let mut addr = self.dma_sif1.madr & 0x001F_FFFC;

        for _ in 0..words {
            let Some(w) = sif.pop_sif1_word() else {
                break;
            };
            let off = addr as usize;
            if off + 4 <= mem.iop_ram_mut().len() {
                mem.iop_ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
            addr = (addr + 4) & 0x001F_FFFC;
        }
        self.dma_sif1.madr = addr;
        self.dma_sif1.chcr &= !(1 << 24);
        sif.sif1_transfers += 1;
        self.dma_transfers += 1;
    }
}
