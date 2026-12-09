//! Emotion Engine (EE) R5900 CPU state and reference interpreter.
//!
//! Supports 128-bit GPRs, MIPS III 64-bit integer instructions, EE-specific 128-bit
//! MMI SIMD instructions, COP0 system control, COP1 single-precision FPU, exact branch
//! delay slot semantics, and HLE EE Kernel syscall interception for bare ELF execution.

#![forbid(unsafe_code)]

use ps2_gs::GsState;

use crate::dmac::Dmac;
use crate::hw::EeHw;
use crate::kernel::EeKernel;
use crate::memory::{MemRegion, MemoryMap, ResolvedAddr, resolve_ee_addr};
use crate::tlb::{Tlb, TlbLookup};
use crate::vif::VifUnit;
use crate::vu::VuUnit;

/// Canonical MIPS/R5900 register names (`$0..$31`).
pub const GPR_NAMES: [&str; 32] = [
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
    "t7", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp",
    "ra",
];

/// COP0 register indices.
pub mod cop0 {
    pub const INDEX: usize = 0;
    pub const RANDOM: usize = 1;
    pub const ENTRYLO0: usize = 2;
    pub const ENTRYLO1: usize = 3;
    pub const CONTEXT: usize = 4;
    pub const PAGEMASK: usize = 5;
    pub const WIRED: usize = 6;
    pub const BADVADDR: usize = 8;
    pub const COUNT: usize = 9;
    pub const ENTRYHI: usize = 10;
    pub const COMPARE: usize = 11;
    pub const STATUS: usize = 12;
    pub const CAUSE: usize = 13;
    pub const EPC: usize = 14;
    pub const PRID: usize = 15;
    pub const CONFIG: usize = 16;
    pub const ERROREPC: usize = 30;
}

/// Recorded EE syscall event for reverse-engineering logs.
#[derive(Debug, Clone)]
pub struct SyscallEvent {
    pub pc: u32,
    pub code: u8,
    pub name: &'static str,
    pub args: [u32; 4],
    pub ret: u64,
}

/// Maps EE Kernel syscall IDs (`$v1`) to official PS2 BIOS names.
pub const fn syscall_name(code: u8) -> &'static str {
    match code {
        0x01 => "ResetEE",
        0x02 => "SetGsCrt",
        0x04 => "Exit",
        0x06 => "LoadExecPS2",
        0x07 => "ExecPS2",
        0x10 => "AddIntcHandler",
        0x11 => "RemoveIntcHandler",
        0x12 => "AddDmacHandler",
        0x13 => "RemoveDmacHandler",
        0x14 => "EnableIntc",
        0x15 => "DisableIntc",
        0x16 => "EnableDmac",
        0x17 => "DisableDmac",
        0x20 => "CreateThread",
        0x21 => "DeleteThread",
        0x22 => "StartThread",
        0x23 => "ExitThread",
        0x29 => "ChangeThreadPriority",
        0x2F => "GetThreadId",
        0x30 => "ReferThreadStatus",
        0x32 => "SleepThread",
        0x33 => "WakeupThread",
        0x34 => "iWakeupThread",
        0x3C => "InitMainThread",
        0x3D => "InitHeap",
        0x3E => "EndOfHeap",
        0x40 => "CreateSema",
        0x41 => "DeleteSema",
        0x42 => "SignalSema",
        0x43 => "iSignalSema",
        0x44 => "WaitSema",
        0x45 => "PollSema",
        0x46 => "iPollSema",
        0x47 => "ReferSemaStatus",
        0x48 => "iReferSemaStatus",
        0x64 => "FlushCache",
        0x70 => "GsPutIMR",
        0x71 => "GsGetIMR",
        0x74 => "SetVSyncFlag",
        0x77 => "SifSetDma",
        0x78 => "SifDmaStat",
        0x79 => "SifSetReg",
        0x7A => "SifGetReg",
        0x7F => "GetMemorySize",
        _ => "UnknownSyscall",
    }
}

/// Emotion Engine R5900 CPU state.
#[derive(Debug, Clone)]
pub struct EeCpu {
    pub gpr: [u128; 32],
    pub pc: u32,
    /// When `Some(target)`, the current instruction is in a branch delay slot and will jump to `target` next.
    pub delay_slot_target: Option<u32>,
    pub hi: u64,
    pub lo: u64,
    pub hi1: u64,
    pub lo1: u64,
    pub sa: u32,
    pub cop0: [u32; 32],
    pub tlb: Tlb,
    pub fpr: [f32; 32],
    pub fpu_acc: f32,
    pub fcr31: u32,
    pub insns_executed: u64,
    pub exceptions_taken: u64,
    pub(crate) pending_exception_pc: Option<u32>,
    pub halted: bool,
    pub icache_invalidated: bool,
    pub last_icache_pc: u32,
    pub last_syscall: Option<SyscallEvent>,
    pub kernel: EeKernel,
}

impl Default for EeCpu {
    fn default() -> Self {
        Self::new()
    }
}

impl EeCpu {
    pub fn new() -> Self {
        let mut cpu = Self {
            gpr: [0; 32],
            pc: 0xBFC0_0000, // PS2 BIOS reset vector
            delay_slot_target: None,
            hi: 0,
            lo: 0,
            hi1: 0,
            lo1: 0,
            sa: 0,
            cop0: [0; 32],
            tlb: Tlb::new(),
            fpr: [0.0; 32],
            fpu_acc: 0.0,
            fcr31: 0,
            insns_executed: 0,
            exceptions_taken: 0,
            pending_exception_pc: None,
            halted: false,
            icache_invalidated: false,
            last_icache_pc: 0,
            last_syscall: None,
            kernel: EeKernel::new(),
        };
        cpu.reset_boot_state();
        cpu
    }

    pub fn reset_boot_state(&mut self) {
        self.gpr = [0; 32];
        self.pc = 0xBFC0_0000;
        self.delay_slot_target = None;
        self.hi = 0;
        self.lo = 0;
        self.hi1 = 0;
        self.lo1 = 0;
        self.sa = 0;
        self.cop0 = [0; 32];
        self.cop0[cop0::STATUS] = 0x7040_0004; // BEV=1, ERL=1, CU0/1/2 enabled
        self.cop0[cop0::PRID] = 0x0000_2E20; // EE R5900 revision 2.0
        self.cop0[cop0::CONFIG] = 0x0000_0440;
        self.tlb.reset();
        self.fpr = [0.0; 32];
        self.fpu_acc = 0.0;
        self.fcr31 = 0;
        self.insns_executed = 0;
        self.exceptions_taken = 0;
        self.pending_exception_pc = None;
        self.halted = false;
        self.last_syscall = None;
        self.kernel.reset();
    }

    /// Initializes CPU registers for direct ELF execution (mirrors `LoadExecPS2` state).
    pub fn reset_for_elf(&mut self, entry_point: u32) {
        self.reset_boot_state();
        self.pc = entry_point;
        self.cop0[cop0::STATUS] = 0x7001_0001; // IE=1, EIE=1, CU0/1/2 enabled
        self.set_gpr_u64(29, 0x01FF_FFE0); // $sp near top of 32 MiB EE RAM
        self.set_gpr_u64(31, 0x0000_0000); // $ra
    }

    #[inline]
    pub fn gpr_u32(&self, reg: usize) -> u32 {
        self.gpr[reg] as u32
    }

    #[inline]
    pub fn gpr_i32(&self, reg: usize) -> i32 {
        self.gpr[reg] as i32
    }

    #[inline]
    pub fn gpr_u64(&self, reg: usize) -> u64 {
        self.gpr[reg] as u64
    }

    #[inline]
    pub fn gpr_i64(&self, reg: usize) -> i64 {
        self.gpr[reg] as i64
    }

    #[inline]
    pub fn set_gpr_i32(&mut self, reg: usize, val: i32) {
        if reg != 0 {
            self.gpr[reg] = (val as i64) as u64 as u128;
        }
    }

    #[inline]
    pub fn set_gpr_u64(&mut self, reg: usize, val: u64) {
        if reg != 0 {
            self.gpr[reg] = val as u128;
        }
    }

    #[inline]
    pub fn set_gpr_u128(&mut self, reg: usize, val: u128) {
        if reg != 0 {
            self.gpr[reg] = val;
        }
    }

    /// Reflects live INTC (IP2) and DMAC (IP3) interrupt lines into `COP0.CAUSE` and dispatches
    /// an external interrupt exception if unmasked and not in a delay slot. Returns `true` if taken.
    pub fn check_interrupts(&mut self, dmac: &Dmac, hw: &EeHw) -> bool {
        let intc_bit = if hw.intc.pending() { 1 << 10 } else { 0 };
        let dmac_bit = if ((dmac.d_stat & 0x3FF) & ((dmac.d_stat >> 16) & 0x3FF)) != 0 {
            1 << 11
        } else {
            0
        };
        self.cop0[cop0::CAUSE] = (self.cop0[cop0::CAUSE] & !0x0C00) | intc_bit | dmac_bit;
        let status = self.cop0[cop0::STATUS];
        if self.delay_slot_target.is_none()
            && (status & ((1 << 16) | 1)) == ((1 << 16) | 1)
            && (status & 0x06) == 0
            && ((self.cop0[cop0::CAUSE] & status) & 0x0C00) != 0
        {
            self.pc = self.raise_exception(0, self.pc, None, false);
            return true;
        }
        false
    }

    /// Executes exactly one R5900 instruction and returns EE cycles consumed.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        mem: &mut MemoryMap,
        dmac: &mut Dmac,
        hw: &mut EeHw,
        gs: &mut GsState,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
    ) -> u64 {
        self.step_inner(mem, dmac, hw, gs, vif0, vif1, vu0, vu1, true)
    }

    /// Executes one R5900 instruction without taking asynchronous external IRQs (for mid-block JIT slow calls).
    #[allow(clippy::too_many_arguments)]
    pub fn step_no_irq(
        &mut self,
        mem: &mut MemoryMap,
        dmac: &mut Dmac,
        hw: &mut EeHw,
        gs: &mut GsState,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
    ) -> u64 {
        self.step_inner(mem, dmac, hw, gs, vif0, vif1, vu0, vu1, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_inner(
        &mut self,
        mem: &mut MemoryMap,
        dmac: &mut Dmac,
        hw: &mut EeHw,
        gs: &mut GsState,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
        check_irq: bool,
    ) -> u64 {
        if self.halted {
            return 1;
        }

        if check_irq {
            self.check_interrupts(dmac, hw);
        }

        let pc = self.pc;
        let opcode_word = mem.fetch_u32(pc);
        let next_seq = pc.wrapping_add(4);
        let pending_branch = self.delay_slot_target.take();

        self.cop0[cop0::COUNT] = self.cop0[cop0::COUNT].wrapping_add(1);
        self.insns_executed += 1;
        self.last_syscall = None;

        let mut next_pc = pending_branch.unwrap_or(next_seq);
        let mut new_delay_target: Option<u32> = None;
        let mut nullify_delay_slot = false;

        let op = (opcode_word >> 26) & 0x3F;
        let rs = ((opcode_word >> 21) & 0x1F) as usize;
        let rt = ((opcode_word >> 16) & 0x1F) as usize;
        let rd = ((opcode_word >> 11) & 0x1F) as usize;
        let sa = (opcode_word >> 6) & 0x1F;
        let funct = opcode_word & 0x3F;
        let imm16 = (opcode_word & 0xFFFF) as u16;
        let simm16 = imm16 as i16;
        let target26 = opcode_word & 0x03FF_FFFF;

        match op {
            // SPECIAL
            0x00 => match funct {
                0x00 => self.set_gpr_i32(rd, (self.gpr_u32(rt).wrapping_shl(sa)) as i32), // SLL
                0x02 => self.set_gpr_i32(rd, (self.gpr_u32(rt).wrapping_shr(sa)) as i32), // SRL
                0x03 => self.set_gpr_i32(rd, self.gpr_i32(rt).wrapping_shr(sa)),          // SRA
                0x04 => {
                    let sh = self.gpr_u32(rs) & 0x1F;
                    self.set_gpr_i32(rd, (self.gpr_u32(rt).wrapping_shl(sh)) as i32); // SLLV
                }
                0x06 => {
                    let sh = self.gpr_u32(rs) & 0x1F;
                    self.set_gpr_i32(rd, (self.gpr_u32(rt).wrapping_shr(sh)) as i32); // SRLV
                }
                0x07 => {
                    let sh = self.gpr_u32(rs) & 0x1F;
                    self.set_gpr_i32(rd, self.gpr_i32(rt).wrapping_shr(sh)); // SRAV
                }
                0x08 => new_delay_target = Some(self.gpr_u32(rs)), // JR
                0x09 => {
                    let tgt = self.gpr_u32(rs);
                    self.set_gpr_i32(rd, pc.wrapping_add(8) as i32);
                    new_delay_target = Some(tgt); // JALR
                }
                0x0A => {
                    if self.gpr_u64(rt) == 0 {
                        self.set_gpr_u64(rd, self.gpr_u64(rs)); // MOVZ
                    }
                }
                0x0B => {
                    if self.gpr_u64(rt) != 0 {
                        self.set_gpr_u64(rd, self.gpr_u64(rs)); // MOVN
                    }
                }
                0x0C => {
                    // SYSCALL
                    if !mem.has_bios() {
                        let ev = self.handle_hle_syscall(pc, mem, dmac, gs, hw);
                        self.last_syscall = Some(ev);
                    } else {
                        self.cop0[cop0::EPC] = pc;
                        self.cop0[cop0::CAUSE] = (8 << 2) | (self.cop0[cop0::CAUSE] & !0x7C);
                        self.cop0[cop0::STATUS] |= 1 << 1; // EXL
                        next_pc = 0x8000_0180;
                    }
                }
                0x0D => self.halted = true, // BREAK
                0x0F => {}                  // SYNC
                0x10 => self.set_gpr_u64(rd, self.hi),
                0x11 => self.hi = self.gpr_u64(rs),
                0x12 => self.set_gpr_u64(rd, self.lo),
                0x13 => self.lo = self.gpr_u64(rs),
                0x14 => {
                    let sh = self.gpr_u32(rs) & 0x3F;
                    self.set_gpr_u64(rd, self.gpr_u64(rt).wrapping_shl(sh)); // DSLLV
                }
                0x16 => {
                    let sh = self.gpr_u32(rs) & 0x3F;
                    self.set_gpr_u64(rd, self.gpr_u64(rt).wrapping_shr(sh)); // DSRLV
                }
                0x17 => {
                    let sh = self.gpr_u32(rs) & 0x3F;
                    self.set_gpr_u64(rd, self.gpr_i64(rt).wrapping_shr(sh) as u64); // DSRAV
                }
                0x18 => {
                    // MULT (R5900 also writes lo to rd!)
                    let prod = (self.gpr_i32(rs) as i64).wrapping_mul(self.gpr_i32(rt) as i64);
                    self.lo = (prod as i32) as i64 as u64;
                    self.hi = ((prod >> 32) as i32) as i64 as u64;
                    self.set_gpr_u64(rd, self.lo);
                }
                0x19 => {
                    // MULTU
                    let prod = (self.gpr_u32(rs) as u64).wrapping_mul(self.gpr_u32(rt) as u64);
                    self.lo = (prod as i32) as i64 as u64;
                    self.hi = ((prod >> 32) as i32) as i64 as u64;
                    self.set_gpr_u64(rd, self.lo);
                }
                0x1A => {
                    // DIV
                    let num = self.gpr_i32(rs);
                    let den = self.gpr_i32(rt);
                    if den == 0 {
                        self.lo = if num >= 0 { u64::MAX } else { 1 };
                        self.hi = num as i64 as u64;
                    } else if num == i32::MIN && den == -1 {
                        self.lo = i32::MIN as i64 as u64;
                        self.hi = 0;
                    } else {
                        self.lo = (num / den) as i64 as u64;
                        self.hi = (num % den) as i64 as u64;
                    }
                }
                0x1B => {
                    // DIVU
                    let num = self.gpr_u32(rs);
                    let den = self.gpr_u32(rt);
                    if let Some(q) = num.checked_div(den) {
                        self.lo = (q as i32) as i64 as u64;
                        self.hi = ((num % den) as i32) as i64 as u64;
                    } else {
                        self.lo = u64::MAX;
                        self.hi = (num as i32) as i64 as u64;
                    }
                }
                0x20 | 0x21 => {
                    self.set_gpr_i32(rd, self.gpr_i32(rs).wrapping_add(self.gpr_i32(rt)))
                } // ADD/ADDU
                0x22 | 0x23 => {
                    self.set_gpr_i32(rd, self.gpr_i32(rs).wrapping_sub(self.gpr_i32(rt)))
                } // SUB/SUBU
                0x24 => self.set_gpr_u64(rd, self.gpr_u64(rs) & self.gpr_u64(rt)), // AND
                0x25 => self.set_gpr_u64(rd, self.gpr_u64(rs) | self.gpr_u64(rt)), // OR
                0x26 => self.set_gpr_u64(rd, self.gpr_u64(rs) ^ self.gpr_u64(rt)), // XOR
                0x27 => self.set_gpr_u64(rd, !(self.gpr_u64(rs) | self.gpr_u64(rt))), // NOR
                0x28 => self.set_gpr_u64(rd, self.sa as u64),                      // MFSA
                0x29 => self.sa = self.gpr_u32(rs) & 0x7F,                         // MTSA
                0x2A => self.set_gpr_u64(rd, u64::from(self.gpr_i64(rs) < self.gpr_i64(rt))), // SLT
                0x2B => self.set_gpr_u64(rd, u64::from(self.gpr_u64(rs) < self.gpr_u64(rt))), // SLTU
                0x2C | 0x2D => {
                    self.set_gpr_u64(rd, self.gpr_u64(rs).wrapping_add(self.gpr_u64(rt)))
                } // DADD/DADDU
                0x2E | 0x2F => {
                    self.set_gpr_u64(rd, self.gpr_u64(rs).wrapping_sub(self.gpr_u64(rt)))
                } // DSUB/DSUBU
                0x38 => self.set_gpr_u64(rd, self.gpr_u64(rt).wrapping_shl(sa)), // DSLL
                0x3A => self.set_gpr_u64(rd, self.gpr_u64(rt).wrapping_shr(sa)), // DSRL
                0x3B => self.set_gpr_u64(rd, self.gpr_i64(rt).wrapping_shr(sa) as u64), // DSRA
                0x3C => self.set_gpr_u64(rd, self.gpr_u64(rt).wrapping_shl(sa + 32)), // DSLL32
                0x3E => self.set_gpr_u64(rd, self.gpr_u64(rt).wrapping_shr(sa + 32)), // DSRL32
                0x3F => self.set_gpr_u64(rd, self.gpr_i64(rt).wrapping_shr(sa + 32) as u64), // DSRA32
                _ => {}
            },

            // REGIMM
            0x01 => {
                let btarget = next_seq.wrapping_add(((simm16 as i32) << 2) as u32);
                let val = self.gpr_i64(rs);
                match rt {
                    0x00 => {
                        if val < 0 {
                            new_delay_target = Some(btarget);
                        }
                    }
                    0x01 => {
                        if val >= 0 {
                            new_delay_target = Some(btarget);
                        }
                    }
                    0x02 => {
                        if val < 0 {
                            new_delay_target = Some(btarget);
                        } else {
                            nullify_delay_slot = true;
                        }
                    }
                    0x03 => {
                        if val >= 0 {
                            new_delay_target = Some(btarget);
                        } else {
                            nullify_delay_slot = true;
                        }
                    }
                    0x10 => {
                        self.set_gpr_i32(31, pc.wrapping_add(8) as i32);
                        if val < 0 {
                            new_delay_target = Some(btarget);
                        }
                    }
                    0x11 => {
                        self.set_gpr_i32(31, pc.wrapping_add(8) as i32);
                        if val >= 0 {
                            new_delay_target = Some(btarget);
                        }
                    }
                    0x18 => self.sa = ((self.gpr_u32(rs) ^ (imm16 as u32)) & 0xF) * 8, // MTSAB
                    0x19 => self.sa = ((self.gpr_u32(rs) ^ (imm16 as u32)) & 0x7) * 16, // MTSAH
                    _ => {}
                }
            }

            // J / JAL
            0x02 => new_delay_target = Some((next_seq & 0xF000_0000) | (target26 << 2)),
            0x03 => {
                self.set_gpr_i32(31, pc.wrapping_add(8) as i32);
                new_delay_target = Some((next_seq & 0xF000_0000) | (target26 << 2));
            }

            // Branches
            0x04 => {
                if self.gpr_u64(rs) == self.gpr_u64(rt) {
                    new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                }
            }
            0x05 => {
                if self.gpr_u64(rs) != self.gpr_u64(rt) {
                    new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                }
            }
            0x06 => {
                if self.gpr_i64(rs) <= 0 {
                    new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                }
            }
            0x07 => {
                if self.gpr_i64(rs) > 0 {
                    new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                }
            }
            // Immediate ALU
            0x08 | 0x09 => {
                self.set_gpr_i32(rt, self.gpr_i32(rs).wrapping_add(simm16 as i32)); // ADDI/ADDIU
            }
            0x0A => self.set_gpr_u64(rt, u64::from(self.gpr_i64(rs) < simm16 as i64)), // SLTI
            0x0B => self.set_gpr_u64(rt, u64::from(self.gpr_u64(rs) < (simm16 as i64) as u64)), // SLTIU
            0x0C => self.set_gpr_u64(rt, self.gpr_u64(rs) & (imm16 as u64)), // ANDI
            0x0D => self.set_gpr_u64(rt, self.gpr_u64(rs) | (imm16 as u64)), // ORI
            0x0E => self.set_gpr_u64(rt, self.gpr_u64(rs) ^ (imm16 as u64)), // XORI
            0x0F => self.set_gpr_i32(rt, (imm16 as i32) << 16),              // LUI

            // COP0
            0x10 => self.exec_cop0(rs, rt, rd, funct, &mut next_pc),
            // COP1 (FPU)
            0x11 => self.exec_cop1(
                rs,
                rt,
                rd,
                sa,
                funct,
                simm16,
                next_seq,
                &mut new_delay_target,
                &mut nullify_delay_slot,
            ),
            // COP2 (VU0 Macro Mode)
            0x12 => self.exec_cop2(rs, rt, rd, opcode_word, vu0),

            // Branch Likely
            0x14 => {
                if self.gpr_u64(rs) == self.gpr_u64(rt) {
                    new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                } else {
                    nullify_delay_slot = true;
                }
            }
            0x15 => {
                if self.gpr_u64(rs) != self.gpr_u64(rt) {
                    new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                } else {
                    nullify_delay_slot = true;
                }
            }
            0x16 => {
                if self.gpr_i64(rs) <= 0 {
                    new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                } else {
                    nullify_delay_slot = true;
                }
            }
            0x17 => {
                if self.gpr_i64(rs) > 0 {
                    new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                } else {
                    nullify_delay_slot = true;
                }
            }

            // DADDI / DADDIU
            0x18 | 0x19 => {
                self.set_gpr_u64(rt, self.gpr_u64(rs).wrapping_add((simm16 as i64) as u64));
            }
            // LDL / LDR (64-bit unaligned little-endian loads)
            0x1A => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let shift = (7 - (addr & 7)) * 8;
                let mem_v = self.bus_read64(addr & !7, mem, dmac, hw, gs, vif0, vif1);
                let reg_v = self.gpr_u64(rt);
                let mask = if shift == 0 {
                    0
                } else {
                    u64::MAX >> (64 - shift)
                };
                self.set_gpr_u64(rt, (reg_v & mask) | (mem_v << shift));
            }
            0x1B => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let shift = (addr & 7) * 8;
                let mem_v = self.bus_read64(addr & !7, mem, dmac, hw, gs, vif0, vif1);
                let reg_v = self.gpr_u64(rt);
                let mask = if shift == 0 {
                    0
                } else {
                    u64::MAX << (64 - shift)
                };
                self.set_gpr_u64(rt, (reg_v & mask) | (mem_v >> shift));
            }

            // MMI (R5900 128-bit SIMD extensions)
            0x1C => self.exec_mmi(rs, rt, rd, sa, funct),

            // LQ / SQ (128-bit quadword load/store)
            0x1E => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32) & !0xF;
                let val = self.bus_read128(addr, mem, dmac, hw, gs);
                self.set_gpr_u128(rt, val);
            }
            0x1F => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32) & !0xF;
                let val = self.gpr[rt];
                self.bus_write128(addr, val, mem, dmac, hw, gs, vif0, vif1, vu0, vu1);
            }

            // Loads
            0x20 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let v = self.bus_read8(addr, mem, dmac, hw, gs) as i8 as i32;
                self.set_gpr_i32(rt, v);
            }
            0x21 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let v = self.bus_read16(addr, mem, dmac, hw, gs) as i16 as i32;
                self.set_gpr_i32(rt, v);
            }
            // LWL (32-bit unaligned little-endian load left, sign-extended to 64-bit)
            0x22 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let shift = (3 - (addr & 3)) * 8;
                let mem_v = self.bus_read32(addr & !3, mem, dmac, hw, gs, vif0, vif1);
                let reg_v = self.gpr_u32(rt);
                let mask = if shift == 0 {
                    0
                } else {
                    u32::MAX >> (32 - shift)
                };
                self.set_gpr_i32(rt, ((reg_v & mask) | (mem_v << shift)) as i32);
            }
            0x23 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let v = self.bus_read32(addr, mem, dmac, hw, gs, vif0, vif1) as i32;
                self.set_gpr_i32(rt, v);
            }
            0x24 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let v = self.bus_read8(addr, mem, dmac, hw, gs) as u64;
                self.set_gpr_u64(rt, v);
            }
            0x25 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let v = self.bus_read16(addr, mem, dmac, hw, gs) as u64;
                self.set_gpr_u64(rt, v);
            }
            // LWR (32-bit unaligned little-endian load right, sign-extended to 64-bit)
            0x26 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let shift = (addr & 3) * 8;
                let mem_v = self.bus_read32(addr & !3, mem, dmac, hw, gs, vif0, vif1);
                let reg_v = self.gpr_u32(rt);
                let mask = if shift == 0 {
                    0
                } else {
                    u32::MAX << (32 - shift)
                };
                self.set_gpr_i32(rt, ((reg_v & mask) | (mem_v >> shift)) as i32);
            }
            0x27 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let v = self.bus_read32(addr, mem, dmac, hw, gs, vif0, vif1) as u64;
                self.set_gpr_u64(rt, v);
            }
            // Stores
            0x28 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                self.bus_write8(addr, self.gpr_u32(rt) as u8, mem, dmac, hw, gs);
            }
            0x29 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                self.bus_write16(addr, self.gpr_u32(rt) as u16, mem, dmac, hw, gs);
            }
            // SWL (32-bit unaligned little-endian store left)
            0x2A => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let aligned = addr & !3;
                let shift = (3 - (addr & 3)) * 8;
                let mem_v = self.bus_read32(aligned, mem, dmac, hw, gs, vif0, vif1);
                let reg_v = self.gpr_u32(rt);
                let mask = if shift == 0 {
                    0
                } else {
                    u32::MAX << (32 - shift)
                };
                self.bus_write32(
                    aligned,
                    (mem_v & mask) | (reg_v >> shift),
                    mem,
                    dmac,
                    hw,
                    gs,
                    vif0,
                    vif1,
                    vu0,
                    vu1,
                );
            }
            0x2B => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                self.bus_write32(
                    addr,
                    self.gpr_u32(rt),
                    mem,
                    dmac,
                    hw,
                    gs,
                    vif0,
                    vif1,
                    vu0,
                    vu1,
                );
            }
            // SDL / SDR (64-bit unaligned little-endian stores)
            0x2C => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let aligned = addr & !7;
                let shift = (7 - (addr & 7)) * 8;
                let mem_v = self.bus_read64(aligned, mem, dmac, hw, gs, vif0, vif1);
                let reg_v = self.gpr_u64(rt);
                let mask = if shift == 0 {
                    0
                } else {
                    u64::MAX << (64 - shift)
                };
                self.bus_write64(
                    aligned,
                    (mem_v & mask) | (reg_v >> shift),
                    mem,
                    dmac,
                    hw,
                    gs,
                    vif0,
                    vif1,
                    vu0,
                    vu1,
                );
            }
            0x2D => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let aligned = addr & !7;
                let shift = (addr & 7) * 8;
                let mem_v = self.bus_read64(aligned, mem, dmac, hw, gs, vif0, vif1);
                let reg_v = self.gpr_u64(rt);
                let mask = if shift == 0 {
                    0
                } else {
                    u64::MAX >> (64 - shift)
                };
                self.bus_write64(
                    aligned,
                    (mem_v & mask) | (reg_v << shift),
                    mem,
                    dmac,
                    hw,
                    gs,
                    vif0,
                    vif1,
                    vu0,
                    vu1,
                );
            }
            // SWR (32-bit unaligned little-endian store right)
            0x2E => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let aligned = addr & !3;
                let shift = (addr & 3) * 8;
                let mem_v = self.bus_read32(aligned, mem, dmac, hw, gs, vif0, vif1);
                let reg_v = self.gpr_u32(rt);
                let mask = if shift == 0 {
                    0
                } else {
                    u32::MAX >> (32 - shift)
                };
                self.bus_write32(
                    aligned,
                    (mem_v & mask) | (reg_v << shift),
                    mem,
                    dmac,
                    hw,
                    gs,
                    vif0,
                    vif1,
                    vu0,
                    vu1,
                );
            }
            // CACHE / PREF (no-op in architectural model)
            0x2F => {
                // CACHE instruction: signal JIT code cache verification on true I-cache ops
                // (`0x07` IXIN / `0x0B` BHINBT). `0x0C` (BFH) only flushes the hardware BTAC.
                if matches!(rt, 0x07 | 0x0B) {
                    self.icache_invalidated = true;
                    self.last_icache_pc = pc;
                }
            }
            0x33 => {}
            // LWC1 / SWC1
            0x31 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                self.fpr[rt] = f32::from_bits(self.bus_read32(addr, mem, dmac, hw, gs, vif0, vif1));
            }
            // LQC2 / SQC2 (128-bit VU0 vector load/store)
            0x36 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32) & !0xF;
                let qw = self.bus_read128(addr, mem, dmac, hw, gs);
                vu0.set_vf_u128(rt, qw);
            }
            0x39 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                self.bus_write32(
                    addr,
                    self.fpr[rt].to_bits(),
                    mem,
                    dmac,
                    hw,
                    gs,
                    vif0,
                    vif1,
                    vu0,
                    vu1,
                );
            }
            0x3E => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32) & !0xF;
                let qw = vu0.vf_as_u128(rt);
                self.bus_write128(addr, qw, mem, dmac, hw, gs, vif0, vif1, vu0, vu1);
            }
            // LD / SD
            0x37 => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let v = self.bus_read64(addr, mem, dmac, hw, gs, vif0, vif1);
                self.set_gpr_u64(rt, v);
            }
            0x3F => {
                let addr = self.gpr_u32(rs).wrapping_add(simm16 as i32 as u32);
                let v = self.gpr_u64(rt);
                self.bus_write64(addr, v, mem, dmac, hw, gs, vif0, vif1, vu0, vu1);
            }
            _ => {}
        }

        if let Some(exc_pc) = self.pending_exception_pc.take() {
            self.pc = exc_pc;
            self.delay_slot_target = None;
        } else if nullify_delay_slot {
            self.pc = next_seq.wrapping_add(4);
            self.delay_slot_target = None;
        } else {
            self.pc = next_pc;
            self.delay_slot_target = new_delay_target;
        }

        1
    }

    fn exec_cop0(&mut self, rs: usize, rt: usize, rd: usize, funct: u32, next_pc: &mut u32) {
        match rs {
            0x00 => self.set_gpr_i32(rt, self.cop0[rd] as i32), // MFC0
            0x04 => self.cop0[rd] = self.gpr_u32(rt),           // MTC0
            0x10 => match funct {
                0x01 => {
                    // TLBR
                    let idx = (self.cop0[cop0::INDEX] & 0x3F) as usize;
                    let entry = self.tlb.read_entry(idx);
                    self.cop0[cop0::PAGEMASK] = entry.page_mask;
                    self.cop0[cop0::ENTRYHI] = entry.entry_hi;
                    self.cop0[cop0::ENTRYLO0] = entry.entry_lo0;
                    self.cop0[cop0::ENTRYLO1] = entry.entry_lo1;
                }
                0x02 => {
                    // TLBWI
                    let idx = (self.cop0[cop0::INDEX] & 0x3F) as usize;
                    self.tlb.write_entry(
                        idx,
                        self.cop0[cop0::PAGEMASK],
                        self.cop0[cop0::ENTRYHI],
                        self.cop0[cop0::ENTRYLO0],
                        self.cop0[cop0::ENTRYLO1],
                    );
                }
                0x06 => {
                    // TLBWR
                    let wired = (self.cop0[cop0::WIRED] as usize).min(47);
                    let span = (48 - wired).max(1);
                    let idx = wired + ((self.cop0[cop0::COUNT] as usize) % span);
                    self.cop0[cop0::RANDOM] = idx as u32;
                    self.tlb.write_entry(
                        idx,
                        self.cop0[cop0::PAGEMASK],
                        self.cop0[cop0::ENTRYHI],
                        self.cop0[cop0::ENTRYLO0],
                        self.cop0[cop0::ENTRYLO1],
                    );
                }
                0x08 => {
                    // TLBP
                    self.cop0[cop0::INDEX] = self.tlb.probe(self.cop0[cop0::ENTRYHI]);
                }
                0x18 => {
                    // ERET
                    if (self.cop0[cop0::STATUS] & (1 << 2)) != 0 {
                        *next_pc = self.cop0[cop0::ERROREPC];
                        self.cop0[cop0::STATUS] &= !(1 << 2);
                    } else {
                        *next_pc = self.cop0[cop0::EPC];
                        self.cop0[cop0::STATUS] &= !(1 << 1);
                    }
                }
                0x38 => self.cop0[cop0::STATUS] |= 1 << 16, // EI
                0x39 => self.cop0[cop0::STATUS] &= !(1 << 16), // DI
                _ => {}
            },
            _ => {}
        }
    }

    /// Raises an R5900 COP0 exception and returns the vector target PC.
    pub fn raise_exception(
        &mut self,
        exc_code: u32,
        epc: u32,
        bad_vaddr: Option<u32>,
        is_tlb_refill: bool,
    ) -> u32 {
        let in_exl = (self.cop0[cop0::STATUS] & (1 << 1)) != 0;
        let bev = (self.cop0[cop0::STATUS] & (1 << 22)) != 0;
        if !in_exl {
            self.cop0[cop0::EPC] = epc;
            self.cop0[cop0::STATUS] |= 1 << 1; // EXL
        }
        self.cop0[cop0::CAUSE] = (self.cop0[cop0::CAUSE] & !0x7C) | ((exc_code & 0x1F) << 2);
        if let Some(vaddr) = bad_vaddr {
            self.cop0[cop0::BADVADDR] = vaddr;
            self.cop0[cop0::ENTRYHI] = (self.cop0[cop0::ENTRYHI] & 0xFF) | (vaddr & !0x1FFF);
        }
        self.exceptions_taken += 1;

        // PS2 R5900 Level-1 exception vectors:
        //   Interrupt (ExcCode == 0): 0x8000_0200 (BEV=0) / 0xBFC0_0400 (BEV=1)
        //   TLB Refill (EXL=0):       0x8000_0000 (BEV=0) / 0xBFC0_0200 (BEV=1)
        //   General (SYSCALL/etc.):   0x8000_0180 (BEV=0) / 0xBFC0_0380 (BEV=1)
        if exc_code == 0 {
            if bev { 0xBFC0_0400 } else { 0x8000_0200 }
        } else {
            match (bev, is_tlb_refill && !in_exl) {
                (true, true) => 0xBFC0_0200,
                (true, false) => 0xBFC0_0380,
                (false, true) => 0x8000_0000,
                (false, false) => 0x8000_0180,
            }
        }
    }

    #[inline]
    fn translate_vaddr(&mut self, addr: u32, is_write: bool) -> ResolvedAddr {
        // O(1) fast paths: KUSEG Main RAM (< 32 MiB), uncached Main RAM mirrors (0x20/0x30),
        // Scratchpad (0x7000_0000..0x7000_4000), and unmapped KSEG0/KSEG1 (0x8000_0000..0xC000_0000).
        if self.tlb.is_identity_main_ram() {
            if addr < crate::MAIN_RAM_SIZE as u32 {
                return ResolvedAddr {
                    region: MemRegion::MainRam,
                    offset: addr as usize,
                };
            }
            if (addr & 0xFFFF_C000) == 0x7000_0000 {
                return ResolvedAddr {
                    region: MemRegion::Scratchpad,
                    offset: (addr & 0x3FFF) as usize,
                };
            }
            let masked = addr & 0xCFFF_FFFF;
            if (addr & 0xE000_0000) == 0x2000_0000 && masked < crate::MAIN_RAM_SIZE as u32 {
                return ResolvedAddr {
                    region: MemRegion::MainRam,
                    offset: masked as usize,
                };
            }
        }
        if (0x8000_0000..0xC000_0000).contains(&addr) {
            return resolve_ee_addr(addr);
        }
        let asid = (self.cop0[cop0::ENTRYHI] & 0xFF) as u8;
        if let Some(lookup) = self.tlb.try_translate(addr, asid, is_write) {
            match lookup {
                TlbLookup::Hit(paddr) => return resolve_ee_addr(paddr),
                TlbLookup::Miss => {
                    let exc = if is_write { 3 } else { 2 }; // TLBS / TLBL
                    let vec_pc = self.raise_exception(exc, self.pc, Some(addr), true);
                    self.pending_exception_pc = Some(vec_pc);
                    return ResolvedAddr {
                        region: MemRegion::Unmapped,
                        offset: 0,
                    };
                }
                TlbLookup::Invalid => {
                    let exc = if is_write { 3 } else { 2 };
                    let vec_pc = self.raise_exception(exc, self.pc, Some(addr), false);
                    self.pending_exception_pc = Some(vec_pc);
                    return ResolvedAddr {
                        region: MemRegion::Unmapped,
                        offset: 0,
                    };
                }
                TlbLookup::Modified => {
                    let vec_pc = self.raise_exception(1, self.pc, Some(addr), false);
                    self.pending_exception_pc = Some(vec_pc);
                    return ResolvedAddr {
                        region: MemRegion::Unmapped,
                        offset: 0,
                    };
                }
            }
        }
        resolve_ee_addr(addr)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_cop1(
        &mut self,
        rs: usize,
        rt: usize,
        rd: usize,
        sa: u32,
        funct: u32,
        simm16: i16,
        next_seq: u32,
        new_delay_target: &mut Option<u32>,
        nullify_delay: &mut bool,
    ) {
        let fd = sa as usize;
        let fs = rd;
        let ft = rt;
        match rs {
            0x00 => self.set_gpr_i32(rt, self.fpr[fs].to_bits() as i32), // MFC1
            0x02 => self.set_gpr_i32(rt, if fs == 31 { self.fcr31 as i32 } else { 0x2E00 }), // CFC1
            0x04 => self.fpr[fs] = f32::from_bits(self.gpr_u32(rt)),     // MTC1
            0x06 => {
                if fs == 31 {
                    self.fcr31 = self.gpr_u32(rt);
                }
            }
            0x08 => {
                let cond = (self.fcr31 & (1 << 23)) != 0;
                let want = (rt & 1) != 0;
                let likely = (rt & 2) != 0;
                if cond == want {
                    *new_delay_target = Some(next_seq.wrapping_add(((simm16 as i32) << 2) as u32));
                } else if likely {
                    *nullify_delay = true;
                }
            }
            // Single-precision `.S` arithmetic
            0x10 => match funct {
                0x00 => self.fpr[fd] = self.fpr[fs] + self.fpr[ft],
                0x01 => self.fpr[fd] = self.fpr[fs] - self.fpr[ft],
                0x02 => self.fpr[fd] = self.fpr[fs] * self.fpr[ft],
                0x03 => self.fpr[fd] = self.fpr[fs] / self.fpr[ft],
                0x04 => self.fpr[fd] = self.fpr[ft].abs().sqrt(),
                0x05 => self.fpr[fd] = self.fpr[fs].abs(),
                0x06 => self.fpr[fd] = self.fpr[fs],
                0x07 => self.fpr[fd] = -self.fpr[fs],
                0x16 => self.fpr[fd] = self.fpr[fs] / self.fpr[ft].abs().sqrt(),
                0x18 => self.fpu_acc = self.fpr[fs] + self.fpr[ft],
                0x19 => self.fpu_acc = self.fpr[fs] - self.fpr[ft],
                0x1A => self.fpu_acc = self.fpr[fs] * self.fpr[ft],
                0x1C => self.fpr[fd] = self.fpu_acc + self.fpr[fs] * self.fpr[ft],
                0x1D => self.fpr[fd] = self.fpu_acc - self.fpr[fs] * self.fpr[ft],
                0x1E => self.fpu_acc += self.fpr[fs] * self.fpr[ft],
                0x1F => self.fpu_acc -= self.fpr[fs] * self.fpr[ft],
                0x24 => self.fpr[fd] = f32::from_bits((self.fpr[fs] as i32) as u32), // CVT.W.S
                0x28 => self.fpr[fd] = self.fpr[fs].max(self.fpr[ft]),
                0x29 => self.fpr[fd] = self.fpr[fs].min(self.fpr[ft]),
                0x30 => self.fcr31 &= !(1 << 23), // C.F.S
                0x32 => self.set_fpu_cond(self.fpr[fs] == self.fpr[ft]), // C.EQ.S
                0x34 => self.set_fpu_cond(self.fpr[fs] < self.fpr[ft]), // C.LT.S
                0x36 => self.set_fpu_cond(self.fpr[fs] <= self.fpr[ft]), // C.LE.S
                _ => {}
            },
            // Word `.W` conversion (`CVT.S.W`)
            0x14 if funct == 0x20 => {
                self.fpr[fd] = (self.fpr[fs].to_bits() as i32) as f32;
            }
            _ => {}
        }
    }

    /// Executes EE COP2 (VU0 Macro Mode) vector transfers and SIMD arithmetic.
    fn exec_cop2(&mut self, rs: usize, rt: usize, rd: usize, word: u32, vu0: &mut VuUnit) {
        match rs {
            0x01 => self.set_gpr_u128(rt, vu0.vf_as_u128(rd)), // QMFC2
            0x02 => {
                // CFC2 (VI / status / clip / Q)
                let val = if rd < 16 {
                    vu0.vi[rd] as i16 as i32
                } else {
                    match rd {
                        16 => vu0.status_flags as i32,
                        17 => vu0.mac_flags as i32,
                        18 => vu0.clip_flags as i32,
                        21 => vu0.i_reg.to_bits() as i32,
                        22 => vu0.q.to_bits() as i32,
                        _ => 0,
                    }
                };
                self.set_gpr_i32(rt, val);
            }
            0x05 => vu0.set_vf_u128(rd, self.gpr[rt]), // QMTC2
            0x06 => {
                // CTC2
                let val = self.gpr_u32(rt);
                if rd < 16 && rd != 0 {
                    vu0.vi[rd] = val as u16;
                } else if rd == 16 {
                    // CTC2 writes the sticky flags and preserves the current flags.
                    vu0.status_flags = (vu0.status_flags & 0x003F) | (val as u16 & 0x0FC0);
                } else if rd == 21 {
                    vu0.i_reg = f32::from_bits(val);
                } else if rd == 22 {
                    vu0.q = f32::from_bits(val);
                }
            }
            0x10..=0x1F => {
                // Macro vector arithmetic + Lower Special2 (VMOVE, VDIV, VSQRT, VRSQRT, VCALLMS, etc.)
                vu0.exec_macro(word);
            }
            _ => {}
        }
    }

    #[inline]
    fn set_fpu_cond(&mut self, cond: bool) {
        if cond {
            self.fcr31 |= 1 << 23;
        } else {
            self.fcr31 &= !(1 << 23);
        }
    }

    /// Executes R5900 128-bit MMI SIMD instructions (`opcode = 0x1C`).
    fn exec_mmi(&mut self, rs: usize, rt: usize, rd: usize, sa: u32, funct: u32) {
        match funct {
            0x00 => {
                // MADD: (hi:lo) += i32(rs) * i32(rt); rd = lo
                let acc = ((self.hi as i32 as i64) << 32) | (self.lo as u32 as u64 as i64);
                let prod = (self.gpr_i32(rs) as i64).wrapping_mul(self.gpr_i32(rt) as i64);
                let res = acc.wrapping_add(prod);
                self.lo = (res as i32) as i64 as u64;
                self.hi = ((res >> 32) as i32) as i64 as u64;
                self.set_gpr_u64(rd, self.lo);
            }
            0x01 => {
                // MADDU
                let acc = ((self.hi as u32 as u64) << 32) | (self.lo as u32 as u64);
                let prod = (self.gpr_u32(rs) as u64).wrapping_mul(self.gpr_u32(rt) as u64);
                let res = acc.wrapping_add(prod);
                self.lo = (res as i32) as i64 as u64;
                self.hi = ((res >> 32) as i32) as i64 as u64;
                self.set_gpr_u64(rd, self.lo);
            }
            0x04 => {
                // PLZCW: count leading sign bits per 32-bit half of lower 64 bits
                let w0 = self.gpr_u32(rs);
                let w1 = (self.gpr_u64(rs) >> 32) as u32;
                let c0 = count_leading_sign_bits(w0);
                let c1 = count_leading_sign_bits(w1);
                self.set_gpr_u64(rd, (c0 as u64) | ((c1 as u64) << 32));
            }
            0x08 => self.exec_mmi0(rs, rt, rd, sa),
            0x09 => self.exec_mmi2(rs, rt, rd, sa),
            0x10 => self.set_gpr_u64(rd, self.hi1),
            0x11 => self.hi1 = self.gpr_u64(rs),
            0x12 => self.set_gpr_u64(rd, self.lo1),
            0x13 => self.lo1 = self.gpr_u64(rs),
            0x18 => {
                // MULT1
                let prod = (self.gpr_i32(rs) as i64).wrapping_mul(self.gpr_i32(rt) as i64);
                self.lo1 = (prod as i32) as i64 as u64;
                self.hi1 = ((prod >> 32) as i32) as i64 as u64;
                self.set_gpr_u64(rd, self.lo1);
            }
            0x19 => {
                // MULTU1
                let prod = (self.gpr_u32(rs) as u64).wrapping_mul(self.gpr_u32(rt) as u64);
                self.lo1 = (prod as i32) as i64 as u64;
                self.hi1 = ((prod >> 32) as i32) as i64 as u64;
                self.set_gpr_u64(rd, self.lo1);
            }
            0x1A => {
                // DIV1
                let num = self.gpr_i32(rs);
                let den = self.gpr_i32(rt);
                if den == 0 {
                    self.lo1 = if num >= 0 { u64::MAX } else { 1 };
                    self.hi1 = (num as i64) as u64;
                } else if num == i32::MIN && den == -1 {
                    self.lo1 = (i32::MIN as i64) as u64;
                    self.hi1 = 0;
                } else {
                    self.lo1 = (num.wrapping_div(den) as i64) as u64;
                    self.hi1 = (num.wrapping_rem(den) as i64) as u64;
                }
            }
            0x1B => {
                // DIVU1
                let num = self.gpr_u32(rs);
                let den = self.gpr_u32(rt);
                if let Some(q) = num.checked_div(den) {
                    self.lo1 = (q as i32 as i64) as u64;
                    self.hi1 = ((num % den) as i32 as i64) as u64;
                } else {
                    self.lo1 = u64::MAX;
                    self.hi1 = (num as i32 as i64) as u64;
                }
            }
            0x20 => {
                // MADD1
                let acc = ((self.hi1 as i32 as i64) << 32) | (self.lo1 as u32 as u64 as i64);
                let prod = (self.gpr_i32(rs) as i64).wrapping_mul(self.gpr_i32(rt) as i64);
                let res = acc.wrapping_add(prod);
                self.lo1 = (res as i32) as i64 as u64;
                self.hi1 = ((res >> 32) as i32) as i64 as u64;
                self.set_gpr_u64(rd, self.lo1);
            }
            0x21 => {
                // MADDU1
                let acc = ((self.hi1 as u32 as u64) << 32) | (self.lo1 as u32 as u64);
                let prod = (self.gpr_u32(rs) as u64).wrapping_mul(self.gpr_u32(rt) as u64);
                let res = acc.wrapping_add(prod);
                self.lo1 = (res as i32) as i64 as u64;
                self.hi1 = ((res >> 32) as i32) as i64 as u64;
                self.set_gpr_u64(rd, self.lo1);
            }
            0x28 => self.exec_mmi1(rs, rt, rd, sa),
            0x29 => self.exec_mmi3(rs, rt, rd, sa),
            0x34 | 0x36 | 0x37 => {
                // PSLLH / PSRLH / PSRAH (8×16-bit shift by sa & 0xF)
                let sh = sa & 0xF;
                let b = self.gpr[rt].to_le_bytes();
                let mut out = [0u8; 16];
                for i in 0..8 {
                    let v = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
                    let r = match funct {
                        0x34 => v.wrapping_shl(sh),
                        0x36 => v.wrapping_shr(sh),
                        _ => ((v as i16).wrapping_shr(sh)) as u16,
                    };
                    out[i * 2..i * 2 + 2].copy_from_slice(&r.to_le_bytes());
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x3C | 0x3E | 0x3F => {
                // PSLLW / PSRLW / PSRAW (4×32-bit shift by sa & 0x1F)
                let sh = sa & 0x1F;
                let b = self.gpr[rt].to_le_bytes();
                let mut out = [0u8; 16];
                for i in 0..4 {
                    let v =
                        u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                    let r = match funct {
                        0x3C => v.wrapping_shl(sh),
                        0x3E => v.wrapping_shr(sh),
                        _ => ((v as i32).wrapping_shr(sh)) as u32,
                    };
                    out[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            _ => {}
        }
    }

    fn exec_mmi0(&mut self, rs: usize, rt: usize, rd: usize, sa: u32) {
        let a = self.gpr[rs].to_le_bytes();
        let b = self.gpr[rt].to_le_bytes();
        let mut out = [0u8; 16];
        match sa {
            0x00 | 0x01 | 0x02 | 0x03 | 0x10 | 0x11 => {
                for i in 0..4 {
                    let av =
                        u32::from_le_bytes([a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3]]);
                    let bv =
                        u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                    let r = match sa {
                        0x00 => av.wrapping_add(bv),
                        0x01 => av.wrapping_sub(bv),
                        0x02 => {
                            if (av as i32) > (bv as i32) {
                                u32::MAX
                            } else {
                                0
                            }
                        }
                        0x03 => (av as i32).max(bv as i32) as u32,
                        0x10 => (av as i32).saturating_add(bv as i32) as u32,
                        _ => (av as i32).saturating_sub(bv as i32) as u32,
                    };
                    out[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x04 | 0x05 | 0x06 | 0x07 | 0x14 | 0x15 => {
                for i in 0..8 {
                    let av = u16::from_le_bytes([a[i * 2], a[i * 2 + 1]]);
                    let bv = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
                    let r = match sa {
                        0x04 => av.wrapping_add(bv),
                        0x05 => av.wrapping_sub(bv),
                        0x06 => {
                            if (av as i16) > (bv as i16) {
                                u16::MAX
                            } else {
                                0
                            }
                        }
                        0x07 => (av as i16).max(bv as i16) as u16,
                        0x14 => (av as i16).saturating_add(bv as i16) as u16,
                        _ => (av as i16).saturating_sub(bv as i16) as u16,
                    };
                    out[i * 2..i * 2 + 2].copy_from_slice(&r.to_le_bytes());
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x08 | 0x09 | 0x0A | 0x18 | 0x19 => {
                for i in 0..16 {
                    out[i] = match sa {
                        0x08 => a[i].wrapping_add(b[i]),
                        0x09 => a[i].wrapping_sub(b[i]),
                        0x0A => {
                            if (a[i] as i8) > (b[i] as i8) {
                                0xFF
                            } else {
                                0
                            }
                        }
                        0x18 => (a[i] as i8).saturating_add(b[i] as i8) as u8,
                        _ => (a[i] as i8).saturating_sub(b[i] as i8) as u8,
                    };
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x12 => {
                // PEXTLW: interleave lower 2×32-bit words of rt and rs
                out[0..4].copy_from_slice(&b[0..4]);
                out[4..8].copy_from_slice(&a[0..4]);
                out[8..12].copy_from_slice(&b[4..8]);
                out[12..16].copy_from_slice(&a[4..8]);
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x13 => {
                // PPACW: pack lower 32-bit of each 64-bit lane from rt then rs
                out[0..4].copy_from_slice(&b[0..4]);
                out[4..8].copy_from_slice(&b[8..12]);
                out[8..12].copy_from_slice(&a[0..4]);
                out[12..16].copy_from_slice(&a[8..12]);
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x16 => {
                // PEXTLH: interleave lower 4×16-bit halfwords
                for i in 0..4 {
                    out[i * 4..i * 4 + 2].copy_from_slice(&b[i * 2..i * 2 + 2]);
                    out[i * 4 + 2..i * 4 + 4].copy_from_slice(&a[i * 2..i * 2 + 2]);
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x17 => {
                // PPACH: pack lower 16-bit of each 32-bit word from rt then rs
                for i in 0..4 {
                    out[i * 2..i * 2 + 2].copy_from_slice(&b[i * 4..i * 4 + 2]);
                    out[8 + i * 2..8 + i * 2 + 2].copy_from_slice(&a[i * 4..i * 4 + 2]);
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1A => {
                // PEXTLB: interleave lower 8 bytes
                for i in 0..8 {
                    out[i * 2] = b[i];
                    out[i * 2 + 1] = a[i];
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1B => {
                // PPACB: pack lower 8-bit of each 16-bit halfword from rt then rs
                for i in 0..8 {
                    out[i] = b[i * 2];
                    out[8 + i] = a[i * 2];
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            _ => {}
        }
    }

    fn exec_mmi1(&mut self, rs: usize, rt: usize, rd: usize, sa: u32) {
        let a = self.gpr[rs].to_le_bytes();
        let b = self.gpr[rt].to_le_bytes();
        let mut out = [0u8; 16];
        match sa {
            0x01 | 0x02 | 0x03 | 0x10 | 0x11 => {
                for i in 0..4 {
                    let av =
                        u32::from_le_bytes([a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3]]);
                    let bv =
                        u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                    let r = match sa {
                        0x01 => (bv as i32).saturating_abs() as u32, // PABSW
                        0x02 => {
                            if av == bv {
                                u32::MAX
                            } else {
                                0
                            }
                        } // PCEQW
                        0x03 => (av as i32).min(bv as i32) as u32,   // PMINW
                        0x10 => av.saturating_add(bv),               // PADDUW
                        _ => av.saturating_sub(bv),                  // PSUBUW
                    };
                    out[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x05 | 0x06 | 0x07 | 0x14 | 0x15 => {
                for i in 0..8 {
                    let av = u16::from_le_bytes([a[i * 2], a[i * 2 + 1]]);
                    let bv = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
                    let r = match sa {
                        0x05 => (bv as i16).saturating_abs() as u16, // PABSH
                        0x06 => {
                            if av == bv {
                                u16::MAX
                            } else {
                                0
                            }
                        } // PCEQH
                        0x07 => (av as i16).min(bv as i16) as u16,   // PMINH
                        0x14 => av.saturating_add(bv),               // PADDUH
                        _ => av.saturating_sub(bv),                  // PSUBUH
                    };
                    out[i * 2..i * 2 + 2].copy_from_slice(&r.to_le_bytes());
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x0A | 0x18 | 0x19 => {
                for i in 0..16 {
                    out[i] = match sa {
                        0x0A => {
                            if a[i] == b[i] {
                                0xFF
                            } else {
                                0
                            }
                        } // PCEQB
                        0x18 => a[i].saturating_add(b[i]), // PADDUB
                        _ => a[i].saturating_sub(b[i]),    // PSUBUB
                    };
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x12 => {
                // PEXTUW: interleave upper 2×32-bit words of rt and rs
                out[0..4].copy_from_slice(&b[8..12]);
                out[4..8].copy_from_slice(&a[8..12]);
                out[8..12].copy_from_slice(&b[12..16]);
                out[12..16].copy_from_slice(&a[12..16]);
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x16 => {
                // PEXTUH: interleave upper 4×16-bit halfwords
                for i in 0..4 {
                    out[i * 4..i * 4 + 2].copy_from_slice(&b[8 + i * 2..8 + i * 2 + 2]);
                    out[i * 4 + 2..i * 4 + 4].copy_from_slice(&a[8 + i * 2..8 + i * 2 + 2]);
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1A => {
                // PEXTUB: interleave upper 8 bytes
                for i in 0..8 {
                    out[i * 2] = b[8 + i];
                    out[i * 2 + 1] = a[8 + i];
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1B => {
                // QFSRV: extract 128 bits starting at bit offset `self.sa` from 256-bit (rs:rt)
                let sh = self.sa & 0x7F;
                let res = if sh == 0 {
                    self.gpr[rt]
                } else {
                    (self.gpr[rt] >> sh) | (self.gpr[rs] << (128 - sh))
                };
                self.set_gpr_u128(rd, res);
            }
            _ => {}
        }
    }

    fn exec_mmi2(&mut self, rs: usize, rt: usize, rd: usize, sa: u32) {
        let b = self.gpr[rt].to_le_bytes();
        let mut out = [0u8; 16];
        match sa {
            0x0A => {
                // PINTH: interleave lower 4 halfwords of rt with upper 4 halfwords of rs
                let a = self.gpr[rs].to_le_bytes();
                for i in 0..4 {
                    out[i * 4..i * 4 + 2].copy_from_slice(&b[i * 2..i * 2 + 2]);
                    out[i * 4 + 2..i * 4 + 4].copy_from_slice(&a[8 + i * 2..8 + i * 2 + 2]);
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x0E => {
                // PCPYLD: [rs[0..64], rt[0..64]]
                let lo = self.gpr[rt] & u64::MAX as u128;
                let hi = self.gpr[rs] & u64::MAX as u128;
                self.set_gpr_u128(rd, lo | (hi << 64));
            }
            0x12 => self.set_gpr_u128(rd, self.gpr[rs] & self.gpr[rt]), // PAND
            0x13 => self.set_gpr_u128(rd, self.gpr[rs] ^ self.gpr[rt]), // PXOR
            0x1A => {
                // PEXEH: exchange even halfwords (0<->2, 4<->6)
                out.copy_from_slice(&b);
                out[0..2].copy_from_slice(&b[4..6]);
                out[4..6].copy_from_slice(&b[0..2]);
                out[8..10].copy_from_slice(&b[12..14]);
                out[12..14].copy_from_slice(&b[8..10]);
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1B => {
                // PREVH: reverse halfwords within each 64-bit lane
                for lane in 0..2 {
                    let base = lane * 8;
                    for i in 0..4 {
                        let src = base + (3 - i) * 2;
                        out[base + i * 2..base + i * 2 + 2].copy_from_slice(&b[src..src + 2]);
                    }
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1E => {
                // PEXEW: exchange words 0<->2
                out.copy_from_slice(&b);
                out[0..4].copy_from_slice(&b[8..12]);
                out[8..12].copy_from_slice(&b[0..4]);
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1F => {
                // PROT3W: rotate lower 3 words (0<-1, 1<-2, 2<-0, 3<-3)
                out[0..4].copy_from_slice(&b[4..8]);
                out[4..8].copy_from_slice(&b[8..12]);
                out[8..12].copy_from_slice(&b[0..4]);
                out[12..16].copy_from_slice(&b[12..16]);
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            _ => {}
        }
    }

    fn exec_mmi3(&mut self, rs: usize, rt: usize, rd: usize, sa: u32) {
        let b = self.gpr[rt].to_le_bytes();
        let mut out = [0u8; 16];
        match sa {
            0x0A => {
                // PINTEH: interleave even halfwords (low 16 bits of each 32-bit word) of rt and rs
                let a = self.gpr[rs].to_le_bytes();
                for i in 0..4 {
                    out[i * 4..i * 4 + 2].copy_from_slice(&b[i * 4..i * 4 + 2]);
                    out[i * 4 + 2..i * 4 + 4].copy_from_slice(&a[i * 4..i * 4 + 2]);
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x0E => {
                // PCPYUD: [rt[64..128], rs[64..128]]
                let lo = self.gpr[rs] >> 64;
                let hi = self.gpr[rt] >> 64;
                self.set_gpr_u128(rd, lo | (hi << 64));
            }
            0x12 => self.set_gpr_u128(rd, self.gpr[rs] | self.gpr[rt]), // POR
            0x13 => self.set_gpr_u128(rd, !(self.gpr[rs] | self.gpr[rt])), // PNOR
            0x1A => {
                // PEXCH: exchange center halfwords (1<->2, 5<->6)
                out.copy_from_slice(&b);
                out[2..4].copy_from_slice(&b[4..6]);
                out[4..6].copy_from_slice(&b[2..4]);
                out[10..12].copy_from_slice(&b[12..14]);
                out[12..14].copy_from_slice(&b[10..12]);
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1B => {
                // PCPYH: replicate halfword 0 into 0..3 and halfword 4 into 4..7
                for i in 0..4 {
                    out[i * 2..i * 2 + 2].copy_from_slice(&b[0..2]);
                    out[8 + i * 2..8 + i * 2 + 2].copy_from_slice(&b[8..10]);
                }
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            0x1E => {
                // PEXCW: exchange center words (1<->2)
                out.copy_from_slice(&b);
                out[4..8].copy_from_slice(&b[8..12]);
                out[8..12].copy_from_slice(&b[4..8]);
                self.set_gpr_u128(rd, u128::from_le_bytes(out));
            }
            _ => {}
        }
    }

    fn handle_hle_syscall(
        &mut self,
        pc: u32,
        mem: &mut MemoryMap,
        dmac: &mut Dmac,
        gs: &mut GsState,
        hw: &mut EeHw,
    ) -> SyscallEvent {
        let code = (self.gpr_i32(3).unsigned_abs() & 0xFF) as u8;
        let args = [
            self.gpr_u32(4),
            self.gpr_u32(5),
            self.gpr_u32(6),
            self.gpr_u32(7),
        ];
        let (ret, should_halt) = self.kernel.dispatch(code, args, mem, dmac, hw, gs);
        if should_halt {
            self.halted = true;
        }
        self.set_gpr_u64(2, ret);
        SyscallEvent {
            pc,
            code,
            name: syscall_name(code),
            args,
            ret,
        }
    }

    fn bus_read8(
        &mut self,
        addr: u32,
        mem: &MemoryMap,
        dmac: &Dmac,
        hw: &mut EeHw,
        gs: &GsState,
    ) -> u8 {
        let resolved = self.translate_vaddr(addr, false);
        match resolved.region {
            MemRegion::EeIo => {
                let w = if (0x8000..=0xE070).contains(&resolved.offset) {
                    dmac.read32(resolved.offset & !3)
                } else {
                    hw.read32(resolved.offset & !3)
                };
                (w >> ((addr & 3) * 8)) as u8
            }
            MemRegion::GsPriv => {
                (gs.read_priv((resolved.offset & !7) as u32) >> ((addr & 7) * 8)) as u8
            }
            _ => mem.read_u8_raw(resolved),
        }
    }

    fn bus_read16(
        &mut self,
        addr: u32,
        mem: &MemoryMap,
        dmac: &Dmac,
        hw: &mut EeHw,
        gs: &GsState,
    ) -> u16 {
        // PS2 DVE (Digital Video Encoder) status at 0x1A00_0006: bit 1 = ready
        if (addr & 0x1FFF_FFFF) == 0x1A00_0006 {
            return 2;
        }
        let resolved = self.translate_vaddr(addr, false);
        match resolved.region {
            MemRegion::EeIo => {
                let w = if (0x8000..=0xE070).contains(&resolved.offset) {
                    dmac.read32(resolved.offset & !3)
                } else {
                    hw.read32(resolved.offset & !3)
                };
                (w >> ((addr & 2) * 8)) as u16
            }
            MemRegion::GsPriv => {
                (gs.read_priv((resolved.offset & !7) as u32) >> ((addr & 6) * 8)) as u16
            }
            _ => mem.read_u16_raw(resolved),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bus_read32(
        &mut self,
        addr: u32,
        mem: &MemoryMap,
        dmac: &Dmac,
        hw: &mut EeHw,
        gs: &GsState,
        vif0: &VifUnit,
        vif1: &VifUnit,
    ) -> u32 {
        let resolved = self.translate_vaddr(addr, false);
        match resolved.region {
            MemRegion::EeIo => {
                if (0x8000..=0xE070).contains(&resolved.offset) {
                    dmac.read32(resolved.offset)
                } else if (0x3800..0x3A00).contains(&resolved.offset) {
                    vif0.read32(resolved.offset - 0x3800)
                } else if (0x3C00..0x3E00).contains(&resolved.offset) {
                    vif1.read32(resolved.offset - 0x3C00)
                } else {
                    hw.read32(resolved.offset)
                }
            }
            MemRegion::GsPriv => {
                let val = gs.read_priv((resolved.offset & !7) as u32);
                if (resolved.offset & 4) != 0 {
                    (val >> 32) as u32
                } else {
                    val as u32
                }
            }
            _ => mem.read_u32_raw(resolved),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bus_read64(
        &mut self,
        addr: u32,
        mem: &MemoryMap,
        dmac: &Dmac,
        hw: &mut EeHw,
        gs: &GsState,
        vif0: &VifUnit,
        vif1: &VifUnit,
    ) -> u64 {
        let resolved = self.translate_vaddr(addr, false);
        match resolved.region {
            MemRegion::GsPriv => gs.read_priv(resolved.offset as u32),
            MemRegion::EeIo => {
                let lo = self.bus_read32(addr, mem, dmac, hw, gs, vif0, vif1) as u64;
                if matches!(resolved.offset, 0x2000 | 0x2030) {
                    let hi =
                        self.bus_read32(addr.wrapping_add(4), mem, dmac, hw, gs, vif0, vif1) as u64;
                    lo | (hi << 32)
                } else {
                    lo
                }
            }
            _ => mem.read_u64_raw(resolved),
        }
    }

    fn bus_read128(
        &mut self,
        addr: u32,
        mem: &MemoryMap,
        _dmac: &Dmac,
        _hw: &mut EeHw,
        _gs: &GsState,
    ) -> u128 {
        let resolved = self.translate_vaddr(addr, false);
        mem.read_u128_raw(resolved)
    }

    fn bus_write8(
        &mut self,
        addr: u32,
        val: u8,
        mem: &mut MemoryMap,
        _dmac: &mut Dmac,
        hw: &mut EeHw,
        _gs: &mut GsState,
    ) {
        let resolved = self.translate_vaddr(addr, true);
        if resolved.region == MemRegion::EeIo {
            hw.write8(resolved.offset, val);
        } else {
            mem.write_u8_raw(resolved, val);
        }
    }

    fn bus_write16(
        &mut self,
        addr: u32,
        val: u16,
        mem: &mut MemoryMap,
        _dmac: &mut Dmac,
        _hw: &mut EeHw,
        _gs: &mut GsState,
    ) {
        let resolved = self.translate_vaddr(addr, true);
        mem.write_u16_raw(resolved, val);
    }

    #[allow(clippy::too_many_arguments)]
    fn bus_write32(
        &mut self,
        addr: u32,
        val: u32,
        mem: &mut MemoryMap,
        dmac: &mut Dmac,
        hw: &mut EeHw,
        gs: &mut GsState,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
    ) {
        let resolved = self.translate_vaddr(addr, true);
        match resolved.region {
            MemRegion::EeIo => {
                if (0x8000..=0xE070).contains(&resolved.offset) {
                    dmac.write32_with_ipu(
                        resolved.offset,
                        val,
                        mem,
                        gs,
                        &mut hw.sif,
                        Some(&mut hw.ipu),
                        vif0,
                        vif1,
                        vu0,
                        vu1,
                    );
                    if !hw.ipu.out_qwords.is_empty() {
                        dmac.pump_from_ipu_dma(mem, Some(&mut hw.ipu));
                    }
                    if vif0.take_irq() {
                        hw.intc.raise(crate::hw::Intc::IRQ_VIF0);
                    }
                    if vif1.take_irq() {
                        hw.intc.raise(crate::hw::Intc::IRQ_VIF1);
                    }
                } else if (0x3800..0x3A00).contains(&resolved.offset) {
                    vif0.write32(resolved.offset - 0x3800, val);
                } else if (0x3C00..0x3E00).contains(&resolved.offset) {
                    vif1.write32_with_gs(resolved.offset - 0x3C00, val, Some(gs));
                } else if resolved.offset == 0x2000 {
                    hw.ipu
                        .exec_cmd_with_refill(val, &mut |dev| dmac.pull_one_to_ipu_qword(mem, dev));
                    dmac.pump_to_ipu_dma(mem, Some(&mut hw.ipu));
                    dmac.pump_from_ipu_dma(mem, Some(&mut hw.ipu));
                } else {
                    hw.write32(resolved.offset, val);
                    if (0x2000..=0x203F).contains(&resolved.offset) {
                        dmac.pump_to_ipu_dma(mem, Some(&mut hw.ipu));
                        dmac.pump_from_ipu_dma(mem, Some(&mut hw.ipu));
                    }
                }
            }
            MemRegion::GsPriv => gs.write_priv(resolved.offset as u32, val as u64),
            _ => mem.write_u32_raw(resolved, val),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bus_write64(
        &mut self,
        addr: u32,
        val: u64,
        mem: &mut MemoryMap,
        dmac: &mut Dmac,
        hw: &mut EeHw,
        gs: &mut GsState,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
    ) {
        let resolved = self.translate_vaddr(addr, true);
        match resolved.region {
            MemRegion::GsPriv => gs.write_priv(resolved.offset as u32, val),
            MemRegion::EeIo => {
                self.bus_write32(addr, val as u32, mem, dmac, hw, gs, vif0, vif1, vu0, vu1);
            }
            _ => mem.write_u64_raw(resolved, val),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bus_write128(
        &mut self,
        addr: u32,
        val: u128,
        mem: &mut MemoryMap,
        dmac: &mut Dmac,
        hw: &mut EeHw,
        gs: &mut GsState,
        vif0: &mut VifUnit,
        vif1: &mut VifUnit,
        vu0: &mut VuUnit,
        vu1: &mut VuUnit,
    ) {
        let resolved = self.translate_vaddr(addr, true);
        if resolved.region == MemRegion::EeIo {
            if (0x4000..0x5000).contains(&resolved.offset) {
                vif0.push_qword(val, vu0, None);
                if vif0.take_irq() {
                    hw.intc.raise(crate::hw::Intc::IRQ_VIF0);
                }
                return;
            }
            if (0x5000..0x6000).contains(&resolved.offset) {
                vif1.push_qword(val, vu1, Some(gs));
                if vif1.take_irq() {
                    hw.intc.raise(crate::hw::Intc::IRQ_VIF1);
                }
                return;
            }
            if (0x6000..0x7000).contains(&resolved.offset) {
                gs.push_gif_qword(val);
                return;
            }
            if (0x7010..0x7020).contains(&resolved.offset) {
                hw.ipu.push_in_qword(val);
                if hw.ipu.is_busy() {
                    hw.ipu
                        .try_resume_pending(&mut |dev| dmac.pull_one_to_ipu_qword(mem, dev));
                }
                if !hw.ipu.out_qwords.is_empty() {
                    dmac.pump_from_ipu_dma(mem, Some(&mut hw.ipu));
                }
                return;
            }
        }
        mem.write_u128_raw(resolved, val);
    }
}

#[inline]
fn count_leading_sign_bits(w: u32) -> u32 {
    let sign = (w >> 31) & 1;
    let normalized = if sign == 1 { !w } else { w };
    normalized.leading_zeros().saturating_sub(1)
}
