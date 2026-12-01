//! Native VU1 VLIW microcode → x86_64/SSE2 JIT compiler backed by W^X `mmap`.
//!
//! Compiles straight-line PS2 VU1 microprograms (including 4×4 matrix×vertex transforms:
//! `LQ`, `SQ`, `MULAbc`, `MADDAbc`, `MADDbc`, `ADD`, `SUB`, `MUL`, `MADD`, `IADDIU`)
//! directly into native 128-bit SSE FP32 machine code operating on `VuUnit`'s `vf`, `acc`,
//! `vi`, and `data_mem` buffers.

#![allow(unsafe_code)]

use std::collections::HashMap;

use ps2_core::VuUnit;

use crate::code_buffer::ExecCodeCache;
use crate::x86_emitter::{Reg64, X86Emitter};

#[repr(C)]
struct VuJitCtx {
    vf_ptr: *mut [f32; 4],
    acc_ptr: *mut [f32; 4],
    data_ptr: *mut u8,
    vi_ptr: *mut u16,
    data_mask: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VuJitStats {
    pub programs_compiled: u64,
    pub executions: u64,
    pub code_bytes: usize,
    pub native_vliw_insns: u64,
}

#[derive(Debug, Clone, Copy)]
struct CompiledVuProg {
    code_offset: usize,
    vliw_insns: u32,
}

/// Native x86_64/SSE2 JIT compiler for PS2 VU1 VLIW microprograms.
pub struct Vu1NativeJit {
    code_cache: ExecCodeCache,
    progs: HashMap<u16, CompiledVuProg>,
    pub stats: VuJitStats,
}

impl Vu1NativeJit {
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        Ok(Self {
            code_cache: ExecCodeCache::new(capacity_bytes)?,
            progs: HashMap::with_capacity(64),
            stats: VuJitStats::default(),
        })
    }

    pub fn clear(&mut self) {
        self.progs.clear();
        self.code_cache.reset();
        self.stats = VuJitStats::default();
    }

    /// Compiles (if uncached) and executes a VU1 VLIW microprogram natively in SSE2.
    /// Returns `Ok(vliw_insns_executed)` if all instructions were lowered natively,
    /// or `Err` if the microprogram contains an unsupported opcode (caller falls back to interpreter).
    pub fn run_native(&mut self, vu: &mut VuUnit, start_pc: u16) -> Result<u32, &'static str> {
        let entry = if let Some(&cached) = self.progs.get(&start_pc) {
            cached
        } else {
            let compiled = self.compile_program(vu, start_pc)?;
            self.progs.insert(start_pc, compiled);
            compiled
        };

        let data_mask = (vu.data_mem().len() - 1) as u32;
        let mut ctx = VuJitCtx {
            vf_ptr: vu.vf.as_mut_ptr(),
            acc_ptr: std::ptr::from_mut(&mut vu.acc),
            data_ptr: vu.data_mem_mut().as_mut_ptr(),
            vi_ptr: vu.vi.as_mut_ptr(),
            data_mask,
        };

        // SAFETY: `entry.code_offset` was emitted into `self.code_cache` for this epoch and
        // `ctx` holds live pointers to `vu` for the synchronous duration of the call.
        unsafe {
            self.code_cache
                .call_block(entry.code_offset, std::ptr::from_mut(&mut ctx).cast::<u8>());
        }

        // Preserve VU0/VU1 hardware invariants
        vu.vf[0] = [0.0, 0.0, 0.0, 1.0];
        vu.vi[0] = 0;
        vu.insns_executed += entry.vliw_insns as u64;
        self.stats.executions += 1;
        Ok(entry.vliw_insns)
    }

    fn compile_program(
        &mut self,
        vu: &VuUnit,
        start_pc: u16,
    ) -> Result<CompiledVuProg, &'static str> {
        let code = vu.code_mem();
        let mask = (code.len() / 8) - 1;
        let mut em = X86Emitter::with_capacity(512);

        // Prologue: 5 pushes = 48 bytes (16-byte stack aligned)
        em.push(Reg64::Rbx);
        em.push(Reg64::R12);
        em.push(Reg64::R13);
        em.push(Reg64::R14);
        em.push(Reg64::R15);

        em.mov_rr64(Reg64::Rbx, Reg64::Rdi);
        em.load64(Reg64::R12, Reg64::Rbx, 0); // vf_ptr
        em.load64(Reg64::R13, Reg64::Rbx, 8); // acc_ptr
        em.load64(Reg64::R14, Reg64::Rbx, 16); // data_ptr
        em.load64(Reg64::R15, Reg64::Rbx, 24); // vi_ptr

        let mut pc = start_pc;
        let mut stop_after_next = false;
        let mut count = 0u32;

        for _ in 0..256 {
            let off = ((pc as usize) & mask) * 8;
            let lower =
                u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
            let upper =
                u32::from_le_bytes([code[off + 4], code[off + 5], code[off + 6], code[off + 7]]);
            let i_bit = (upper & (1 << 31)) != 0;
            let e_bit = (upper & (1 << 30)) != 0;
            if i_bit {
                return Err("VU I-bit immediate not yet lowered in native VU JIT");
            }

            emit_vu_upper(&mut em, upper)?;
            emit_vu_lower(&mut em, lower)?;

            count += 1;
            pc = pc.wrapping_add(1);
            if stop_after_next {
                break;
            }
            if e_bit {
                stop_after_next = true;
            }
        }

        em.mov_ri32(Reg64::Rax, count);
        em.pop(Reg64::R15);
        em.pop(Reg64::R14);
        em.pop(Reg64::R13);
        em.pop(Reg64::R12);
        em.pop(Reg64::Rbx);
        em.ret();

        let code_offset = self
            .code_cache
            .write_block(em.bytes())
            .ok_or("VU1 JIT code cache full")?;
        self.stats.programs_compiled += 1;
        self.stats.code_bytes = self.code_cache.used_bytes();
        self.stats.native_vliw_insns += count as u64;

        Ok(CompiledVuProg {
            code_offset,
            vliw_insns: count,
        })
    }
}

fn broadcast_imm(bc: u32) -> u8 {
    match bc & 3 {
        0 => 0x00, // .xxxx
        1 => 0x55, // .yyyy
        2 => 0xAA, // .zzzz
        _ => 0xFF, // .wwww
    }
}

fn emit_vu_upper(em: &mut X86Emitter, upper: u32) -> Result<(), &'static str> {
    let dest = ((upper >> 21) & 0xF) as u8;
    let ft = ((upper >> 16) & 0x1F) as i32;
    let fs = ((upper >> 11) & 0x1F) as i32;
    let fd = ((upper >> 6) & 0x1F) as i32;
    let op6 = upper & 0x3F;

    // Require full `.xyzw` mask (0xF) for zero-overhead single-instruction SSE2 lowering
    let is_nop = (op6 & 0x3C) == 0x3C && ((((upper >> 6) & 0x1F) << 2) | (op6 & 3)) == 0x2F;
    if is_nop {
        return Ok(());
    }
    if dest != 0xF {
        return Err("partial VU destination mask falls back to VU interpreter");
    }

    match op6 {
        // ADDbc / SUBbc / MADDbc / MULbc
        0x00..=0x03 => {
            em.movups_load(0, Reg64::R12, fs * 16);
            em.movups_load(1, Reg64::R12, ft * 16);
            em.shufps_rri(1, 1, broadcast_imm(op6));
            em.addps_rr(0, 1);
            if fd != 0 {
                em.movups_store(Reg64::R12, fd * 16, 0);
            }
        }
        0x04..=0x07 => {
            em.movups_load(0, Reg64::R12, fs * 16);
            em.movups_load(1, Reg64::R12, ft * 16);
            em.shufps_rri(1, 1, broadcast_imm(op6));
            em.subps_rr(0, 1);
            if fd != 0 {
                em.movups_store(Reg64::R12, fd * 16, 0);
            }
        }
        0x08..=0x0B => {
            em.movups_load(0, Reg64::R12, fs * 16);
            em.movups_load(1, Reg64::R12, ft * 16);
            em.shufps_rri(1, 1, broadcast_imm(op6));
            em.mulps_rr(0, 1);
            em.movups_load(2, Reg64::R13, 0);
            em.addps_rr(0, 2);
            if fd != 0 {
                em.movups_store(Reg64::R12, fd * 16, 0);
            }
        }
        0x18..=0x1B => {
            em.movups_load(0, Reg64::R12, fs * 16);
            em.movups_load(1, Reg64::R12, ft * 16);
            em.shufps_rri(1, 1, broadcast_imm(op6));
            em.mulps_rr(0, 1);
            if fd != 0 {
                em.movups_store(Reg64::R12, fd * 16, 0);
            }
        }
        0x28 => {
            // ADD
            em.movups_load(0, Reg64::R12, fs * 16);
            em.movups_load(1, Reg64::R12, ft * 16);
            em.addps_rr(0, 1);
            if fd != 0 {
                em.movups_store(Reg64::R12, fd * 16, 0);
            }
        }
        0x29 => {
            // MADD
            em.movups_load(0, Reg64::R12, fs * 16);
            em.movups_load(1, Reg64::R12, ft * 16);
            em.mulps_rr(0, 1);
            em.movups_load(2, Reg64::R13, 0);
            em.addps_rr(0, 2);
            if fd != 0 {
                em.movups_store(Reg64::R12, fd * 16, 0);
            }
        }
        0x2A => {
            // MUL
            em.movups_load(0, Reg64::R12, fs * 16);
            em.movups_load(1, Reg64::R12, ft * 16);
            em.mulps_rr(0, 1);
            if fd != 0 {
                em.movups_store(Reg64::R12, fd * 16, 0);
            }
        }
        0x2C => {
            // SUB
            em.movups_load(0, Reg64::R12, fs * 16);
            em.movups_load(1, Reg64::R12, ft * 16);
            em.subps_rr(0, 1);
            if fd != 0 {
                em.movups_store(Reg64::R12, fd * 16, 0);
            }
        }
        0x3C..=0x3F => {
            let sub = (((upper >> 6) & 0x1F) << 2) | (op6 & 3);
            match sub {
                // MADDAbc
                0x08..=0x0B => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.mulps_rr(0, 1);
                    em.movups_load(2, Reg64::R13, 0);
                    em.addps_rr(0, 2);
                    em.movups_store(Reg64::R13, 0, 0);
                }
                // MULAbc
                0x18..=0x1B => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.mulps_rr(0, 1);
                    em.movups_store(Reg64::R13, 0, 0);
                }
                0x2F => {} // NOP
                _ => return Err("unsupported VU special2 upper opcode"),
            }
        }
        _ => return Err("unsupported VU upper opcode"),
    }
    Ok(())
}

fn emit_vu_lower(em: &mut X86Emitter, lower: u32) -> Result<(), &'static str> {
    if lower == 0x8000_033C || lower == 0 {
        return Ok(()); // Lower NOP
    }
    let top = (lower >> 25) & 0x7F;
    let dest = ((lower >> 21) & 0xF) as u8;
    let it = ((lower >> 16) & 0x1F) as i32;
    let is = ((lower >> 11) & 0x1F) as i32;
    let imm11 = ((lower & 0x7FF) as i16) << 5 >> 5;

    match top {
        0x00 if dest == 0xF => {
            // LQ ft, imm11(is)
            em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
            if imm11 != 0 {
                em.add_ri32(Reg64::Rax, imm11 as i32);
            }
            em.shl_ri32(Reg64::Rax, 4);
            em.load32(Reg64::Rcx, Reg64::Rbx, 32); // data_mask
            em.and_rr64(Reg64::Rax, Reg64::Rcx);
            em.movups_load_indexed(0, Reg64::R14, Reg64::Rax);
            if it != 0 {
                em.movups_store(Reg64::R12, it * 16, 0);
            }
        }
        0x01 if dest == 0xF => {
            // SQ fs, imm11(it)
            em.load16_zx(Reg64::Rax, Reg64::R15, (it & 15) * 2);
            if imm11 != 0 {
                em.add_ri32(Reg64::Rax, imm11 as i32);
            }
            em.shl_ri32(Reg64::Rax, 4);
            em.load32(Reg64::Rcx, Reg64::Rbx, 32); // data_mask
            em.and_rr64(Reg64::Rax, Reg64::Rcx);
            em.movups_load(0, Reg64::R12, is * 16);
            em.movups_store_indexed(Reg64::R14, Reg64::Rax, 0);
        }
        0x08 => {
            // IADDIU it, is, imm15
            let imm15 = ((lower & 0x7FF) | (((lower >> 21) & 0xF) << 11)) as i32;
            em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
            em.add_ri32(Reg64::Rax, imm15);
            if (it & 15) != 0 {
                em.store16(Reg64::R15, (it & 15) * 2, Reg64::Rax);
            }
        }
        _ => return Err("unsupported VU lower opcode"),
    }
    Ok(())
}
