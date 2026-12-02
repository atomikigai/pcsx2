//! Native VU1 VLIW microcode → x86_64/SSE2 block JIT compiler backed by W^X `mmap`.
//!
//! Compiles arbitrary PS2 VU1 microprograms (including loops with self-chaining,
//! branches with 1-instruction delay slots, partial `.xyzw` destination masks,
//! `I`-bit immediates, pipelined `DIV`/`SQRT`/`RSQRT`/`WAITQ`, `FTOI`/`ITOF`,
//! `XGKICK`, and compile-time VLIW hazard resolution) directly into native
//! 128-bit SSE2 machine code. Rare opcodes delegate transparently to `extern "C"`
//! helpers without aborting native execution.

#![allow(unsafe_code)]

use ps2_core::{GsState, VuMicroExecutor, VuUnit};

use crate::code_buffer::ExecCodeCache;
use crate::x86_emitter::{Jcc, Reg64, X86Emitter};

const VU_BLOCK_SLOTS: usize = 2048;

/// Byte offsets into `VuJitCtx` (verified by const assertions below).
const OFF_VF_PTR: i32 = 0;
const OFF_ACC_PTR: i32 = 8;
const OFF_DATA_PTR: i32 = 16;
const OFF_VI_PTR: i32 = 24;
const OFF_SLOW_UPPER: i32 = 48;
const OFF_SLOW_LOWER: i32 = 56;
const OFF_XGKICK_FN: i32 = 64;
const OFF_Q_VAL: i32 = 72;
const OFF_Q_PENDING: i32 = 76;
const OFF_Q_DELAY: i32 = 80;
const OFF_P_VAL: i32 = 84;
const OFF_P_PENDING: i32 = 88;
const OFF_P_DELAY: i32 = 92;
const OFF_I_REG: i32 = 96;
const OFF_DATA_MASK: i32 = 100;
const OFF_NEXT_PC: i32 = 104;
const OFF_EXECUTED_INSNS: i32 = 108;
const OFF_STOPPED: i32 = 112;
const OFF_BUDGET: i32 = 116;
const OFF_CLIP_FLAGS: i32 = 120;
const OFF_XTOP: i32 = 124;
const OFF_XITOP: i32 = 128;
const OFF_SCRATCH_VF: i32 = 132;
const OFF_CLIP_PIPE: i32 = 148;

#[repr(C)]
struct VuJitCtx {
    vf_ptr: *mut [f32; 4],
    acc_ptr: *mut [f32; 4],
    data_ptr: *mut u8,
    vi_ptr: *mut u16,
    vu_ptr: *mut VuUnit,
    gs_ptr: *mut GsState,
    slow_upper: extern "C" fn(*mut VuJitCtx, u32),
    slow_lower: extern "C" fn(*mut VuJitCtx, u32, u32),
    xgkick_fn: extern "C" fn(*mut VuJitCtx, u32),
    q_val: f32,
    q_pending: f32,
    q_delay: u32,
    p_val: f32,
    p_pending: f32,
    p_delay: u32,
    i_reg: f32,
    data_mask: u32,
    next_pc: u32,
    executed_insns: u32,
    stopped: u32,
    budget: u32,
    clip_flags: u32,
    xtop: u32,
    xitop: u32,
    scratch_vf: [f32; 4],
    clip_pipe: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VuJitStats {
    pub programs_compiled: u64,
    pub executions: u64,
    pub code_bytes: usize,
    pub native_vliw_insns: u64,
    pub slow_upper_calls: u64,
    pub slow_lower_calls: u64,
    pub self_loops_compiled: u64,
}

#[derive(Debug, Clone, Copy)]
struct CompiledVuBlock {
    code_offset: usize,
}

/// Native x86_64/SSE2 block JIT compiler for PS2 VU1 VLIW microprograms.
pub struct Vu1NativeJit {
    code_cache: ExecCodeCache,
    blocks: Box<[Option<CompiledVuBlock>; VU_BLOCK_SLOTS]>,
    cached_code_gen: u64,
    code_has_q_ops: bool,
    code_has_p_ops: bool,
    code_has_clip_ops: bool,
    code_has_fs_readers: bool,
    code_has_fm_readers: bool,
    pub stats: VuJitStats,
}

// SAFETY: `Vu1NativeJit` exclusively owns its W^X code cache and contains no interior mutability
// shared across threads; moving it across threads (e.g. into `EmuWorker`) is sound.
unsafe impl Send for Vu1NativeJit {}

extern "C" fn vu_jit_slow_upper(ctx_ptr: *mut VuJitCtx, upper: u32) {
    // SAFETY: `ctx_ptr` and `vu_ptr` remain valid for the synchronous native block call.
    unsafe {
        let ctx = &mut *ctx_ptr;
        let vu = &mut *ctx.vu_ptr;
        vu.q = ctx.q_val;
        vu.i_reg = ctx.i_reg;
        vu.clip_flags = ctx.clip_flags;
        vu.clip_pipe = ctx.clip_pipe;
        vu.exec_upper(upper);
        vu.vf[0] = [0.0, 0.0, 0.0, 1.0];
        ctx.clip_flags = vu.clip_flags;
        ctx.clip_pipe = vu.clip_pipe;
    }
}

extern "C" fn vu_jit_slow_lower(ctx_ptr: *mut VuJitCtx, lower: u32, next_seq: u32) {
    // SAFETY: `ctx_ptr`, `vu_ptr`, and optional `gs_ptr` remain valid during the call.
    unsafe {
        let ctx = &mut *ctx_ptr;
        let vu = &mut *ctx.vu_ptr;
        vu.q = ctx.q_val;
        vu.q_pending = ctx.q_pending;
        vu.q_delay = ctx.q_delay as u8;
        vu.p = ctx.p_val;
        vu.p_pending = ctx.p_pending;
        vu.p_delay = ctx.p_delay as u8;
        vu.i_reg = ctx.i_reg;
        vu.clip_flags = ctx.clip_flags;
        vu.clip_pipe = ctx.clip_pipe;
        let gs = if ctx.gs_ptr.is_null() {
            None
        } else {
            Some(&mut *ctx.gs_ptr)
        };
        if let Some(target) = vu.exec_lower_pub(lower, next_seq as u16, gs) {
            ctx.next_pc = target as u32;
        }
        vu.vf[0] = [0.0, 0.0, 0.0, 1.0];
        vu.vi[0] = 0;
        ctx.q_val = vu.q;
        ctx.q_pending = vu.q_pending;
        ctx.q_delay = vu.q_delay as u32;
        ctx.p_val = vu.p;
        ctx.p_pending = vu.p_pending;
        ctx.p_delay = vu.p_delay as u32;
        ctx.i_reg = vu.i_reg;
        ctx.clip_flags = vu.clip_flags;
        ctx.clip_pipe = vu.clip_pipe;
    }
}

extern "C" fn vu_jit_xgkick(ctx_ptr: *mut VuJitCtx, start_qw: u32) {
    // SAFETY: `ctx_ptr`, `vu_ptr`, and optional `gs_ptr` remain valid during the call.
    unsafe {
        let ctx = &mut *ctx_ptr;
        if !ctx.gs_ptr.is_null() {
            let vu = &mut *ctx.vu_ptr;
            let gs = &mut *ctx.gs_ptr;
            vu.execute_xgkick_pub(start_qw as u16, gs);
        }
    }
}

impl Vu1NativeJit {
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        Ok(Self {
            code_cache: ExecCodeCache::new(capacity_bytes)?,
            blocks: Box::new([None; VU_BLOCK_SLOTS]),
            cached_code_gen: u64::MAX,
            code_has_q_ops: true,
            code_has_p_ops: false,
            code_has_clip_ops: false,
            code_has_fs_readers: false,
            code_has_fm_readers: false,
            stats: VuJitStats::default(),
        })
    }

    pub fn clear(&mut self) {
        self.blocks.fill(None);
        self.code_cache.reset();
        self.cached_code_gen = u64::MAX;
        self.stats = VuJitStats::default();
    }

    /// Compiles (if uncached) and executes a VU1 VLIW microprogram natively in SSE2.
    /// Kept for direct testing parity (`VuUnit` without GS).
    pub fn run_native(&mut self, vu: &mut VuUnit, start_pc: u16) -> Result<u32, &'static str> {
        let before = vu.insns_executed;
        if self.execute_program(vu, start_pc, None, 65_536) {
            Ok((vu.insns_executed - before) as u32)
        } else {
            Err("VU1 JIT code cache full")
        }
    }

    fn sync_code_gen(&mut self, vu: &VuUnit) {
        if self.cached_code_gen == vu.code_gen {
            return;
        }
        self.blocks.fill(None);
        self.code_cache.reset();
        self.cached_code_gen = vu.code_gen;

        // Scan VU1 Code Memory once per MPG upload (~5 us) to elide unused Q/P/MAC tracking!
        let code = vu.code_mem();
        let mut has_q = false;
        let mut has_p = false;
        let mut has_clip = false;
        let mut has_fs_reader = false;
        let mut has_fm_reader = false;
        for chunk in code.as_chunks::<8>().0 {
            let lower = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let upper = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let up_op6 = upper & 0x3F;
            if up_op6 >= 0x3C {
                let up_sub = (((upper >> 6) & 0x1F) << 2) | (up_op6 & 3);
                if up_sub == 0x1F {
                    has_clip = true;
                }
            }
            if (upper & (1 << 31)) != 0 {
                continue; // I-bit: lower is immediate float
            }
            let top = (lower >> 25) & 0x7F;
            match top {
                0x14 | 0x16 | 0x17 => has_fs_reader = true, // FSEQ / FSAND / FSOR (FSSET 0x15 only writes!)
                0x18 | 0x1A | 0x1B => has_fm_reader = true, // FMEQ / FMAND / FMOR
                0x40 => {
                    let op6 = lower & 0x3F;
                    if (0x3C..=0x3F).contains(&op6) {
                        let sub = (((lower >> 6) & 0x1F) << 2) | (op6 & 3);
                        match sub {
                            0x38..=0x3B => has_q = true,        // DIV/SQRT/RSQRT/WAITQ
                            0x64 | 0x70..=0x7F => has_p = true, // MFP/EFU/WAITP
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        self.code_has_q_ops = has_q;
        self.code_has_p_ops = has_p;
        self.code_has_clip_ops = has_clip;
        self.code_has_fs_readers = has_fs_reader;
        self.code_has_fm_readers = has_fm_reader;
    }

    fn execute_program(
        &mut self,
        vu: &mut VuUnit,
        start_pc: u16,
        gs: Option<&mut GsState>,
        max_steps: u32,
    ) -> bool {
        self.sync_code_gen(vu);

        let code_mask = ((vu.code_mem().len() / 8) - 1) as u16;
        let data_mask = (vu.data_mem().len() - 1) as u32;
        vu.pc = start_pc & code_mask;
        vu.running = true;

        let gs_ptr = match gs {
            Some(g) => std::ptr::from_mut(g),
            None => std::ptr::null_mut(),
        };

        let mut ctx = VuJitCtx {
            vf_ptr: vu.vf.as_mut_ptr(),
            acc_ptr: std::ptr::from_mut(&mut vu.acc),
            data_ptr: vu.data_mem_mut().as_mut_ptr(),
            vi_ptr: vu.vi.as_mut_ptr(),
            vu_ptr: std::ptr::from_mut(vu),
            gs_ptr,
            slow_upper: vu_jit_slow_upper,
            slow_lower: vu_jit_slow_lower,
            xgkick_fn: vu_jit_xgkick,
            q_val: vu.q,
            q_pending: vu.q_pending,
            q_delay: vu.q_delay as u32,
            p_val: vu.p,
            p_pending: vu.p_pending,
            p_delay: vu.p_delay as u32,
            i_reg: vu.i_reg,
            data_mask,
            next_pc: (start_pc & code_mask) as u32,
            executed_insns: 0,
            stopped: 0,
            budget: max_steps,
            clip_flags: vu.clip_flags,
            xtop: vu.xtop as u32,
            xitop: vu.xitop as u32,
            scratch_vf: [0.0; 4],
            clip_pipe: vu.clip_pipe,
        };

        while ctx.stopped == 0 && ctx.executed_insns < max_steps {
            let pc = (ctx.next_pc as u16) & code_mask;
            let slot = (pc as usize) & (VU_BLOCK_SLOTS - 1);
            let block = if let Some(b) = self.blocks[slot] {
                b
            } else {
                // SAFETY: `ctx.vu_ptr` points to live `vu`; reading immutable `code_mem` only.
                let code_mem = unsafe { (*ctx.vu_ptr).code_mem() };
                let compiled = match self.compile_block(code_mem, pc, code_mask) {
                    Some(c) => c,
                    None => {
                        // Code cache full: reset and recompile this block once
                        self.blocks.fill(None);
                        self.code_cache.reset();
                        let Some(recompiled) = self.compile_block(code_mem, pc, code_mask) else {
                            vu.running = false;
                            return false;
                        };
                        recompiled
                    }
                };
                self.blocks[slot] = Some(compiled);
                compiled
            };

            // SAFETY: `block.code_offset` was emitted into `self.code_cache` for this epoch and
            // `ctx` holds live pointers to `vu`/`gs` for the synchronous duration of the call.
            unsafe {
                self.code_cache
                    .call_block(block.code_offset, std::ptr::from_mut(&mut ctx).cast::<u8>());
            }
        }

        // Flush any remaining pending Q/P at microprogram end (matches `VuUnit::run_microprogram`).
        if ctx.q_delay > 0 {
            ctx.q_val = ctx.q_pending;
            ctx.q_delay = 0;
        }
        if ctx.p_delay > 0 {
            ctx.p_val = ctx.p_pending;
            ctx.p_delay = 0;
        }
        while ctx.clip_pipe != 0 {
            let stage0 = ctx.clip_pipe & 0xFF;
            ctx.clip_pipe >>= 8;
            if (stage0 & 0x80) != 0 {
                ctx.clip_flags = ((ctx.clip_flags << 6) | (stage0 & 0x3F)) & 0x00FF_FFFF;
            }
        }

        vu.q = ctx.q_val;
        vu.q_pending = ctx.q_pending;
        vu.q_delay = ctx.q_delay as u8;
        vu.p = ctx.p_val;
        vu.p_pending = ctx.p_pending;
        vu.p_delay = ctx.p_delay as u8;
        vu.i_reg = ctx.i_reg;
        vu.clip_flags = ctx.clip_flags;
        vu.clip_pipe = ctx.clip_pipe;
        vu.pc = (ctx.next_pc as u16) & code_mask;
        vu.vf[0] = [0.0, 0.0, 0.0, 1.0];
        vu.vi[0] = 0;
        vu.insns_executed += ctx.executed_insns as u64;
        vu.running = false;
        self.stats.executions += 1;
        true
    }

    fn compile_block(
        &mut self,
        code: &[u8],
        start_pc: u16,
        code_mask: u16,
    ) -> Option<CompiledVuBlock> {
        let mut em = X86Emitter::with_capacity(1024);

        // Prologue: 5 pushes = 48 bytes (16-byte stack aligned for `call`)
        em.push(Reg64::Rbx);
        em.push(Reg64::R12);
        em.push(Reg64::R13);
        em.push(Reg64::R14);
        em.push(Reg64::R15);

        em.mov_rr64(Reg64::Rbx, Reg64::Rdi);
        em.load64(Reg64::R12, Reg64::Rbx, OFF_VF_PTR);
        em.load64(Reg64::R13, Reg64::Rbx, OFF_ACC_PTR);
        em.load64(Reg64::R14, Reg64::Rbx, OFF_DATA_PTR);
        em.load64(Reg64::R15, Reg64::Rbx, OFF_VI_PTR);

        let loop_top_pos = em.pos();

        let tick_q = self.code_has_q_ops;
        let tick_p = self.code_has_p_ops;

        const MAX_BLOCK_VLIW: usize = 64;

        // Pre-scan the block's VLIW sequence so we can run exact backwards MAC-flag liveness!
        // Only Upper FMAC ops whose MAC/Status output can actually be observed by an `FM*`/`FS*`
        // reader need flag updates; all other FMAC ops lower 100% natively to pure SSE2!
        let mut block_insns: [(u16, u32, u32); MAX_BLOCK_VLIW + 2] =
            [(0, 0, 0); MAX_BLOCK_VLIW + 2];
        let mut block_len = 0usize;
        let mut scan_pc = start_pc;
        let mut block_ends_branch = false;
        let mut block_ends_stop = false;
        while block_len < MAX_BLOCK_VLIW {
            let (lower, upper) = read_vliw(code, scan_pc, code_mask);
            let i_bit = (upper & (1 << 31)) != 0;
            let e_bit = (upper & (1 << 30)) != 0;
            let next_seq = scan_pc.wrapping_add(1) & code_mask;
            block_insns[block_len] = (scan_pc, lower, upper);
            block_len += 1;
            if !i_bit && is_lower_branch(lower) {
                let (d_lo, d_up) = read_vliw(code, next_seq, code_mask);
                block_insns[block_len] = (next_seq, d_lo, d_up);
                block_len += 1;
                block_ends_branch = true;
                if e_bit {
                    block_ends_stop = true;
                }
                break;
            }
            scan_pc = next_seq;
            if e_bit {
                let (d_lo, d_up) = read_vliw(code, scan_pc, code_mask);
                block_insns[block_len] = (scan_pc, d_lo, d_up);
                block_len += 1;
                block_ends_stop = true;
                break;
            }
        }

        // Exact backwards MAC-flag liveness across `block_insns[..block_len]`.
        let mut need_mac = [false; MAX_BLOCK_VLIW + 2];
        if self.code_has_fs_readers || self.code_has_fm_readers {
            let mut block_has_fs = false;
            for &(_, lo, up) in &block_insns[..block_len] {
                if (up & (1 << 31)) == 0 && matches!((lo >> 25) & 0x7F, 0x14 | 0x16 | 0x17) {
                    block_has_fs = true;
                    break;
                }
            }
            if block_has_fs {
                // Sticky status flags read inside this block: preserve exact status flags in this block.
                for slot in &mut need_mac[..block_len] {
                    *slot = true;
                }
            } else {
                // Non-sticky MAC flags: only the last FMAC before an `FM*` reader (or block exit
                // when `FM*` exists in code_mem and block doesn't stop) can ever be observed!
                let mut live = !block_ends_stop && self.code_has_fm_readers;
                for i in (0..block_len).rev() {
                    let (_, lo, up) = block_insns[i];
                    if (up & (1 << 31)) == 0 && matches!((lo >> 25) & 0x7F, 0x18 | 0x1A | 0x1B) {
                        live = true;
                    }
                    if upper_writes_mac(up) {
                        need_mac[i] = live;
                        live = false;
                    }
                }
            }
        }

        let mut pc = start_pc;
        let mut count = 0u32;
        let mut ended_with_stop = false;
        let mut ended_with_branch = false;
        let mut self_loop_target = false;

        let mut i = 0usize;
        while i < block_len {
            let (ipc, lower, upper) = block_insns[i];
            let e_bit = (upper & (1 << 30)) != 0;
            let next_seq = ipc.wrapping_add(1) & code_mask;

            if block_ends_branch && i + 2 == block_len {
                let (branch_target_opt, _) = self.emit_vliw_with_branch(
                    &mut em,
                    upper,
                    lower,
                    ipc,
                    code_mask,
                    tick_q,
                    tick_p,
                    need_mac[i],
                );
                count += 1;

                let (d_pc, d_lower, d_upper) = block_insns[i + 1];
                let d_next_seq = d_pc.wrapping_add(1) & code_mask;
                let d_i_bit = (d_upper & (1 << 31)) != 0;
                let d_is_branch = !d_i_bit && is_lower_branch(d_lower);
                self.emit_single_vliw(
                    &mut em,
                    d_upper,
                    d_lower,
                    d_next_seq,
                    tick_q,
                    tick_p,
                    need_mac[i + 1],
                );
                count += 1;

                ended_with_branch = true;
                if e_bit {
                    ended_with_stop = true;
                } else if branch_target_opt == Some(start_pc)
                    && !d_is_branch
                    && (d_upper & (1 << 30)) == 0
                {
                    self_loop_target = true;
                }
                break;
            }

            self.emit_single_vliw(&mut em, upper, lower, next_seq, tick_q, tick_p, need_mac[i]);
            count += 1;
            pc = next_seq;
            i += 1;

            if !block_ends_branch && e_bit && i < block_len {
                let (d_pc, d_lower, d_upper) = block_insns[i];
                let d_next_seq = d_pc.wrapping_add(1) & code_mask;
                self.emit_single_vliw(
                    &mut em,
                    d_upper,
                    d_lower,
                    d_next_seq,
                    tick_q,
                    tick_p,
                    need_mac[i],
                );
                count += 1;
                pc = d_next_seq;
                ended_with_stop = true;
                break;
            }
        }
        let _ = block_ends_stop;

        // Account executed VLIW instructions for this block iteration
        em.add_mem32_imm(Reg64::Rbx, OFF_EXECUTED_INSNS, count);

        if ended_with_stop {
            em.store32_imm(Reg64::Rbx, OFF_STOPPED, 1);
            if !ended_with_branch {
                em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, pc as u32);
            }
        } else if self_loop_target {
            // Tight self-loop chaining inside W^X memory: if `ctx.next_pc == start_pc` and
            // `ctx.executed_insns < ctx.budget`, jump straight back to `loop_top_pos`!
            em.load32(Reg64::Rax, Reg64::Rbx, OFF_NEXT_PC);
            em.cmp_ri32(Reg64::Rax, start_pc as u32);
            let exit_ne = em.jcc_rel32(Jcc::Ne);
            em.load32(Reg64::Rax, Reg64::Rbx, OFF_EXECUTED_INSNS);
            em.load32(Reg64::Rcx, Reg64::Rbx, OFF_BUDGET);
            em.cmp_rr32(Reg64::Rax, Reg64::Rcx);
            em.jcc_to(Jcc::L, loop_top_pos);
            em.patch_here(exit_ne);
            self.stats.self_loops_compiled += 1;
        } else if !ended_with_branch {
            em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, pc as u32);
        }

        em.pop(Reg64::R15);
        em.pop(Reg64::R14);
        em.pop(Reg64::R13);
        em.pop(Reg64::R12);
        em.pop(Reg64::Rbx);
        em.ret();

        let code_offset = self.code_cache.write_block(em.bytes())?;
        self.stats.programs_compiled += 1;
        self.stats.code_bytes = self.code_cache.used_bytes();
        self.stats.native_vliw_insns += count as u64;

        Some(CompiledVuBlock { code_offset })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_single_vliw(
        &mut self,
        em: &mut X86Emitter,
        upper: u32,
        lower: u32,
        next_seq: u16,
        tick_q: bool,
        tick_p: bool,
        needs_mac: bool,
    ) {
        if tick_q {
            emit_tick_delay(em, OFF_Q_DELAY, OFF_Q_PENDING, OFF_Q_VAL);
        }
        if tick_p {
            emit_tick_delay(em, OFF_P_DELAY, OFF_P_PENDING, OFF_P_VAL);
        }
        if self.code_has_clip_ops {
            emit_tick_clip_pipe(em);
        }

        let i_bit = (upper & (1 << 31)) != 0;
        let (u_dst, u_mask) = upper_write_vf(upper);

        if i_bit {
            self.emit_upper_or_slow(em, upper, needs_mac);
            em.store32_imm(Reg64::Rbx, OFF_I_REG, lower);
            return;
        }

        let (lo_reads_u, lo_write_mask) = if u_dst != 0 {
            lower_vf_hazard(lower, u_dst)
        } else {
            (false, 0)
        };

        if u_dst != 0 && (lo_reads_u || lo_write_mask != 0) {
            // Compile-time detected VLIW WAR/WAW conflict on `vf[u_dst]`:
            // save pre-upper value in `ctx.scratch_vf` (ABI-safe across any helper call!),
            // run upper, save post-upper into `ctx.scratch_vf`, restore pre-upper, run lower, merge!
            let disp = (u_dst as i32) * 16;
            em.movups_load(6, Reg64::R12, disp);
            em.movups_store(Reg64::Rbx, OFF_SCRATCH_VF, 6);
            self.emit_upper_or_slow(em, upper, needs_mac);
            em.movups_load(7, Reg64::R12, disp);
            em.movups_load(6, Reg64::Rbx, OFF_SCRATCH_VF);
            em.movups_store(Reg64::R12, disp, 6);
            em.movups_store(Reg64::Rbx, OFF_SCRATCH_VF, 7);
            self.emit_lower_non_branch_or_slow(em, lower, next_seq);
            em.movups_load(7, Reg64::Rbx, OFF_SCRATCH_VF);
            let keep_upper = u_mask & !lo_write_mask;
            if keep_upper == 0xF && lo_write_mask == 0 {
                em.movups_store(Reg64::R12, disp, 7);
            } else if keep_upper != 0 {
                emit_store_vf_masked(em, Reg64::R12, disp, 7, keep_upper);
            }
        } else {
            self.emit_upper_or_slow(em, upper, needs_mac);
            self.emit_lower_non_branch_or_slow(em, lower, next_seq);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vliw_with_branch(
        &mut self,
        em: &mut X86Emitter,
        upper: u32,
        lower: u32,
        pc: u16,
        code_mask: u16,
        tick_q: bool,
        tick_p: bool,
        needs_mac: bool,
    ) -> (Option<u16>, bool) {
        if tick_q {
            emit_tick_delay(em, OFF_Q_DELAY, OFF_Q_PENDING, OFF_Q_VAL);
        }
        if tick_p {
            emit_tick_delay(em, OFF_P_DELAY, OFF_P_PENDING, OFF_P_VAL);
        }
        if self.code_has_clip_ops {
            emit_tick_clip_pipe(em);
        }
        // Branches never read or write VF registers -> zero VF hazard with Upper!
        self.emit_upper_or_slow(em, upper, needs_mac);

        let top = (lower >> 25) & 0x7F;
        let it = ((lower >> 16) & 0xF) as i32;
        let is = ((lower >> 11) & 0xF) as i32;
        let imm11 = (((lower & 0x7FF) as i16) << 5) >> 5;
        let next_seq = pc.wrapping_add(1);
        let target_imm = next_seq.wrapping_add(imm11 as u16) & code_mask;
        let fallthrough = pc.wrapping_add(2) & code_mask;

        match top {
            0x20 => {
                // B imm11
                em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, target_imm as u32);
                (Some(target_imm), false)
            }
            0x21 => {
                // BAL it, imm11
                if it != 0 {
                    em.mov_ri32(Reg64::Rax, fallthrough as u32);
                    em.store16(Reg64::R15, it * 2, Reg64::Rax);
                }
                em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, target_imm as u32);
                (Some(target_imm), false)
            }
            0x24 => {
                // JR is
                em.load16_zx(Reg64::Rax, Reg64::R15, is * 2);
                em.and_ri32(Reg64::Rax, code_mask as u32);
                em.store32(Reg64::Rbx, OFF_NEXT_PC, Reg64::Rax);
                (None, false)
            }
            0x25 => {
                // JALR it, is (read `is` before writing `it`!)
                em.load16_zx(Reg64::Rax, Reg64::R15, is * 2);
                em.and_ri32(Reg64::Rax, code_mask as u32);
                if it != 0 {
                    em.mov_ri32(Reg64::Rcx, fallthrough as u32);
                    em.store16(Reg64::R15, it * 2, Reg64::Rcx);
                }
                em.store32(Reg64::Rbx, OFF_NEXT_PC, Reg64::Rax);
                (None, false)
            }
            0x28 | 0x29 => {
                // IBEQ / IBNE it, is, imm11
                em.load16_zx(Reg64::Rax, Reg64::R15, is * 2);
                em.load16_zx(Reg64::Rcx, Reg64::R15, it * 2);
                em.cmp_rr32(Reg64::Rax, Reg64::Rcx);
                let cc = if top == 0x28 { Jcc::E } else { Jcc::Ne };
                emit_cond_next_pc(em, cc, target_imm, fallthrough);
                (Some(target_imm), true)
            }
            0x2C..=0x2F => {
                // IBLTZ / IBGTZ / IBLEZ / IBGEZ is, imm11 (signed 16-bit comparison vs 0)
                em.load16_sx(Reg64::Rax, Reg64::R15, is * 2);
                em.cmp_ri32(Reg64::Rax, 0);
                let cc = match top {
                    0x2C => Jcc::L,
                    0x2D => Jcc::G,
                    0x2E => Jcc::Le,
                    _ => Jcc::Ge,
                };
                emit_cond_next_pc(em, cc, target_imm, fallthrough);
                (Some(target_imm), true)
            }
            _ => {
                em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, fallthrough as u32);
                (None, false)
            }
        }
    }

    fn emit_upper_or_slow(&mut self, em: &mut X86Emitter, upper: u32, needs_mac: bool) {
        if !needs_mac && emit_vu_upper_native(em, upper) {
            return;
        }
        // Fallback: call `vu_jit_slow_upper(ctx, upper)`
        self.stats.slow_upper_calls += 1;
        em.mov_rr64(Reg64::Rdi, Reg64::Rbx);
        em.mov_ri32(Reg64::Rsi, upper);
        em.load64(Reg64::Rax, Reg64::Rbx, OFF_SLOW_UPPER);
        em.call_r64(Reg64::Rax);
    }

    fn emit_lower_non_branch_or_slow(&mut self, em: &mut X86Emitter, lower: u32, next_seq: u16) {
        if emit_vu_lower_native(em, lower) {
            return;
        }
        // Fallback: call `vu_jit_slow_lower(ctx, lower, next_seq)`
        self.stats.slow_lower_calls += 1;
        em.mov_rr64(Reg64::Rdi, Reg64::Rbx);
        em.mov_ri32(Reg64::Rsi, lower);
        em.mov_ri32(Reg64::Rdx, next_seq as u32);
        em.load64(Reg64::Rax, Reg64::Rbx, OFF_SLOW_LOWER);
        em.call_r64(Reg64::Rax);
    }
}

impl VuMicroExecutor for Vu1NativeJit {
    fn run(
        &mut self,
        vu: &mut VuUnit,
        start_pc: u16,
        gs: Option<&mut GsState>,
        max_steps: u32,
    ) -> bool {
        self.execute_program(vu, start_pc, gs, max_steps)
    }

    fn invalidate(&mut self) {
        self.clear();
    }

    fn stats_summary(&self) -> String {
        format!(
            "blocks={} execs={} self_loops={} vliw_compiled={} slow_up={} slow_lo={} q_ops={} p_ops={} fs_rd={} fm_rd={} code_bytes={}",
            self.stats.programs_compiled,
            self.stats.executions,
            self.stats.self_loops_compiled,
            self.stats.native_vliw_insns,
            self.stats.slow_upper_calls,
            self.stats.slow_lower_calls,
            u8::from(self.code_has_q_ops),
            u8::from(self.code_has_p_ops),
            u8::from(self.code_has_fs_readers),
            u8::from(self.code_has_fm_readers),
            self.stats.code_bytes,
        )
    }
}

#[inline]
fn upper_writes_mac(upper: u32) -> bool {
    let op6 = upper & 0x3F;
    if op6 < 0x3C {
        matches!(op6, 0x00..=0x0F | 0x18..=0x1C | 0x1E | 0x20..=0x2A | 0x2C..=0x2E)
    } else {
        let sub = (((upper >> 6) & 0x1F) << 2) | (op6 & 3);
        matches!(sub, 0x00..=0x0F | 0x18..=0x1C | 0x1E | 0x20..=0x2A | 0x2C..=0x2E)
    }
}

#[inline]
fn read_vliw(code: &[u8], pc: u16, code_mask: u16) -> (u32, u32) {
    let off = ((pc & code_mask) as usize) * 8;
    let lower = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
    let upper = u32::from_le_bytes([code[off + 4], code[off + 5], code[off + 6], code[off + 7]]);
    (lower, upper)
}

#[inline]
fn is_lower_branch(lower: u32) -> bool {
    let top = (lower >> 25) & 0x7F;
    matches!(top, 0x20 | 0x21 | 0x24 | 0x25 | 0x28 | 0x29 | 0x2C..=0x2F)
}

/// Returns `(dst_vf, dest_mask)` written by an Upper instruction (`(0, 0)` if none/ACC/CLIP/NOP).
#[inline]
fn upper_write_vf(upper: u32) -> (usize, u8) {
    let dest = ((upper >> 21) & 0xF) as u8;
    let op6 = upper & 0x3F;
    if op6 < 0x3C {
        let fd = ((upper >> 6) & 0x1F) as usize;
        (fd, if fd != 0 { dest } else { 0 })
    } else {
        let sub = (((upper >> 6) & 0x1F) << 2) | (op6 & 3);
        if matches!(sub, 0x10..=0x17 | 0x1D) {
            let ft = ((upper >> 16) & 0x1F) as usize;
            (ft, if ft != 0 { dest } else { 0 })
        } else {
            (0, 0)
        }
    }
}

/// Returns `(reads_vf, write_mask_on_vf)` for Lower instruction against `target_vf`.
#[inline]
fn lower_vf_hazard(lower: u32, target_vf: usize) -> (bool, u8) {
    if lower == 0x8000_033C || lower == 0 {
        return (false, 0);
    }
    let top = (lower >> 25) & 0x7F;
    let dest = ((lower >> 21) & 0xF) as u8;
    let it = ((lower >> 16) & 0x1F) as usize;
    let is = ((lower >> 11) & 0x1F) as usize;
    match top {
        0x00 => (false, if it == target_vf { dest } else { 0 }), // LQ ft
        0x01 => (is == target_vf, 0),                            // SQ fs
        0x40 => {
            let op6 = lower & 0x3F;
            if (0x3C..=0x3F).contains(&op6) {
                let sub = (((lower >> 6) & 0x1F) << 2) | (op6 & 3);
                match sub {
                    0x30 | 0x31 => (is == target_vf, if it == target_vf { dest } else { 0 }), // MOVE / MR32
                    0x34 | 0x36 => (false, if it == target_vf { dest } else { 0 }), // LQI / LQD
                    0x35 | 0x37 => (is == target_vf, 0),                            // SQI / SQD
                    0x38 | 0x3A => (is == target_vf || it == target_vf, 0),         // DIV / RSQRT
                    0x39 => (it == target_vf, 0),                                   // SQRT
                    0x3C => (is == target_vf, 0),                                   // MTIR
                    0x3D | 0x40 | 0x41 | 0x64 => (false, if it == target_vf { dest } else { 0 }), // MFIR/RNEXT/RGET/MFP
                    0x42 | 0x43 | 0x70..=0x7A | 0x7C..=0x7E => (is == target_vf, 0), // RINIT/RXOR/EFU
                    _ => (false, 0),
                }
            } else {
                (false, 0)
            }
        }
        _ => (false, 0),
    }
}

#[inline]
fn broadcast_imm(bc: u32) -> u8 {
    match bc & 3 {
        0 => 0x00, // .xxxx
        1 => 0x55, // .yyyy
        2 => 0xAA, // .zzzz
        _ => 0xFF, // .wwww
    }
}

fn emit_tick_delay(em: &mut X86Emitter, off_delay: i32, off_pending: i32, off_val: i32) {
    em.load32(Reg64::Rax, Reg64::Rbx, off_delay);
    em.test_rr64(Reg64::Rax, Reg64::Rax);
    let skip = em.jcc_rel32(Jcc::E);
    em.sub_ri32(Reg64::Rax, 1);
    em.store32(Reg64::Rbx, off_delay, Reg64::Rax);
    let not_zero = em.jcc_rel32(Jcc::Ne);
    em.load32(Reg64::Rax, Reg64::Rbx, off_pending);
    em.store32(Reg64::Rbx, off_val, Reg64::Rax);
    em.patch_here(skip);
    em.patch_here(not_zero);
}

fn emit_tick_clip_pipe(em: &mut X86Emitter) {
    em.load32(Reg64::Rax, Reg64::Rbx, OFF_CLIP_PIPE);
    em.test_rr64(Reg64::Rax, Reg64::Rax);
    let skip = em.jcc_rel32(Jcc::E);
    em.mov_rr64(Reg64::Rdx, Reg64::Rax);
    em.shr_ri32(Reg64::Rax, 8);
    em.store32(Reg64::Rbx, OFF_CLIP_PIPE, Reg64::Rax);
    em.test_ri32(Reg64::Rdx, 0x80);
    let no_commit = em.jcc_rel32(Jcc::E);
    em.and_ri32(Reg64::Rdx, 0x3F);
    em.load32(Reg64::Rax, Reg64::Rbx, OFF_CLIP_FLAGS);
    em.shl_ri32(Reg64::Rax, 6);
    em.or_rr32(Reg64::Rax, Reg64::Rdx);
    em.and_ri32(Reg64::Rax, 0x00FF_FFFF);
    em.store32(Reg64::Rbx, OFF_CLIP_FLAGS, Reg64::Rax);
    em.patch_here(skip);
    em.patch_here(no_commit);
}

fn emit_cond_next_pc(em: &mut X86Emitter, cc: Jcc, target: u16, fallthrough: u16) {
    let taken = em.jcc_rel32(cc);
    em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, fallthrough as u32);
    let done = em.jmp_rel32();
    em.patch_here(taken);
    em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, target as u32);
    em.patch_here(done);
}

/// Emits masked SSE2 store of `xmm` into `[base + disp]` according to VU 4-bit `dest` (`XYZW` = `8,4,2,1`).
/// Clobbers `xmm5` when `dest` requires lane extraction.
fn emit_store_vf_masked(em: &mut X86Emitter, base: Reg64, disp: i32, xmm: u8, dest: u8) {
    match dest & 0xF {
        0x0 => {}
        0xF => em.movups_store(base, disp, xmm),
        0x8 => em.movss_store(base, disp, xmm),      // .x
        0xC => em.movlps_store(base, disp, xmm),     // .xy
        0x3 => em.movhps_store(base, disp + 8, xmm), // .zw
        0xE => {
            // .xyz (most frequent 3D mask!)
            em.movlps_store(base, disp, xmm);
            em.movhlps_rr(5, xmm);
            em.movss_store(base, disp + 8, 5);
        }
        0x4 => {
            // .y
            em.movaps_rr(5, xmm);
            em.shufps_rri(5, 5, 0x55);
            em.movss_store(base, disp + 4, 5);
        }
        0x2 => {
            // .z
            em.movhlps_rr(5, xmm);
            em.movss_store(base, disp + 8, 5);
        }
        0x1 => {
            // .w
            em.movaps_rr(5, xmm);
            em.shufps_rri(5, 5, 0xFF);
            em.movss_store(base, disp + 12, 5);
        }
        mask => {
            if (mask & 0xC) == 0xC {
                em.movlps_store(base, disp, xmm);
            } else {
                if (mask & 0x8) != 0 {
                    em.movss_store(base, disp, xmm);
                }
                if (mask & 0x4) != 0 {
                    em.movaps_rr(5, xmm);
                    em.shufps_rri(5, 5, 0x55);
                    em.movss_store(base, disp + 4, 5);
                }
            }
            if (mask & 0x3) == 0x3 {
                em.movhps_store(base, disp + 8, xmm);
            } else {
                if (mask & 0x2) != 0 {
                    em.movhlps_rr(5, xmm);
                    em.movss_store(base, disp + 8, 5);
                }
                if (mask & 0x1) != 0 {
                    em.movaps_rr(5, xmm);
                    em.shufps_rri(5, 5, 0xFF);
                    em.movss_store(base, disp + 12, 5);
                }
            }
        }
    }
}

/// Broadcasts a 32-bit scalar float stored at `[Rbx + ctx_off]` into all 4 lanes of `xmm`.
fn emit_load_scalar_broadcast(em: &mut X86Emitter, xmm: u8, ctx_off: i32) {
    em.movss_load(xmm, Reg64::Rbx, ctx_off);
    em.shufps_rri(xmm, xmm, 0x00);
}

/// Broadcasts a constant 32-bit immediate float/int `bits` into all 4 lanes of `xmm`.
fn emit_const_broadcast(em: &mut X86Emitter, xmm: u8, bits: u32) {
    em.mov_ri32(Reg64::Rax, bits);
    em.movd_xmm_r32(xmm, Reg64::Rax);
    em.shufps_rri(xmm, xmm, 0x00);
}

/// Lowers VU Upper floating-point vector ops to native SSE2. Returns `false` if slow helper needed.
fn emit_vu_upper_native(em: &mut X86Emitter, upper: u32) -> bool {
    let dest = ((upper >> 21) & 0xF) as u8;
    let ft = ((upper >> 16) & 0x1F) as i32;
    let fs = ((upper >> 11) & 0x1F) as i32;
    let fd = ((upper >> 6) & 0x1F) as i32;
    let op6 = upper & 0x3F;

    match op6 {
        // ADDbc / SUBbc / MADDbc / MSUBbc
        0x00..=0x03 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.addps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x04..=0x07 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x08..=0x0B => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.mulps_rr(0, 1);
                em.movups_load(2, Reg64::R13, 0);
                em.addps_rr(0, 2);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x0C..=0x0F => {
            if fd != 0 {
                em.movups_load(1, Reg64::R12, fs * 16);
                em.movups_load(2, Reg64::R12, ft * 16);
                em.shufps_rri(2, 2, broadcast_imm(op6));
                em.mulps_rr(1, 2);
                em.movups_load(0, Reg64::R13, 0);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // MAXbc / MINIbc
        0x10..=0x13 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.maxps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x14..=0x17 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.minps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // MULbc
        0x18..=0x1B => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.mulps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // MULq
        0x1C => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                em.mulps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // MAXi
        0x1D => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.maxps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // MULi
        0x1E => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.mulps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // MINIi
        0x1F => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.minps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // ADDq / MADDq / ADDi / MADDi / SUBq / MSUBq / SUBi / MSUBi
        0x20 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                em.addps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x21 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                em.mulps_rr(0, 1);
                em.movups_load(2, Reg64::R13, 0);
                em.addps_rr(0, 2);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x22 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.addps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x23 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.mulps_rr(0, 1);
                em.movups_load(2, Reg64::R13, 0);
                em.addps_rr(0, 2);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x24 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x25 => {
            if fd != 0 {
                em.movups_load(1, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 2, OFF_Q_VAL);
                em.mulps_rr(1, 2);
                em.movups_load(0, Reg64::R13, 0);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x26 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x27 => {
            if fd != 0 {
                em.movups_load(1, Reg64::R12, fs * 16);
                emit_load_scalar_broadcast(em, 2, OFF_I_REG);
                em.mulps_rr(1, 2);
                em.movups_load(0, Reg64::R13, 0);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // ADD / MADD / MUL / MAX / SUB / MSUB / OPMSUB / MINI
        0x28 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.addps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x29 => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.mulps_rr(0, 1);
                em.movups_load(2, Reg64::R13, 0);
                em.addps_rr(0, 2);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x2A => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.mulps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x2B => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.maxps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x2C => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x2D => {
            if fd != 0 {
                em.movups_load(1, Reg64::R12, fs * 16);
                em.movups_load(2, Reg64::R12, ft * 16);
                em.mulps_rr(1, 2);
                em.movups_load(0, Reg64::R13, 0);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        0x2E => {
            // OPMSUB: fd.xyz = ACC.xyz - (fs.yzx * ft.zxy)
            if fd != 0 {
                em.movups_load(1, Reg64::R12, fs * 16);
                em.shufps_rri(1, 1, 0xC9); // (y, z, x, w)
                em.movups_load(2, Reg64::R12, ft * 16);
                em.shufps_rri(2, 2, 0xD2); // (z, x, y, w)
                em.mulps_rr(1, 2);
                em.movups_load(0, Reg64::R13, 0);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, 0xE);
            }
        }
        0x2F => {
            if fd != 0 {
                em.movups_load(0, Reg64::R12, fs * 16);
                em.movups_load(1, Reg64::R12, ft * 16);
                em.minps_rr(0, 1);
                emit_store_vf_masked(em, Reg64::R12, fd * 16, 0, dest);
            }
        }
        // Special2 (0x3C..=0x3F)
        0x3C..=0x3F => {
            let sub = (((upper >> 6) & 0x1F) << 2) | (op6 & 3);
            match sub {
                // ADDAbc / SUBAbc
                0x00..=0x03 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.addps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x04..=0x07 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                // MADDAbc / MSUBAbc
                0x08..=0x0B => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.mulps_rr(0, 1);
                    em.movups_load(2, Reg64::R13, 0);
                    em.addps_rr(0, 2);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x0C..=0x0F => {
                    em.movups_load(1, Reg64::R12, fs * 16);
                    em.movups_load(2, Reg64::R12, ft * 16);
                    em.shufps_rri(2, 2, broadcast_imm(sub));
                    em.mulps_rr(1, 2);
                    em.movups_load(0, Reg64::R13, 0);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                // ITOF0 / ITOF4 / ITOF12 / ITOF15
                0x10..=0x13 => {
                    if ft != 0 {
                        em.movups_load(0, Reg64::R12, fs * 16);
                        em.cvtdq2ps_rr(0, 0);
                        if sub != 0x10 {
                            let scale = match sub {
                                0x11 => (1.0f32 / 16.0).to_bits(),
                                0x12 => (1.0f32 / 4096.0).to_bits(),
                                _ => (1.0f32 / 32768.0).to_bits(),
                            };
                            emit_const_broadcast(em, 1, scale);
                            em.mulps_rr(0, 1);
                        }
                        emit_store_vf_masked(em, Reg64::R12, ft * 16, 0, dest);
                    }
                }
                // FTOI0 / FTOI4 / FTOI12 / FTOI15
                0x14..=0x17 => {
                    if ft != 0 {
                        em.movups_load(0, Reg64::R12, fs * 16);
                        if sub != 0x14 {
                            let scale = match sub {
                                0x15 => 16.0f32.to_bits(),
                                0x16 => 4096.0f32.to_bits(),
                                _ => 32768.0f32.to_bits(),
                            };
                            emit_const_broadcast(em, 1, scale);
                            em.mulps_rr(0, 1);
                        }
                        em.cvttps2dq_rr(0, 0);
                        emit_store_vf_masked(em, Reg64::R12, ft * 16, 0, dest);
                    }
                }
                // MULAbc
                0x18..=0x1B => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.mulps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                // MULAq
                0x1C => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                    em.mulps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                // ABS
                0x1D => {
                    if ft != 0 {
                        em.movups_load(0, Reg64::R12, fs * 16);
                        emit_const_broadcast(em, 1, 0x7FFF_FFFF);
                        em.andps_rr(0, 1);
                        emit_store_vf_masked(em, Reg64::R12, ft * 16, 0, dest);
                    }
                }
                // MULAi
                0x1E => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                    em.mulps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                // CLIPw.xyz -> native SSE2 4-cycle clip_pipe update (bit-exact with VuUnit::exec_upper)
                0x1F => {
                    // xmm0 = vf[fs] = (x, y, z, w)
                    em.movups_load(0, Reg64::R12, fs * 16);
                    // xmm1 = broadcast(|vf[ft].w|)
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.shufps_rri(1, 1, 0xFF);
                    emit_const_broadcast(em, 2, 0x7FFF_FFFF);
                    em.andps_rr(1, 2);
                    // xmm2 = broadcast(-|vf[ft].w|)
                    em.movaps_rr(2, 1);
                    emit_const_broadcast(em, 3, 0x8000_0000);
                    em.xorps_rr(2, 3);
                    // eax[0..3] = (s.x > +w, s.y > +w, s.z > +w) via (+w < s)
                    em.cmpltps_rr(1, 0);
                    em.movmskps_r32_xmm(Reg64::Rax, 1);
                    // ecx[0..3] = (s.x < -w, s.y < -w, s.z < -w)
                    em.cmpltps_rr(0, 2);
                    em.movmskps_r32_xmm(Reg64::Rcx, 0);
                    // Pack 6-bit mask: bit0=+x, bit1=-x, bit2=+y, bit3=-y, bit4=+z, bit5=-z
                    em.mov_rr32(Reg64::Rdx, Reg64::Rax);
                    em.and_ri32(Reg64::Rdx, 1); // +x -> bit 0
                    em.mov_rr32(Reg64::R10, Reg64::Rax);
                    em.and_ri32(Reg64::R10, 2);
                    em.shl_ri32(Reg64::R10, 1);
                    em.or_rr32(Reg64::Rdx, Reg64::R10); // +y -> bit 2
                    em.and_ri32(Reg64::Rax, 4);
                    em.shl_ri32(Reg64::Rax, 2);
                    em.or_rr32(Reg64::Rdx, Reg64::Rax); // +z -> bit 4
                    em.mov_rr32(Reg64::R10, Reg64::Rcx);
                    em.and_ri32(Reg64::R10, 1);
                    em.shl_ri32(Reg64::R10, 1);
                    em.or_rr32(Reg64::Rdx, Reg64::R10); // -x -> bit 1
                    em.mov_rr32(Reg64::R10, Reg64::Rcx);
                    em.and_ri32(Reg64::R10, 2);
                    em.shl_ri32(Reg64::R10, 2);
                    em.or_rr32(Reg64::Rdx, Reg64::R10); // -y -> bit 3
                    em.and_ri32(Reg64::Rcx, 4);
                    em.shl_ri32(Reg64::Rcx, 3);
                    em.or_rr32(Reg64::Rdx, Reg64::Rcx); // -z -> bit 5
                    em.or_ri32(Reg64::Rdx, 0x80); // valid stage-3 tag
                    // Write byte 3 of `ctx.clip_pipe` (`(0x80 | bits) << 24`)
                    em.store8(Reg64::Rbx, OFF_CLIP_PIPE + 3, Reg64::Rdx);
                }
                // ADDAq / MADDAq / ADDAi / MADDAi / SUBAq / MSUBAq / SUBAi / MSUBAi
                0x20 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                    em.addps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x21 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                    em.mulps_rr(0, 1);
                    em.movups_load(2, Reg64::R13, 0);
                    em.addps_rr(0, 2);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x22 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                    em.addps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x23 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                    em.mulps_rr(0, 1);
                    em.movups_load(2, Reg64::R13, 0);
                    em.addps_rr(0, 2);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x24 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x25 => {
                    em.movups_load(1, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 2, OFF_Q_VAL);
                    em.mulps_rr(1, 2);
                    em.movups_load(0, Reg64::R13, 0);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x26 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x27 => {
                    em.movups_load(1, Reg64::R12, fs * 16);
                    emit_load_scalar_broadcast(em, 2, OFF_I_REG);
                    em.mulps_rr(1, 2);
                    em.movups_load(0, Reg64::R13, 0);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                // ADDA / MADDA / MULA / SUBA / MSUBA / OPMULA / NOP
                0x28 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.addps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x29 => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.mulps_rr(0, 1);
                    em.movups_load(2, Reg64::R13, 0);
                    em.addps_rr(0, 2);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x2A => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.mulps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x2C => {
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x2D => {
                    em.movups_load(1, Reg64::R12, fs * 16);
                    em.movups_load(2, Reg64::R12, ft * 16);
                    em.mulps_rr(1, 2);
                    em.movups_load(0, Reg64::R13, 0);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, dest);
                }
                0x2E => {
                    // OPMULA: ACC.xyz = fs.yzx * ft.zxy
                    em.movups_load(0, Reg64::R12, fs * 16);
                    em.shufps_rri(0, 0, 0xC9);
                    em.movups_load(1, Reg64::R12, ft * 16);
                    em.shufps_rri(1, 1, 0xD2);
                    em.mulps_rr(0, 1);
                    emit_store_vf_masked(em, Reg64::R13, 0, 0, 0xE);
                }
                0x2F => {} // NOP
                _ => return false,
            }
        }
        _ => return false,
    }
    true
}

/// Computes `Rax = ((vi[base_vi] + imm11) << 4) & ctx.data_mask` (byte offset into VU Data RAM).
fn emit_vu_data_addr(em: &mut X86Emitter, base_vi: i32, imm11: i32) {
    if base_vi == 0 {
        em.mov_ri32(Reg64::Rax, (imm11 as u32).wrapping_shl(4));
    } else {
        em.load16_zx(Reg64::Rax, Reg64::R15, (base_vi & 15) * 2);
        if imm11 != 0 {
            em.add_ri32(Reg64::Rax, imm11);
        }
        em.shl_ri32(Reg64::Rax, 4);
    }
    em.load32(Reg64::Rcx, Reg64::Rbx, OFF_DATA_MASK);
    em.and_rr32(Reg64::Rax, Reg64::Rcx);
}

/// Lowers non-branch VU Lower instructions to native x86_64/SSE2. Returns `false` for slow helper.
fn emit_vu_lower_native(em: &mut X86Emitter, lower: u32) -> bool {
    if lower == 0x8000_033C || lower == 0 {
        return true; // Lower NOP
    }
    let top = (lower >> 25) & 0x7F;
    let dest = ((lower >> 21) & 0xF) as u8;
    let it = ((lower >> 16) & 0x1F) as i32;
    let is = ((lower >> 11) & 0x1F) as i32;
    let imm11 = (((lower & 0x7FF) as i16) << 5) >> 5;

    match top {
        0x00 => {
            // LQ ft, imm11(is)
            if it != 0 && dest != 0 {
                emit_vu_data_addr(em, is, imm11 as i32);
                em.movups_load_indexed(0, Reg64::R14, Reg64::Rax);
                emit_store_vf_masked(em, Reg64::R12, it * 16, 0, dest);
            }
        }
        0x01 => {
            // SQ fs, imm11(it)
            if dest != 0 {
                emit_vu_data_addr(em, it, imm11 as i32);
                if dest == 0xF {
                    em.movups_load(0, Reg64::R12, is * 16);
                    em.movups_store_indexed(Reg64::R14, Reg64::Rax, 0);
                } else {
                    em.add_rr64(Reg64::Rax, Reg64::R14);
                    em.movups_load(0, Reg64::R12, is * 16);
                    emit_store_vf_masked(em, Reg64::Rax, 0, 0, dest);
                }
            }
        }
        0x04 => {
            // ILW it, imm11(is).lane
            let it4 = it & 15;
            if it4 != 0 {
                let lane_off = dest_to_lane_off(dest);
                emit_vu_data_addr(em, is, imm11 as i32);
                em.add_rr64(Reg64::Rax, Reg64::R14);
                em.load16_zx(Reg64::Rcx, Reg64::Rax, lane_off);
                em.store16(Reg64::R15, it4 * 2, Reg64::Rcx);
            }
        }
        0x05 => {
            // ISW it, imm11(is).lane
            let lane_off = dest_to_lane_off(dest);
            emit_vu_data_addr(em, is, imm11 as i32);
            em.add_rr64(Reg64::Rax, Reg64::R14);
            em.load16_zx(Reg64::Rcx, Reg64::R15, (it & 15) * 2);
            em.store32(Reg64::Rax, lane_off, Reg64::Rcx);
        }
        0x08 => {
            // IADDIU it, is, imm15
            let it4 = it & 15;
            if it4 != 0 {
                let imm15 = ((lower & 0x7FF) | (((lower >> 21) & 0xF) << 11)) as i32;
                em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                if imm15 != 0 {
                    em.add_ri32(Reg64::Rax, imm15);
                }
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
        }
        0x09 => {
            // ISUBIU it, is, imm15
            let it4 = it & 15;
            if it4 != 0 {
                let imm15 = (lower & 0x7FF) | (((lower >> 21) & 0xF) << 11);
                em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                if imm15 != 0 {
                    em.sub_ri32(Reg64::Rax, imm15);
                }
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
        }
        0x10 => {
            // FCEQ vi01, imm24
            let imm24 = lower & 0x00FF_FFFF;
            em.load32(Reg64::Rax, Reg64::Rbx, OFF_CLIP_FLAGS);
            em.and_ri32(Reg64::Rax, 0x00FF_FFFF);
            em.cmp_ri32(Reg64::Rax, imm24);
            em.sete_al();
            em.movzx_eax_al();
            em.store16(Reg64::R15, 2, Reg64::Rax);
        }
        0x11 => {
            // FCSET imm24
            em.store32_imm(Reg64::Rbx, OFF_CLIP_FLAGS, lower & 0x00FF_FFFF);
        }
        0x12 => {
            // FCAND vi01, imm24
            let imm24 = lower & 0x00FF_FFFF;
            em.load32(Reg64::Rax, Reg64::Rbx, OFF_CLIP_FLAGS);
            em.and_ri32(Reg64::Rax, imm24);
            em.cmp_ri32(Reg64::Rax, 0);
            let is_zero = em.jcc_rel32(Jcc::E);
            em.mov_ri32(Reg64::Rax, 1);
            em.patch_here(is_zero);
            em.store16(Reg64::R15, 2, Reg64::Rax);
        }
        0x13 => {
            // FCOR vi01, imm24
            let imm24 = lower & 0x00FF_FFFF;
            em.load32(Reg64::Rax, Reg64::Rbx, OFF_CLIP_FLAGS);
            em.mov_ri32(Reg64::Rcx, imm24);
            em.or_rr32(Reg64::Rax, Reg64::Rcx);
            em.and_ri32(Reg64::Rax, 0x00FF_FFFF);
            em.cmp_ri32(Reg64::Rax, 0x00FF_FFFF);
            em.sete_al();
            em.movzx_eax_al();
            em.store16(Reg64::R15, 2, Reg64::Rax);
        }
        0x1C => {
            // FCGET it
            let it4 = it & 15;
            if it4 != 0 {
                em.load32(Reg64::Rax, Reg64::Rbx, OFF_CLIP_FLAGS);
                em.and_ri32(Reg64::Rax, 0xFFF);
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
        }
        0x40 => {
            let op6 = lower & 0x3F;
            let id = ((lower >> 6) & 0xF) as i32;
            match op6 {
                0x30 => {
                    // IADD id, is, it
                    if id != 0 {
                        em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                        em.load16_zx(Reg64::Rcx, Reg64::R15, (it & 15) * 2);
                        em.add_rr32(Reg64::Rax, Reg64::Rcx);
                        em.store16(Reg64::R15, id * 2, Reg64::Rax);
                    }
                }
                0x31 => {
                    // ISUB id, is, it
                    if id != 0 {
                        em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                        em.load16_zx(Reg64::Rcx, Reg64::R15, (it & 15) * 2);
                        em.sub_rr32(Reg64::Rax, Reg64::Rcx);
                        em.store16(Reg64::R15, id * 2, Reg64::Rax);
                    }
                }
                0x32 => {
                    // IADDI it, is, imm5 (signed 5-bit in bits 6..10)
                    let it4 = it & 15;
                    if it4 != 0 {
                        let imm5 = ((((lower >> 6) & 0x1F) as i8) << 3) >> 3;
                        em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                        if imm5 != 0 {
                            em.add_ri32(Reg64::Rax, imm5 as i32);
                        }
                        em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
                    }
                }
                0x34 => {
                    // IAND id, is, it
                    if id != 0 {
                        em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                        em.load16_zx(Reg64::Rcx, Reg64::R15, (it & 15) * 2);
                        em.and_rr32(Reg64::Rax, Reg64::Rcx);
                        em.store16(Reg64::R15, id * 2, Reg64::Rax);
                    }
                }
                0x35 => {
                    // IOR id, is, it
                    if id != 0 {
                        em.load16_zx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                        em.load16_zx(Reg64::Rcx, Reg64::R15, (it & 15) * 2);
                        em.or_rr32(Reg64::Rax, Reg64::Rcx);
                        em.store16(Reg64::R15, id * 2, Reg64::Rax);
                    }
                }
                0x3C..=0x3F => {
                    let sub = (((lower >> 6) & 0x1F) << 2) | (op6 & 3);
                    match sub {
                        0x30 => {
                            // MOVE ft, fs
                            if it != 0 && dest != 0 {
                                em.movups_load(0, Reg64::R12, is * 16);
                                emit_store_vf_masked(em, Reg64::R12, it * 16, 0, dest);
                            }
                        }
                        0x31 => {
                            // MR32 ft, fs: rotate right 32 bits -> (y, z, w, x)
                            if it != 0 && dest != 0 {
                                em.movups_load(0, Reg64::R12, is * 16);
                                em.shufps_rri(0, 0, 0x39); // [1, 2, 3, 0]
                                emit_store_vf_masked(em, Reg64::R12, it * 16, 0, dest);
                            }
                        }
                        0x34 => {
                            // LQI ft, (is++)
                            let is4 = is & 15;
                            em.load16_zx(Reg64::Rax, Reg64::R15, is4 * 2);
                            if is4 != 0 {
                                em.mov_rr32(Reg64::Rdx, Reg64::Rax);
                                em.add_ri32(Reg64::Rdx, 1);
                                em.store16(Reg64::R15, is4 * 2, Reg64::Rdx);
                            }
                            if it != 0 && dest != 0 {
                                em.shl_ri32(Reg64::Rax, 4);
                                em.load32(Reg64::Rcx, Reg64::Rbx, OFF_DATA_MASK);
                                em.and_rr32(Reg64::Rax, Reg64::Rcx);
                                em.movups_load_indexed(0, Reg64::R14, Reg64::Rax);
                                emit_store_vf_masked(em, Reg64::R12, it * 16, 0, dest);
                            }
                        }
                        0x35 => {
                            // SQI fs, (it++)
                            let it4 = it & 15;
                            em.load16_zx(Reg64::Rax, Reg64::R15, it4 * 2);
                            if it4 != 0 {
                                em.mov_rr32(Reg64::Rdx, Reg64::Rax);
                                em.add_ri32(Reg64::Rdx, 1);
                                em.store16(Reg64::R15, it4 * 2, Reg64::Rdx);
                            }
                            if dest != 0 {
                                em.shl_ri32(Reg64::Rax, 4);
                                em.load32(Reg64::Rcx, Reg64::Rbx, OFF_DATA_MASK);
                                em.and_rr32(Reg64::Rax, Reg64::Rcx);
                                em.movups_load(0, Reg64::R12, is * 16);
                                if dest == 0xF {
                                    em.movups_store_indexed(Reg64::R14, Reg64::Rax, 0);
                                } else {
                                    em.add_rr64(Reg64::Rax, Reg64::R14);
                                    emit_store_vf_masked(em, Reg64::Rax, 0, 0, dest);
                                }
                            }
                        }
                        0x36 => {
                            // LQD ft, (--is)
                            let is4 = is & 15;
                            em.load16_zx(Reg64::Rax, Reg64::R15, is4 * 2);
                            em.sub_ri32(Reg64::Rax, 1);
                            em.and_ri32(Reg64::Rax, 0xFFFF);
                            if is4 != 0 {
                                em.store16(Reg64::R15, is4 * 2, Reg64::Rax);
                            }
                            if it != 0 && dest != 0 {
                                em.shl_ri32(Reg64::Rax, 4);
                                em.load32(Reg64::Rcx, Reg64::Rbx, OFF_DATA_MASK);
                                em.and_rr32(Reg64::Rax, Reg64::Rcx);
                                em.movups_load_indexed(0, Reg64::R14, Reg64::Rax);
                                emit_store_vf_masked(em, Reg64::R12, it * 16, 0, dest);
                            }
                        }
                        0x37 => {
                            // SQD fs, (--it)
                            let it4 = it & 15;
                            em.load16_zx(Reg64::Rax, Reg64::R15, it4 * 2);
                            em.sub_ri32(Reg64::Rax, 1);
                            em.and_ri32(Reg64::Rax, 0xFFFF);
                            if it4 != 0 {
                                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
                            }
                            if dest != 0 {
                                em.shl_ri32(Reg64::Rax, 4);
                                em.load32(Reg64::Rcx, Reg64::Rbx, OFF_DATA_MASK);
                                em.and_rr32(Reg64::Rax, Reg64::Rcx);
                                em.movups_load(0, Reg64::R12, is * 16);
                                if dest == 0xF {
                                    em.movups_store_indexed(Reg64::R14, Reg64::Rax, 0);
                                } else {
                                    em.add_rr64(Reg64::Rax, Reg64::R14);
                                    emit_store_vf_masked(em, Reg64::Rax, 0, 0, dest);
                                }
                            }
                        }
                        0x38 => {
                            // DIV Q, fs[fsf], ft[ftf] (7-cycle pipeline!)
                            let fsf = ((lower >> 21) & 3) as i32;
                            let ftf = ((lower >> 23) & 3) as i32;
                            em.movss_load(0, Reg64::R12, is * 16 + fsf * 4);
                            em.movss_load(1, Reg64::R12, it * 16 + ftf * 4);
                            em.xorps_rr(2, 2);
                            em.ucomiss_rr(1, 2);
                            let zero_den = em.jcc_rel32(Jcc::E);
                            em.divss_rr(0, 1);
                            em.movss_store(Reg64::Rbx, OFF_Q_PENDING, 0);
                            let done_div = em.jmp_rel32();
                            em.patch_here(zero_den);
                            // den == 0: +/- f32::MAX according to numerator sign bit
                            em.movd_r32_xmm(Reg64::Rax, 0);
                            em.and_ri32(Reg64::Rax, 0x8000_0000);
                            em.mov_ri32(Reg64::Rcx, f32::MAX.to_bits());
                            em.or_rr32(Reg64::Rax, Reg64::Rcx);
                            em.store32(Reg64::Rbx, OFF_Q_PENDING, Reg64::Rax);
                            em.patch_here(done_div);
                            em.store32_imm(Reg64::Rbx, OFF_Q_DELAY, 7);
                        }
                        0x39 => {
                            // SQRT Q, ft[ftf] (7-cycle pipeline)
                            let ftf = ((lower >> 23) & 3) as i32;
                            em.movss_load(0, Reg64::R12, it * 16 + ftf * 4);
                            emit_const_broadcast(em, 1, 0x7FFF_FFFF);
                            em.andps_rr(0, 1);
                            em.sqrtss_rr(0, 0);
                            em.movss_store(Reg64::Rbx, OFF_Q_PENDING, 0);
                            em.store32_imm(Reg64::Rbx, OFF_Q_DELAY, 7);
                        }
                        0x3A => {
                            // RSQRT Q, fs[fsf], ft[ftf] (13-cycle pipeline)
                            let fsf = ((lower >> 21) & 3) as i32;
                            let ftf = ((lower >> 23) & 3) as i32;
                            em.movss_load(0, Reg64::R12, is * 16 + fsf * 4);
                            em.movss_load(1, Reg64::R12, it * 16 + ftf * 4);
                            emit_const_broadcast(em, 2, 0x7FFF_FFFF);
                            em.andps_rr(1, 2);
                            em.sqrtss_rr(1, 1);
                            em.xorps_rr(2, 2);
                            em.ucomiss_rr(1, 2);
                            let zero_den = em.jcc_rel32(Jcc::E);
                            em.divss_rr(0, 1);
                            em.movss_store(Reg64::Rbx, OFF_Q_PENDING, 0);
                            let done_rsqrt = em.jmp_rel32();
                            em.patch_here(zero_den);
                            em.store32_imm(Reg64::Rbx, OFF_Q_PENDING, f32::MAX.to_bits());
                            em.patch_here(done_rsqrt);
                            em.store32_imm(Reg64::Rbx, OFF_Q_DELAY, 13);
                        }
                        0x3B => {
                            // WAITQ
                            em.load32(Reg64::Rax, Reg64::Rbx, OFF_Q_DELAY);
                            em.test_rr64(Reg64::Rax, Reg64::Rax);
                            let done = em.jcc_rel32(Jcc::E);
                            em.store32_imm(Reg64::Rbx, OFF_Q_DELAY, 0);
                            em.load32(Reg64::Rax, Reg64::Rbx, OFF_Q_PENDING);
                            em.store32(Reg64::Rbx, OFF_Q_VAL, Reg64::Rax);
                            em.patch_here(done);
                        }
                        0x3C => {
                            // MTIR it, fs[fsf]
                            let it4 = it & 15;
                            if it4 != 0 {
                                let fsf = ((lower >> 21) & 3) as i32;
                                em.load16_zx(Reg64::Rax, Reg64::R12, is * 16 + fsf * 4);
                                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
                            }
                        }
                        0x3D => {
                            // MFIR ft, is (sign-extended 16-bit int into masked lanes)
                            if it != 0 && dest != 0 {
                                em.load16_sx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                                em.movd_xmm_r32(0, Reg64::Rax);
                                em.shufps_rri(0, 0, 0x00);
                                emit_store_vf_masked(em, Reg64::R12, it * 16, 0, dest);
                            }
                        }
                        0x3E => {
                            // ILWR it, (is).lane
                            let it4 = it & 15;
                            if it4 != 0 {
                                let lane_off = dest_to_lane_off(dest);
                                emit_vu_data_addr(em, is, 0);
                                em.add_rr64(Reg64::Rax, Reg64::R14);
                                em.load16_zx(Reg64::Rcx, Reg64::Rax, lane_off);
                                em.store16(Reg64::R15, it4 * 2, Reg64::Rcx);
                            }
                        }
                        0x3F => {
                            // ISWR it, (is).lane
                            let lane_off = dest_to_lane_off(dest);
                            emit_vu_data_addr(em, is, 0);
                            em.add_rr64(Reg64::Rax, Reg64::R14);
                            em.load16_zx(Reg64::Rcx, Reg64::R15, (it & 15) * 2);
                            em.store32(Reg64::Rax, lane_off, Reg64::Rcx);
                        }
                        0x64 => {
                            // MFP ft
                            if it != 0 && dest != 0 {
                                emit_load_scalar_broadcast(em, 0, OFF_P_VAL);
                                emit_store_vf_masked(em, Reg64::R12, it * 16, 0, dest);
                            }
                        }
                        0x68 => {
                            // XTOP it
                            let it4 = it & 15;
                            if it4 != 0 {
                                em.load32(Reg64::Rax, Reg64::Rbx, OFF_XTOP);
                                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
                            }
                        }
                        0x69 => {
                            // XITOP it
                            let it4 = it & 15;
                            if it4 != 0 {
                                em.load32(Reg64::Rax, Reg64::Rbx, OFF_XITOP);
                                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
                            }
                        }
                        0x6C => {
                            // XGKICK is -> direct helper call `vu_jit_xgkick(ctx, vi[is])`!
                            em.load16_zx(Reg64::Rsi, Reg64::R15, (is & 15) * 2);
                            em.mov_rr64(Reg64::Rdi, Reg64::Rbx);
                            em.load64(Reg64::Rax, Reg64::Rbx, OFF_XGKICK_FN);
                            em.call_r64(Reg64::Rax);
                        }
                        0x7B => {
                            // WAITP
                            em.load32(Reg64::Rax, Reg64::Rbx, OFF_P_DELAY);
                            em.test_rr64(Reg64::Rax, Reg64::Rax);
                            let done = em.jcc_rel32(Jcc::E);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 0);
                            em.load32(Reg64::Rax, Reg64::Rbx, OFF_P_PENDING);
                            em.store32(Reg64::Rbx, OFF_P_VAL, Reg64::Rax);
                            em.patch_here(done);
                        }
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
        _ => return false,
    }
    true
}

#[inline]
fn dest_to_lane_off(dest: u8) -> i32 {
    match dest {
        8 => 0,
        4 => 4,
        2 => 8,
        _ => 12,
    }
}
