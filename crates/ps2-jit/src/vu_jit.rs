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
const OFF_BLOCK_PTRS: i32 = 152;
const OFF_R_REG: i32 = 160;
const OFF_MAC_FLAGS: i32 = 164;
const OFF_STATUS_FLAGS: i32 = 168;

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
    block_ptrs: *const usize,
    r_reg: u32,
    mac_flags: u32,
    status_flags: u32,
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

#[derive(Clone, Copy, Default)]
struct VuPipeSteps {
    q: u8,
    clip: u8,
}

#[derive(Debug, Clone, Copy)]
struct CompiledVuBlock {
    code_offset: usize,
    body_offset: usize,
}

/// Native x86_64/SSE2 block JIT compiler for PS2 VU1 VLIW microprograms.
pub struct Vu1NativeJit {
    code_cache: ExecCodeCache,
    blocks: Box<[Option<CompiledVuBlock>; VU_BLOCK_SLOTS]>,
    block_body_ptrs: Box<[usize; VU_BLOCK_SLOTS]>,
    cached_code_gen: u64,
    code_has_q_ops: bool,
    code_has_p_ops: bool,
    code_has_clip_ops: bool,
    code_has_fs_readers: bool,
    code_has_fm_readers: bool,
    indirect_fm_live: bool,
    fm_live_at_entry: Box<[bool; VU_BLOCK_SLOTS]>,
    q_live_pc: Box<[bool; VU_BLOCK_SLOTS]>,
    p_live_pc: Box<[bool; VU_BLOCK_SLOTS]>,
    clip_live_pc: Box<[bool; VU_BLOCK_SLOTS]>,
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
        vu.mac_flags = ctx.mac_flags as u16;
        vu.status_flags = ctx.status_flags as u16;
        vu.exec_upper(upper);
        vu.vf[0] = [0.0, 0.0, 0.0, 1.0];
        ctx.clip_flags = vu.clip_flags;
        ctx.clip_pipe = vu.clip_pipe;
        ctx.mac_flags = vu.mac_flags as u32;
        ctx.status_flags = vu.status_flags as u32;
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
        vu.r_reg = ctx.r_reg;
        vu.mac_flags = ctx.mac_flags as u16;
        vu.status_flags = ctx.status_flags as u16;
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
        ctx.r_reg = vu.r_reg;
        ctx.mac_flags = vu.mac_flags as u32;
        ctx.status_flags = vu.status_flags as u32;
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
            block_body_ptrs: Box::new([0usize; VU_BLOCK_SLOTS]),
            cached_code_gen: u64::MAX,
            code_has_q_ops: true,
            code_has_p_ops: false,
            code_has_clip_ops: false,
            code_has_fs_readers: false,
            code_has_fm_readers: false,
            indirect_fm_live: false,
            fm_live_at_entry: Box::new([false; VU_BLOCK_SLOTS]),
            q_live_pc: Box::new([false; VU_BLOCK_SLOTS]),
            p_live_pc: Box::new([false; VU_BLOCK_SLOTS]),
            clip_live_pc: Box::new([false; VU_BLOCK_SLOTS]),
            stats: VuJitStats::default(),
        })
    }

    pub fn clear(&mut self) {
        self.blocks.fill(None);
        self.block_body_ptrs.fill(0);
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
        self.block_body_ptrs.fill(0);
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

        // Per-PC bounded forward propagation for Q (<=14 cyc), P (<=30 cyc), and CLIP (4 cyc)
        // pipes so microprograms/loops without active pipes emit ZERO per-VLIW pipe-tick code!
        self.q_live_pc.fill(false);
        self.p_live_pc.fill(false);
        self.clip_live_pc.fill(false);
        if has_q || has_p || has_clip {
            let n_insns = (code.len() / 8).min(VU_BLOCK_SLOTS);
            let code_mask = n_insns.saturating_sub(1);
            let mut q_rem = [0u8; VU_BLOCK_SLOTS];
            let mut p_rem = [0u8; VU_BLOCK_SLOTS];
            let mut c_rem = [0u8; VU_BLOCK_SLOTS];
            let mut e_bit = [false; VU_BLOCK_SLOTS];
            let mut waitq = [false; VU_BLOCK_SLOTS];
            let mut waitp = [false; VU_BLOCK_SLOTS];
            let mut branch_succ = [(u16::MAX, u16::MAX, false); VU_BLOCK_SLOTS];
            let mut is_ind_tgt = [false; VU_BLOCK_SLOTS];
            is_ind_tgt[0] = true;

            for p in 0..n_insns {
                let off = p * 8;
                let lo =
                    u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
                let up = u32::from_le_bytes([
                    code[off + 4],
                    code[off + 5],
                    code[off + 6],
                    code[off + 7],
                ]);
                let i_bit = (up & (1 << 31)) != 0;
                e_bit[p] = (up & (1 << 30)) != 0;
                if e_bit[p] {
                    is_ind_tgt[(p + 2) & code_mask] = true;
                }
                let up_op6 = up & 0x3F;
                if up_op6 >= 0x3C && ((((up >> 6) & 0x1F) << 2) | (up_op6 & 3)) == 0x1F {
                    // CLIPw.xyz writes stage 3 -> needs 4 ticks starting on the NEXT instruction
                    c_rem[(p + 1) & code_mask] = 4;
                }
                if !i_bit {
                    let top = (lo >> 25) & 0x7F;
                    if is_lower_branch(lo) {
                        let imm11 = (((lo & 0x7FF) as i16) << 5) >> 5;
                        let tgt =
                            (p.wrapping_add(1).wrapping_add(imm11 as usize) & code_mask) as u16;
                        let fall = ((p + 2) & code_mask) as u16;
                        is_ind_tgt[tgt as usize] = true;
                        if matches!(top, 0x21 | 0x25) {
                            is_ind_tgt[fall as usize] = true;
                        }
                        branch_succ[p] = match top {
                            0x20 | 0x21 => (tgt, u16::MAX, false),
                            0x24 | 0x25 => (u16::MAX, u16::MAX, true),
                            _ => (tgt, fall, false),
                        };
                    } else if top == 0x40 {
                        let op6 = lo & 0x3F;
                        if (0x3C..=0x3F).contains(&op6) {
                            let sub = (((lo >> 6) & 0x1F) << 2) | (op6 & 3);
                            match sub {
                                0x38..=0x3A => q_rem[(p + 1) & code_mask] = 14,
                                0x3B => waitq[p] = true,
                                0x70..=0x7E => p_rem[(p + 1) & code_mask] = 30,
                                0x7F => waitp[p] = true,
                                _ => {}
                            }
                        }
                    }
                }
            }
            let propagate = |rem: &mut [u8; VU_BLOCK_SLOTS],
                             wait_arr: Option<&[bool; VU_BLOCK_SLOTS]>,
                             live_out: &mut [bool; VU_BLOCK_SLOTS]| {
                for _ in 0..64 {
                    let mut changed = false;
                    for p in 0..n_insns {
                        let r = rem[p];
                        if r == 0 {
                            continue;
                        }
                        live_out[p] = true;
                        if wait_arr.is_some_and(|w| w[p]) || r <= 1 || e_bit[p] {
                            continue;
                        }
                        let nr = r - 1;
                        let next1 = (p + 1) & code_mask;
                        if branch_succ[p].2 {
                            // Indirect JR/JALR: delay slot runs, then any indirect target
                            if nr > rem[next1] {
                                rem[next1] = nr;
                                changed = true;
                            }
                            if nr > 1 {
                                let nr2 = nr - 1;
                                for t in 0..n_insns {
                                    if is_ind_tgt[t] && nr2 > rem[t] {
                                        rem[t] = nr2;
                                        changed = true;
                                    }
                                }
                            }
                        } else if branch_succ[p].0 != u16::MAX {
                            if nr > rem[next1] {
                                rem[next1] = nr;
                                changed = true;
                            }
                            if nr > 1 {
                                let nr2 = nr - 1;
                                let (t0, t1, _) = branch_succ[p];
                                if nr2 > rem[t0 as usize] {
                                    rem[t0 as usize] = nr2;
                                    changed = true;
                                }
                                if t1 != u16::MAX && nr2 > rem[t1 as usize] {
                                    rem[t1 as usize] = nr2;
                                    changed = true;
                                }
                            }
                        } else if nr > rem[next1] {
                            rem[next1] = nr;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            };
            if has_q {
                propagate(&mut q_rem, Some(&waitq), &mut self.q_live_pc);
            }
            if has_p {
                propagate(&mut p_rem, Some(&waitp), &mut self.p_live_pc);
            }
            if has_clip {
                propagate(&mut c_rem, None, &mut self.clip_live_pc);
            }
        }

        // Compute exact per-PC backwards MAC-flag liveness so non-FM vertex loops never
        // bail to `vu_jit_slow_upper` just because an unrelated microprogram uses `FMAND`!
        self.fm_live_at_entry.fill(false);
        self.indirect_fm_live = false;
        if has_fm_reader {
            let n_insns = (code.len() / 8).min(VU_BLOCK_SLOTS);
            let code_mask = n_insns.saturating_sub(1);
            let mut reads_fm = [false; VU_BLOCK_SLOTS];
            let mut writes_mac = [false; VU_BLOCK_SLOTS];
            let mut e_bit = [false; VU_BLOCK_SLOTS];
            let mut is_indirect_target = [false; VU_BLOCK_SLOTS];
            let mut branch_succ = [(u16::MAX, u16::MAX, false); VU_BLOCK_SLOTS];
            is_indirect_target[0] = true;
            for p in 0..n_insns {
                let off = p * 8;
                let lo =
                    u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
                let up = u32::from_le_bytes([
                    code[off + 4],
                    code[off + 5],
                    code[off + 6],
                    code[off + 7],
                ]);
                let i_bit = (up & (1 << 31)) != 0;
                reads_fm[p] = !i_bit && matches!((lo >> 25) & 0x7F, 0x18 | 0x1A | 0x1B);
                writes_mac[p] = upper_writes_mac(up);
                e_bit[p] = (up & (1 << 30)) != 0;
                if e_bit[p] {
                    is_indirect_target[(p + 2) & code_mask] = true;
                }
                if !i_bit && is_lower_branch(lo) {
                    let top = (lo >> 25) & 0x7F;
                    let imm11 = (((lo & 0x7FF) as i16) << 5) >> 5;
                    let tgt = (p.wrapping_add(1).wrapping_add(imm11 as usize) & code_mask) as u16;
                    let fall = ((p + 2) & code_mask) as u16;
                    is_indirect_target[tgt as usize] = true;
                    if matches!(top, 0x21 | 0x25) {
                        is_indirect_target[fall as usize] = true;
                    }
                    branch_succ[p] = match top {
                        0x20 | 0x21 => (tgt, u16::MAX, false),
                        0x24 | 0x25 => (u16::MAX, u16::MAX, true), // indirect JR/JALR
                        _ => (tgt, fall, false),
                    };
                }
            }
            for p in 0..n_insns {
                if reads_fm[p] {
                    self.fm_live_at_entry[p] = true;
                }
            }
            for _ in 0..64 {
                let mut changed = false;
                for p in (0..n_insns).rev() {
                    if self.fm_live_at_entry[p] || writes_mac[p] {
                        continue;
                    }
                    let next1 = (p + 1) & code_mask;
                    let live_out = if e_bit[p] || branch_succ[p].2 {
                        reads_fm[next1]
                    } else if branch_succ[p].0 != u16::MAX {
                        let (t0, t1, _) = branch_succ[p];
                        let post_delay = self.fm_live_at_entry[t0 as usize]
                            || (t1 != u16::MAX && self.fm_live_at_entry[t1 as usize]);
                        reads_fm[next1] || (!writes_mac[next1] && post_delay)
                    } else {
                        self.fm_live_at_entry[next1]
                    };
                    if live_out {
                        self.fm_live_at_entry[p] = true;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            self.indirect_fm_live =
                (0..n_insns).any(|p| is_indirect_target[p] && self.fm_live_at_entry[p]);
            if self.indirect_fm_live {
                for _ in 0..64 {
                    let mut changed = false;
                    for p in (0..n_insns).rev() {
                        if self.fm_live_at_entry[p] || writes_mac[p] {
                            continue;
                        }
                        let next1 = (p + 1) & code_mask;
                        let live_out = if e_bit[p] {
                            reads_fm[next1]
                        } else if branch_succ[p].2 {
                            reads_fm[next1] || !writes_mac[next1]
                        } else if branch_succ[p].0 != u16::MAX {
                            let (t0, t1, _) = branch_succ[p];
                            let post_delay = self.fm_live_at_entry[t0 as usize]
                                || (t1 != u16::MAX && self.fm_live_at_entry[t1 as usize]);
                            reads_fm[next1] || (!writes_mac[next1] && post_delay)
                        } else {
                            self.fm_live_at_entry[next1]
                        };
                        if live_out {
                            self.fm_live_at_entry[p] = true;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
        }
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
            block_ptrs: self.block_body_ptrs.as_ptr(),
            r_reg: vu.r_reg,
            mac_flags: vu.mac_flags as u32,
            status_flags: vu.status_flags as u32,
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
                        self.block_body_ptrs.fill(0);
                        self.code_cache.reset();
                        let Some(recompiled) = self.compile_block(code_mem, pc, code_mask) else {
                            vu.running = false;
                            return false;
                        };
                        recompiled
                    }
                };
                self.blocks[slot] = Some(compiled);
                self.block_body_ptrs[slot] = self.code_cache.exec_addr(compiled.body_offset);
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
        vu.r_reg = ctx.r_reg;
        vu.mac_flags = ctx.mac_flags as u16;
        vu.status_flags = ctx.status_flags as u16;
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
        em.load64(Reg64::R14, Reg64::Rbx, OFF_DATA_PTR);
        em.load64(Reg64::R15, Reg64::Rbx, OFF_VI_PTR);
        // Pin VU1 `ACC` permanently in `xmm7` across chained blocks to eliminate
        // 15-cycle partial store-to-load forwarding stalls on every 4×4 matrix transform!
        emit_load_acc(&mut em);
        // R13 preserves the count across chained blocks and System V helper calls.
        em.load32(Reg64::R13, Reg64::Rbx, OFF_EXECUTED_INSNS);

        let loop_top_pos = em.pos();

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
                // Non-sticky MAC flags: exact per-PC liveness at block exit successors!
                let mut live = if block_ends_stop || !self.code_has_fm_readers {
                    false
                } else if block_ends_branch && block_len >= 2 {
                    let (bpc, blo, _) = block_insns[block_len - 2];
                    let top = (blo >> 25) & 0x7F;
                    match top {
                        0x24 | 0x25 => self.indirect_fm_live, // indirect JR/JALR
                        0x20 | 0x21 => {
                            let imm11 = (((blo & 0x7FF) as i16) << 5) >> 5;
                            let tgt = bpc.wrapping_add(1).wrapping_add(imm11 as u16) & code_mask;
                            self.fm_live_at_entry[tgt as usize]
                        }
                        _ => {
                            let imm11 = (((blo & 0x7FF) as i16) << 5) >> 5;
                            let tgt = bpc.wrapping_add(1).wrapping_add(imm11 as u16) & code_mask;
                            let fall = bpc.wrapping_add(2) & code_mask;
                            self.fm_live_at_entry[tgt as usize]
                                || self.fm_live_at_entry[fall as usize]
                        }
                    }
                } else if block_len > 0 {
                    let next_pc = block_insns[block_len - 1].0.wrapping_add(1) & code_mask;
                    self.fm_live_at_entry[next_pc as usize]
                } else {
                    false
                };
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

        // Advance delayed results before they can be observed or replaced, and
        // at block exits so directly chained blocks see the correct pipe state.
        let mut pipe_steps = [VuPipeSteps::default(); MAX_BLOCK_VLIW + 2];
        let mut pipe_tail = VuPipeSteps::default();
        for (i, &(pc, lower, upper)) in block_insns[..block_len].iter().enumerate() {
            pipe_tail.q += u8::from(self.q_live_pc[pc as usize]);
            pipe_tail.clip += u8::from(self.clip_live_pc[pc as usize]);

            let upper_op = upper & 0x3F;
            let upper_sub = (((upper >> 6) & 0x1F) << 2) | (upper_op & 3);
            let upper_fn = if upper_op >= 0x3C {
                upper_sub
            } else {
                upper_op
            };
            let reads_q = matches!(upper_fn, 0x1C | 0x20 | 0x21 | 0x24 | 0x25);
            let has_lower = upper >> 31 == 0;
            let lower_op = (lower >> 25) & 0x7F;
            let lower_fn = lower & 0x3F;
            let lower_sub = (((lower >> 6) & 0x1F) << 2) | (lower_fn & 3);
            let updates_q = has_lower
                && lower_op == 0x40
                && lower_fn >= 0x3C
                && matches!(lower_sub, 0x38..=0x3B);
            if reads_q || updates_q {
                pipe_steps[i].q = std::mem::take(&mut pipe_tail.q);
            }

            let writes_clip = upper_op >= 0x3C && upper_sub == 0x1F;
            let reads_or_sets_clip = has_lower && matches!(lower_op, 0x10..=0x13 | 0x1C);
            if writes_clip || reads_or_sets_clip {
                pipe_steps[i].clip = std::mem::take(&mut pipe_tail.clip);
            }
        }

        let mut pc = start_pc;
        let mut count = 0u32;
        let mut ended_with_stop = false;
        let mut ended_with_branch = false;
        let mut self_loop_target = false;

        // Predict whether this block ends with a self-loop back to `start_pc` so we can pin
        // up to 8 hot VFs across loop iterations (min_uses=2) while avoiding setup/teardown
        // overhead on short non-loop blocks (min_uses=4).
        let is_self_loop_block = if block_ends_branch && block_len >= 2 {
            let (b_pc, b_lo, b_up) = block_insns[block_len - 2];
            let (_, d_lo, d_up) = block_insns[block_len - 1];
            let b_e_bit = (b_up & (1 << 30)) != 0;
            let d_e_bit = (d_up & (1 << 30)) != 0;
            let d_i_bit = (d_up & (1 << 31)) != 0;
            let d_is_branch = !d_i_bit && is_lower_branch(d_lo);
            let b_top = (b_lo >> 25) & 0x7F;
            let imm11 = (((b_lo & 0x7FF) as i16) << 5) >> 5;
            let tgt = b_pc.wrapping_add(1).wrapping_add(imm11 as u16) & code_mask;
            !b_e_bit && !d_e_bit && !d_is_branch && !matches!(b_top, 0x24 | 0x25) && tgt == start_pc
        } else {
            false
        };

        // Static per-block hot-VF register pinning into `XMM8..XMM15` (8 full 128-bit SSE regs!).
        // Loaded ONCE at block entry (`loop_top_pos`) and flushed ONCE on block exit; self-loops
        // jump directly to `self_loop_inner_pos` keeping all 8 hot VFs live across iterations!
        let pins = VfPinMap::analyze(&block_insns[..block_len], is_self_loop_block);
        pins.emit_load_all(&mut em);
        let self_loop_inner_pos = em.pos();

        let mut i = 0usize;
        while i < block_len {
            let (ipc, lower, upper) = block_insns[i];
            let e_bit = (upper & (1 << 30)) != 0;
            let next_seq = ipc.wrapping_add(1) & code_mask;

            if block_ends_branch && i + 2 == block_len {
                let tp = self.p_live_pc[ipc as usize];
                let (branch_target_opt, _) = self.emit_vliw_with_branch(
                    &mut em,
                    &pins,
                    upper,
                    lower,
                    ipc,
                    code_mask,
                    tp,
                    pipe_steps[i],
                    need_mac[i],
                );
                count += 1;

                let (d_pc, d_lower, d_upper) = block_insns[i + 1];
                let d_next_seq = d_pc.wrapping_add(1) & code_mask;
                let d_i_bit = (d_upper & (1 << 31)) != 0;
                let d_is_branch = !d_i_bit && is_lower_branch(d_lower);
                self.emit_single_vliw(
                    &mut em,
                    &pins,
                    d_upper,
                    d_lower,
                    d_next_seq,
                    self.p_live_pc[d_pc as usize],
                    pipe_steps[i + 1],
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

            self.emit_single_vliw(
                &mut em,
                &pins,
                upper,
                lower,
                next_seq,
                self.p_live_pc[ipc as usize],
                pipe_steps[i],
                need_mac[i],
            );
            count += 1;
            pc = next_seq;
            i += 1;

            if !block_ends_branch && e_bit && i < block_len {
                let (d_pc, d_lower, d_upper) = block_insns[i];
                let d_next_seq = d_pc.wrapping_add(1) & code_mask;
                self.emit_single_vliw(
                    &mut em,
                    &pins,
                    d_upper,
                    d_lower,
                    d_next_seq,
                    self.p_live_pc[d_pc as usize],
                    pipe_steps[i],
                    need_mac[i],
                );
                count += 1;
                pc = d_next_seq;
                ended_with_stop = true;
                break;
            }
        }
        let _ = block_ends_stop;
        emit_advance_vu_pipes(&mut em, pipe_tail, false);

        // Account executed VLIW instructions for this block iteration
        em.add_ri32(Reg64::R13, count as i32);

        if ended_with_stop {
            em.store32_imm(Reg64::Rbx, OFF_STOPPED, 1);
            if !ended_with_branch {
                em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, pc as u32);
            }
            pins.emit_flush_written(&mut em);
        } else if self_loop_target {
            // Tight self-loop chaining inside W^X memory: if `ctx.next_pc == start_pc` and
            // `ctx.executed_insns < ctx.budget`, jump straight back to `self_loop_inner_pos`
            // keeping all 8 pinned VFs in `XMM8..XMM15` with ZERO memory flush/reload!
            em.load32(Reg64::Rax, Reg64::Rbx, OFF_NEXT_PC);
            em.cmp_ri32(Reg64::Rax, start_pc as u32);
            let exit_ne = em.jcc_rel32(Jcc::Ne);
            em.load32(Reg64::Rcx, Reg64::Rbx, OFF_BUDGET);
            em.cmp_rr32(Reg64::R13, Reg64::Rcx);
            em.jcc_to(Jcc::L, self_loop_inner_pos);
            em.patch_here(exit_ne);
            pins.emit_flush_written(&mut em);
            self.stats.self_loops_compiled += 1;
        } else {
            if !ended_with_branch {
                em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, pc as u32);
            }
            pins.emit_flush_written(&mut em);
        }

        if !ended_with_stop {
            // Direct cross-block VU1 dispatch inside W^X code cache:
            em.load32(Reg64::Rcx, Reg64::Rbx, OFF_BUDGET);
            em.cmp_rr32(Reg64::R13, Reg64::Rcx);
            let budget_hit = em.jae_rel32();
            em.load32(Reg64::Rcx, Reg64::Rbx, OFF_NEXT_PC);
            em.and_ri32(Reg64::Rcx, (VU_BLOCK_SLOTS as u32) - 1);
            em.shl_ri64(Reg64::Rcx, 3);
            em.load64(Reg64::Rdx, Reg64::Rbx, OFF_BLOCK_PTRS);
            em.load64_indexed(Reg64::Rax, Reg64::Rdx, Reg64::Rcx);
            em.test_rr64(Reg64::Rax, Reg64::Rax);
            let uncompiled = em.jcc_rel32(Jcc::E);
            em.jmp_r64(Reg64::Rax);
            em.patch_here(budget_hit);
            em.patch_here(uncompiled);
        }

        em.store32(Reg64::Rbx, OFF_EXECUTED_INSNS, Reg64::R13);
        emit_store_acc(&mut em);
        em.pop(Reg64::R15);
        em.pop(Reg64::R14);
        em.pop(Reg64::R13);
        em.pop(Reg64::R12);
        em.pop(Reg64::Rbx);
        em.ret();

        let code_offset = self.code_cache.write_block(em.bytes())?;
        self.code_cache.register_perf_symbol(
            code_offset,
            em.bytes().len(),
            &format!("vu1_jit::0x{start_pc:04X}"),
        );
        self.stats.programs_compiled += 1;
        self.stats.code_bytes = self.code_cache.used_bytes();
        self.stats.native_vliw_insns += count as u64;

        Some(CompiledVuBlock {
            code_offset,
            body_offset: code_offset + loop_top_pos,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_single_vliw(
        &mut self,
        em: &mut X86Emitter,
        pins: &VfPinMap,
        upper: u32,
        lower: u32,
        next_seq: u16,
        tick_p: bool,
        pipe_steps: VuPipeSteps,
        needs_mac: bool,
    ) {
        emit_advance_vu_pipes(em, pipe_steps, tick_p);

        let i_bit = (upper & (1 << 31)) != 0;
        let (u_dst, u_mask) = upper_write_vf(upper);

        if i_bit {
            self.emit_upper_or_slow(em, pins, upper, needs_mac);
            em.store32_imm(Reg64::Rbx, OFF_I_REG, lower);
            return;
        }

        // Real PS2 VU hardware: `WAITQ` (0x3B) and `WAITP` (0x7B) stall BEFORE the paired Upper
        // instruction executes, committing pending `Q`/`P` before `MULq`/`ADDq`/etc. reads it!
        if ((lower >> 25) & 0x7F) == 0x40 {
            let lo_op6 = lower & 0x3F;
            if (0x3C..=0x3F).contains(&lo_op6) {
                let lo_sub = (((lower >> 6) & 0x1F) << 2) | (lo_op6 & 3);
                if lo_sub == 0x3B {
                    em.load32(Reg64::Rax, Reg64::Rbx, OFF_Q_DELAY);
                    em.test_rr64(Reg64::Rax, Reg64::Rax);
                    let done = em.jcc_rel32(Jcc::E);
                    em.store32_imm(Reg64::Rbx, OFF_Q_DELAY, 0);
                    em.load32(Reg64::Rax, Reg64::Rbx, OFF_Q_PENDING);
                    em.store32(Reg64::Rbx, OFF_Q_VAL, Reg64::Rax);
                    em.patch_here(done);
                } else if lo_sub == 0x7B {
                    em.load32(Reg64::Rax, Reg64::Rbx, OFF_P_DELAY);
                    em.test_rr64(Reg64::Rax, Reg64::Rax);
                    let done = em.jcc_rel32(Jcc::E);
                    em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 0);
                    em.load32(Reg64::Rax, Reg64::Rbx, OFF_P_PENDING);
                    em.store32(Reg64::Rbx, OFF_P_VAL, Reg64::Rax);
                    em.patch_here(done);
                }
            }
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
            // NOTE: XMM7 holds pinned VU1 ACC and XMM8..XMM15 hold pinned VFs — use XMM5/XMM6!
            let vf_i = u_dst as i32;
            pins.emit_load(em, 6, vf_i);
            em.movups_store(Reg64::Rbx, OFF_SCRATCH_VF, 6);
            self.emit_upper_or_slow(em, pins, upper, needs_mac);
            pins.emit_load(em, 5, vf_i);
            em.movups_load(6, Reg64::Rbx, OFF_SCRATCH_VF);
            pins.emit_store(em, vf_i, 6, 0xF);
            em.movups_store(Reg64::Rbx, OFF_SCRATCH_VF, 5);
            self.emit_lower_non_branch_or_slow(em, pins, lower, next_seq);
            em.movups_load(5, Reg64::Rbx, OFF_SCRATCH_VF);
            let keep_upper = u_mask & !lo_write_mask;
            if keep_upper != 0 {
                pins.emit_store(em, vf_i, 5, keep_upper);
            }
        } else {
            self.emit_upper_or_slow(em, pins, upper, needs_mac);
            self.emit_lower_non_branch_or_slow(em, pins, lower, next_seq);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vliw_with_branch(
        &mut self,
        em: &mut X86Emitter,
        pins: &VfPinMap,
        upper: u32,
        lower: u32,
        pc: u16,
        code_mask: u16,
        tick_p: bool,
        pipe_steps: VuPipeSteps,
        needs_mac: bool,
    ) -> (Option<u16>, bool) {
        emit_advance_vu_pipes(em, pipe_steps, tick_p);
        // Branches never read or write VF registers -> zero VF hazard with Upper!
        self.emit_upper_or_slow(em, pins, upper, needs_mac);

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

    fn emit_upper_or_slow(
        &mut self,
        em: &mut X86Emitter,
        pins: &VfPinMap,
        upper: u32,
        needs_mac: bool,
    ) {
        if !needs_mac && emit_vu_upper_native(em, pins, upper) {
            return;
        }
        // Fallback: spill live `ACC` (`xmm7`) + written pinned VFs, call helper, reload all
        self.stats.slow_upper_calls += 1;
        emit_store_acc(em);
        pins.emit_flush_written(em);
        em.mov_rr64(Reg64::Rdi, Reg64::Rbx);
        em.mov_ri32(Reg64::Rsi, upper);
        em.load64(Reg64::Rax, Reg64::Rbx, OFF_SLOW_UPPER);
        em.call_r64(Reg64::Rax);
        emit_load_acc(em);
        pins.emit_load_all(em);
    }

    fn emit_lower_non_branch_or_slow(
        &mut self,
        em: &mut X86Emitter,
        pins: &VfPinMap,
        lower: u32,
        next_seq: u16,
    ) {
        if emit_vu_lower_native(em, pins, lower) {
            return;
        }
        // Fallback: spill live `ACC` (`xmm7`) + written pinned VFs, call helper, reload all
        self.stats.slow_lower_calls += 1;
        emit_store_acc(em);
        pins.emit_flush_written(em);
        em.mov_rr64(Reg64::Rdi, Reg64::Rbx);
        em.mov_ri32(Reg64::Rsi, lower);
        em.mov_ri32(Reg64::Rdx, next_seq as u32);
        em.load64(Reg64::Rax, Reg64::Rbx, OFF_SLOW_LOWER);
        em.call_r64(Reg64::Rax);
        emit_load_acc(em);
        pins.emit_load_all(em);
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

fn emit_advance_vu_pipes(em: &mut X86Emitter, steps: VuPipeSteps, tick_p: bool) {
    if steps.q != 0 {
        emit_advance_scalar_pipe(em, OFF_Q_DELAY, OFF_Q_PENDING, OFF_Q_VAL, steps.q);
    }
    if tick_p {
        emit_advance_scalar_pipe(em, OFF_P_DELAY, OFF_P_PENDING, OFF_P_VAL, 1);
    }
    emit_advance_clip_pipe(em, steps.clip);
}

fn emit_advance_scalar_pipe(
    em: &mut X86Emitter,
    off_delay: i32,
    off_pending: i32,
    off_val: i32,
    steps: u8,
) {
    em.load32(Reg64::Rax, Reg64::Rbx, off_delay);
    em.test_rr64(Reg64::Rax, Reg64::Rax);
    let idle = em.jcc_rel32(Jcc::E);
    em.sub_ri32(Reg64::Rax, u32::from(steps));
    if steps == 1 {
        em.store32(Reg64::Rbx, off_delay, Reg64::Rax);
        let still_pending = em.jcc_rel32(Jcc::Ne);
        em.load32(Reg64::Rax, Reg64::Rbx, off_pending);
        em.store32(Reg64::Rbx, off_val, Reg64::Rax);
        em.patch_here(still_pending);
    } else {
        let still_pending = em.jcc_rel32(Jcc::G);
        em.store32_imm(Reg64::Rbx, off_delay, 0);
        em.load32(Reg64::Rcx, Reg64::Rbx, off_pending);
        em.store32(Reg64::Rbx, off_val, Reg64::Rcx);
        let done = em.jmp_rel32();
        em.patch_here(still_pending);
        em.store32(Reg64::Rbx, off_delay, Reg64::Rax);
        em.patch_here(done);
    }
    em.patch_here(idle);
}

fn emit_load_acc(em: &mut X86Emitter) {
    em.load64(Reg64::Rax, Reg64::Rbx, OFF_ACC_PTR);
    em.movups_load(7, Reg64::Rax, 0);
}

fn emit_store_acc(em: &mut X86Emitter) {
    em.load64(Reg64::Rax, Reg64::Rbx, OFF_ACC_PTR);
    em.movups_store(Reg64::Rax, 0, 7);
}

fn emit_advance_clip_pipe(em: &mut X86Emitter, steps: u8) {
    let stages = steps.min(4);
    if stages == 0 {
        return;
    }
    em.load32(Reg64::Rdx, Reg64::Rbx, OFF_CLIP_PIPE);
    em.test_rr64(Reg64::Rdx, Reg64::Rdx);
    let empty = em.jcc_rel32(Jcc::E);
    if stages == 4 {
        em.store32_imm(Reg64::Rbx, OFF_CLIP_PIPE, 0);
    } else {
        em.mov_rr32(Reg64::Rax, Reg64::Rdx);
        em.shr_ri32(Reg64::Rax, stages * 8);
        em.store32(Reg64::Rbx, OFF_CLIP_PIPE, Reg64::Rax);
    }

    let valid = 0x8080_8080 >> (32 - stages * 8);
    em.test_ri32(Reg64::Rdx, valid);
    let no_result_ready = em.jcc_rel32(Jcc::E);
    em.load32(Reg64::Rax, Reg64::Rbx, OFF_CLIP_FLAGS);
    for stage in 0..stages {
        let invalid_stage = if stages > 1 {
            em.test_ri32(Reg64::Rdx, 0x80);
            Some(em.jcc_rel32(Jcc::E))
        } else {
            None
        };
        em.mov_rr32(Reg64::Rcx, Reg64::Rdx);
        em.and_ri32(Reg64::Rcx, 0x3F);
        em.shl_ri32(Reg64::Rax, 6);
        em.or_rr32(Reg64::Rax, Reg64::Rcx);
        if let Some(invalid) = invalid_stage {
            em.patch_here(invalid);
        }
        if stage + 1 != stages {
            em.shr_ri32(Reg64::Rdx, 8);
        }
    }
    em.and_ri32(Reg64::Rax, 0x00FF_FFFF);
    em.store32(Reg64::Rbx, OFF_CLIP_FLAGS, Reg64::Rax);
    em.patch_here(empty);
    em.patch_here(no_result_ready);
}

fn emit_cond_next_pc(em: &mut X86Emitter, cc: Jcc, target: u16, fallthrough: u16) {
    let taken = em.jcc_rel32(cc);
    em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, fallthrough as u32);
    let done = em.jmp_rel32();
    em.patch_here(taken);
    em.store32_imm(Reg64::Rbx, OFF_NEXT_PC, target as u32);
    em.patch_here(done);
}

#[inline]
fn vu_dest_to_blend_imm(dest: u8) -> u8 {
    ((dest & 8) >> 3) | ((dest & 4) >> 1) | ((dest & 2) << 1) | ((dest & 1) << 3)
}

#[inline]
fn host_has_sse41() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Updates VU1's register-pinned `ACC` (`xmm7`) with 4-bit VU `dest` mask (`xyzw`).
fn emit_store_acc_masked(em: &mut X86Emitter, src_xmm: u8, dest: u8) {
    match dest & 0xF {
        0x0 => {}
        0xF => em.movaps_rr(7, src_xmm),
        mask => {
            if host_has_sse41() {
                em.blendps_rri(7, src_xmm, vu_dest_to_blend_imm(mask));
            } else {
                em.load64(Reg64::Rax, Reg64::Rbx, OFF_ACC_PTR);
                em.movups_store(Reg64::Rax, 0, 7);
                emit_store_vf_masked(em, Reg64::Rax, 0, src_xmm, mask);
                em.movups_load(7, Reg64::Rax, 0);
            }
        }
    }
}

/// Emits masked SSE2/SSE4.1 store of `xmm` into `[base + disp]` according to VU 4-bit `dest` (`XYZW` = `8,4,2,1`).
/// Uses SSE4.1 `blendps` + full 16-byte `movups` when available to avoid 15-cycle partial
/// store-to-load forwarding stalls on subsequent 16-byte vector reads!
/// Clobbers `xmm5` when `dest` requires lane extraction.
fn emit_store_vf_masked(em: &mut X86Emitter, base: Reg64, disp: i32, xmm: u8, dest: u8) {
    match dest & 0xF {
        0x0 => {}
        0xF => em.movups_store(base, disp, xmm),
        mask if host_has_sse41() => {
            em.movups_load(5, base, disp);
            em.blendps_rri(5, xmm, vu_dest_to_blend_imm(mask));
            em.movups_store(base, disp, 5);
        }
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

/// Per-block static hot-VF register pinning into `XMM8..XMM15` (8 full 128-bit SSE regs!).
#[derive(Clone, Copy)]
struct VfPinMap {
    vf_to_xmm: [u8; 32],
    slots: [(u8, bool); 8],
    count: usize,
}

impl VfPinMap {
    fn analyze(insns: &[(u16, u32, u32)], is_self_loop: bool) -> Self {
        let mut map = Self {
            vf_to_xmm: [0; 32],
            slots: [(0, false); 8],
            count: 0,
        };
        if !host_has_sse41() || (!is_self_loop && insns.len() < 6) {
            return map;
        }
        let min_uses: u16 = if is_self_loop { 2 } else { 4 };
        let mut uses = [0u16; 32];
        let mut written = [false; 32];
        for &(_, lower, upper) in insns {
            let (u_dst, _) = upper_write_vf(upper);
            if u_dst != 0 && u_dst < 32 {
                uses[u_dst] = uses[u_dst].saturating_add(1);
                written[u_dst] = true;
            }
            let fs = ((upper >> 11) & 0x1F) as usize;
            let ft = ((upper >> 16) & 0x1F) as usize;
            if fs != 0 {
                uses[fs] = uses[fs].saturating_add(1);
            }
            if ft != 0 {
                uses[ft] = uses[ft].saturating_add(1);
            }
            if (upper & (1 << 31)) == 0 && lower != 0 && lower != 0x8000_033C {
                let top = (lower >> 25) & 0x7F;
                let it = ((lower >> 16) & 0x1F) as usize;
                let is = ((lower >> 11) & 0x1F) as usize;
                match top {
                    0x00 => {
                        if it != 0 {
                            uses[it] = uses[it].saturating_add(1);
                            written[it] = true;
                        }
                    }
                    0x01 => {
                        if is != 0 {
                            uses[is] = uses[is].saturating_add(1);
                        }
                    }
                    0x40 => {
                        let fn6 = lower & 0x3F;
                        if fn6 >= 0x3C {
                            let sub = (((lower >> 6) & 0x1F) << 2) | (fn6 & 3);
                            match sub {
                                0x30 | 0x31 => {
                                    if is != 0 {
                                        uses[is] = uses[is].saturating_add(1);
                                    }
                                    if it != 0 {
                                        uses[it] = uses[it].saturating_add(1);
                                        written[it] = true;
                                    }
                                }
                                0x34 | 0x36 | 0x3D | 0x40 | 0x41 | 0x64 => {
                                    if it != 0 {
                                        uses[it] = uses[it].saturating_add(1);
                                        written[it] = true;
                                    }
                                }
                                0x35 | 0x37 | 0x3C | 0x42 | 0x43 | 0x70..=0x7A => {
                                    if is != 0 {
                                        uses[is] = uses[is].saturating_add(1);
                                    }
                                }
                                0x38 | 0x3A => {
                                    if is != 0 {
                                        uses[is] = uses[is].saturating_add(1);
                                    }
                                    if it != 0 {
                                        uses[it] = uses[it].saturating_add(1);
                                    }
                                }
                                0x39 if it != 0 => {
                                    uses[it] = uses[it].saturating_add(1);
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut cands: [(u16, u8); 31] = [(0, 0); 31];
        for r in 1..32usize {
            cands[r - 1] = (uses[r], r as u8);
        }
        cands.sort_by_key(|a| std::cmp::Reverse(a.0));
        for &(cnt, vf) in cands.iter().take(8) {
            if cnt < min_uses {
                break;
            }
            let xmm = 8 + (map.count as u8);
            map.vf_to_xmm[vf as usize] = xmm;
            map.slots[map.count] = (vf, written[vf as usize]);
            map.count += 1;
        }
        map
    }

    #[inline]
    fn emit_load_all(&self, em: &mut X86Emitter) {
        for (i, &(vf, _)) in self.slots.iter().enumerate().take(self.count) {
            em.movups_load(8 + (i as u8), Reg64::R12, (vf as i32) * 16);
        }
    }

    #[inline]
    fn emit_flush_written(&self, em: &mut X86Emitter) {
        for (i, &(vf, is_written)) in self.slots.iter().enumerate().take(self.count) {
            if is_written {
                em.movups_store(Reg64::R12, (vf as i32) * 16, 8 + (i as u8));
            }
        }
    }

    #[inline]
    fn emit_load(&self, em: &mut X86Emitter, xmm_dst: u8, vf: i32) {
        if (1..32).contains(&vf) {
            let pin = self.vf_to_xmm[vf as usize];
            if pin != 0 {
                em.movaps_rr(xmm_dst, pin);
                return;
            }
        }
        em.movups_load(xmm_dst, Reg64::R12, vf * 16);
    }

    #[inline]
    fn emit_store(&self, em: &mut X86Emitter, vf: i32, xmm_src: u8, dest: u8) {
        let mask = dest & 0xF;
        if !(1..32).contains(&vf) || mask == 0 {
            return;
        }
        let pin = self.vf_to_xmm[vf as usize];
        if pin != 0 {
            if mask == 0xF {
                em.movaps_rr(pin, xmm_src);
            } else {
                em.blendps_rri(pin, xmm_src, vu_dest_to_blend_imm(mask));
            }
            return;
        }
        emit_store_vf_masked(em, Reg64::R12, vf * 16, xmm_src, mask);
    }

    #[inline]
    fn emit_broadcast(&self, em: &mut X86Emitter, dst: u8, vf: i32, lane: u32) {
        let pin = self.vf_to_xmm[vf as usize];
        let shuffle = broadcast_imm(lane);
        if pin != 0 {
            em.pshufd_rri(dst, pin, shuffle);
        } else {
            em.movss_load(dst, Reg64::R12, vf * 16 + ((lane & 3) as i32) * 4);
            em.shufps_rri(dst, dst, 0);
        }
    }

    #[inline]
    fn emit_load_lane_ss(&self, em: &mut X86Emitter, xmm_dst: u8, vf: i32, lane: i32) {
        if (1..32).contains(&vf) {
            let pin = self.vf_to_xmm[vf as usize];
            if pin != 0 {
                if lane == 0 {
                    em.movaps_rr(xmm_dst, pin);
                } else {
                    em.pshufd_rri(xmm_dst, pin, broadcast_imm(lane as u32));
                }
                return;
            }
        }
        em.movss_load(xmm_dst, Reg64::R12, vf * 16 + lane * 4);
    }

    #[inline]
    fn emit_load_lane_u32(&self, em: &mut X86Emitter, reg_dst: Reg64, vf: i32, lane: i32) {
        if (1..32).contains(&vf) {
            let pin = self.vf_to_xmm[vf as usize];
            if pin != 0 {
                if lane == 0 {
                    em.movd_r32_xmm(reg_dst, pin);
                } else {
                    em.pextrd_r32_xmm(reg_dst, pin, lane as u8);
                }
                return;
            }
        }
        em.load32(reg_dst, Reg64::R12, vf * 16 + lane * 4);
    }
}

/// Lowers VU Upper floating-point vector ops to native SSE2. Returns `false` if slow helper needed.
fn emit_vu_upper_native(em: &mut X86Emitter, pins: &VfPinMap, upper: u32) -> bool {
    let dest = ((upper >> 21) & 0xF) as u8;
    let ft = ((upper >> 16) & 0x1F) as i32;
    let fs = ((upper >> 11) & 0x1F) as i32;
    let fd = ((upper >> 6) & 0x1F) as i32;
    let op6 = upper & 0x3F;

    match op6 {
        // ADDbc / SUBbc / MADDbc / MSUBbc
        0x00..=0x03 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_broadcast(em, 1, ft, op6);
                em.addps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x04..=0x07 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_broadcast(em, 1, ft, op6);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x08..=0x0B => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_broadcast(em, 1, ft, op6);
                em.mulps_rr(0, 1);
                em.addps_rr(0, 7);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x0C..=0x0F => {
            if fd != 0 {
                pins.emit_load(em, 1, fs);
                pins.emit_broadcast(em, 2, ft, op6);
                em.mulps_rr(1, 2);
                em.movaps_rr(0, 7);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // MAXbc / MINIbc
        0x10..=0x13 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_broadcast(em, 1, ft, op6);
                em.maxps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x14..=0x17 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_broadcast(em, 1, ft, op6);
                em.minps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // MULbc
        0x18..=0x1B => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_broadcast(em, 1, ft, op6);
                em.mulps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // MULq
        0x1C => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                em.mulps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // MAXi
        0x1D => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.maxps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // MULi
        0x1E => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.mulps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // MINIi
        0x1F => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.minps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // ADDq / MADDq / ADDi / MADDi / SUBq / MSUBq / SUBi / MSUBi
        0x20 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                em.addps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x21 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                em.mulps_rr(0, 1);
                em.addps_rr(0, 7);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x22 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.addps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x23 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.mulps_rr(0, 1);
                em.addps_rr(0, 7);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x24 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x25 => {
            if fd != 0 {
                pins.emit_load(em, 1, fs);
                emit_load_scalar_broadcast(em, 2, OFF_Q_VAL);
                em.mulps_rr(1, 2);
                em.movaps_rr(0, 7);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x26 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x27 => {
            if fd != 0 {
                pins.emit_load(em, 1, fs);
                emit_load_scalar_broadcast(em, 2, OFF_I_REG);
                em.mulps_rr(1, 2);
                em.movaps_rr(0, 7);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // ADD / MADD / MUL / MAX / SUB / MSUB / OPMSUB / MINI
        0x28 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_load(em, 1, ft);
                em.addps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x29 => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_load(em, 1, ft);
                em.mulps_rr(0, 1);
                em.addps_rr(0, 7);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x2A => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_load(em, 1, ft);
                em.mulps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x2B => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_load(em, 1, ft);
                em.maxps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x2C => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_load(em, 1, ft);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x2D => {
            if fd != 0 {
                pins.emit_load(em, 1, fs);
                pins.emit_load(em, 2, ft);
                em.mulps_rr(1, 2);
                em.movaps_rr(0, 7);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        0x2E => {
            // OPMSUB: fd.xyz = ACC.xyz - (fs.yzx * ft.zxy)
            if fd != 0 {
                pins.emit_load(em, 1, fs);
                em.shufps_rri(1, 1, 0xC9); // (y, z, x, w)
                pins.emit_load(em, 2, ft);
                em.shufps_rri(2, 2, 0xD2); // (z, x, y, w)
                em.mulps_rr(1, 2);
                em.movaps_rr(0, 7);
                em.subps_rr(0, 1);
                pins.emit_store(em, fd, 0, 0xE);
            }
        }
        0x2F => {
            if fd != 0 {
                pins.emit_load(em, 0, fs);
                pins.emit_load(em, 1, ft);
                em.minps_rr(0, 1);
                pins.emit_store(em, fd, 0, dest);
            }
        }
        // Special2 (0x3C..=0x3F)
        0x3C..=0x3F => {
            let sub = (((upper >> 6) & 0x1F) << 2) | (op6 & 3);
            match sub {
                // ADDAbc / SUBAbc
                0x00..=0x03 => {
                    pins.emit_load(em, 0, fs);
                    pins.emit_broadcast(em, 1, ft, sub);
                    em.addps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x04..=0x07 => {
                    pins.emit_load(em, 0, fs);
                    pins.emit_broadcast(em, 1, ft, sub);
                    em.subps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                // MADDAbc / MSUBAbc
                0x08..=0x0B => {
                    pins.emit_load(em, 0, fs);
                    pins.emit_broadcast(em, 1, ft, sub);
                    em.mulps_rr(0, 1);
                    em.addps_rr(0, 7);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x0C..=0x0F => {
                    pins.emit_load(em, 1, fs);
                    pins.emit_broadcast(em, 2, ft, sub);
                    em.mulps_rr(1, 2);
                    em.movaps_rr(0, 7);
                    em.subps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                // ITOF0 / ITOF4 / ITOF12 / ITOF15
                0x10..=0x13 => {
                    if ft != 0 {
                        pins.emit_load(em, 0, fs);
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
                        pins.emit_store(em, ft, 0, dest);
                    }
                }
                // FTOI0 / FTOI4 / FTOI12 / FTOI15
                0x14..=0x17 => {
                    if ft != 0 {
                        pins.emit_load(em, 0, fs);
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
                        pins.emit_store(em, ft, 0, dest);
                    }
                }
                // MULAbc
                0x18..=0x1B => {
                    pins.emit_load(em, 0, fs);
                    pins.emit_broadcast(em, 1, ft, sub);
                    em.mulps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                // MULAq
                0x1C => {
                    pins.emit_load(em, 0, fs);
                    emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                    em.mulps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                // ABS
                0x1D => {
                    if ft != 0 {
                        pins.emit_load(em, 0, fs);
                        emit_const_broadcast(em, 1, 0x7FFF_FFFF);
                        em.andps_rr(0, 1);
                        pins.emit_store(em, ft, 0, dest);
                    }
                }
                // MULAi
                0x1E => {
                    pins.emit_load(em, 0, fs);
                    emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                    em.mulps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                // CLIPw.xyz -> native SSE2 4-cycle clip_pipe update (bit-exact with VuUnit::exec_upper)
                0x1F => {
                    // xmm0 = vf[fs] = (x, y, z, w)
                    pins.emit_load(em, 0, fs);
                    // xmm1 = broadcast(|vf[ft].w|)
                    pins.emit_broadcast(em, 1, ft, 3);
                    emit_const_broadcast(em, 2, 0x7FFF_FFFF);
                    em.andps_rr(1, 2);
                    // xmm2 = broadcast(-|vf[ft].w|)
                    em.movaps_rr(2, 1);
                    emit_const_broadcast(em, 3, 0x8000_0000);
                    em.xorps_rr(2, 3);
                    em.cmpltps_rr(1, 0); // +w < s
                    em.cmpltps_rr(0, 2); // s < -w

                    // Interleave positive and negative tests, then narrow the all-ones
                    // comparison lanes to bytes: +x, -x, +y, -y, +z, -z, +w, -w.
                    em.movaps_rr(3, 1);
                    em.punpckldq_rr(3, 0);
                    em.punpckhdq_rr(1, 0);
                    em.packssdw_rr(3, 1);
                    em.packsswb_rr(3, 3);
                    em.pmovmskb_r32_xmm(Reg64::Rdx, 3);
                    em.and_ri32(Reg64::Rdx, 0x3F);
                    em.or_ri32(Reg64::Rdx, 0x80); // valid stage-3 tag
                    em.store8(Reg64::Rbx, OFF_CLIP_PIPE + 3, Reg64::Rdx);
                }
                // ADDAq / MADDAq / ADDAi / MADDAi / SUBAq / MSUBAq / SUBAi / MSUBAi
                0x20 => {
                    pins.emit_load(em, 0, fs);
                    emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                    em.addps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x21 => {
                    pins.emit_load(em, 0, fs);
                    emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                    em.mulps_rr(0, 1);
                    em.addps_rr(0, 7);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x22 => {
                    pins.emit_load(em, 0, fs);
                    emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                    em.addps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x23 => {
                    pins.emit_load(em, 0, fs);
                    emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                    em.mulps_rr(0, 1);
                    em.addps_rr(0, 7);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x24 => {
                    pins.emit_load(em, 0, fs);
                    emit_load_scalar_broadcast(em, 1, OFF_Q_VAL);
                    em.subps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x25 => {
                    pins.emit_load(em, 1, fs);
                    emit_load_scalar_broadcast(em, 2, OFF_Q_VAL);
                    em.mulps_rr(1, 2);
                    em.movaps_rr(0, 7);
                    em.subps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x26 => {
                    pins.emit_load(em, 0, fs);
                    emit_load_scalar_broadcast(em, 1, OFF_I_REG);
                    em.subps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x27 => {
                    pins.emit_load(em, 1, fs);
                    emit_load_scalar_broadcast(em, 2, OFF_I_REG);
                    em.mulps_rr(1, 2);
                    em.movaps_rr(0, 7);
                    em.subps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                // ADDA / MADDA / MULA / SUBA / MSUBA / OPMULA / NOP
                0x28 => {
                    pins.emit_load(em, 0, fs);
                    pins.emit_load(em, 1, ft);
                    em.addps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x29 => {
                    pins.emit_load(em, 0, fs);
                    pins.emit_load(em, 1, ft);
                    em.mulps_rr(0, 1);
                    em.addps_rr(0, 7);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x2A => {
                    pins.emit_load(em, 0, fs);
                    pins.emit_load(em, 1, ft);
                    em.mulps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x2C => {
                    pins.emit_load(em, 0, fs);
                    pins.emit_load(em, 1, ft);
                    em.subps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x2D => {
                    pins.emit_load(em, 1, fs);
                    pins.emit_load(em, 2, ft);
                    em.mulps_rr(1, 2);
                    em.movaps_rr(0, 7);
                    em.subps_rr(0, 1);
                    emit_store_acc_masked(em, 0, dest);
                }
                0x2E => {
                    // OPMULA: ACC.xyz = fs.yzx * ft.zxy
                    pins.emit_load(em, 0, fs);
                    em.shufps_rri(0, 0, 0xC9);
                    pins.emit_load(em, 1, ft);
                    em.shufps_rri(1, 1, 0xD2);
                    em.mulps_rr(0, 1);
                    emit_store_acc_masked(em, 0, 0xE);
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
fn emit_vu_lower_native(em: &mut X86Emitter, pins: &VfPinMap, lower: u32) -> bool {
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
                pins.emit_store(em, it, 0, dest);
            }
        }
        0x01 => {
            // SQ fs, imm11(it)
            if dest != 0 {
                emit_vu_data_addr(em, it, imm11 as i32);
                if dest == 0xF {
                    pins.emit_load(em, 0, is);
                    em.movups_store_indexed(Reg64::R14, Reg64::Rax, 0);
                } else {
                    em.add_rr64(Reg64::Rax, Reg64::R14);
                    pins.emit_load(em, 0, is);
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
        0x14 => {
            // FSEQ it, imm12
            let it4 = it & 15;
            if it4 != 0 {
                let imm12 = lower & 0xFFF;
                em.load32(Reg64::Rax, Reg64::Rbx, OFF_STATUS_FLAGS);
                em.and_ri32(Reg64::Rax, 0xFFF);
                em.cmp_ri32(Reg64::Rax, imm12);
                em.sete_al();
                em.movzx_eax_al();
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
        }
        0x15 => {
            // FSSET imm12
            em.store32_imm(Reg64::Rbx, OFF_STATUS_FLAGS, lower & 0xFFF);
        }
        0x16 => {
            // FSAND it, imm12
            let it4 = it & 15;
            if it4 != 0 {
                em.load32(Reg64::Rax, Reg64::Rbx, OFF_STATUS_FLAGS);
                em.and_ri32(Reg64::Rax, lower & 0xFFF);
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
        }
        0x17 => {
            // FSOR it, imm12
            let it4 = it & 15;
            if it4 != 0 {
                em.load32(Reg64::Rax, Reg64::Rbx, OFF_STATUS_FLAGS);
                em.mov_ri32(Reg64::Rcx, lower & 0xFFF);
                em.or_rr32(Reg64::Rax, Reg64::Rcx);
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
        }
        0x18 => {
            // FMEQ it, is
            let it4 = it & 15;
            if it4 != 0 {
                em.load32(Reg64::Rax, Reg64::Rbx, OFF_MAC_FLAGS);
                em.and_ri32(Reg64::Rax, 0xFFFF);
                em.load16_zx(Reg64::Rcx, Reg64::R15, (is & 15) * 2);
                em.cmp_rr32(Reg64::Rax, Reg64::Rcx);
                em.sete_al();
                em.movzx_eax_al();
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
        }
        0x1A => {
            // FMAND it, is
            let it4 = it & 15;
            if it4 != 0 {
                em.load32(Reg64::Rax, Reg64::Rbx, OFF_MAC_FLAGS);
                em.load16_zx(Reg64::Rcx, Reg64::R15, (is & 15) * 2);
                em.and_rr32(Reg64::Rax, Reg64::Rcx);
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
        }
        0x1B => {
            // FMOR it, is
            let it4 = it & 15;
            if it4 != 0 {
                em.load32(Reg64::Rax, Reg64::Rbx, OFF_MAC_FLAGS);
                em.load16_zx(Reg64::Rcx, Reg64::R15, (is & 15) * 2);
                em.or_rr32(Reg64::Rax, Reg64::Rcx);
                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
            }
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
                                pins.emit_load(em, 0, is);
                                pins.emit_store(em, it, 0, dest);
                            }
                        }
                        0x31 => {
                            // MR32 ft, fs: rotate right 32 bits -> (y, z, w, x)
                            if it != 0 && dest != 0 {
                                pins.emit_load(em, 0, is);
                                em.shufps_rri(0, 0, 0x39); // [1, 2, 3, 0]
                                pins.emit_store(em, it, 0, dest);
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
                                pins.emit_store(em, it, 0, dest);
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
                                pins.emit_load(em, 0, is);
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
                                pins.emit_store(em, it, 0, dest);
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
                                pins.emit_load(em, 0, is);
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
                            pins.emit_load_lane_ss(em, 0, is, fsf);
                            pins.emit_load_lane_ss(em, 1, it, ftf);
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
                            pins.emit_load_lane_ss(em, 0, it, ftf);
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
                            pins.emit_load_lane_ss(em, 0, is, fsf);
                            pins.emit_load_lane_ss(em, 1, it, ftf);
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
                                pins.emit_load_lane_u32(em, Reg64::Rax, is, fsf);
                                em.store16(Reg64::R15, it4 * 2, Reg64::Rax);
                            }
                        }
                        0x3D => {
                            // MFIR ft, is (sign-extended 16-bit int into masked lanes)
                            if it != 0 && dest != 0 {
                                em.load16_sx(Reg64::Rax, Reg64::R15, (is & 15) * 2);
                                em.movd_xmm_r32(0, Reg64::Rax);
                                em.shufps_rri(0, 0, 0x00);
                                pins.emit_store(em, it, 0, dest);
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
                        0x40 => {
                            // RNEXT ft: LFSR step r = 0x3F800000 | (((r << 1) | ((r>>4 ^ r>>22) & 1)) & 0x7FFFFF)
                            em.load32(Reg64::Rax, Reg64::Rbx, OFF_R_REG);
                            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
                            em.shr_ri32(Reg64::Rcx, 4);
                            em.mov_rr32(Reg64::Rdx, Reg64::Rax);
                            em.shr_ri32(Reg64::Rdx, 22);
                            em.xor_rr64(Reg64::Rcx, Reg64::Rdx);
                            em.and_ri32(Reg64::Rcx, 1);
                            em.shl_ri32(Reg64::Rax, 1);
                            em.or_rr32(Reg64::Rax, Reg64::Rcx);
                            em.and_ri32(Reg64::Rax, 0x007F_FFFF);
                            em.mov_ri32(Reg64::Rcx, 0x3F80_0000);
                            em.or_rr32(Reg64::Rax, Reg64::Rcx);
                            em.store32(Reg64::Rbx, OFF_R_REG, Reg64::Rax);
                            if it != 0 && dest != 0 {
                                em.movd_xmm_r32(0, Reg64::Rax);
                                em.shufps_rri(0, 0, 0x00);
                                pins.emit_store(em, it, 0, dest);
                            }
                        }
                        0x41 => {
                            // RGET ft
                            if it != 0 && dest != 0 {
                                emit_load_scalar_broadcast(em, 0, OFF_R_REG);
                                pins.emit_store(em, it, 0, dest);
                            }
                        }
                        0x42 => {
                            // RINIT fs[fsf]
                            let fsf = ((lower >> 21) & 3) as i32;
                            pins.emit_load_lane_u32(em, Reg64::Rax, is, fsf);
                            em.and_ri32(Reg64::Rax, 0x007F_FFFF);
                            em.mov_ri32(Reg64::Rcx, 0x3F80_0000);
                            em.or_rr32(Reg64::Rax, Reg64::Rcx);
                            em.store32(Reg64::Rbx, OFF_R_REG, Reg64::Rax);
                        }
                        0x43 => {
                            // RXOR fs[fsf]
                            let fsf = ((lower >> 21) & 3) as i32;
                            pins.emit_load_lane_u32(em, Reg64::Rax, is, fsf);
                            em.load32(Reg64::Rcx, Reg64::Rbx, OFF_R_REG);
                            em.xor_rr64(Reg64::Rax, Reg64::Rcx);
                            em.and_ri32(Reg64::Rax, 0x007F_FFFF);
                            em.mov_ri32(Reg64::Rcx, 0x3F80_0000);
                            em.or_rr32(Reg64::Rax, Reg64::Rcx);
                            em.store32(Reg64::Rbx, OFF_R_REG, Reg64::Rax);
                        }
                        0x64 => {
                            // MFP ft
                            if it != 0 && dest != 0 {
                                emit_load_scalar_broadcast(em, 0, OFF_P_VAL);
                                pins.emit_store(em, it, 0, dest);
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
                            // XGKICK is -> spill `ACC` (`xmm7`) + written pinned VFs, call `vu_jit_xgkick`, reload all!
                            emit_store_acc(em);
                            pins.emit_flush_written(em);
                            em.load16_zx(Reg64::Rsi, Reg64::R15, (is & 15) * 2);
                            em.mov_rr64(Reg64::Rdi, Reg64::Rbx);
                            em.load64(Reg64::Rax, Reg64::Rbx, OFF_XGKICK_FN);
                            em.call_r64(Reg64::Rax);
                            emit_load_acc(em);
                            pins.emit_load_all(em);
                        }
                        0x70 => {
                            // ESADD (11 cycles): s.x^2 + s.y^2 + s.z^2 -> P
                            pins.emit_load(em, 0, is);
                            em.mulps_rr(0, 0);
                            em.movaps_rr(1, 0);
                            em.shufps_rri(1, 1, 0x55); // y^2
                            em.addss_rr(0, 1);
                            em.movaps_rr(1, 0);
                            pins.emit_load(em, 2, is);
                            em.mulps_rr(2, 2);
                            em.shufps_rri(2, 2, 0xAA); // z^2
                            em.addss_rr(0, 2);
                            em.movss_store(Reg64::Rbx, OFF_P_PENDING, 0);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 11);
                        }
                        0x71 => {
                            // ERSADD (18 cycles): 1 / (s.x^2 + s.y^2 + s.z^2) -> P
                            pins.emit_load(em, 0, is);
                            em.mulps_rr(0, 0);
                            em.movaps_rr(1, 0);
                            em.shufps_rri(1, 1, 0x55);
                            em.movaps_rr(2, 0);
                            em.shufps_rri(2, 2, 0xAA);
                            em.addss_rr(0, 1);
                            em.addss_rr(0, 2);
                            em.xorps_rr(2, 2);
                            em.ucomiss_rr(0, 2);
                            let zero = em.jcc_rel32(Jcc::E);
                            emit_const_broadcast(em, 1, 1.0f32.to_bits());
                            em.divss_rr(1, 0);
                            em.movss_store(Reg64::Rbx, OFF_P_PENDING, 1);
                            let done = em.jmp_rel32();
                            em.patch_here(zero);
                            em.store32_imm(Reg64::Rbx, OFF_P_PENDING, f32::MAX.to_bits());
                            em.patch_here(done);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 18);
                        }
                        0x72 => {
                            // ELENG (18 cycles): sqrt(s.x^2 + s.y^2 + s.z^2) -> P
                            pins.emit_load(em, 0, is);
                            em.mulps_rr(0, 0);
                            em.movaps_rr(1, 0);
                            em.shufps_rri(1, 1, 0x55);
                            em.movaps_rr(2, 0);
                            em.shufps_rri(2, 2, 0xAA);
                            em.addss_rr(0, 1);
                            em.addss_rr(0, 2);
                            em.sqrtss_rr(0, 0);
                            em.movss_store(Reg64::Rbx, OFF_P_PENDING, 0);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 18);
                        }
                        0x73 => {
                            // ERLENG (24 cycles): 1 / sqrt(s.x^2 + s.y^2 + s.z^2) -> P
                            pins.emit_load(em, 0, is);
                            em.mulps_rr(0, 0);
                            em.movaps_rr(1, 0);
                            em.shufps_rri(1, 1, 0x55);
                            em.movaps_rr(2, 0);
                            em.shufps_rri(2, 2, 0xAA);
                            em.addss_rr(0, 1);
                            em.addss_rr(0, 2);
                            em.sqrtss_rr(0, 0);
                            em.xorps_rr(2, 2);
                            em.ucomiss_rr(0, 2);
                            let zero = em.jcc_rel32(Jcc::E);
                            emit_const_broadcast(em, 1, 1.0f32.to_bits());
                            em.divss_rr(1, 0);
                            em.movss_store(Reg64::Rbx, OFF_P_PENDING, 1);
                            let done = em.jmp_rel32();
                            em.patch_here(zero);
                            em.store32_imm(Reg64::Rbx, OFF_P_PENDING, f32::MAX.to_bits());
                            em.patch_here(done);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 24);
                        }
                        0x76 => {
                            // ESUM (12 cycles): s.x + s.y + s.z + s.w -> P
                            pins.emit_load(em, 0, is);
                            em.movaps_rr(1, 0);
                            em.shufps_rri(1, 1, 0x4E); // [z, w, x, y]
                            em.addps_rr(0, 1); // [x+z, y+w, ...]
                            em.movaps_rr(1, 0);
                            em.shufps_rri(1, 1, 0x55); // y+w
                            em.addss_rr(0, 1);
                            em.movss_store(Reg64::Rbx, OFF_P_PENDING, 0);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 12);
                        }
                        0x78 => {
                            // ERCPR (12 cycles): 1 / s[fsf] -> P
                            let fsf = ((lower >> 21) & 3) as i32;
                            pins.emit_load_lane_ss(em, 0, is, fsf);
                            em.xorps_rr(2, 2);
                            em.ucomiss_rr(0, 2);
                            let zero = em.jcc_rel32(Jcc::E);
                            emit_const_broadcast(em, 1, 1.0f32.to_bits());
                            em.divss_rr(1, 0);
                            em.movss_store(Reg64::Rbx, OFF_P_PENDING, 1);
                            let done = em.jmp_rel32();
                            em.patch_here(zero);
                            em.store32_imm(Reg64::Rbx, OFF_P_PENDING, f32::MAX.to_bits());
                            em.patch_here(done);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 12);
                        }
                        0x79 => {
                            // ESQRT (12 cycles): sqrt(|s[fsf]|) -> P
                            let fsf = ((lower >> 21) & 3) as i32;
                            pins.emit_load_lane_ss(em, 0, is, fsf);
                            emit_const_broadcast(em, 1, 0x7FFF_FFFF);
                            em.andps_rr(0, 1);
                            em.sqrtss_rr(0, 0);
                            em.movss_store(Reg64::Rbx, OFF_P_PENDING, 0);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 12);
                        }
                        0x7A => {
                            // ERSQRT (18 cycles): 1 / sqrt(|s[fsf]|) -> P
                            let fsf = ((lower >> 21) & 3) as i32;
                            pins.emit_load_lane_ss(em, 0, is, fsf);
                            emit_const_broadcast(em, 1, 0x7FFF_FFFF);
                            em.andps_rr(0, 1);
                            em.sqrtss_rr(0, 0);
                            em.xorps_rr(2, 2);
                            em.ucomiss_rr(0, 2);
                            let zero = em.jcc_rel32(Jcc::E);
                            emit_const_broadcast(em, 1, 1.0f32.to_bits());
                            em.divss_rr(1, 0);
                            em.movss_store(Reg64::Rbx, OFF_P_PENDING, 1);
                            let done = em.jmp_rel32();
                            em.patch_here(zero);
                            em.store32_imm(Reg64::Rbx, OFF_P_PENDING, f32::MAX.to_bits());
                            em.patch_here(done);
                            em.store32_imm(Reg64::Rbx, OFF_P_DELAY, 18);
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

/// Returns `true` if EE COP2 VU0 macro instruction `word` (`op == 0x12, rs >= 0x10`) can be
/// lowered directly to native x86_64/SSE2 inside `NativeJit` without calling `exec_macro`.
#[inline]
pub(crate) fn is_vu0_macro_native(word: u32) -> bool {
    let op6 = word & 0x3F;
    match op6 {
        0x00..=0x1B | 0x28..=0x2F => true,
        0x3C..=0x3F => {
            let sub = (((word >> 6) & 0x1F) << 2) | (op6 & 3);
            matches!(
                sub,
                0x00..=0x1B | 0x1D | 0x28..=0x2A | 0x2C..=0x31
            )
        }
        _ => false,
    }
}

/// Emits native SSE2 code for an EE COP2 VU0 macro instruction using `vf_reg` (`&vu0.vf[0]`)
/// and `acc_reg` (`&vu0.acc`). Clobbers `Rax` and `Xmm0..=Xmm5`.
pub(crate) fn emit_vu0_macro_native(em: &mut X86Emitter, word: u32, vf_reg: Reg64, acc_reg: Reg64) {
    let dest = ((word >> 21) & 0xF) as u8;
    let ft = ((word >> 16) & 0x1F) as i32;
    let fs = ((word >> 11) & 0x1F) as i32;
    let fd = ((word >> 6) & 0x1F) as i32;
    let op6 = word & 0x3F;

    match op6 {
        0x00..=0x03 => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.addps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x04..=0x07 => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x08..=0x0B => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.mulps_rr(0, 1);
                em.movups_load(2, acc_reg, 0);
                em.addps_rr(0, 2);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x0C..=0x0F => {
            if fd != 0 {
                em.movups_load(1, vf_reg, fs * 16);
                em.movups_load(2, vf_reg, ft * 16);
                em.shufps_rri(2, 2, broadcast_imm(op6));
                em.mulps_rr(1, 2);
                em.movups_load(0, acc_reg, 0);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x10..=0x13 => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.maxps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x14..=0x17 => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.minps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x18..=0x1B => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.shufps_rri(1, 1, broadcast_imm(op6));
                em.mulps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x28 => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.addps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x29 => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.mulps_rr(0, 1);
                em.movups_load(2, acc_reg, 0);
                em.addps_rr(0, 2);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x2A => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.mulps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x2B => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.maxps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x2C => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x2D => {
            if fd != 0 {
                em.movups_load(1, vf_reg, fs * 16);
                em.movups_load(2, vf_reg, ft * 16);
                em.mulps_rr(1, 2);
                em.movups_load(0, acc_reg, 0);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x2E => {
            if fd != 0 {
                em.movups_load(1, vf_reg, fs * 16);
                em.shufps_rri(1, 1, 0xC9);
                em.movups_load(2, vf_reg, ft * 16);
                em.shufps_rri(2, 2, 0xD2);
                em.mulps_rr(1, 2);
                em.movups_load(0, acc_reg, 0);
                em.subps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, 0xE);
            }
        }
        0x2F => {
            if fd != 0 {
                em.movups_load(0, vf_reg, fs * 16);
                em.movups_load(1, vf_reg, ft * 16);
                em.minps_rr(0, 1);
                emit_store_vf_masked(em, vf_reg, fd * 16, 0, dest);
            }
        }
        0x3C..=0x3F => {
            let sub = (((word >> 6) & 0x1F) << 2) | (op6 & 3);
            match sub {
                0x00..=0x03 => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.addps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x04..=0x07 => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x08..=0x0B => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.mulps_rr(0, 1);
                    em.movups_load(2, acc_reg, 0);
                    em.addps_rr(0, 2);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x0C..=0x0F => {
                    em.movups_load(1, vf_reg, fs * 16);
                    em.movups_load(2, vf_reg, ft * 16);
                    em.shufps_rri(2, 2, broadcast_imm(sub));
                    em.mulps_rr(1, 2);
                    em.movups_load(0, acc_reg, 0);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x10..=0x13 => {
                    if ft != 0 {
                        em.movups_load(0, vf_reg, fs * 16);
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
                        emit_store_vf_masked(em, vf_reg, ft * 16, 0, dest);
                    }
                }
                0x14..=0x17 => {
                    if ft != 0 {
                        em.movups_load(0, vf_reg, fs * 16);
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
                        emit_store_vf_masked(em, vf_reg, ft * 16, 0, dest);
                    }
                }
                0x18..=0x1B => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.shufps_rri(1, 1, broadcast_imm(sub));
                    em.mulps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x1D => {
                    if ft != 0 {
                        em.movups_load(0, vf_reg, fs * 16);
                        emit_const_broadcast(em, 1, 0x7FFF_FFFF);
                        em.andps_rr(0, 1);
                        emit_store_vf_masked(em, vf_reg, ft * 16, 0, dest);
                    }
                }
                0x28 => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.addps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x29 => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.mulps_rr(0, 1);
                    em.movups_load(2, acc_reg, 0);
                    em.addps_rr(0, 2);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x2A => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.mulps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x2C => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x2D => {
                    em.movups_load(1, vf_reg, fs * 16);
                    em.movups_load(2, vf_reg, ft * 16);
                    em.mulps_rr(1, 2);
                    em.movups_load(0, acc_reg, 0);
                    em.subps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, dest);
                }
                0x2E => {
                    em.movups_load(0, vf_reg, fs * 16);
                    em.shufps_rri(0, 0, 0xC9);
                    em.movups_load(1, vf_reg, ft * 16);
                    em.shufps_rri(1, 1, 0xD2);
                    em.mulps_rr(0, 1);
                    emit_store_vf_masked(em, acc_reg, 0, 0, 0xE);
                }
                0x2F => {} // VNOP
                0x30 => {
                    // VMOVE: ft.dest = fs.dest
                    if ft != 0 {
                        em.movups_load(0, vf_reg, fs * 16);
                        emit_store_vf_masked(em, vf_reg, ft * 16, 0, dest);
                    }
                }
                0x31 => {
                    // VMR32: ft.dest = (fs.y, fs.z, fs.w, fs.x) -> shufps 0x39
                    if ft != 0 {
                        em.movups_load(0, vf_reg, fs * 16);
                        em.shufps_rri(0, 0, 0x39);
                        emit_store_vf_masked(em, vf_reg, ft * 16, 0, dest);
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
}
