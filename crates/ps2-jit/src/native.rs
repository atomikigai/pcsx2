//! Tier-2 Native x86_64/SSE2 bare-metal Dynarec backend with:
//! - Block-local host register caching (`R8`, `R9`, `R11`) to eliminate GPR load/store stalls
//! - Native branch & jump lowering (`J`, `JAL`, `JR`, `BEQ`, `BNE`, `BLTZ`, `BGEZ`, `BLEZ`, `BGTZ`)
//! - Direct native self-loop chaining inside `mmap` W^X code (zero Rust dispatch overhead)
//! - Direct-mapped L1 block LUT (`4096` slots, O(1) lookup with zero hashing)
//! - Fastmem direct EE RAM lowering with pinned `R14` limit and automatic TLB/MMIO fallback

#![allow(unsafe_code)]

use std::collections::HashMap;

use ps2_core::{MAIN_RAM_SIZE, Ps2Machine};

use crate::code_buffer::ExecCodeCache;
use crate::iop_jit::IopNativeJit;
use crate::ir::{BlockExit, BranchCond, IrOp, compile_block};
use crate::x86_emitter::{Jcc, Reg64, X86Emitter};

const L1_CACHE_SLOTS: usize = 65_536;

/// ABI struct passed in `rdi` to every Tier-2 compiled native x86_64 block.
///
/// Field offsets (bytes):
/// - `0`:  `gpr_ptr` (`*mut u128`)
/// - `8`:  `ram_ptr` (`*mut u8`)
/// - `16`: `machine_ptr` (`*mut Ps2Machine`)
/// - `24`: `slow_helper` (`extern "C" fn(*mut Ps2Machine, u32)`)
/// - `32`: `fastmem_limit` (`u32`)
/// - `36`: `next_pc` (`u32`)
/// - `40`: `executed_insns` (`u32`, accumulated across chained self-loops!)
/// - `44`: `budget` (`u32`, max instructions to execute before yielding back to host)
/// - `48`: `fpr_ptr` (`*mut f32`, points to `machine.ee.fpr[0]`)
/// - `56`: `hi_ptr` (`*mut u64`, points to `machine.ee.hi`)
/// - `64`: `lo_ptr` (`*mut u64`, points to `machine.ee.lo`)
/// - `72`: `fpu_acc_ptr` (`*mut f32`, points to `machine.ee.fpu_acc`)
/// - `80`: `fcr31_ptr` (`*mut u32`, points to `machine.ee.fcr31`)
/// - `88`: `spr_ptr` (`*mut u8`, points to `machine.mem.scratchpad_mut()`)
/// - `96`: `dispatch_lut` (`*const DispatchSlot`, inline L1 cross-block dispatch table)
#[repr(C)]
struct JitRuntimeCtx {
    gpr_ptr: *mut u128,
    ram_ptr: *mut u8,
    machine_ptr: *mut Ps2Machine,
    slow_helper: extern "C" fn(*mut Ps2Machine, u32),
    fastmem_limit: u32,
    next_pc: u32,
    executed_insns: u32,
    budget: u32,
    fpr_ptr: *mut f32,
    hi_ptr: *mut u64,
    lo_ptr: *mut u64,
    fpu_acc_ptr: *mut f32,
    fcr31_ptr: *mut u32,
    spr_ptr: *mut u8,
    dispatch_lut: *const DispatchSlot,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DispatchSlot {
    tag_pc: u32,
    _pad: u32,
    body_ptr: usize,
}

impl DispatchSlot {
    const EMPTY: Self = Self {
        tag_pc: u32::MAX,
        _pad: 0,
        body_ptr: 0,
    };
}

/// Trampoline invoked only for cold MMIO, TLB misses, syscalls, and rare opcodes.
extern "C" fn jit_interpret_one(machine: *mut Ps2Machine, pc: u32) {
    // SAFETY: `machine` is a live `&mut Ps2Machine` owned synchronously by `NativeJit`.
    let m = unsafe { &mut *machine };
    m.ee.pc = pc;
    m.step_jit_slow();
    // If a slow branch/jump (e.g. BEQL taken, BLTZAL) armed a non-nullified delay slot,
    // execute that delay slot immediately so control returns to the JIT cleanly at the target PC!
    if m.ee.delay_slot_target.is_some() {
        m.step_jit_slow();
    }
}

/// Telemetry counters for the Tier-2 native bare-metal x86_64 Dynarec.
#[derive(Debug, Clone, Copy, Default)]
pub struct NativeJitStats {
    pub blocks_compiled: u64,
    pub code_bytes_emitted: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub total_fused_consts: u64,
    pub total_eliminated_nops: u64,
    pub native_ops_emitted: u64,
    pub fallback_ops_emitted: u64,
    pub self_chained_loops: u64,
    pub cross_block_chains: u64,
    pub reg_cache_hits: u64,
    pub guest_insns_executed: u64,
}

#[derive(Debug, Clone, Copy)]
struct NativeBlockEntry {
    start_pc: u32,
    code_offset: usize,
    body_offset: usize,
    end_pc: u32,
    uses_native_next_pc: bool,
    ends_with_slow_cf: bool,
    chainable: bool,
}

/// 3-slot block-local host register cache (`R8`, `R9`, `R11`) eliminating redundant
/// `[r12 + reg*16]` reloads and store-to-load forwarding stalls inside hot blocks.
#[derive(Default)]
struct RegCache {
    slots: [Option<CachedReg>; 3],
    lru_clock: u32,
    pub hits: u64,
}

#[derive(Clone, Copy)]
struct CachedReg {
    guest: u8,
    dirty: bool,
    last_used: u32,
}

const CACHE_HOST_REGS: [Reg64; 3] = [Reg64::R8, Reg64::R9, Reg64::R11];

impl RegCache {
    fn read_gpr(&mut self, em: &mut X86Emitter, guest: u8) -> Reg64 {
        self.lru_clock += 1;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(c) = slot
                && c.guest == guest
            {
                c.last_used = self.lru_clock;
                self.hits += 1;
                return CACHE_HOST_REGS[i];
            }
        }
        let victim = self.alloc_slot(em);
        let host = CACHE_HOST_REGS[victim];
        if guest == 0 {
            em.mov_ri32(host, 0);
        } else {
            em.load64(host, Reg64::R12, (guest as i32) * 16);
        }
        self.slots[victim] = Some(CachedReg {
            guest,
            dirty: false,
            last_used: self.lru_clock,
        });
        host
    }

    /// Acquires a host register to overwrite `guest` (marks dirty; caller writes result into it).
    fn write_gpr(&mut self, em: &mut X86Emitter, guest: u8) -> Reg64 {
        self.lru_clock += 1;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(c) = slot
                && c.guest == guest
            {
                c.dirty = true;
                c.last_used = self.lru_clock;
                self.hits += 1;
                return CACHE_HOST_REGS[i];
            }
        }
        let victim = self.alloc_slot(em);
        self.slots[victim] = Some(CachedReg {
            guest,
            dirty: true,
            last_used: self.lru_clock,
        });
        CACHE_HOST_REGS[victim]
    }

    /// Flushes a single guest register if dirty and evicts it (used before 128-bit MMI access).
    fn flush_and_evict(&mut self, em: &mut X86Emitter, guest: u8) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(c) = *slot
                && c.guest == guest
            {
                if c.dirty && c.guest != 0 {
                    emit_store_gpr64(em, c.guest, CACHE_HOST_REGS[i]);
                }
                *slot = None;
            }
        }
    }

    /// Emits stores for all currently dirty cached registers WITHOUT modifying cache metadata
    /// (used inside cold slow-path stubs so the hot fast-path stays 100% flush-free!).
    fn emit_cold_spill(&self, em: &mut X86Emitter) {
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(c) = slot
                && c.dirty
                && c.guest != 0
            {
                emit_store_gpr64(em, c.guest, CACHE_HOST_REGS[i]);
            }
        }
    }

    /// Emits reloads for all currently cached registers after a cold slow-path C call.
    fn emit_cold_reload(&self, em: &mut X86Emitter) {
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(c) = slot {
                let host = CACHE_HOST_REGS[i];
                if c.guest == 0 {
                    em.mov_ri32(host, 0);
                } else {
                    em.load64(host, Reg64::R12, (c.guest as i32) * 16);
                }
            }
        }
    }

    /// Flushes all dirty cached GPRs back to `[r12 + reg*16]` and clears the cache.
    fn flush_all(&mut self, em: &mut X86Emitter) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(c) = slot.take()
                && c.dirty
                && c.guest != 0
            {
                emit_store_gpr64(em, c.guest, CACHE_HOST_REGS[i]);
            }
        }
    }

    fn alloc_slot(&mut self, em: &mut X86Emitter) -> usize {
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.is_none() {
                return i;
            }
        }
        let mut best_i = 0;
        let mut best_lru = u32::MAX;
        for (i, slot) in self.slots.iter().enumerate() {
            if let Some(c) = slot
                && c.last_used < best_lru
            {
                best_lru = c.last_used;
                best_i = i;
            }
        }
        if let Some(c) = self.slots[best_i].take()
            && c.dirty
            && c.guest != 0
        {
            emit_store_gpr64(em, c.guest, CACHE_HOST_REGS[best_i]);
        }
        best_i
    }
}

fn emit_store_gpr64(em: &mut X86Emitter, dst: u8, src: Reg64) {
    if dst == 0 {
        return;
    }
    // Single 128-bit zero-extended store via `movq xmm2, src; movdqu [r12 + disp], xmm2`:
    // avoids x86_64 store-to-load forwarding stalls when a 128-bit MMI `movdqu` reads it next!
    let disp = (dst as i32) * 16;
    em.movq_xmm_r64(2, src);
    em.movdqu_store(Reg64::R12, disp, 2);
}

fn emit_slow_call(em: &mut X86Emitter, pc: u32) {
    em.load64(Reg64::Rdi, Reg64::Rbx, 16); // machine_ptr
    em.mov_ri32(Reg64::Rsi, pc);
    em.load64(Reg64::Rax, Reg64::Rbx, 24); // slow_helper
    em.call_r64(Reg64::Rax);
}

/// Tier-2 Bare-Metal x86_64 Dynarec with native loops, register caching, and fastmem.
pub struct NativeJit {
    code_cache: ExecCodeCache,
    l1_lut: Box<[Option<NativeBlockEntry>; L1_CACHE_SLOTS]>,
    l1_dispatch: Box<[DispatchSlot; L1_CACHE_SLOTS]>,
    blocks: HashMap<u32, NativeBlockEntry>,
    pub iop_jit: IopNativeJit,
    pub stats: NativeJitStats,
    pub prof_enabled: bool,
    pub prof_iop_ns: u64,
    pub prof_sync_ns: u64,
    max_block_insns: usize,
}

impl NativeJit {
    /// Creates a new Tier-2 native Dynarec with a `code_cache_bytes` W^X `mmap` code cache.
    pub fn new(code_cache_bytes: usize) -> Result<Self, String> {
        Ok(Self {
            code_cache: ExecCodeCache::new(code_cache_bytes)?,
            l1_lut: Box::new([None; L1_CACHE_SLOTS]),
            l1_dispatch: Box::new([DispatchSlot::EMPTY; L1_CACHE_SLOTS]),
            blocks: HashMap::with_capacity(1024),
            iop_jit: IopNativeJit::new(2 * 1024 * 1024)?,
            stats: NativeJitStats::default(),
            prof_enabled: false,
            prof_iop_ns: 0,
            prof_sync_ns: 0,
            max_block_insns: 64,
        })
    }

    pub fn clear(&mut self) {
        self.blocks.clear();
        self.l1_lut.fill(None);
        self.l1_dispatch.fill(DispatchSlot::EMPTY);
        self.code_cache.reset();
        self.iop_jit.clear();
        self.stats = NativeJitStats::default();
    }

    pub fn invalidate_page(&mut self, addr: u32) {
        let page = addr & !0xFFF;
        self.blocks
            .retain(|&start_pc, _| (start_pc & !0xFFF) != page);
        for (slot, dslot) in self.l1_lut.iter_mut().zip(self.l1_dispatch.iter_mut()) {
            if let Some(e) = slot
                && (e.start_pc & !0xFFF) == page
            {
                *slot = None;
                *dslot = DispatchSlot::EMPTY;
            }
        }
    }

    #[inline]
    fn set_l1_slot(&mut self, idx: usize, entry: NativeBlockEntry) {
        self.l1_lut[idx] = Some(entry);
        self.l1_dispatch[idx] = if entry.chainable {
            DispatchSlot {
                tag_pc: entry.start_pc,
                _pad: 0,
                body_ptr: self.code_cache.exec_addr(entry.body_offset),
            }
        } else {
            DispatchSlot::EMPTY
        };
    }

    #[inline]
    fn lookup_or_compile(&mut self, machine: &Ps2Machine, start_pc: u32) -> NativeBlockEntry {
        let idx = ((start_pc >> 2) as usize) & (L1_CACHE_SLOTS - 1);
        if let Some(entry) = self.l1_lut[idx]
            && entry.start_pc == start_pc
        {
            self.stats.cache_hits += 1;
            return entry;
        }
        if let Some(&entry) = self.blocks.get(&start_pc) {
            self.set_l1_slot(idx, entry);
            self.stats.cache_hits += 1;
            return entry;
        }
        let compiled = self.compile_native_block(machine, start_pc);
        self.blocks.insert(start_pc, compiled);
        self.set_l1_slot(idx, compiled);
        compiled
    }

    /// Executes a single native block (budget = 1 block, ideal for stepping / differential tests).
    pub fn execute_block(&mut self, machine: &mut Ps2Machine) -> u32 {
        machine.ee.check_interrupts(&machine.dmac, &machine.hw);
        machine.maybe_apply_eeload_fast_boot();
        let ran = self.execute_native_slice(machine, 1);
        if ran > 0 {
            self.sync_peripherals(machine, ran as u64);
        }
        ran
    }

    /// Runs native Tier-2 x86_64 code (including tight self-loop chaining inside W^X memory!)
    /// until at least `instruction_budget` guest instructions have executed or CPU halts.
    /// Batches peripheral timer/IOP/scheduler syncs across small blocks (up to 256 EE cycles)
    /// while flushing immediately on scheduler events, SIF DMA activity, IRQs, or I-cache flushes.
    pub fn execute_budget(&mut self, machine: &mut Ps2Machine, instruction_budget: u32) -> u32 {
        const PERIPH_SYNC_QUANTUM: u64 = 2048;
        let mut total = 0u32;
        let mut pending_sync = 0u64;
        machine.ee.check_interrupts(&machine.dmac, &machine.hw);
        machine.maybe_apply_eeload_fast_boot();

        while total < instruction_budget && !machine.ee.halted {
            if machine.needs_fast_boot_patch() {
                machine.maybe_apply_eeload_fast_boot();
            }
            let rem = instruction_budget.saturating_sub(total);
            let ran = self.execute_native_slice(machine, rem);
            if ran == 0 {
                break;
            }
            total = total.saturating_add(ran);
            pending_sync += ran as u64;

            let dmac_irq =
                ((machine.dmac.d_stat & 0x3FF) & ((machine.dmac.d_stat >> 16) & 0x3FF)) != 0;
            let need_sync = pending_sync >= PERIPH_SYNC_QUANTUM
                || machine.scheduler.cycle().wrapping_add(pending_sync)
                    >= machine.scheduler.next_event_cycle()
                || machine.iop.needs_sif1_pump(&machine.hw.sif)
                || machine.dmac.needs_sif0_pump(&machine.hw.sif)
                || machine.hw.intc.pending()
                || dmac_irq
                || machine.ee.icache_invalidated
                || machine.ee.halted;

            if need_sync {
                self.sync_peripherals(machine, pending_sync);
                pending_sync = 0;
                machine.ee.check_interrupts(&machine.dmac, &machine.hw);
                machine.maybe_apply_eeload_fast_boot();
            }
        }
        if pending_sync > 0 {
            self.sync_peripherals(machine, pending_sync);
        }
        total
    }

    #[inline]
    fn sync_peripherals(&mut self, machine: &mut Ps2Machine, cycles: u64) {
        let t0 = self.prof_enabled.then(std::time::Instant::now);
        machine.hw.tick_timers(cycles as u32);
        let t_iop = self.prof_enabled.then(std::time::Instant::now);
        self.iop_jit.sync_ee_cycles(machine, cycles);
        if let Some(t) = t_iop {
            self.prof_iop_ns = self.prof_iop_ns.wrapping_add(t.elapsed().as_nanos() as u64);
        }
        machine.scheduler.advance(cycles);
        machine.pump_events();
        if let Some(t) = t0 {
            self.prof_sync_ns = self
                .prof_sync_ns
                .wrapping_add(t.elapsed().as_nanos() as u64);
        }
    }

    fn execute_native_slice(&mut self, machine: &mut Ps2Machine, budget: u32) -> u32 {
        // Invalidate compiled blocks when EE flushes I-cache (`CACHE` instruction / `FlushCache`).
        if machine.ee.icache_invalidated {
            machine.ee.icache_invalidated = false;
            machine.dmac.ram_code_dirty = false;
            self.blocks.clear();
            self.l1_lut.fill(None);
            self.l1_dispatch.fill(DispatchSlot::EMPTY);
            self.code_cache.reset();
        }

        let start_pc = machine.ee.pc & !3;
        let entry = self.lookup_or_compile(machine, start_pc);

        let fastmem_limit = if machine.ee.tlb.is_identity_main_ram() {
            (MAIN_RAM_SIZE - 16) as u32
        } else {
            0
        };

        let before_insns = machine.ee.insns_executed;
        let spr_ptr = machine.mem.scratchpad_mut().as_mut_ptr();
        let mut ctx = JitRuntimeCtx {
            gpr_ptr: machine.ee.gpr.as_mut_ptr(),
            ram_ptr: machine.mem.ram_mut().as_mut_ptr(),
            machine_ptr: std::ptr::from_mut(machine),
            slow_helper: jit_interpret_one,
            fastmem_limit,
            next_pc: entry.end_pc,
            executed_insns: 0,
            budget: budget.clamp(1, 2048),
            fpr_ptr: machine.ee.fpr.as_mut_ptr(),
            hi_ptr: std::ptr::from_mut(&mut machine.ee.hi),
            lo_ptr: std::ptr::from_mut(&mut machine.ee.lo),
            fpu_acc_ptr: std::ptr::from_mut(&mut machine.ee.fpu_acc),
            fcr31_ptr: std::ptr::from_mut(&mut machine.ee.fcr31),
            spr_ptr,
            dispatch_lut: self.l1_dispatch.as_ptr(),
        };

        // SAFETY: `entry.code_offset` was emitted into `self.code_cache` for this epoch and
        // `ctx` holds valid pointers to `machine` for the synchronous duration of the call.
        unsafe {
            self.code_cache
                .call_block(entry.code_offset, std::ptr::from_mut(&mut ctx).cast::<u8>());
        }

        let block_total_insns = ctx.executed_insns as u64;
        let slow_ran = machine.ee.insns_executed.saturating_sub(before_insns);
        let native_insns = block_total_insns.saturating_sub(slow_ran);

        if native_insns > 0 {
            machine.ee.insns_executed += native_insns;
            machine.ee.cop0[9] = machine.ee.cop0[9].wrapping_add(native_insns as u32);
        }

        if entry.uses_native_next_pc {
            machine.ee.pc = ctx.next_pc;
        } else if !entry.ends_with_slow_cf {
            machine.ee.pc = entry.end_pc;
        }

        self.stats.guest_insns_executed += block_total_insns;
        ctx.executed_insns
    }

    fn compile_native_block(&mut self, machine: &Ps2Machine, start_pc: u32) -> NativeBlockEntry {
        let ir = compile_block(&machine.mem, start_pc, self.max_block_insns);
        let predicted_base = self.code_cache.next_aligned_offset();
        let mut em = X86Emitter::with_capacity(ir.ops.len() * 24 + 128);
        let mut reg_cache = RegCache::default();

        // Prologue: 5 callee-saved pushes -> 48 bytes -> 16-byte stack aligned for System V calls!
        em.push(Reg64::Rbx);
        em.push(Reg64::R12);
        em.push(Reg64::R13);
        em.push(Reg64::R14);
        em.push(Reg64::R15);

        em.mov_rr64(Reg64::Rbx, Reg64::Rdi);
        em.load64(Reg64::R12, Reg64::Rbx, 0); // gpr_ptr
        em.load64(Reg64::R13, Reg64::Rbx, 8); // ram_ptr (fastmem base)
        em.load32(Reg64::R14, Reg64::Rbx, 32); // fastmem_limit pinned in R14d!
        em.load32(Reg64::R15, Reg64::Rbx, 44); // instruction budget pinned in R15d!

        // Loop / Cross-block chain entry anchor (post-prologue!)
        let loop_body_pos = em.pos();

        let mut native_ops = 0u64;
        let mut fallback_ops = 0u64;

        for &op in &ir.ops {
            emit_ir_op(
                &mut em,
                &mut reg_cache,
                op,
                &mut native_ops,
                &mut fallback_ops,
            );
        }

        // Decrement remaining budget in R15d (no memory RMW inside hot self-loops!)
        em.sub_ri32(Reg64::R15, ir.guest_insns);

        let mut uses_native_next_pc = false;
        let mut ends_with_slow_cf = false;

        match ir.exit {
            BlockExit::Fallthrough => {
                uses_native_next_pc = true;
                reg_cache.flush_all(&mut em);
                em.store32_imm(Reg64::Rbx, 36, ir.end_pc);
            }
            BlockExit::SlowControlFlow => {
                reg_cache.flush_all(&mut em);
                ends_with_slow_cf = true;
            }
            BlockExit::Jump {
                target_pc,
                link_reg,
                link_pc,
                delay_op,
            } => {
                uses_native_next_pc = true;
                if let Some(lreg) = link_reg {
                    let h = reg_cache.write_gpr(&mut em, lreg);
                    em.mov_ri64(h, (link_pc as i32) as i64 as u64);
                }
                if let Some(ds) = delay_op {
                    emit_ir_op(
                        &mut em,
                        &mut reg_cache,
                        ds,
                        &mut native_ops,
                        &mut fallback_ops,
                    );
                }
                reg_cache.flush_all(&mut em);
                native_ops += 1;

                // Direct native self-loop OR cross-block chaining inside W^X code cache!
                if target_pc == start_pc && fallback_ops == 0 {
                    self.stats.self_chained_loops += 1;
                    em.cmp_ri32(Reg64::R15, 0);
                    em.jcc_to(Jcc::G, loop_body_pos);
                } else if let Some(target_entry) = self.blocks.get(&target_pc)
                    && !target_entry.ends_with_slow_cf
                    && predicted_base + em.pos() + 64 < self.code_cache.capacity_bytes()
                {
                    self.stats.cross_block_chains += 1;
                    em.cmp_ri32(Reg64::R15, 0);
                    em.jcc_abs_cache_offset(Jcc::G, predicted_base, target_entry.body_offset);
                }
                em.store32_imm(Reg64::Rbx, 36, target_pc);
            }
            BlockExit::JumpReg {
                reg,
                link_reg,
                link_pc,
                delay_op,
            } => {
                uses_native_next_pc = true;
                // Read target register BEFORE executing delay slot (exact MIPS semantics!)
                let target_host = reg_cache.read_gpr(&mut em, reg);
                em.store32(Reg64::Rbx, 36, target_host);
                if let Some(lreg) = link_reg {
                    let h = reg_cache.write_gpr(&mut em, lreg);
                    em.mov_ri64(h, (link_pc as i32) as i64 as u64);
                }
                if let Some(ds) = delay_op {
                    emit_ir_op(
                        &mut em,
                        &mut reg_cache,
                        ds,
                        &mut native_ops,
                        &mut fallback_ops,
                    );
                }
                reg_cache.flush_all(&mut em);
                native_ops += 1;
            }
            BlockExit::CondBranch {
                cond,
                rs,
                rt,
                taken_pc,
                fallthrough_pc,
                delay_op,
            } => {
                uses_native_next_pc = true;
                let jcc = match cond {
                    BranchCond::FpuFalse | BranchCond::FpuTrue => {
                        em.load64(Reg64::R10, Reg64::Rbx, 80); // fcr31_ptr
                        em.load32(Reg64::Rax, Reg64::R10, 0);
                        em.test_ri32(Reg64::Rax, 1 << 23);
                        if cond == BranchCond::FpuFalse {
                            Jcc::E
                        } else {
                            Jcc::Ne
                        }
                    }
                    _ => {
                        let rs_h = reg_cache.read_gpr(&mut em, rs);
                        em.mov_rr64(Reg64::Rax, rs_h);
                        if matches!(cond, BranchCond::Eq | BranchCond::Ne) {
                            let rt_h = reg_cache.read_gpr(&mut em, rt);
                            em.cmp_rr64(Reg64::Rax, rt_h);
                        } else {
                            em.test_rr64(Reg64::Rax, Reg64::Rax);
                        }
                        match cond {
                            BranchCond::Eq => Jcc::E,
                            BranchCond::Ne => Jcc::Ne,
                            BranchCond::Ltz => Jcc::L,
                            BranchCond::Gez => Jcc::Ge,
                            BranchCond::Lez => Jcc::Le,
                            BranchCond::Gtz => Jcc::G,
                            BranchCond::FpuFalse | BranchCond::FpuTrue => unreachable!(),
                        }
                    }
                };
                let taken_jump = em.jcc_rel32(jcc);
                em.store32_imm(Reg64::Rbx, 36, fallthrough_pc);
                let after_cond = em.jmp_rel32();
                em.patch_here(taken_jump);
                em.store32_imm(Reg64::Rbx, 36, taken_pc);
                em.patch_here(after_cond);

                if let Some(ds) = delay_op {
                    emit_ir_op(
                        &mut em,
                        &mut reg_cache,
                        ds,
                        &mut native_ops,
                        &mut fallback_ops,
                    );
                }
                reg_cache.flush_all(&mut em);
                native_ops += 1;

                // Self-loop chaining on conditional backward branch (`bne/beq ... -> start_pc`)!
                if taken_pc == start_pc && fallback_ops == 0 {
                    self.stats.self_chained_loops += 1;
                    em.load32(Reg64::Rax, Reg64::Rbx, 36);
                    em.cmp_ri32(Reg64::Rax, start_pc);
                    let not_loop = em.jcc_rel32(Jcc::Ne);
                    em.cmp_ri32(Reg64::R15, 0);
                    em.jcc_to(Jcc::G, loop_body_pos);
                    em.patch_here(not_loop);
                }
            }
        }

        // Inline O(1) L1 cross-block dispatch (`l1_dispatch[(next_pc >> 2) & 0xFFFF]`):
        // Keeps execution inside pure x86_64 code across branches, calls, fallthroughs,
        // and `jr $ra` returns for the entire budget without returning to Rust!
        let chainable = uses_native_next_pc && !ends_with_slow_cf && fallback_ops == 0;
        if chainable {
            em.cmp_ri32(Reg64::R15, 0);
            let budget_done = em.jcc_rel32(Jcc::Le);
            em.load32(Reg64::Rax, Reg64::Rbx, 36); // eax = next_pc
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.shr_ri32(Reg64::Rcx, 2);
            em.and_ri32(Reg64::Rcx, (L1_CACHE_SLOTS as u32) - 1);
            em.shl_ri64(Reg64::Rcx, 4); // * 16 bytes per DispatchSlot
            em.load64(Reg64::Rdx, Reg64::Rbx, 96); // rdx = l1_dispatch ptr
            em.add_rr64(Reg64::Rdx, Reg64::Rcx); // rdx = &l1_dispatch[idx]
            em.load32(Reg64::Rcx, Reg64::Rdx, 0); // ecx = slot.tag_pc
            em.cmp_rr32(Reg64::Rcx, Reg64::Rax);
            let lut_miss = em.jcc_rel32(Jcc::Ne);
            em.load64(Reg64::Rax, Reg64::Rdx, 8); // rax = slot.body_ptr
            em.jmp_r64(Reg64::Rax);
            em.patch_here(budget_done);
            em.patch_here(lut_miss);
        }

        // Epilogue: executed_insns = initial_budget - R15d
        em.load32(Reg64::Rax, Reg64::Rbx, 44);
        em.sub_rr32(Reg64::Rax, Reg64::R15);
        em.store32(Reg64::Rbx, 40, Reg64::Rax);
        em.pop(Reg64::R15);
        em.pop(Reg64::R14);
        em.pop(Reg64::R13);
        em.pop(Reg64::R12);
        em.pop(Reg64::Rbx);
        em.ret();

        let code = em.bytes();
        let code_offset = match self.code_cache.write_block(code) {
            Some(off) => off,
            None => {
                self.blocks.clear();
                self.l1_lut.fill(None);
                self.l1_dispatch.fill(DispatchSlot::EMPTY);
                self.code_cache.reset();
                self.code_cache
                    .write_block(code)
                    .expect("fresh code cache fits block")
            }
        };

        self.stats.blocks_compiled += 1;
        self.stats.cache_misses += 1;
        self.stats.code_bytes_emitted = self.code_cache.used_bytes();
        self.stats.total_fused_consts += ir.fused_const_pairs as u64;
        self.stats.total_eliminated_nops += ir.eliminated_nops as u64;
        self.stats.native_ops_emitted += native_ops;
        self.stats.fallback_ops_emitted += fallback_ops;
        self.stats.reg_cache_hits += reg_cache.hits;

        NativeBlockEntry {
            start_pc,
            code_offset,
            body_offset: code_offset + loop_body_pos,
            end_pc: ir.end_pc,
            uses_native_next_pc,
            ends_with_slow_cf,
            chainable,
        }
    }
}

fn emit_ir_op(
    em: &mut X86Emitter,
    rc: &mut RegCache,
    op: IrOp,
    native_ops: &mut u64,
    fallback_ops: &mut u64,
) {
    match op {
        IrOp::Const32 { dst, value } => {
            let h = rc.write_gpr(em, dst);
            em.mov_ri64(h, (value as i64) as u64);
            *native_ops += 1;
        }
        IrOp::AddI32 { dst, src, imm } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.add_ri32(Reg64::Rax, imm);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Add32 { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.add_rr32(Reg64::Rax, r);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Sub32 { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.sub_rr32(Reg64::Rax, r);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Add64 { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.add_rr64(Reg64::Rax, r);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Sub64 { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.sub_rr64(Reg64::Rax, r);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::And64 { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.and_rr64(Reg64::Rax, r);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Or64 { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.or_rr64(Reg64::Rax, r);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Xor64 { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.xor_rr64(Reg64::Rax, r);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::OrI64 { dst, src, imm } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.mov_ri64(Reg64::Rcx, imm);
            em.or_rr64(Reg64::Rax, Reg64::Rcx);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::AndI64 { dst, src, imm } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.mov_ri64(Reg64::Rcx, imm);
            em.and_rr64(Reg64::Rax, Reg64::Rcx);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Shl32 { dst, src, shamt } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.shl_ri32(Reg64::Rax, shamt);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Shr32 { dst, src, shamt } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.shr_ri32(Reg64::Rax, shamt);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Sar32 { dst, src, shamt } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.sar_ri32(Reg64::Rax, shamt);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::DShl32 { dst, src, shamt } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.shl_ri64(Reg64::Rax, shamt + 32);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        // === 128-bit EE MMI SIMD -> Native SSE2 ===
        IrOp::Paddw { dst, lhs, rhs }
        | IrOp::Psubw { dst, lhs, rhs }
        | IrOp::Pand { dst, lhs, rhs }
        | IrOp::Por { dst, lhs, rhs }
        | IrOp::Pxor { dst, lhs, rhs } => {
            rc.flush_and_evict(em, lhs);
            rc.flush_and_evict(em, rhs);
            rc.flush_and_evict(em, dst);
            em.movdqu_load(0, Reg64::R12, (lhs as i32) * 16);
            em.movdqu_load(1, Reg64::R12, (rhs as i32) * 16);
            match op {
                IrOp::Paddw { .. } => em.paddd_rr(0, 1),
                IrOp::Psubw { .. } => em.psubd_rr(0, 1),
                IrOp::Pand { .. } => em.pand_rr(0, 1),
                IrOp::Por { .. } => em.por_rr(0, 1),
                IrOp::Pxor { .. } => em.pxor_rr(0, 1),
                _ => {}
            }
            em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            *native_ops += 1;
        }
        // === Fastmem Loads/Stores with pinned `R14d` limit & ZERO hot-path cache flush! ===
        // Handles Cached (0x00xx), Uncached (0x20xx), Uncached Accelerated (0x30xx) Main RAM,
        // and Scratchpad (0x7000_0000..0x7000_3FF0) all natively without slow-path C calls!
        IrOp::Lw {
            pc,
            dst,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.load32_sx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.load32_sx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Sw {
            pc,
            src,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            let s = rc.read_gpr(em, src);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.store32_indexed(Reg64::R13, Reg64::Rcx, s);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.store32_indexed(Reg64::Rcx, Reg64::Rax, s);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            *native_ops += 1;
        }
        IrOp::Ld {
            pc,
            dst,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.load64_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.load64_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Sd {
            pc,
            src,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            let s = rc.read_gpr(em, src);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.store64_indexed(Reg64::R13, Reg64::Rcx, s);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.store64_indexed(Reg64::Rcx, Reg64::Rax, s);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            *native_ops += 1;
        }
        IrOp::Lq {
            pc,
            dst,
            base,
            offset,
        } => {
            rc.flush_all(em);
            em.load32(Reg64::Rax, Reg64::R12, (base as i32) * 16);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            em.and_ri32(Reg64::Rax, !0xF);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.movdqu_load_indexed(0, Reg64::R13, Reg64::Rcx);
            em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.movdqu_load_indexed(0, Reg64::Rcx, Reg64::Rax);
            em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            emit_slow_call(em, pc);
            em.patch_here(done);
            em.patch_here(spr_done);
            *native_ops += 1;
        }
        IrOp::Sq {
            pc,
            src,
            base,
            offset,
        } => {
            rc.flush_all(em);
            em.load32(Reg64::Rax, Reg64::R12, (base as i32) * 16);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            em.and_ri32(Reg64::Rax, !0xF);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.movdqu_load(0, Reg64::R12, (src as i32) * 16);
            em.movdqu_store_indexed(Reg64::R13, Reg64::Rcx, 0);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.movdqu_load(0, Reg64::R12, (src as i32) * 16);
            em.movdqu_store_indexed(Reg64::Rcx, Reg64::Rax, 0);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            emit_slow_call(em, pc);
            em.patch_here(done);
            em.patch_here(spr_done);
            *native_ops += 1;
        }
        IrOp::Slt { dst, lhs, rhs } | IrOp::Sltu { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.cmp_rr64(Reg64::Rax, r);
            if matches!(op, IrOp::Slt { .. }) {
                em.setl_al();
            } else {
                em.setb_al();
            }
            em.movzx_eax_al();
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Slti { dst, src, imm } | IrOp::Sltiu { dst, src, imm } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.mov_ri64(Reg64::Rcx, (imm as i64) as u64);
            em.cmp_rr64(Reg64::Rax, Reg64::Rcx);
            if matches!(op, IrOp::Slti { .. }) {
                em.setl_al();
            } else {
                em.setb_al();
            }
            em.movzx_eax_al();
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Mfc1 { rt, fs } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32_sx(Reg64::Rax, Reg64::R10, (fs as i32) * 4);
            let d = rc.write_gpr(em, rt);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Mtc1 { rt, fs } => {
            let s = rc.read_gpr(em, rt);
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.store32(Reg64::R10, (fs as i32) * 4, s);
            *native_ops += 1;
        }
        IrOp::FAddS { fd, fs, ft }
        | IrOp::FSubS { fd, fs, ft }
        | IrOp::FMulS { fd, fs, ft }
        | IrOp::FDivS { fd, fs, ft }
        | IrOp::FMaxS { fd, fs, ft }
        | IrOp::FMinS { fd, fs, ft } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.movss_load(0, Reg64::R10, (fs as i32) * 4);
            em.movss_load(1, Reg64::R10, (ft as i32) * 4);
            match op {
                IrOp::FAddS { .. } => em.addss_rr(0, 1),
                IrOp::FSubS { .. } => em.subss_rr(0, 1),
                IrOp::FMulS { .. } => em.mulss_rr(0, 1),
                IrOp::FDivS { .. } => em.divss_rr(0, 1),
                IrOp::FMaxS { .. } => em.maxss_rr(0, 1),
                IrOp::FMinS { .. } => em.minss_rr(0, 1),
                _ => unreachable!(),
            }
            em.movss_store(Reg64::R10, (fd as i32) * 4, 0);
            *native_ops += 1;
        }
        IrOp::FSqrtS { fd, ft } => {
            // PS2 EE SQRT.S operates on |ft|
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32(Reg64::Rax, Reg64::R10, (ft as i32) * 4);
            em.and_ri32(Reg64::Rax, 0x7FFF_FFFF);
            em.movd_xmm_r32(0, Reg64::Rax);
            em.sqrtss_rr(0, 0);
            em.movss_store(Reg64::R10, (fd as i32) * 4, 0);
            *native_ops += 1;
        }
        IrOp::FAbsS { fd, fs } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32(Reg64::Rax, Reg64::R10, (fs as i32) * 4);
            em.and_ri32(Reg64::Rax, 0x7FFF_FFFF);
            em.store32(Reg64::R10, (fd as i32) * 4, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::FMovS { fd, fs } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32(Reg64::Rax, Reg64::R10, (fs as i32) * 4);
            em.store32(Reg64::R10, (fd as i32) * 4, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::FNegS { fd, fs } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32(Reg64::Rax, Reg64::R10, (fs as i32) * 4);
            em.xor_ri32(Reg64::Rax, 0x8000_0000);
            em.store32(Reg64::R10, (fd as i32) * 4, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Lwc1 {
            pc,
            ft,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.load32_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx);
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.store32(Reg64::R10, (ft as i32) * 4, Reg64::Rdx);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.load32_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.store32(Reg64::R10, (ft as i32) * 4, Reg64::Rdx);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            *native_ops += 1;
        }
        IrOp::Swc1 {
            pc,
            ft,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32(Reg64::Rdx, Reg64::R10, (ft as i32) * 4);
            em.store32_indexed(Reg64::R13, Reg64::Rcx, Reg64::Rdx);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32(Reg64::Rdx, Reg64::R10, (ft as i32) * 4);
            em.store32_indexed(Reg64::Rcx, Reg64::Rax, Reg64::Rdx);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            *native_ops += 1;
        }
        IrOp::XorI64 { dst, src, imm } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.mov_ri64(Reg64::Rcx, imm);
            em.xor_rr64(Reg64::Rax, Reg64::Rcx);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Nor64 { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr64(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.or_rr64(Reg64::Rax, r);
            em.not64(Reg64::Rax);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Movz { dst, src, cond } | IrOp::Movn { dst, src, cond } => {
            let cur = rc.read_gpr(em, dst);
            em.mov_rr64(Reg64::Rax, cur);
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rcx, s);
            let c = rc.read_gpr(em, cond);
            em.test_rr64(c, c);
            if matches!(op, IrOp::Movz { .. }) {
                em.cmovz_rr64(Reg64::Rax, Reg64::Rcx);
            } else {
                em.cmovnz_rr64(Reg64::Rax, Reg64::Rcx);
            }
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::ShlV32 {
            dst,
            src,
            shamt_reg,
        }
        | IrOp::ShrV32 {
            dst,
            src,
            shamt_reg,
        }
        | IrOp::SarV32 {
            dst,
            src,
            shamt_reg,
        } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            let sh = rc.read_gpr(em, shamt_reg);
            em.mov_rr64(Reg64::Rcx, sh);
            match op {
                IrOp::ShlV32 { .. } => em.shl32_cl(Reg64::Rax),
                IrOp::ShrV32 { .. } => em.shr32_cl(Reg64::Rax),
                IrOp::SarV32 { .. } => em.sar32_cl(Reg64::Rax),
                _ => unreachable!(),
            }
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Mult { dst, lhs, rhs } | IrOp::Multu { dst, lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            if matches!(op, IrOp::Mult { .. }) {
                em.movsxd_rr(Reg64::Rax, l);
            } else {
                em.mov_rr32(Reg64::Rax, l);
            }
            let r = rc.read_gpr(em, rhs);
            if matches!(op, IrOp::Mult { .. }) {
                em.movsxd_rr(Reg64::Rcx, r);
            } else {
                em.mov_rr32(Reg64::Rcx, r);
            }
            em.imul_rr64(Reg64::Rax, Reg64::Rcx);
            // lo = sign_ext_32(eax)
            em.movsxd_rr(Reg64::Rdx, Reg64::Rax);
            em.load64(Reg64::R10, Reg64::Rbx, 64); // lo_ptr
            em.store64(Reg64::R10, 0, Reg64::Rdx);
            // hi = sign_ext_32(rax >> 32)
            em.shr64_imm(Reg64::Rax, 32);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            em.load64(Reg64::R10, Reg64::Rbx, 56); // hi_ptr
            em.store64(Reg64::R10, 0, Reg64::Rax);
            if dst != 0 {
                let d = rc.write_gpr(em, dst);
                em.mov_rr64(d, Reg64::Rdx);
            }
            *native_ops += 1;
        }
        IrOp::Mfhi { dst } => {
            em.load64(Reg64::R10, Reg64::Rbx, 56);
            em.load64(Reg64::Rax, Reg64::R10, 0);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Mflo { dst } => {
            em.load64(Reg64::R10, Reg64::Rbx, 64);
            em.load64(Reg64::Rax, Reg64::R10, 0);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Mthi { src } => {
            let s = rc.read_gpr(em, src);
            em.load64(Reg64::R10, Reg64::Rbx, 56);
            em.store64(Reg64::R10, 0, s);
            *native_ops += 1;
        }
        IrOp::Mtlo { src } => {
            let s = rc.read_gpr(em, src);
            em.load64(Reg64::R10, Reg64::Rbx, 64);
            em.store64(Reg64::R10, 0, s);
            *native_ops += 1;
        }
        IrOp::Lb {
            pc,
            dst,
            base,
            offset,
        }
        | IrOp::Lbu {
            pc,
            dst,
            base,
            offset,
        }
        | IrOp::Lh {
            pc,
            dst,
            base,
            offset,
        }
        | IrOp::Lhu {
            pc,
            dst,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            match op {
                IrOp::Lb { .. } => em.load8_sx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx),
                IrOp::Lbu { .. } => em.load8_zx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx),
                IrOp::Lh { .. } => em.load16_sx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx),
                IrOp::Lhu { .. } => em.load16_zx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx),
                _ => unreachable!(),
            }
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            match op {
                IrOp::Lb { .. } => em.load8_sx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax),
                IrOp::Lbu { .. } => em.load8_zx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax),
                IrOp::Lh { .. } => em.load16_sx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax),
                IrOp::Lhu { .. } => em.load16_zx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax),
                _ => unreachable!(),
            }
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Sb {
            pc,
            src,
            base,
            offset,
        }
        | IrOp::Sh {
            pc,
            src,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            let s = rc.read_gpr(em, src);
            em.mov_rr32(Reg64::R10, s);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            match op {
                IrOp::Sb { .. } => em.store8_indexed(Reg64::R13, Reg64::Rcx, Reg64::R10),
                IrOp::Sh { .. } => em.store16_indexed(Reg64::R13, Reg64::Rcx, Reg64::R10),
                _ => unreachable!(),
            }
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            match op {
                IrOp::Sb { .. } => em.store8_indexed(Reg64::Rcx, Reg64::Rax, Reg64::R10),
                IrOp::Sh { .. } => em.store16_indexed(Reg64::Rcx, Reg64::Rax, Reg64::R10),
                _ => unreachable!(),
            }
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            *native_ops += 1;
        }
        IrOp::FAddAS { fs, ft } | IrOp::FSubAS { fs, ft } | IrOp::FMulAS { fs, ft } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48); // fpr_ptr
            em.movss_load(0, Reg64::R10, (fs as i32) * 4);
            em.movss_load(1, Reg64::R10, (ft as i32) * 4);
            match op {
                IrOp::FAddAS { .. } => em.addss_rr(0, 1),
                IrOp::FSubAS { .. } => em.subss_rr(0, 1),
                IrOp::FMulAS { .. } => em.mulss_rr(0, 1),
                _ => unreachable!(),
            }
            em.load64(Reg64::R10, Reg64::Rbx, 72); // fpu_acc_ptr
            em.movss_store(Reg64::R10, 0, 0);
            *native_ops += 1;
        }
        IrOp::FMaddS { fd, fs, ft } | IrOp::FMsubS { fd, fs, ft } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.movss_load(1, Reg64::R10, (fs as i32) * 4);
            em.movss_load(2, Reg64::R10, (ft as i32) * 4);
            em.mulss_rr(1, 2); // xmm1 = fs * ft
            em.load64(Reg64::Rdx, Reg64::Rbx, 72); // fpu_acc_ptr
            em.movss_load(0, Reg64::Rdx, 0); // xmm0 = acc
            if matches!(op, IrOp::FMaddS { .. }) {
                em.addss_rr(0, 1);
            } else {
                em.subss_rr(0, 1);
            }
            em.movss_store(Reg64::R10, (fd as i32) * 4, 0);
            *native_ops += 1;
        }
        IrOp::FMaddAS { fs, ft } | IrOp::FMsubAS { fs, ft } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.movss_load(1, Reg64::R10, (fs as i32) * 4);
            em.movss_load(2, Reg64::R10, (ft as i32) * 4);
            em.mulss_rr(1, 2);
            em.load64(Reg64::Rdx, Reg64::Rbx, 72);
            em.movss_load(0, Reg64::Rdx, 0);
            if matches!(op, IrOp::FMaddAS { .. }) {
                em.addss_rr(0, 1);
            } else {
                em.subss_rr(0, 1);
            }
            em.movss_store(Reg64::Rdx, 0, 0);
            *native_ops += 1;
        }
        IrOp::FCvtSW { fd, fs } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32(Reg64::Rax, Reg64::R10, (fs as i32) * 4);
            em.cvtsi2ss_xmm_r32(0, Reg64::Rax);
            em.movss_store(Reg64::R10, (fd as i32) * 4, 0);
            *native_ops += 1;
        }
        IrOp::FCvtWS { fd, fs } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.movss_load(0, Reg64::R10, (fs as i32) * 4);
            em.cvttss2si_r32_xmm(Reg64::Rax, 0);
            em.store32(Reg64::R10, (fd as i32) * 4, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::FCmpEqS { fs, ft } | IrOp::FCmpLtS { fs, ft } | IrOp::FCmpLeS { fs, ft } => {
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.movss_load(0, Reg64::R10, (fs as i32) * 4);
            em.movss_load(1, Reg64::R10, (ft as i32) * 4);
            em.ucomiss_rr(0, 1);
            match op {
                IrOp::FCmpEqS { .. } => em.sete_al(),
                IrOp::FCmpLtS { .. } => em.setb_al(),
                IrOp::FCmpLeS { .. } => em.setbe_al(),
                _ => unreachable!(),
            }
            em.setnp_cl();
            em.movzx_eax_al();
            em.movzx_ecx_cl();
            em.and_rr32(Reg64::Rax, Reg64::Rcx);
            em.shl32_imm8(Reg64::Rax, 23);
            em.load64(Reg64::R10, Reg64::Rbx, 80); // fcr31_ptr
            em.load32(Reg64::Rdx, Reg64::R10, 0);
            em.and_ri32(Reg64::Rdx, !(1 << 23));
            em.or_rr32(Reg64::Rdx, Reg64::Rax);
            em.store32(Reg64::R10, 0, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::DAddI64 { dst, src, imm } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            em.mov_ri64(Reg64::Rcx, (imm as i64) as u64);
            em.add_rr64(Reg64::Rax, Reg64::Rcx);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::DShl { dst, src, shamt } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            if shamt != 0 {
                em.shl64_imm(Reg64::Rax, shamt);
            }
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::DShr { dst, src, shamt } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            if shamt != 0 {
                em.shr64_imm(Reg64::Rax, shamt);
            }
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::DSar { dst, src, shamt } => {
            let s = rc.read_gpr(em, src);
            em.mov_rr64(Reg64::Rax, s);
            if shamt != 0 {
                em.sar64_imm(Reg64::Rax, shamt);
            }
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::Div { lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr32(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.mov_rr32(Reg64::Rcx, r);
            // Guard den == 0
            em.cmp_ri32(Reg64::Rcx, 0);
            let is_zero = em.jcc_rel32(Jcc::E);
            // Guard num == i32::MIN && den == -1
            em.cmp_ri32(Reg64::Rax, i32::MIN as u32);
            let normal1 = em.jcc_rel32(Jcc::Ne);
            em.cmp_ri32(Reg64::Rcx, (-1i32) as u32);
            let normal2 = em.jcc_rel32(Jcc::Ne);
            // Overflow case: lo = sign_ext(i32::MIN), hi = 0
            em.mov_ri64(Reg64::Rax, (i32::MIN as i64) as u64);
            em.mov_ri64(Reg64::Rdx, 0);
            let done_ovf = em.jmp_rel32();
            // Zero divisor case: hi = sign_ext(num), lo = (num >= 0) ? -1 : 1
            em.patch_here(is_zero);
            em.movsxd_rr(Reg64::Rdx, Reg64::Rax);
            em.test_rr64(Reg64::Rdx, Reg64::Rdx);
            em.mov_ri64(Reg64::Rax, u64::MAX);
            let non_neg = em.jcc_rel32(Jcc::Ge);
            em.mov_ri64(Reg64::Rax, 1);
            em.patch_here(non_neg);
            let done_zero = em.jmp_rel32();
            // Normal signed division
            em.patch_here(normal1);
            em.patch_here(normal2);
            em.cdq();
            em.idiv_r32(Reg64::Rcx);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            em.movsxd_rr(Reg64::Rdx, Reg64::Rdx);
            em.patch_here(done_ovf);
            em.patch_here(done_zero);
            em.load64(Reg64::R10, Reg64::Rbx, 64); // lo_ptr
            em.store64(Reg64::R10, 0, Reg64::Rax);
            em.load64(Reg64::R10, Reg64::Rbx, 56); // hi_ptr
            em.store64(Reg64::R10, 0, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Divu { lhs, rhs } => {
            let l = rc.read_gpr(em, lhs);
            em.mov_rr32(Reg64::Rax, l);
            let r = rc.read_gpr(em, rhs);
            em.mov_rr32(Reg64::Rcx, r);
            em.cmp_ri32(Reg64::Rcx, 0);
            let is_zero = em.jcc_rel32(Jcc::E);
            em.xor_edx_edx();
            em.div_r32(Reg64::Rcx);
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            em.movsxd_rr(Reg64::Rdx, Reg64::Rdx);
            let done = em.jmp_rel32();
            em.patch_here(is_zero);
            em.movsxd_rr(Reg64::Rdx, Reg64::Rax);
            em.mov_ri64(Reg64::Rax, u64::MAX);
            em.patch_here(done);
            em.load64(Reg64::R10, Reg64::Rbx, 64); // lo_ptr
            em.store64(Reg64::R10, 0, Reg64::Rax);
            em.load64(Reg64::R10, Reg64::Rbx, 56); // hi_ptr
            em.store64(Reg64::R10, 0, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Lwu {
            pc,
            dst,
            base,
            offset,
        } => {
            let b = rc.read_gpr(em, base);
            em.mov_rr32(Reg64::Rax, b);
            if offset != 0 {
                em.add_ri32(Reg64::Rax, offset as i32);
            }
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0xDFFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let slow = em.jae_rel32();
            let ram_hit = em.pos();
            em.load32_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            em.jcc_to(Jcc::B, ram_hit);
            em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = em.jcc_rel32(Jcc::E);
            em.sub_ri32(Reg64::Rax, 0x7000_0000);
            em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = em.jae_rel32();
            em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            em.load32_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
            let spr_done = em.jmp_rel32();
            em.patch_here(spr_miss0);
            em.patch_here(spr_miss1);
            rc.emit_cold_spill(em);
            emit_slow_call(em, pc);
            em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(em);
            em.patch_here(done);
            em.patch_here(spr_done);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::InterpretOne { pc } => {
            rc.flush_all(em);
            emit_slow_call(em, pc);
            *fallback_ops += 1;
        }
    }
}
