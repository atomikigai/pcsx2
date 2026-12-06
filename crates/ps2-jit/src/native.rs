//! Tier-2 Native x86_64/SSE2 bare-metal Dynarec backend with:
//! - Block-local host register caching (`R8`, `R9`, `R11`) to eliminate GPR load/store stalls
//! - Native branch & jump lowering (`J`, `JAL`, `JR`, `BEQ`, `BNE`, `BLTZ`, `BGEZ`, `BLEZ`, `BGTZ`)
//! - Direct native self-loop chaining inside `mmap` W^X code (zero Rust dispatch overhead)
//! - Direct-mapped L1 block LUT (`4096` slots, O(1) lookup with zero hashing)
//! - Fastmem direct EE RAM lowering with pinned `R14` limit and automatic TLB/MMIO fallback

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use ps2_core::{MAIN_RAM_SIZE, Ps2Machine};

use crate::code_buffer::ExecCodeCache;
use crate::iop_jit::IopNativeJit;
use crate::ir::{
    BlockExit, BranchCond, IrOp, MmiMulKind, MmiPackKind, MmiShiftKind, MmiShuffleKind,
    MmiVec2Kind, compile_block,
};
use crate::x86_emitter::{Jcc, Reg64, X86Emitter};

/// Zero-SipHash multiplicative hasher for `u32` MIPS PC keys in the JIT block map.
#[derive(Default)]
struct PcFxHasher(u64);

impl Hasher for PcFxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type PcHashMap<V> = HashMap<u32, V, BuildHasherDefault<PcFxHasher>>;

const L1_CACHE_SLOTS: usize = 65_536;
const L1_DISPATCH_SLOTS: usize = 65_536;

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
/// - `104`: `vu0_vf_ptr` (`*mut [f32; 4]`, points to `machine.vu0.vf[0]`)
/// - `112`: `vu0_acc_ptr` (`*mut [f32; 4]`, points to `machine.vu0.acc`)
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
    vu0_vf_ptr: *mut [f32; 4],
    vu0_acc_ptr: *mut [f32; 4],
    hi1_ptr: *mut u64,
    lo1_ptr: *mut u64,
    cop0_ptr: *const u32,
    sa_ptr: *const u32,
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
    /// Full code-cache flushes by cause: hot region full, verified I-cache change, RAM patch.
    pub flushes_capacity: u64,
    pub flushes_icache: u64,
    pub flushes_page: u64,
}

#[derive(Debug, Clone, Copy)]
struct NativeBlockEntry {
    start_pc: u32,
    code_offset: usize,
    body_offset: usize,
    end_pc: u32,
    code_hash: u64,
    word_count: u16,
    uses_native_next_pc: bool,
    ends_with_slow_cf: bool,
    chainable: bool,
}

/// 5-slot block-local host register cache (`R8`, `R9`, `R11`, `Rsi`, `Rdi`) eliminating redundant
/// `[r12 + reg*16]` reloads and store-to-load forwarding stalls inside hot blocks.
#[derive(Default)]
struct RegCache {
    slots: [Option<CachedReg>; 5],
    lru_clock: u32,
    pub hits: u64,
}

#[derive(Clone, Copy)]
struct CachedReg {
    guest: u8,
    dirty: bool,
    last_used: u32,
}

const CACHE_HOST_REGS: [Reg64; 5] = [Reg64::R8, Reg64::R9, Reg64::R11, Reg64::Rsi, Reg64::Rdi];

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
    l1_dispatch: Box<[DispatchSlot; L1_DISPATCH_SLOTS]>,
    blocks: PcHashMap<NativeBlockEntry>,
    pending_links: PcHashMap<Vec<usize>>,
    pub iop_jit: IopNativeJit,
    pub stats: NativeJitStats,
    pub prof_enabled: bool,
    pub prof_iop_ns: u64,
    pub prof_sync_ns: u64,
    pending_icache_verify: bool,
    pending_icache_pc: u32,
    max_block_insns: usize,
}

impl NativeJit {
    /// Creates a new Tier-2 native Dynarec with a `code_cache_bytes` W^X `mmap` code cache,
    /// split 50/50 into a hot block region and an out-of-line cold slow-path stub region.
    pub fn new(code_cache_bytes: usize) -> Result<Self, String> {
        let cap = code_cache_bytes.max(128 * 1024);
        Ok(Self {
            code_cache: ExecCodeCache::new_split(cap, cap / 2)?,
            l1_lut: vec![None; L1_CACHE_SLOTS]
                .into_boxed_slice()
                .try_into()
                .expect("L1 LUT exact size"),
            l1_dispatch: vec![DispatchSlot::EMPTY; L1_DISPATCH_SLOTS]
                .into_boxed_slice()
                .try_into()
                .expect("L1 dispatch exact size"),
            blocks: PcHashMap::with_capacity_and_hasher(2048, BuildHasherDefault::default()),
            pending_links: PcHashMap::default(),
            iop_jit: IopNativeJit::new(2 * 1024 * 1024)?,
            stats: NativeJitStats::default(),
            prof_enabled: false,
            prof_iop_ns: 0,
            prof_sync_ns: 0,
            pending_icache_verify: false,
            pending_icache_pc: 0,
            max_block_insns: 64,
        })
    }

    #[inline]
    fn l1_lut_idx(pc: u32) -> usize {
        (((pc >> 2) ^ (pc >> 18)) as usize) & (L1_CACHE_SLOTS - 1)
    }

    #[inline]
    fn l1_dispatch_idx(pc: u32) -> usize {
        (((pc >> 2) ^ (pc >> 18)) as usize) & (L1_DISPATCH_SLOTS - 1)
    }

    fn clear_dispatch_from_blocks(&mut self) {
        for &pc in self.blocks.keys() {
            self.l1_dispatch[Self::l1_dispatch_idx(pc)] = DispatchSlot::EMPTY;
        }
    }

    pub fn clear(&mut self) {
        self.clear_dispatch_from_blocks();
        self.blocks.clear();
        self.pending_links.clear();
        self.l1_lut.fill(None);
        self.code_cache.reset();
        self.iop_jit.clear();
        self.pending_icache_verify = false;
        self.stats = NativeJitStats::default();
    }

    #[inline]
    fn hash_guest_words(machine: &Ps2Machine, start_pc: u32, word_count: u16) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        let paddr = (start_pc & 0x1FFF_FFFF) as usize;
        let n = word_count as usize;
        if machine.ee.tlb.is_identity_main_ram() && paddr + n * 4 <= MAIN_RAM_SIZE {
            let ram = machine.mem.ram();
            for i in 0..n {
                let off = paddr + i * 4;
                let w = u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
                h ^= w as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        } else {
            for i in 0..n {
                let w = machine.mem.fetch_u32(start_pc.wrapping_add((i * 4) as u32));
                h ^= w as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        h
    }

    fn any_compiled_ram_block_modified(&self, machine: &Ps2Machine) -> bool {
        let identity = machine.ee.tlb.is_identity_main_ram();
        let ram = machine.mem.ram();
        for entry in self.blocks.values() {
            let paddr = (entry.start_pc & 0x1FFF_FFFF) as usize;
            if paddr >= MAIN_RAM_SIZE {
                // BIOS ROM is read-only.
                continue;
            }
            let n = entry.word_count as usize;
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            if identity && paddr + n * 4 <= MAIN_RAM_SIZE {
                for i in 0..n {
                    let off = paddr + i * 4;
                    let w =
                        u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
                    h ^= w as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
            } else {
                for i in 0..n {
                    let w = machine
                        .mem
                        .fetch_u32(entry.start_pc.wrapping_add((i * 4) as u32));
                    h ^= w as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            if h != entry.code_hash {
                return true;
            }
        }
        false
    }

    pub fn invalidate_page(&mut self, addr: u32) {
        let page = addr & !0xFFF;
        let has_hit = self
            .blocks
            .keys()
            .any(|&start_pc| (start_pc & !0xFFF) == page);
        if has_hit {
            self.stats.flushes_page += 1;
            // Direct cross-block links in the hot code cache may target blocks on `page`;
            // flush the code cache so no stale direct jump survives a live RAM hot-patch.
            self.clear_dispatch_from_blocks();
            self.blocks.clear();
            self.pending_links.clear();
            self.l1_lut.fill(None);
            self.code_cache.reset();
        }
    }

    #[inline]
    fn set_l1_slot(&mut self, entry: NativeBlockEntry) {
        let lut_idx = Self::l1_lut_idx(entry.start_pc);
        let disp_idx = Self::l1_dispatch_idx(entry.start_pc);
        self.l1_lut[lut_idx] = Some(entry);
        self.l1_dispatch[disp_idx] = if entry.chainable {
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
        let idx = Self::l1_lut_idx(start_pc);
        if let Some(entry) = self.l1_lut[idx]
            && entry.start_pc == start_pc
        {
            self.stats.cache_hits += 1;
            return entry;
        }
        if let Some(&entry) = self.blocks.get(&start_pc) {
            self.set_l1_slot(entry);
            self.stats.cache_hits += 1;
            return entry;
        }
        let compiled = self.compile_native_block(machine, start_pc);
        self.blocks.insert(start_pc, compiled);
        self.set_l1_slot(compiled);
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
        const PERIPH_SYNC_QUANTUM: u64 = 8192;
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
        // Coalesce I-cache invalidation bursts (e.g. BIOS `FlushCache(2)` 256-line `CACHE 0x07`
        // loops) and only flush the native code cache when at least one compiled RAM block's
        // instruction words actually changed. Eliminates millions of spurious recompiles during
        // DVD audio/world streaming while preserving 100% accuracy for overlays & SMC.
        if machine.ee.icache_invalidated {
            machine.ee.icache_invalidated = false;
            machine.dmac.ram_code_dirty = false;
            self.pending_icache_verify = true;
            self.pending_icache_pc = machine.ee.last_icache_pc;
        }

        let start_pc = machine.ee.pc & !3;
        if self.pending_icache_verify {
            let near_cache_loop = start_pc.abs_diff(self.pending_icache_pc) <= 64;
            let flush = if !near_cache_loop {
                self.pending_icache_verify = false;
                self.any_compiled_ram_block_modified(machine)
            } else if let Some(&entry) = self.blocks.get(&start_pc) {
                Self::hash_guest_words(machine, entry.start_pc, entry.word_count) != entry.code_hash
            } else {
                false
            };
            if flush {
                self.pending_icache_verify = false;
                self.stats.flushes_icache += 1;
                self.clear_dispatch_from_blocks();
                self.blocks.clear();
                self.pending_links.clear();
                self.l1_lut.fill(None);
                self.code_cache.reset();
            }
        }
        let entry = self.lookup_or_compile(machine, start_pc);

        let fastmem_limit = if machine.ee.tlb.is_identity_main_ram() {
            (MAIN_RAM_SIZE - 16) as u32
        } else {
            0
        };

        let before_insns = machine.ee.insns_executed;
        let spr_ptr = machine.mem.scratchpad_mut().as_mut_ptr();
        let vu0_vf_ptr = machine.vu0.vf.as_mut_ptr();
        let vu0_acc_ptr = std::ptr::from_mut(&mut machine.vu0.acc);
        let mut ctx = JitRuntimeCtx {
            gpr_ptr: machine.ee.gpr.as_mut_ptr(),
            ram_ptr: machine.mem.ram_mut().as_mut_ptr(),
            machine_ptr: std::ptr::from_mut(machine),
            slow_helper: jit_interpret_one,
            fastmem_limit,
            next_pc: entry.end_pc,
            executed_insns: 0,
            budget: budget.clamp(1, 8192),
            fpr_ptr: machine.ee.fpr.as_mut_ptr(),
            hi_ptr: std::ptr::from_mut(&mut machine.ee.hi),
            lo_ptr: std::ptr::from_mut(&mut machine.ee.lo),
            fpu_acc_ptr: std::ptr::from_mut(&mut machine.ee.fpu_acc),
            fcr31_ptr: std::ptr::from_mut(&mut machine.ee.fcr31),
            spr_ptr,
            dispatch_lut: self.l1_dispatch.as_ptr(),
            vu0_vf_ptr,
            vu0_acc_ptr,
            hi1_ptr: std::ptr::from_mut(&mut machine.ee.hi1),
            lo1_ptr: std::ptr::from_mut(&mut machine.ee.lo1),
            cop0_ptr: machine.ee.cop0.as_ptr(),
            sa_ptr: std::ptr::from_ref(&machine.ee.sa),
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
        // Ensure both hot and cold regions have ample room BEFORE emitting so all hot<->cold
        // PC-relative offsets are exact with zero post-pass relocation!
        if self.code_cache.next_aligned_offset() + 32_768 > self.code_cache.hot_capacity_bytes()
            || self.code_cache.next_aligned_cold_offset() + 65_536
                > self.code_cache.capacity_bytes()
        {
            self.stats.flushes_capacity += 1;
            self.clear_dispatch_from_blocks();
            self.blocks.clear();
            self.pending_links.clear();
            self.l1_lut.fill(None);
            self.code_cache.reset();
        }
        let predicted_base = self.code_cache.next_aligned_offset();
        let cold_base = self.code_cache.next_aligned_cold_offset();
        let mut em = X86Emitter::with_capacity(ir.ops.len() * 16 + 128);
        let mut cold = ColdStubs {
            em: X86Emitter::with_capacity(256),
            hot_base: predicted_base,
            cold_base,
            spr_bases: (1..32).fold(0u32, |mask, r| {
                let in_spr = (machine.ee.gpr[r] as u32).wrapping_sub(0x7000_0000) < 0x4000;
                mask | (u32::from(in_spr) << r)
            }),
        };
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
                &mut cold,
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
        let mut needs_indirect_dispatch = false;
        let mut new_pending_links: Vec<(u32, usize)> = Vec::new();
        let can_direct_link = !ir.has_sys_fallback;

        // Emits a 6-byte direct PC-relative `jg target_body` if budget remains (`R15d > 0`).
        // If `target_pc` is not compiled yet, emits a `jg +0` placeholder and queues it for
        // instant O(1) back-patching the moment `target_pc` is compiled!
        let emit_direct_link = |em: &mut X86Emitter,
                                target_pc: u32,
                                blocks: &PcHashMap<NativeBlockEntry>,
                                stats: &mut NativeJitStats,
                                pending: &mut Vec<(u32, usize)>| {
            if !can_direct_link {
                return;
            }
            if target_pc == start_pc {
                stats.self_chained_loops += 1;
                em.cmp_ri32(Reg64::R15, 0);
                em.jcc_to(Jcc::G, loop_body_pos);
            } else if let Some(target_entry) = blocks.get(&target_pc)
                && target_entry.chainable
            {
                stats.cross_block_chains += 1;
                em.cmp_ri32(Reg64::R15, 0);
                em.jcc_abs_cache_offset(Jcc::G, predicted_base, target_entry.body_offset);
            } else {
                em.cmp_ri32(Reg64::R15, 0);
                let patch = em.jcc_rel32(Jcc::G);
                pending.push((target_pc, predicted_base + patch.disp_offset()));
            }
        };

        match ir.exit {
            BlockExit::Fallthrough => {
                uses_native_next_pc = true;
                reg_cache.flush_all(&mut em);
                emit_direct_link(
                    &mut em,
                    ir.end_pc,
                    &self.blocks,
                    &mut self.stats,
                    &mut new_pending_links,
                );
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
                        &mut cold,
                        &mut reg_cache,
                        ds,
                        &mut native_ops,
                        &mut fallback_ops,
                    );
                }
                reg_cache.flush_all(&mut em);
                native_ops += 1;

                emit_direct_link(
                    &mut em,
                    target_pc,
                    &self.blocks,
                    &mut self.stats,
                    &mut new_pending_links,
                );
                em.store32_imm(Reg64::Rbx, 36, target_pc);
            }
            BlockExit::JumpReg {
                reg,
                link_reg,
                link_pc,
                delay_op,
            } => {
                uses_native_next_pc = true;
                needs_indirect_dispatch = true;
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
                        &mut cold,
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
                likely,
            } => {
                uses_native_next_pc = true;
                // Load branch operands into scratch regs BEFORE flushing so `flush_all` never
                // disturbs EFLAGS and we can branch directly to linked taken/fallthrough blocks!
                let jcc = match cond {
                    BranchCond::FpuFalse | BranchCond::FpuTrue => {
                        em.load64(Reg64::R10, Reg64::Rbx, 80); // fcr31_ptr
                        em.load32(Reg64::Rax, Reg64::R10, 0);
                        if likely || delay_op.is_none() {
                            reg_cache.flush_all(&mut em);
                        }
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
                            em.mov_rr64(Reg64::Rcx, rt_h);
                            if likely || delay_op.is_none() {
                                reg_cache.flush_all(&mut em);
                            }
                            em.cmp_rr64(Reg64::Rax, Reg64::Rcx);
                        } else {
                            if likely || delay_op.is_none() {
                                reg_cache.flush_all(&mut em);
                            }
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
                if likely {
                    // Branch-Likely (`BEQL`/`BNEL`/`BC1TL`/etc.): execute delay slot ONLY if taken!
                    let taken_jump = em.jcc_rel32(jcc);
                    emit_direct_link(
                        &mut em,
                        fallthrough_pc,
                        &self.blocks,
                        &mut self.stats,
                        &mut new_pending_links,
                    );
                    em.store32_imm(Reg64::Rbx, 36, fallthrough_pc);
                    let after_cond = em.jmp_rel32();
                    em.patch_here(taken_jump);
                    if let Some(ds) = delay_op {
                        emit_ir_op(
                            &mut em,
                            &mut cold,
                            &mut reg_cache,
                            ds,
                            &mut native_ops,
                            &mut fallback_ops,
                        );
                        reg_cache.flush_all(&mut em);
                    }
                    emit_direct_link(
                        &mut em,
                        taken_pc,
                        &self.blocks,
                        &mut self.stats,
                        &mut new_pending_links,
                    );
                    em.store32_imm(Reg64::Rbx, 36, taken_pc);
                    em.patch_here(after_cond);
                    native_ops += 1;
                } else if delay_op.is_none() {
                    // Common NOP delay slot: zero `[rbx+36]` traffic on direct-linked fast paths!
                    let taken_jump = em.jcc_rel32(jcc);
                    emit_direct_link(
                        &mut em,
                        fallthrough_pc,
                        &self.blocks,
                        &mut self.stats,
                        &mut new_pending_links,
                    );
                    em.store32_imm(Reg64::Rbx, 36, fallthrough_pc);
                    let after_cond = em.jmp_rel32();
                    em.patch_here(taken_jump);
                    emit_direct_link(
                        &mut em,
                        taken_pc,
                        &self.blocks,
                        &mut self.stats,
                        &mut new_pending_links,
                    );
                    em.store32_imm(Reg64::Rbx, 36, taken_pc);
                    em.patch_here(after_cond);
                    native_ops += 1;
                } else {
                    let taken_jump = em.jcc_rel32(jcc);
                    em.store32_imm(Reg64::Rbx, 36, fallthrough_pc);
                    let after_cond = em.jmp_rel32();
                    em.patch_here(taken_jump);
                    em.store32_imm(Reg64::Rbx, 36, taken_pc);
                    em.patch_here(after_cond);

                    if let Some(ds) = delay_op {
                        emit_ir_op(
                            &mut em,
                            &mut cold,
                            &mut reg_cache,
                            ds,
                            &mut native_ops,
                            &mut fallback_ops,
                        );
                    }
                    reg_cache.flush_all(&mut em);
                    native_ops += 1;

                    if can_direct_link {
                        em.load32(Reg64::Rax, Reg64::Rbx, 36);
                        em.cmp_ri32(Reg64::Rax, taken_pc);
                        let is_taken = em.jcc_rel32(Jcc::E);
                        emit_direct_link(
                            &mut em,
                            fallthrough_pc,
                            &self.blocks,
                            &mut self.stats,
                            &mut new_pending_links,
                        );
                        let to_epi = em.jmp_rel32();
                        em.patch_here(is_taken);
                        emit_direct_link(
                            &mut em,
                            taken_pc,
                            &self.blocks,
                            &mut self.stats,
                            &mut new_pending_links,
                        );
                        em.patch_here(to_epi);
                    }
                }
            }
        }

        // Inline O(1) L1 indirect dispatch (`JR`/`JALR` only — static jumps/branches use direct rel32 links!):
        let chainable = uses_native_next_pc && !ends_with_slow_cf && !ir.has_sys_fallback;
        if chainable && needs_indirect_dispatch {
            em.cmp_ri32(Reg64::R15, 0);
            let budget_done = em.jcc_rel32(Jcc::Le);
            em.load32(Reg64::Rax, Reg64::Rbx, 36); // eax = next_pc
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.shr_ri32(Reg64::Rcx, 2);
            em.mov_rr32(Reg64::Rdx, Reg64::Rax);
            em.shr_ri32(Reg64::Rdx, 18);
            em.xor_rr64(Reg64::Rcx, Reg64::Rdx);
            em.and_ri32(Reg64::Rcx, (L1_DISPATCH_SLOTS as u32) - 1);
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
        let code_offset = self
            .code_cache
            .write_block(code)
            .expect("pre-checked hot code cache fits block");
        debug_assert_eq!(code_offset, predicted_base);
        self.code_cache.register_perf_symbol(
            code_offset,
            code.len(),
            &format!("ee_jit::0x{start_pc:08X}"),
        );
        let cold_off = self
            .code_cache
            .write_cold_block(cold.em.bytes())
            .expect("pre-checked cold code cache fits stubs");
        debug_assert_eq!(cold_off, cold_base);
        self.code_cache.register_perf_symbol(
            cold_off,
            cold.em.bytes().len(),
            &format!("ee_jit_cold::0x{start_pc:08X}"),
        );

        self.stats.blocks_compiled += 1;
        self.stats.cache_misses += 1;
        self.stats.code_bytes_emitted = self.code_cache.used_bytes();
        self.stats.total_fused_consts += ir.fused_const_pairs as u64;
        self.stats.total_eliminated_nops += ir.eliminated_nops as u64;
        self.stats.native_ops_emitted += native_ops;
        self.stats.fallback_ops_emitted += fallback_ops;
        self.stats.reg_cache_hits += reg_cache.hits;

        let body_offset = code_offset + loop_body_pos;
        for (tgt_pc, patch_off) in new_pending_links {
            self.pending_links
                .entry(tgt_pc)
                .or_default()
                .push(patch_off);
        }
        if chainable && let Some(waiters) = self.pending_links.remove(&start_pc) {
            for patch_off in waiters {
                self.code_cache.patch_rel32(patch_off, body_offset);
                self.stats.cross_block_chains += 1;
            }
        }

        let word_count = ((ir.end_pc.wrapping_sub(start_pc) >> 2).clamp(1, 256)) as u16;
        let code_hash = Self::hash_guest_words(machine, start_pc, word_count);
        NativeBlockEntry {
            start_pc,
            code_offset,
            body_offset,
            end_pc: ir.end_pc,
            code_hash,
            word_count,
            uses_native_next_pc,
            ends_with_slow_cf,
            chainable,
        }
    }
}

struct ColdStubs {
    em: X86Emitter,
    hot_base: usize,
    cold_base: usize,
    /// Bit `r` is set when GPR `r` pointed into scratchpad as the block was compiled (e.g. a
    /// scratchpad stack in `$sp`); accesses based on it test scratchpad inline first instead
    /// of detouring to cold stubs. A wrong guess only costs the extra test.
    spr_bases: u32,
}

/// Inline scratchpad test for accesses whose base register pointed into scratchpad (`Rax` = guest address). On a hit it falls
/// through with `Rax` = scratchpad base and `Rcx` = offset; the returned patches go to the
/// generic RAM/cold path with `Rax` intact. Same bounds as the cold stub's scratchpad branch.
fn emit_spr_stack_check(
    em: &mut X86Emitter,
    cold: &ColdStubs,
    base: u8,
) -> Option<[crate::x86_emitter::PatchRel32; 2]> {
    if (cold.spr_bases >> (base & 31)) & 1 == 0 {
        return None;
    }
    em.mov_rr32(Reg64::Rcx, Reg64::Rax);
    em.sub_ri32(Reg64::Rcx, 0x7000_0000);
    em.cmp_ri32(Reg64::Rcx, 0x3FF0);
    let out_of_range = em.jae_rel32();
    // Fastmem off (`R14` = 0) keeps every access on the slow helper, as in the cold stub.
    em.test_rr64(Reg64::R14, Reg64::R14);
    let fastmem_off = em.jcc_rel32(Jcc::E);
    em.load64(Reg64::Rax, Reg64::Rbx, 88);
    Some([out_of_range, fastmem_off])
}

fn emit_ir_op(
    em: &mut X86Emitter,
    cold: &mut ColdStubs,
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
        IrOp::MmiVec2 { kind, dst, rs, rt } => {
            rc.flush_and_evict(em, rs);
            rc.flush_and_evict(em, rt);
            rc.flush_and_evict(em, dst);
            match kind {
                MmiVec2Kind::Pnor => {
                    em.movdqu_load(0, Reg64::R12, (rs as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rt as i32) * 16);
                    em.por_rr(0, 1);
                    em.pcmpeqd_rr(1, 1);
                    em.pxor_rr(0, 1);
                }
                MmiVec2Kind::Paddh => {
                    em.movdqu_load(0, Reg64::R12, (rs as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rt as i32) * 16);
                    em.paddw_rr(0, 1);
                }
                MmiVec2Kind::Psubh => {
                    em.movdqu_load(0, Reg64::R12, (rs as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rt as i32) * 16);
                    em.psubw_rr(0, 1);
                }
                MmiVec2Kind::Paddb => {
                    em.movdqu_load(0, Reg64::R12, (rs as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rt as i32) * 16);
                    em.paddb_rr(0, 1);
                }
                MmiVec2Kind::Psubb => {
                    em.movdqu_load(0, Reg64::R12, (rs as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rt as i32) * 16);
                    em.psubb_rr(0, 1);
                }
                MmiVec2Kind::Pcpyld => {
                    // [rs[0..64], rt[0..64]] -> punpcklqdq(xmm0=rt, xmm1=rs)
                    em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rs as i32) * 16);
                    em.punpcklqdq_rr(0, 1);
                }
                MmiVec2Kind::Pcpyud => {
                    // [rt[64..128], rs[64..128]] -> punpckhqdq(xmm0=rs, xmm1=rt)
                    em.movdqu_load(0, Reg64::R12, (rs as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rt as i32) * 16);
                    em.punpckhqdq_rr(0, 1);
                }
                MmiVec2Kind::Pextlw => {
                    em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rs as i32) * 16);
                    em.punpckldq_rr(0, 1);
                }
                MmiVec2Kind::Pextuw => {
                    em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rs as i32) * 16);
                    em.punpckhdq_rr(0, 1);
                }
                MmiVec2Kind::Pextlh => {
                    em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rs as i32) * 16);
                    em.punpcklwd_rr(0, 1);
                }
                MmiVec2Kind::Pextuh => {
                    em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rs as i32) * 16);
                    em.punpckhwd_rr(0, 1);
                }
                MmiVec2Kind::Pextlb => {
                    em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rs as i32) * 16);
                    em.punpcklbw_rr(0, 1);
                }
                MmiVec2Kind::Pextub => {
                    em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
                    em.movdqu_load(1, Reg64::R12, (rs as i32) * 16);
                    em.punpckhbw_rr(0, 1);
                }
            }
            em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            *native_ops += 1;
        }
        IrOp::MmiShift { kind, dst, src, sh } => {
            rc.flush_and_evict(em, src);
            rc.flush_and_evict(em, dst);
            em.movdqu_load(0, Reg64::R12, (src as i32) * 16);
            match kind {
                MmiShiftKind::Psllw => em.pshift_d_imm(0, 6, sh),
                MmiShiftKind::Psrlw => em.pshift_d_imm(0, 2, sh),
                MmiShiftKind::Psraw => em.pshift_d_imm(0, 4, sh),
                MmiShiftKind::Psllh => em.pshift_w_imm(0, 6, sh),
                MmiShiftKind::Psrlh => em.pshift_w_imm(0, 2, sh),
                MmiShiftKind::Psrah => em.pshift_w_imm(0, 4, sh),
            }
            em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            *native_ops += 1;
        }
        IrOp::MmiMul {
            kind,
            dst,
            lhs,
            rhs,
        } => {
            match kind {
                MmiMulKind::Mfhi1 => {
                    em.load64(Reg64::R10, Reg64::Rbx, 120);
                    em.load64(Reg64::Rax, Reg64::R10, 0);
                    let d = rc.write_gpr(em, dst);
                    em.mov_rr64(d, Reg64::Rax);
                }
                MmiMulKind::Mflo1 => {
                    em.load64(Reg64::R10, Reg64::Rbx, 128);
                    em.load64(Reg64::Rax, Reg64::R10, 0);
                    let d = rc.write_gpr(em, dst);
                    em.mov_rr64(d, Reg64::Rax);
                }
                MmiMulKind::Mthi1 => {
                    let s = rc.read_gpr(em, lhs);
                    em.load64(Reg64::R10, Reg64::Rbx, 120);
                    em.store64(Reg64::R10, 0, s);
                }
                MmiMulKind::Mtlo1 => {
                    let s = rc.read_gpr(em, lhs);
                    em.load64(Reg64::R10, Reg64::Rbx, 128);
                    em.store64(Reg64::R10, 0, s);
                }
                MmiMulKind::Mult1 | MmiMulKind::Multu1 => {
                    let signed = matches!(kind, MmiMulKind::Mult1);
                    let l = rc.read_gpr(em, lhs);
                    if signed {
                        em.movsxd_rr(Reg64::Rax, l);
                    } else {
                        em.mov_rr32(Reg64::Rax, l);
                    }
                    let r = rc.read_gpr(em, rhs);
                    if signed {
                        em.movsxd_rr(Reg64::Rcx, r);
                    } else {
                        em.mov_rr32(Reg64::Rcx, r);
                    }
                    em.imul_rr64(Reg64::Rax, Reg64::Rcx);
                    em.movsxd_rr(Reg64::Rdx, Reg64::Rax);
                    em.load64(Reg64::R10, Reg64::Rbx, 128); // lo1_ptr
                    em.store64(Reg64::R10, 0, Reg64::Rdx);
                    em.shr64_imm(Reg64::Rax, 32);
                    em.movsxd_rr(Reg64::Rax, Reg64::Rax);
                    em.load64(Reg64::R10, Reg64::Rbx, 120); // hi1_ptr
                    em.store64(Reg64::R10, 0, Reg64::Rax);
                    if dst != 0 {
                        let d = rc.write_gpr(em, dst);
                        em.mov_rr64(d, Reg64::Rdx);
                    }
                }
                MmiMulKind::Madd | MmiMulKind::Maddu | MmiMulKind::Madd1 | MmiMulKind::Maddu1 => {
                    let signed = matches!(kind, MmiMulKind::Madd | MmiMulKind::Madd1);
                    let (hi_off, lo_off) = if matches!(kind, MmiMulKind::Madd | MmiMulKind::Maddu) {
                        (56i32, 64i32)
                    } else {
                        (120i32, 128i32)
                    };
                    let l = rc.read_gpr(em, lhs);
                    if signed {
                        em.movsxd_rr(Reg64::Rax, l);
                    } else {
                        em.mov_rr32(Reg64::Rax, l);
                    }
                    let r = rc.read_gpr(em, rhs);
                    if signed {
                        em.movsxd_rr(Reg64::Rcx, r);
                    } else {
                        em.mov_rr32(Reg64::Rcx, r);
                    }
                    em.imul_rr64(Reg64::Rax, Reg64::Rcx); // rax = prod
                    // acc = ((hi as u32 as u64) << 32) | (lo as u32 as u64)
                    em.load64(Reg64::R10, Reg64::Rbx, hi_off);
                    em.load32(Reg64::Rdx, Reg64::R10, 0);
                    em.shl64_imm(Reg64::Rdx, 32);
                    em.load64(Reg64::R10, Reg64::Rbx, lo_off);
                    em.load32(Reg64::Rcx, Reg64::R10, 0);
                    em.or_rr64(Reg64::Rdx, Reg64::Rcx);
                    em.add_rr64(Reg64::Rax, Reg64::Rdx); // rax = acc + prod
                    // store lo = sign_ext_32(eax)
                    em.movsxd_rr(Reg64::Rdx, Reg64::Rax);
                    em.store64(Reg64::R10, 0, Reg64::Rdx); // R10 still holds lo_ptr!
                    // store hi = sign_ext_32(rax >> 32)
                    em.shr64_imm(Reg64::Rax, 32);
                    em.movsxd_rr(Reg64::Rax, Reg64::Rax);
                    em.load64(Reg64::R10, Reg64::Rbx, hi_off);
                    em.store64(Reg64::R10, 0, Reg64::Rax);
                    if dst != 0 {
                        let d = rc.write_gpr(em, dst);
                        em.mov_rr64(d, Reg64::Rdx);
                    }
                }
            }
            *native_ops += 1;
        }
        // === Fastmem Loads/Stores with pinned `R14d` limit & OUT-OF-LINE cold stubs! ===
        // Hot path is ~18 bytes with ZERO `jmp done` branch and ZERO cold bytes polluting L1 I-cache!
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
            let spr_done = emit_spr_stack_check(em, cold, base).map(|misses| {
                em.load32_sx_indexed(Reg64::Rdx, Reg64::Rax, Reg64::Rcx);
                let done = em.jmp_rel32();
                for m in misses {
                    em.patch_here(m);
                }
                done
            });
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.load32_sx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx);
            let resume = cold.hot_base + em.pos();
            if let Some(done) = spr_done {
                em.patch_here(done);
            }
            // Out-of-line cold stub (upper 16 MiB)
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em
                .load32_sx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            cold.em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            let spr_done = emit_spr_stack_check(em, cold, base).map(|misses| {
                em.store32_indexed(Reg64::Rax, Reg64::Rcx, s);
                let done = em.jmp_rel32();
                for m in misses {
                    em.patch_here(m);
                }
                done
            });
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.store32_indexed(Reg64::R13, Reg64::Rcx, s);
            let resume = cold.hot_base + em.pos();
            if let Some(done) = spr_done {
                em.patch_here(done);
            }
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.store32_indexed(Reg64::Rcx, Reg64::Rax, s);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            let spr_done = emit_spr_stack_check(em, cold, base).map(|misses| {
                em.load64_indexed(Reg64::Rdx, Reg64::Rax, Reg64::Rcx);
                let done = em.jmp_rel32();
                for m in misses {
                    em.patch_here(m);
                }
                done
            });
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.load64_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx);
            let resume = cold.hot_base + em.pos();
            if let Some(done) = spr_done {
                em.patch_here(done);
            }
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.load64_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            cold.em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            let spr_done = emit_spr_stack_check(em, cold, base).map(|misses| {
                em.store64_indexed(Reg64::Rax, Reg64::Rcx, s);
                let done = em.jmp_rel32();
                for m in misses {
                    em.patch_here(m);
                }
                done
            });
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.store64_indexed(Reg64::R13, Reg64::Rcx, s);
            let resume = cold.hot_base + em.pos();
            if let Some(done) = spr_done {
                em.patch_here(done);
            }
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.store64_indexed(Reg64::Rcx, Reg64::Rax, s);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            let spr_done = emit_spr_stack_check(em, cold, base).map(|misses| {
                em.movdqu_load_indexed(0, Reg64::Rax, Reg64::Rcx);
                em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
                let done = em.jmp_rel32();
                for m in misses {
                    em.patch_here(m);
                }
                done
            });
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.movdqu_load_indexed(0, Reg64::R13, Reg64::Rcx);
            em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            let resume = cold.hot_base + em.pos();
            if let Some(done) = spr_done {
                em.patch_here(done);
            }
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.movdqu_load_indexed(0, Reg64::Rcx, Reg64::Rax);
            cold.em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            emit_slow_call(&mut cold.em, pc);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            let spr_done = emit_spr_stack_check(em, cold, base).map(|misses| {
                em.movdqu_load(0, Reg64::R12, (src as i32) * 16);
                em.movdqu_store_indexed(Reg64::Rax, Reg64::Rcx, 0);
                let done = em.jmp_rel32();
                for m in misses {
                    em.patch_here(m);
                }
                done
            });
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.movdqu_load(0, Reg64::R12, (src as i32) * 16);
            em.movdqu_store_indexed(Reg64::R13, Reg64::Rcx, 0);
            let resume = cold.hot_base + em.pos();
            if let Some(done) = spr_done {
                em.patch_here(done);
            }
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.movdqu_load(0, Reg64::R12, (src as i32) * 16);
            cold.em.movdqu_store_indexed(Reg64::Rcx, Reg64::Rax, 0);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            emit_slow_call(&mut cold.em, pc);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            let spr_done = emit_spr_stack_check(em, cold, base).map(|misses| {
                em.load32_indexed(Reg64::Rdx, Reg64::Rax, Reg64::Rcx);
                em.load64(Reg64::R10, Reg64::Rbx, 48);
                em.store32(Reg64::R10, (ft as i32) * 4, Reg64::Rdx);
                let done = em.jmp_rel32();
                for m in misses {
                    em.patch_here(m);
                }
                done
            });
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.load32_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx);
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.store32(Reg64::R10, (ft as i32) * 4, Reg64::Rdx);
            let resume = cold.hot_base + em.pos();
            if let Some(done) = spr_done {
                em.patch_here(done);
            }
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.load32_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
            cold.em.load64(Reg64::R10, Reg64::Rbx, 48);
            cold.em.store32(Reg64::R10, (ft as i32) * 4, Reg64::Rdx);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            let spr_done = emit_spr_stack_check(em, cold, base).map(|misses| {
                em.load64(Reg64::R10, Reg64::Rbx, 48);
                em.load32(Reg64::Rdx, Reg64::R10, (ft as i32) * 4);
                em.store32_indexed(Reg64::Rax, Reg64::Rcx, Reg64::Rdx);
                let done = em.jmp_rel32();
                for m in misses {
                    em.patch_here(m);
                }
                done
            });
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.load64(Reg64::R10, Reg64::Rbx, 48);
            em.load32(Reg64::Rdx, Reg64::R10, (ft as i32) * 4);
            em.store32_indexed(Reg64::R13, Reg64::Rcx, Reg64::Rdx);
            let resume = cold.hot_base + em.pos();
            if let Some(done) = spr_done {
                em.patch_here(done);
            }
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.load64(Reg64::R10, Reg64::Rbx, 48);
            cold.em.load32(Reg64::Rdx, Reg64::R10, (ft as i32) * 4);
            cold.em.store32_indexed(Reg64::Rcx, Reg64::Rax, Reg64::Rdx);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            match op {
                IrOp::Lb { .. } => em.load8_sx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx),
                IrOp::Lbu { .. } => em.load8_zx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx),
                IrOp::Lh { .. } => em.load16_sx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx),
                IrOp::Lhu { .. } => em.load16_zx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx),
                _ => unreachable!(),
            }
            let resume = cold.hot_base + em.pos();
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            match op {
                IrOp::Lb { .. } => cold.em.load8_sx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax),
                IrOp::Lbu { .. } => cold.em.load8_zx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax),
                IrOp::Lh { .. } => cold
                    .em
                    .load16_sx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax),
                IrOp::Lhu { .. } => cold
                    .em
                    .load16_zx_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax),
                _ => unreachable!(),
            }
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            cold.em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            match op {
                IrOp::Sb { .. } => em.store8_indexed(Reg64::R13, Reg64::Rcx, Reg64::R10),
                IrOp::Sh { .. } => em.store16_indexed(Reg64::R13, Reg64::Rcx, Reg64::R10),
                _ => unreachable!(),
            }
            let resume = cold.hot_base + em.pos();
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            match op {
                IrOp::Sb { .. } => cold.em.store8_indexed(Reg64::Rcx, Reg64::Rax, Reg64::R10),
                IrOp::Sh { .. } => cold.em.store16_indexed(Reg64::Rcx, Reg64::Rax, Reg64::R10),
                _ => unreachable!(),
            }
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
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
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.load32_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rcx);
            let resume = cold.hot_base + em.pos();
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.load32_indexed(Reg64::Rdx, Reg64::Rcx, Reg64::Rax);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            cold.em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Lqc2 {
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
            em.and_ri32(Reg64::Rax, !0xF);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            if ft != 0 {
                em.movups_load_indexed(0, Reg64::R13, Reg64::Rcx);
                em.load64(Reg64::R10, Reg64::Rbx, 104); // vu0_vf_ptr
                em.movups_store(Reg64::R10, (ft as i32) * 16, 0);
            }
            let resume = cold.hot_base + em.pos();
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            if ft != 0 {
                cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
                cold.em.movups_load_indexed(0, Reg64::Rcx, Reg64::Rax);
                cold.em.load64(Reg64::R10, Reg64::Rbx, 104);
                cold.em.movups_store(Reg64::R10, (ft as i32) * 16, 0);
            }
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            *native_ops += 1;
        }
        IrOp::Sqc2 {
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
            em.and_ri32(Reg64::Rax, !0xF);
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 0x5FFF_FFFF);
            em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            let ram_hit = cold.hot_base + em.pos();
            em.load64(Reg64::R10, Reg64::Rbx, 104); // vu0_vf_ptr
            em.movups_load(0, Reg64::R10, (ft as i32) * 16);
            em.movups_store_indexed(Reg64::R13, Reg64::Rcx, 0);
            let resume = cold.hot_base + em.pos();
            cold.em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            cold.em.sub_ri32(Reg64::Rcx, 0x3000_0000);
            cold.em.cmp_rr32(Reg64::Rcx, Reg64::R14);
            cold.em
                .jcc_abs_cache_offset(Jcc::B, cold.cold_base, ram_hit);
            cold.em.test_rr64(Reg64::R14, Reg64::R14);
            let spr_miss0 = cold.em.jcc_rel32(Jcc::E);
            cold.em.sub_ri32(Reg64::Rax, 0x7000_0000);
            cold.em.cmp_ri32(Reg64::Rax, 0x3FF0);
            let spr_miss1 = cold.em.jae_rel32();
            cold.em.load64(Reg64::Rcx, Reg64::Rbx, 88);
            cold.em.load64(Reg64::R10, Reg64::Rbx, 104);
            cold.em.movups_load(0, Reg64::R10, (ft as i32) * 16);
            cold.em.movups_store_indexed(Reg64::Rcx, Reg64::Rax, 0);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            cold.em.patch_here(spr_miss0);
            cold.em.patch_here(spr_miss1);
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            *native_ops += 1;
        }
        IrOp::Qmfc2 { rt, rd } => {
            if rt != 0 {
                rc.flush_and_evict(em, rt);
                em.load64(Reg64::R10, Reg64::Rbx, 104); // vu0_vf_ptr
                em.movdqu_load(0, Reg64::R10, (rd as i32) * 16);
                em.movdqu_store(Reg64::R12, (rt as i32) * 16, 0);
            }
            *native_ops += 1;
        }
        IrOp::Qmtc2 { rt, rd } => {
            if rd != 0 {
                rc.flush_and_evict(em, rt);
                em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
                em.load64(Reg64::R10, Reg64::Rbx, 104); // vu0_vf_ptr
                em.movdqu_store(Reg64::R10, (rd as i32) * 16, 0);
            }
            *native_ops += 1;
        }
        IrOp::Vu0Macro { word } => {
            em.load64(Reg64::R10, Reg64::Rbx, 104); // vu0_vf_ptr
            em.load64(Reg64::Rdx, Reg64::Rbx, 112); // vu0_acc_ptr
            crate::vu_jit::emit_vu0_macro_native(em, word, Reg64::R10, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Mfc0 { rt, rd } => {
            em.load64(Reg64::R10, Reg64::Rbx, 136); // cop0_ptr
            em.load32(Reg64::Rax, Reg64::R10, (rd as i32) * 4);
            if rd == 9 {
                // Live COP0.Count = base_cop0_9 + (budget - r15)
                em.load32(Reg64::Rcx, Reg64::Rbx, 44); // budget
                em.sub_rr32(Reg64::Rcx, Reg64::R15); // executed so far
                em.add_rr32(Reg64::Rax, Reg64::Rcx);
            }
            em.movsxd_rr(Reg64::Rax, Reg64::Rax);
            let d = rc.write_gpr(em, rt);
            em.mov_rr64(d, Reg64::Rax);
            *native_ops += 1;
        }
        IrOp::MmiPack { kind, dst, rs, rt } => {
            rc.flush_and_evict(em, rs);
            rc.flush_and_evict(em, rt);
            rc.flush_and_evict(em, dst);
            em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
            em.movdqu_load(1, Reg64::R12, (rs as i32) * 16);
            match kind {
                MmiPackKind::Ppacw => {
                    // [rt.w0, rt.w2, rs.w0, rs.w2]
                    em.shufps_rri(0, 1, 0x88);
                }
                MmiPackKind::Ppach => {
                    // Sign-extend low 16 bits of each 32-bit lane so packssdw never saturates
                    em.pshift_d_imm(0, 6, 16);
                    em.pshift_d_imm(0, 4, 16);
                    em.pshift_d_imm(1, 6, 16);
                    em.pshift_d_imm(1, 4, 16);
                    em.packssdw_rr(0, 1);
                }
                MmiPackKind::Ppacb => {
                    // Zero-extend low 8 bits of each 16-bit lane so packuswb never saturates
                    em.pshift_w_imm(0, 6, 8);
                    em.pshift_w_imm(0, 2, 8);
                    em.pshift_w_imm(1, 6, 8);
                    em.pshift_w_imm(1, 2, 8);
                    em.packuswb_rr(0, 1);
                }
                MmiPackKind::Pinteh => {
                    // Interleave low 16 bits of each 32-bit word: [rt.h0, rs.h0, rt.h2, rs.h2, ...]
                    em.pshift_d_imm(0, 6, 16);
                    em.pshift_d_imm(0, 2, 16);
                    em.pshift_d_imm(1, 6, 16);
                    em.por_rr(0, 1);
                }
            }
            em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            *native_ops += 1;
        }
        IrOp::MmiShuffle { kind, dst, rt } => {
            rc.flush_and_evict(em, rt);
            rc.flush_and_evict(em, dst);
            em.movdqu_load(0, Reg64::R12, (rt as i32) * 16);
            match kind {
                MmiShuffleKind::Prevh => {
                    em.pshuflw_rri(0, 0, 0x1B);
                    em.pshufhw_rri(0, 0, 0x1B);
                }
                MmiShuffleKind::Pcpyh => {
                    em.pshuflw_rri(0, 0, 0x00);
                    em.pshufhw_rri(0, 0, 0x00);
                }
                MmiShuffleKind::Pexeh => {
                    em.pshuflw_rri(0, 0, 0xC6);
                    em.pshufhw_rri(0, 0, 0xC6);
                }
                MmiShuffleKind::Pexch => {
                    em.pshuflw_rri(0, 0, 0xD8);
                    em.pshufhw_rri(0, 0, 0xD8);
                }
                MmiShuffleKind::Pexew => em.pshufd_rri(0, 0, 0xC6),
                MmiShuffleKind::Pexcw => em.pshufd_rri(0, 0, 0xD8),
                MmiShuffleKind::Prot3w => em.pshufd_rri(0, 0, 0xC9),
            }
            em.movdqu_store(Reg64::R12, (dst as i32) * 16, 0);
            *native_ops += 1;
        }
        IrOp::Qfsrv { dst, rs, rt } => {
            rc.flush_and_evict(em, rs);
            rc.flush_and_evict(em, rt);
            rc.flush_and_evict(em, dst);
            em.load64(Reg64::R10, Reg64::Rbx, 144); // sa_ptr
            em.load32(Reg64::Rcx, Reg64::R10, 0);
            em.and_ri32(Reg64::Rcx, 0x7F);
            em.cmp_ri32(Reg64::Rcx, 64);
            let ge64 = em.jcc_rel32(Jcc::Ae);
            // sh < 64: (rt_lo, rt_hi) shifted right by cl, pulling in rs_lo
            em.load64(Reg64::Rax, Reg64::R12, (rt as i32) * 16);
            em.load64(Reg64::Rdx, Reg64::R12, (rt as i32) * 16 + 8);
            em.load64(Reg64::R10, Reg64::R12, (rs as i32) * 16);
            em.shrd64_cl(Reg64::Rax, Reg64::Rdx);
            em.shrd64_cl(Reg64::Rdx, Reg64::R10);
            let to_store = em.jmp_rel32();
            em.patch_here(ge64);
            // sh >= 64: (rt_hi, rs_lo) shifted right by (cl & 63), pulling in rs_hi
            em.load64(Reg64::Rax, Reg64::R12, (rt as i32) * 16 + 8);
            em.load64(Reg64::Rdx, Reg64::R12, (rs as i32) * 16);
            em.load64(Reg64::R10, Reg64::R12, (rs as i32) * 16 + 8);
            em.shrd64_cl(Reg64::Rax, Reg64::Rdx);
            em.shrd64_cl(Reg64::Rdx, Reg64::R10);
            em.patch_here(to_store);
            em.store64(Reg64::R12, (dst as i32) * 16, Reg64::Rax);
            em.store64(Reg64::R12, (dst as i32) * 16 + 8, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Ldl {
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
            let cur = rc.read_gpr(em, dst);
            em.mov_rr32(Reg64::R10, Reg64::Rax);
            em.and_ri32(Reg64::R10, 0x5FFF_FFF8);
            em.cmp_rr32(Reg64::R10, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            em.load64_indexed(Reg64::R10, Reg64::R13, Reg64::R10);
            // shift = (7 - (addr & 7)) * 8
            em.and_ri32(Reg64::Rax, 7);
            em.mov_ri32(Reg64::Rcx, 7);
            em.sub_rr32(Reg64::Rcx, Reg64::Rax);
            em.shl_ri32(Reg64::Rcx, 3);
            // mask = !(u64::MAX << shift)
            em.mov_ri64(Reg64::Rdx, u64::MAX);
            em.shl64_cl(Reg64::Rdx);
            em.not64(Reg64::Rdx);
            em.and_rr64(Reg64::Rdx, cur);
            em.shl64_cl(Reg64::R10);
            em.or_rr64(Reg64::Rdx, Reg64::R10);
            let resume = cold.hot_base + em.pos();
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            cold.em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Ldr {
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
            let cur = rc.read_gpr(em, dst);
            em.mov_rr32(Reg64::R10, Reg64::Rax);
            em.and_ri32(Reg64::R10, 0x5FFF_FFF8);
            em.cmp_rr32(Reg64::R10, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            em.load64_indexed(Reg64::R10, Reg64::R13, Reg64::R10);
            // shift = (addr & 7) * 8
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 7);
            em.shl_ri32(Reg64::Rcx, 3);
            // mask = !(u64::MAX >> shift)
            em.mov_ri64(Reg64::Rdx, u64::MAX);
            em.shr64_cl(Reg64::Rdx);
            em.not64(Reg64::Rdx);
            em.and_rr64(Reg64::Rdx, cur);
            em.shr64_cl(Reg64::R10);
            em.or_rr64(Reg64::Rdx, Reg64::R10);
            let resume = cold.hot_base + em.pos();
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            cold.em.load64(Reg64::Rdx, Reg64::R12, (dst as i32) * 16);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            let d = rc.write_gpr(em, dst);
            em.mov_rr64(d, Reg64::Rdx);
            *native_ops += 1;
        }
        IrOp::Sdl {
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
            em.mov_rr32(Reg64::R10, Reg64::Rax);
            em.and_ri32(Reg64::R10, 0x5FFF_FFF8);
            em.cmp_rr32(Reg64::R10, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            // shift = (7 - (addr & 7)) * 8
            em.and_ri32(Reg64::Rax, 7);
            em.mov_ri32(Reg64::Rcx, 7);
            em.sub_rr32(Reg64::Rcx, Reg64::Rax);
            em.shl_ri32(Reg64::Rcx, 3);
            // mask = !(u64::MAX >> shift); val = (mem_v & mask) | (reg_v >> shift)
            em.mov_ri64(Reg64::Rdx, u64::MAX);
            em.shr64_cl(Reg64::Rdx);
            em.not64(Reg64::Rdx);
            em.load64_indexed(Reg64::Rax, Reg64::R13, Reg64::R10);
            em.and_rr64(Reg64::Rax, Reg64::Rdx);
            em.mov_rr64(Reg64::Rdx, s);
            em.shr64_cl(Reg64::Rdx);
            em.or_rr64(Reg64::Rax, Reg64::Rdx);
            em.store64_indexed(Reg64::R13, Reg64::R10, Reg64::Rax);
            let resume = cold.hot_base + em.pos();
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            *native_ops += 1;
        }
        IrOp::Sdr {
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
            em.mov_rr32(Reg64::R10, Reg64::Rax);
            em.and_ri32(Reg64::R10, 0x5FFF_FFF8);
            em.cmp_rr32(Reg64::R10, Reg64::R14);
            let cold_entry = cold.cold_base + cold.em.pos();
            em.jcc_abs_cache_offset(Jcc::Ae, cold.hot_base, cold_entry);
            // shift = (addr & 7) * 8
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.and_ri32(Reg64::Rcx, 7);
            em.shl_ri32(Reg64::Rcx, 3);
            // mask = !(u64::MAX << shift); val = (mem_v & mask) | (reg_v << shift)
            em.mov_ri64(Reg64::Rdx, u64::MAX);
            em.shl64_cl(Reg64::Rdx);
            em.not64(Reg64::Rdx);
            em.load64_indexed(Reg64::Rax, Reg64::R13, Reg64::R10);
            em.and_rr64(Reg64::Rax, Reg64::Rdx);
            em.mov_rr64(Reg64::Rdx, s);
            em.shl64_cl(Reg64::Rdx);
            em.or_rr64(Reg64::Rax, Reg64::Rdx);
            em.store64_indexed(Reg64::R13, Reg64::R10, Reg64::Rax);
            let resume = cold.hot_base + em.pos();
            rc.emit_cold_spill(&mut cold.em);
            emit_slow_call(&mut cold.em, pc);
            rc.emit_cold_reload(&mut cold.em);
            cold.em.jmp_abs_cache_offset(cold.cold_base, resume);
            *native_ops += 1;
        }
        IrOp::InterpretOne { pc } => {
            rc.flush_all(em);
            emit_slow_call(em, pc);
            *fallback_ops += 1;
        }
    }
}
