//! Bare-metal Native x86_64 Dynamic Recompiler (Dynarec) for the PlayStation 2 IOP
//! (36.864 MHz MIPS R3000A I/O Processor).
//!
//! Features:
//! - Direct-mapped L1 block LUT (`4096` slots) + W^X `ExecCodeCache`
//! - Fastmem direct 2 MiB IOP RAM loads/stores (`LB`/`LBU`/`LH`/`LHU`/`LW`/`SB`/`SH`/`SW`)
//!   with automatic slow-path MMIO fallback (`0x1F80_xxxx`, `0x1F40_xxxx`, `0x1F90_xxxx`, `0x1D00_xxxx`)
//! - Native branch & jump lowering (`J`, `JAL`, `JR`, `JALR`, `BEQ`, `BNE`, `BLEZ`, `BGTZ`, `BLTZ`, `BGEZ`)
//! - Native self-loop chaining (`taken_pc == start_pc`) inside `mmap` code with zero Rust dispatch overhead

#![allow(unsafe_code)]

use std::collections::HashMap;

use ps2_core::{IOP_RAM_SIZE, Ps2Machine};

use crate::code_buffer::ExecCodeCache;
use crate::x86_emitter::{Jcc, Reg64, X86Emitter};

const IOP_L1_SLOTS: usize = 4096;

/// ABI struct passed in `rdi` to every compiled native x86_64 IOP R3000A block.
///
/// Field offsets (bytes):
/// - `0`:  `gpr_ptr` (`*mut u32`, 32 × 4 bytes)
/// - `8`:  `iop_ram_ptr` (`*mut u8`, 2 MiB IOP RAM)
/// - `16`: `machine_ptr` (`*mut Ps2Machine`)
/// - `24`: `slow_helper` (`extern "C" fn(*mut Ps2Machine, u32)`)
/// - `32`: `fastmem_limit` (`u32`, `IOP_RAM_SIZE - 4`)
/// - `36`: `next_pc` (`u32`)
/// - `40`: `executed_insns` (`u32`)
/// - `44`: `budget` (`u32`)
/// - `48`: `dispatch_lut` (`*const IopDispatchSlot`)
#[repr(C)]
struct IopJitCtx {
    gpr_ptr: *mut u32,
    iop_ram_ptr: *mut u8,
    machine_ptr: *mut Ps2Machine,
    slow_helper: extern "C" fn(*mut Ps2Machine, u32),
    fastmem_limit: u32,
    next_pc: u32,
    executed_insns: u32,
    budget: u32,
    dispatch_lut: *const IopDispatchSlot,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct IopDispatchSlot {
    tag_pc: u32,
    _pad: u32,
    body_ptr: usize,
}

impl IopDispatchSlot {
    const EMPTY: Self = Self {
        tag_pc: u32::MAX,
        _pad: 0,
        body_ptr: 0,
    };
}

extern "C" fn iop_interpret_one(machine: *mut Ps2Machine, pc: u32) {
    // SAFETY: `machine` is a live `&mut Ps2Machine` owned synchronously by `IopNativeJit`.
    let m = unsafe { &mut *machine };
    m.iop.pc = pc;
    m.iop.step_no_irq(
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    if m.iop.delay_slot_target.is_some() {
        m.iop.step_no_irq(
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
    }
}

/// Telemetry counters for the IOP R3000A Native x86_64 Dynarec.
#[derive(Debug, Clone, Copy, Default)]
pub struct IopJitStats {
    pub blocks_compiled: u64,
    pub code_bytes_emitted: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub native_ops_emitted: u64,
    pub fallback_ops_emitted: u64,
    pub self_chained_loops: u64,
    pub guest_insns_executed: u64,
}

#[derive(Debug, Clone, Copy)]
struct IopBlockEntry {
    start_pc: u32,
    code_offset: usize,
    body_offset: usize,
    end_pc: u32,
    uses_native_next_pc: bool,
    ends_with_slow_cf: bool,
    chainable: bool,
    is_idle_loop: bool,
}

/// Bare-metal Native x86_64 Dynarec for the PS2 IOP R3000A CPU.
pub struct IopNativeJit {
    code_cache: ExecCodeCache,
    blocks: HashMap<u32, IopBlockEntry>,
    l1_lut: Box<[Option<IopBlockEntry>; IOP_L1_SLOTS]>,
    l1_dispatch: Box<[IopDispatchSlot; IOP_L1_SLOTS]>,
    max_block_insns: usize,
    pub stats: IopJitStats,
}

impl IopNativeJit {
    pub fn new(cache_capacity_bytes: usize) -> Result<Self, String> {
        Ok(Self {
            code_cache: ExecCodeCache::new(cache_capacity_bytes)?,
            blocks: HashMap::with_capacity(512),
            l1_lut: vec![None; IOP_L1_SLOTS]
                .into_boxed_slice()
                .try_into()
                .expect("IOP L1 LUT exact size"),
            l1_dispatch: vec![IopDispatchSlot::EMPTY; IOP_L1_SLOTS]
                .into_boxed_slice()
                .try_into()
                .expect("IOP L1 dispatch exact size"),
            max_block_insns: 64,
            stats: IopJitStats::default(),
        })
    }

    pub fn clear(&mut self) {
        self.blocks.clear();
        self.l1_lut.fill(None);
        self.l1_dispatch.fill(IopDispatchSlot::EMPTY);
        self.code_cache.reset();
        self.stats.code_bytes_emitted = 0;
    }

    #[inline]
    fn set_l1_slot(&mut self, slot: usize, entry: IopBlockEntry) {
        self.l1_lut[slot] = Some(entry);
        self.l1_dispatch[slot] = if entry.chainable {
            IopDispatchSlot {
                tag_pc: entry.start_pc,
                _pad: 0,
                body_ptr: self.code_cache.exec_addr(entry.body_offset),
            }
        } else {
            IopDispatchSlot::EMPTY
        };
    }

    /// Synchronizes IOP execution for `ee_cycles` EE clock cycles using batched native x86_64 IOP JIT.
    pub fn sync_ee_cycles(&mut self, machine: &mut Ps2Machine, ee_cycles: u64) {
        if !machine.iop.enabled || machine.iop.halted {
            return;
        }
        let mut rem = machine.iop.take_iop_budget_batched(ee_cycles, 1024);
        let mut deferred_ticks = 0u32;
        while rem > 0 && !machine.iop.halted {
            // Keep the timer and SPU2 boundary fixed when the compiled
            // block cache is cold after loading a Most Wanted race.
            let budget = if machine.ee_overlay_start.is_some() {
                rem.min(256 - deferred_ticks)
            } else {
                rem
            };
            let ran = self.execute_block_inner(machine, budget, Some(&mut deferred_ticks));
            if ran == 0 {
                break;
            }
            rem = rem.saturating_sub(ran);
            if deferred_ticks >= 256 {
                machine.iop.tick_timers(deferred_ticks);
                machine.spu2.step_cycles(deferred_ticks);
                deferred_ticks = 0;
            }
        }
        if deferred_ticks > 0 {
            machine.iop.tick_timers(deferred_ticks);
            machine.spu2.step_cycles(deferred_ticks);
        }
    }

    /// Executes one compiled native x86_64 IOP basic block (or chained self-loop up to `budget`).
    pub fn execute_block(&mut self, machine: &mut Ps2Machine, budget: u32) -> u32 {
        self.execute_block_inner(machine, budget, None)
    }

    fn execute_block_inner(
        &mut self,
        machine: &mut Ps2Machine,
        budget: u32,
        mut deferred_ticks: Option<&mut u32>,
    ) -> u32 {
        if !machine.iop.enabled || machine.iop.halted {
            return 0;
        }
        if machine.iop.ram_code_dirty {
            machine.iop.ram_code_dirty = false;
            self.clear();
        }
        // Deliver pending hardware IRQs, cache-isolated ops, or delay-slot resumes via reference step.
        if machine.iop.irq_ready()
            || machine.iop.delay_slot_target.is_some()
            || (machine.iop.cop0[12] & (1 << 16)) != 0
        {
            if let Some(dt) = deferred_ticks.as_deref_mut()
                && *dt > 0
            {
                machine.iop.tick_timers(*dt);
                machine.spu2.step_cycles(*dt);
                *dt = 0;
            }
            machine.iop.step(
                &mut machine.mem,
                &mut machine.hw.sif,
                &mut machine.spu2,
                &mut machine.sio2,
                &mut machine.cdvd,
            );
            return 1;
        }

        let start_pc = machine.iop.pc & !3;
        let entry = self.lookup_or_compile(machine, start_pc);

        if entry.is_idle_loop {
            let ran = budget.max(1);
            machine.iop.insns_executed += ran as u64;
            if let Some(dt) = deferred_ticks {
                *dt = dt.saturating_add(ran);
            } else {
                machine.iop.tick_timers(ran);
                machine.spu2.step_cycles(ran);
            }
            self.stats.guest_insns_executed += ran as u64;
            return ran;
        }

        let before_insns = machine.iop.insns_executed;
        let mut ctx = IopJitCtx {
            gpr_ptr: machine.iop.gpr.as_mut_ptr(),
            iop_ram_ptr: machine.mem.iop_ram_mut().as_mut_ptr(),
            machine_ptr: std::ptr::from_mut(machine),
            slow_helper: iop_interpret_one,
            fastmem_limit: (IOP_RAM_SIZE - 4) as u32,
            next_pc: entry.end_pc,
            executed_insns: 0,
            budget: budget.max(1),
            dispatch_lut: self.l1_dispatch.as_ptr(),
        };

        // SAFETY: `entry.code_offset` points to a valid System V x86_64 function in `code_cache`
        // and `ctx` pointers remain live for the duration of the synchronous call.
        unsafe {
            self.code_cache
                .call_block(entry.code_offset, std::ptr::from_mut(&mut ctx).cast::<u8>());
        }

        let block_insns = ctx.executed_insns as u64;
        let slow_ran = machine.iop.insns_executed.saturating_sub(before_insns);
        let native_insns = block_insns.saturating_sub(slow_ran);

        if native_insns > 0 {
            machine.iop.insns_executed += native_insns;
            if let Some(dt) = deferred_ticks {
                *dt = dt.saturating_add(native_insns as u32);
            } else {
                machine.iop.tick_timers(native_insns as u32);
                machine.spu2.step_cycles(native_insns as u32);
            }
        }

        if entry.chainable || entry.uses_native_next_pc {
            machine.iop.pc = ctx.next_pc;
        } else if !entry.ends_with_slow_cf {
            machine.iop.pc = entry.end_pc;
        }

        self.stats.guest_insns_executed += block_insns;
        ctx.executed_insns
    }

    #[inline]
    fn l1_index(pc: u32) -> usize {
        ((pc >> 2) as usize) & (IOP_L1_SLOTS - 1)
    }

    fn lookup_or_compile(&mut self, machine: &Ps2Machine, start_pc: u32) -> IopBlockEntry {
        let slot = Self::l1_index(start_pc);
        if let Some(hit) = self.l1_lut[slot]
            && hit.start_pc == start_pc
        {
            self.stats.cache_hits += 1;
            return hit;
        }
        if let Some(&hit) = self.blocks.get(&start_pc) {
            self.stats.cache_hits += 1;
            self.set_l1_slot(slot, hit);
            return hit;
        }
        let compiled = self.compile_block(machine, start_pc);
        self.blocks.insert(start_pc, compiled);
        self.set_l1_slot(slot, compiled);
        compiled
    }

    fn fetch_iop_word(machine: &Ps2Machine, vaddr: u32) -> u32 {
        let paddr = vaddr & 0x1FFF_FFFF;
        if paddr + 4 <= IOP_RAM_SIZE as u32 {
            let off = paddr as usize;
            let ram = machine.mem.iop_ram();
            u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]])
        } else if (0x1FC0_0000..0x2000_0000).contains(&paddr) {
            let off = (paddr - 0x1FC0_0000) as usize;
            let bios = machine.mem.bios();
            if off + 4 <= bios.len() {
                u32::from_le_bytes([bios[off], bios[off + 1], bios[off + 2], bios[off + 3]])
            } else {
                0
            }
        } else {
            0
        }
    }

    fn compile_block(&mut self, machine: &Ps2Machine, start_pc: u32) -> IopBlockEntry {
        let mut em = X86Emitter::with_capacity(512);

        // Prologue: 5 callee-saved pushes -> 16-byte stack aligned for System V calls
        em.push(Reg64::Rbx);
        em.push(Reg64::R12);
        em.push(Reg64::R13);
        em.push(Reg64::R14);
        em.push(Reg64::R15);

        em.mov_rr64(Reg64::Rbx, Reg64::Rdi);
        em.load64(Reg64::R12, Reg64::Rbx, 0); // gpr_ptr (*mut u32)
        em.load64(Reg64::R13, Reg64::Rbx, 8); // iop_ram_ptr (2 MiB fastmem base)
        em.load32(Reg64::R14, Reg64::Rbx, 32); // fastmem_limit (0x001F_FFFC)
        em.load32(Reg64::R15, Reg64::Rbx, 44); // budget

        let loop_body_pos = em.pos();

        let mut pc = start_pc;
        let mut guest_insns = 0u32;
        let mut native_ops = 0u64;
        let mut fallback_ops = 0u64;
        let mut uses_native_next_pc = false;
        let mut ends_with_slow_cf = false;
        let mut self_loop_taken_pc: Option<u32> = None;

        while (guest_insns as usize) < self.max_block_insns {
            let word = Self::fetch_iop_word(machine, pc);
            guest_insns += 1;

            let op = (word >> 26) & 0x3F;
            let rs = ((word >> 21) & 0x1F) as u8;
            let rt = ((word >> 16) & 0x1F) as u8;
            let rd = ((word >> 11) & 0x1F) as u8;
            let funct = word & 0x3F;
            let simm16 = (word & 0xFFFF) as i16;
            let next_seq = pc.wrapping_add(4);
            let btarget = next_seq.wrapping_add(((simm16 as i32) << 2) as u32);
            let jtarget = (next_seq & 0xF000_0000) | ((word & 0x03FF_FFFF) << 2);

            // Check native branch / jump terminators
            let is_native_cf = matches!(op, 0x02..=0x07)
                || (op == 0x01 && matches!(rt, 0x00 | 0x01))
                || (op == 0x00 && matches!(funct, 0x08 | 0x09));

            if is_native_cf {
                uses_native_next_pc = true;
                match op {
                    0x02 | 0x03 => {
                        if op == 0x03 {
                            em.store32_imm(Reg64::R12, 31 * 4, pc.wrapping_add(8));
                        }
                        em.store32_imm(Reg64::Rbx, 36, jtarget);
                        if jtarget == start_pc {
                            self_loop_taken_pc = Some(jtarget);
                        }
                    }
                    0x00 => {
                        // JR / JALR
                        emit_load_iop_gpr(&mut em, Reg64::Rax, rs);
                        em.store32(Reg64::Rbx, 36, Reg64::Rax);
                        if funct == 0x09 && rd != 0 {
                            em.store32_imm(Reg64::R12, (rd as i32) * 4, pc.wrapping_add(8));
                        }
                    }
                    0x04..=0x07 | 0x01 => {
                        emit_load_iop_gpr(&mut em, Reg64::Rax, rs);
                        let jcc = match (op, rt) {
                            (0x04, _) => {
                                emit_load_iop_gpr(&mut em, Reg64::Rcx, rt);
                                em.cmp_rr32(Reg64::Rax, Reg64::Rcx);
                                Jcc::E
                            }
                            (0x05, _) => {
                                emit_load_iop_gpr(&mut em, Reg64::Rcx, rt);
                                em.cmp_rr32(Reg64::Rax, Reg64::Rcx);
                                Jcc::Ne
                            }
                            (0x06, _) => {
                                em.cmp_ri32(Reg64::Rax, 0);
                                Jcc::Le
                            }
                            (0x07, _) => {
                                em.cmp_ri32(Reg64::Rax, 0);
                                Jcc::G
                            }
                            (0x01, 0x00) => {
                                em.cmp_ri32(Reg64::Rax, 0);
                                Jcc::L
                            }
                            _ => {
                                em.cmp_ri32(Reg64::Rax, 0);
                                Jcc::Ge
                            }
                        };
                        let taken = em.jcc_rel32(jcc);
                        em.store32_imm(Reg64::Rbx, 36, pc.wrapping_add(8));
                        let after = em.jmp_rel32();
                        em.patch_here(taken);
                        em.store32_imm(Reg64::Rbx, 36, btarget);
                        em.patch_here(after);
                        if btarget == start_pc {
                            self_loop_taken_pc = Some(btarget);
                        }
                    }
                    _ => unreachable!(),
                }

                // Compile branch delay slot instruction right before taking the branch!
                let ds_word = Self::fetch_iop_word(machine, next_seq);
                guest_insns += 1;
                if ds_word != 0 {
                    emit_iop_insn(
                        &mut em,
                        next_seq,
                        ds_word,
                        &mut native_ops,
                        &mut fallback_ops,
                    );
                }
                native_ops += 1;
                pc = pc.wrapping_add(8);
                break;
            }

            // Slow control flow (SYSCALL, BREAK, COP0 RFE/MTC0, REGIMM link)
            let is_slow_cf = op == 0x01
                || (op == 0x00 && matches!(funct, 0x0C | 0x0D))
                || (op == 0x10 && (rs == 0x04 || (rs == 0x10 && funct == 0x10)));
            if is_slow_cf {
                ends_with_slow_cf = true;
                emit_iop_slow_call(&mut em, pc);
                fallback_ops += 1;
                pc = pc.wrapping_add(4);
                break;
            }

            if word != 0 {
                emit_iop_insn(&mut em, pc, word, &mut native_ops, &mut fallback_ops);
            }
            pc = pc.wrapping_add(4);
        }

        // Decrement budget
        em.sub_ri32(Reg64::R15, guest_insns);

        // Self-loop chaining on backward branch/jump to `start_pc`!
        if let Some(loop_pc) = self_loop_taken_pc {
            self.stats.self_chained_loops += 1;
            em.load32(Reg64::Rax, Reg64::Rbx, 36);
            em.cmp_ri32(Reg64::Rax, loop_pc);
            let not_loop = em.jcc_rel32(Jcc::Ne);
            em.cmp_ri32(Reg64::R15, 0);
            em.jcc_to(Jcc::G, loop_body_pos);
            em.patch_here(not_loop);
        }

        // Inline O(1) L1 cross-block dispatch (`l1_dispatch[(next_pc >> 2) & 0xFFF]`):
        // Keeps IOP execution inside pure x86_64 code across branches, calls, and fallthroughs!
        let chainable = !ends_with_slow_cf && fallback_ops == 0;
        if chainable {
            if !uses_native_next_pc {
                em.store32_imm(Reg64::Rbx, 36, pc);
            }
            em.cmp_ri32(Reg64::R15, 0);
            let budget_done = em.jcc_rel32(Jcc::Le);
            em.load32(Reg64::Rax, Reg64::Rbx, 36); // eax = next_pc
            em.mov_rr32(Reg64::Rcx, Reg64::Rax);
            em.shr_ri32(Reg64::Rcx, 2);
            em.and_ri32(Reg64::Rcx, (IOP_L1_SLOTS as u32) - 1);
            em.shl_ri64(Reg64::Rcx, 4); // * 16 bytes per IopDispatchSlot
            em.load64(Reg64::Rdx, Reg64::Rbx, 48); // rdx = l1_dispatch ptr
            em.add_rr64(Reg64::Rdx, Reg64::Rcx);
            em.load32(Reg64::Rcx, Reg64::Rdx, 0); // ecx = slot.tag_pc
            em.cmp_rr32(Reg64::Rcx, Reg64::Rax);
            let lut_miss = em.jcc_rel32(Jcc::Ne);
            em.load64(Reg64::Rax, Reg64::Rdx, 8); // rax = slot.body_ptr
            em.jmp_r64(Reg64::Rax);
            em.patch_here(lut_miss);
            em.patch_here(budget_done);
        }

        // Epilogue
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
                self.l1_dispatch.fill(IopDispatchSlot::EMPTY);
                self.code_cache.reset();
                self.code_cache
                    .write_block(code)
                    .expect("fresh IOP code cache fits block")
            }
        };

        self.code_cache.register_perf_symbol(
            code_offset,
            code.len(),
            &format!("iop_jit::0x{start_pc:08X}"),
        );

        self.stats.blocks_compiled += 1;
        self.stats.cache_misses += 1;
        self.stats.code_bytes_emitted = self.code_cache.used_bytes();
        self.stats.native_ops_emitted += native_ops;
        self.stats.fallback_ops_emitted += fallback_ops;

        let w0 = Self::fetch_iop_word(machine, start_pc);
        let w1 = Self::fetch_iop_word(machine, start_pc.wrapping_add(4));
        let j_self = (w0 >> 26) == 2
            && ((start_pc.wrapping_add(4) & 0xF000_0000) | ((w0 & 0x03FF_FFFF) << 2)) == start_pc;
        let is_idle_loop = w1 == 0 && (j_self || w0 == 0x1000_FFFF);

        IopBlockEntry {
            start_pc,
            code_offset,
            body_offset: code_offset + loop_body_pos,
            end_pc: pc,
            uses_native_next_pc,
            ends_with_slow_cf,
            chainable: chainable && machine.ee_overlay_start.is_none(),
            is_idle_loop,
        }
    }
}

#[inline]
fn emit_load_iop_gpr(em: &mut X86Emitter, dst: Reg64, reg: u8) {
    if reg == 0 {
        em.mov_ri32(dst, 0);
    } else {
        em.load32(dst, Reg64::R12, (reg as i32) * 4);
    }
}

#[inline]
fn emit_store_iop_gpr(em: &mut X86Emitter, reg: u8, src: Reg64) {
    if reg != 0 {
        em.store32(Reg64::R12, (reg as i32) * 4, src);
    }
}

fn emit_iop_slow_call(em: &mut X86Emitter, pc: u32) {
    em.load64(Reg64::Rdi, Reg64::Rbx, 16); // machine_ptr
    em.mov_ri32(Reg64::Rsi, pc);
    em.load64(Reg64::Rax, Reg64::Rbx, 24); // slow_helper
    em.call_r64(Reg64::Rax);
}

fn emit_iop_insn(
    em: &mut X86Emitter,
    pc: u32,
    word: u32,
    native_ops: &mut u64,
    fallback_ops: &mut u64,
) {
    let op = (word >> 26) & 0x3F;
    let rs = ((word >> 21) & 0x1F) as u8;
    let rt = ((word >> 16) & 0x1F) as u8;
    let rd = ((word >> 11) & 0x1F) as u8;
    let sa = ((word >> 6) & 0x1F) as u8;
    let funct = word & 0x3F;
    let imm16 = (word & 0xFFFF) as u16;
    let simm16 = imm16 as i16;

    match op {
        0x08 | 0x09 => {
            // ADDI / ADDIU
            emit_load_iop_gpr(em, Reg64::Rax, rs);
            em.add_ri32(Reg64::Rax, simm16 as i32);
            emit_store_iop_gpr(em, rt, Reg64::Rax);
            *native_ops += 1;
        }
        0x0A | 0x0B => {
            // SLTI / SLTIU
            emit_load_iop_gpr(em, Reg64::Rax, rs);
            em.cmp_ri32(Reg64::Rax, (simm16 as i32) as u32);
            if op == 0x0A {
                em.setl_al();
            } else {
                em.setb_al();
            }
            em.movzx_eax_al();
            emit_store_iop_gpr(em, rt, Reg64::Rax);
            *native_ops += 1;
        }
        0x0C => {
            // ANDI
            emit_load_iop_gpr(em, Reg64::Rax, rs);
            em.and_ri32(Reg64::Rax, imm16 as u32);
            emit_store_iop_gpr(em, rt, Reg64::Rax);
            *native_ops += 1;
        }
        0x0D => {
            // ORI
            emit_load_iop_gpr(em, Reg64::Rax, rs);
            em.mov_ri32(Reg64::Rcx, imm16 as u32);
            em.or_rr32(Reg64::Rax, Reg64::Rcx);
            emit_store_iop_gpr(em, rt, Reg64::Rax);
            *native_ops += 1;
        }
        0x0E => {
            // XORI
            emit_load_iop_gpr(em, Reg64::Rax, rs);
            em.xor_ri32(Reg64::Rax, imm16 as u32);
            emit_store_iop_gpr(em, rt, Reg64::Rax);
            *native_ops += 1;
        }
        0x0F => {
            // LUI
            em.mov_ri32(Reg64::Rax, (imm16 as u32) << 16);
            emit_store_iop_gpr(em, rt, Reg64::Rax);
            *native_ops += 1;
        }
        0x00 => match funct {
            0x00 => {
                emit_load_iop_gpr(em, Reg64::Rax, rt);
                if sa != 0 {
                    em.shl_ri32(Reg64::Rax, sa);
                }
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x02 => {
                emit_load_iop_gpr(em, Reg64::Rax, rt);
                if sa != 0 {
                    em.shr_ri32(Reg64::Rax, sa);
                }
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x03 => {
                emit_load_iop_gpr(em, Reg64::Rax, rt);
                if sa != 0 {
                    em.sar_ri32(Reg64::Rax, sa);
                }
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x04 | 0x06 | 0x07 => {
                emit_load_iop_gpr(em, Reg64::Rax, rt);
                emit_load_iop_gpr(em, Reg64::Rcx, rs);
                match funct {
                    0x04 => em.shl32_cl(Reg64::Rax),
                    0x06 => em.shr32_cl(Reg64::Rax),
                    _ => em.sar32_cl(Reg64::Rax),
                }
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x20 | 0x21 => {
                emit_load_iop_gpr(em, Reg64::Rax, rs);
                emit_load_iop_gpr(em, Reg64::Rcx, rt);
                em.add_rr32(Reg64::Rax, Reg64::Rcx);
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x22 | 0x23 => {
                emit_load_iop_gpr(em, Reg64::Rax, rs);
                emit_load_iop_gpr(em, Reg64::Rcx, rt);
                em.sub_rr32(Reg64::Rax, Reg64::Rcx);
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x24 => {
                emit_load_iop_gpr(em, Reg64::Rax, rs);
                emit_load_iop_gpr(em, Reg64::Rcx, rt);
                em.and_rr32(Reg64::Rax, Reg64::Rcx);
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x25 => {
                emit_load_iop_gpr(em, Reg64::Rax, rs);
                emit_load_iop_gpr(em, Reg64::Rcx, rt);
                em.or_rr32(Reg64::Rax, Reg64::Rcx);
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x26 => {
                emit_load_iop_gpr(em, Reg64::Rax, rs);
                emit_load_iop_gpr(em, Reg64::Rcx, rt);
                em.xor_rr64(Reg64::Rax, Reg64::Rcx);
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x27 => {
                emit_load_iop_gpr(em, Reg64::Rax, rs);
                emit_load_iop_gpr(em, Reg64::Rcx, rt);
                em.or_rr32(Reg64::Rax, Reg64::Rcx);
                em.not64(Reg64::Rax);
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            0x2A | 0x2B => {
                emit_load_iop_gpr(em, Reg64::Rax, rs);
                emit_load_iop_gpr(em, Reg64::Rcx, rt);
                em.cmp_rr32(Reg64::Rax, Reg64::Rcx);
                if funct == 0x2A {
                    em.setl_al();
                } else {
                    em.setb_al();
                }
                em.movzx_eax_al();
                emit_store_iop_gpr(em, rd, Reg64::Rax);
                *native_ops += 1;
            }
            _ => {
                emit_iop_slow_call(em, pc);
                *fallback_ops += 1;
            }
        },
        // Fastmem 2 MiB IOP RAM Loads (LB, LH, LW, LBU, LHU) with automatic MMIO fallback
        0x20 | 0x21 | 0x23 | 0x24 | 0x25 => {
            emit_load_iop_gpr(em, Reg64::Rax, rs);
            if simm16 != 0 {
                em.add_ri32(Reg64::Rax, simm16 as i32);
            }
            em.and_ri32(Reg64::Rax, 0x1FFF_FFFF);
            em.cmp_rr32(Reg64::Rax, Reg64::R14);
            let slow = em.jae_rel32();
            match op {
                0x20 => em.load8_sx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rax),
                0x21 => em.load16_sx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rax),
                0x23 => em.load32_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rax),
                0x24 => em.load8_zx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rax),
                _ => em.load16_zx_indexed(Reg64::Rdx, Reg64::R13, Reg64::Rax),
            }
            emit_store_iop_gpr(em, rt, Reg64::Rdx);
            let done = em.jmp_rel32();
            em.patch_here(slow);
            emit_iop_slow_call(em, pc);
            em.patch_here(done);
            *native_ops += 1;
        }
        // Fastmem 2 MiB IOP RAM Stores (SB, SH, SW) with automatic MMIO fallback
        0x28 | 0x29 | 0x2B => {
            emit_load_iop_gpr(em, Reg64::Rax, rs);
            if simm16 != 0 {
                em.add_ri32(Reg64::Rax, simm16 as i32);
            }
            em.and_ri32(Reg64::Rax, 0x1FFF_FFFF);
            em.cmp_rr32(Reg64::Rax, Reg64::R14);
            let slow = em.jae_rel32();
            emit_load_iop_gpr(em, Reg64::Rcx, rt);
            match op {
                0x28 => em.store8_indexed(Reg64::R13, Reg64::Rax, Reg64::Rcx),
                0x29 => em.store16_indexed(Reg64::R13, Reg64::Rax, Reg64::Rcx),
                _ => em.store32_indexed(Reg64::R13, Reg64::Rax, Reg64::Rcx),
            }
            let done = em.jmp_rel32();
            em.patch_here(slow);
            emit_iop_slow_call(em, pc);
            em.patch_here(done);
            *native_ops += 1;
        }
        _ => {
            emit_iop_slow_call(em, pc);
            *fallback_ops += 1;
        }
    }
}
