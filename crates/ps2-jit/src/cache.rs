//! Block cache & Micro-IR evaluator for differential verification against the reference interpreter.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use ps2_core::Ps2Machine;

use crate::ir::{
    BlockExit, BranchCond, CompiledBlock, IrOp, MmiMulKind, MmiPackKind, MmiShiftKind,
    MmiShuffleKind, MmiVec2Kind, compile_block,
};

/// Aggregate Dynarec / Micro-IR cache telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct JitStats {
    pub blocks_compiled: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub total_fused_consts: u64,
    pub total_eliminated_nops: u64,
    pub guest_insns_executed: u64,
}

/// Page-invalidatable block cache for R5900 basic blocks.
pub struct BlockCache {
    blocks: HashMap<u32, CompiledBlock>,
    pub stats: JitStats,
    max_block_insns: usize,
}

impl Default for BlockCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockCache {
    pub fn new() -> Self {
        Self {
            blocks: HashMap::with_capacity(1024),
            stats: JitStats::default(),
            max_block_insns: 64,
        }
    }

    pub fn clear(&mut self) {
        self.blocks.clear();
        self.stats = JitStats::default();
    }

    /// Invalidates all cached blocks intersecting the 4 KiB page containing `addr`.
    pub fn invalidate_page(&mut self, addr: u32) {
        let page = addr & !0xFFF;
        self.blocks
            .retain(|&start_pc, _| (start_pc & !0xFFF) != page);
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Compiles (if absent) and returns an immutable reference to the block at `pc`.
    pub fn get_or_compile(&mut self, machine: &Ps2Machine, pc: u32) -> &CompiledBlock {
        let key = pc & !3;
        if self.blocks.contains_key(&key) {
            self.stats.cache_hits += 1;
        } else {
            let block = compile_block(&machine.mem, key, self.max_block_insns);
            self.stats.blocks_compiled += 1;
            self.stats.cache_misses += 1;
            self.stats.total_fused_consts += block.fused_const_pairs as u64;
            self.stats.total_eliminated_nops += block.eliminated_nops as u64;
            self.blocks.insert(key, block);
        }
        self.blocks.get(&key).expect("block inserted")
    }

    /// Executes one compiled basic block at `machine.ee.pc` through the Micro-IR engine.
    pub fn execute_block(&mut self, machine: &mut Ps2Machine) -> u32 {
        let start_pc = machine.ee.pc & !3;
        let (ops, exit, end_pc, guest_insns, ends_with_control_flow) = {
            let key = start_pc;
            if let Some(block) = self.blocks.get_mut(&key) {
                self.stats.cache_hits += 1;
                block.executions += 1;
                (
                    block.ops.clone(),
                    block.exit,
                    block.end_pc,
                    block.guest_insns,
                    block.ends_with_control_flow,
                )
            } else {
                let mut block = compile_block(&machine.mem, key, self.max_block_insns);
                block.executions = 1;
                self.stats.blocks_compiled += 1;
                self.stats.cache_misses += 1;
                self.stats.total_fused_consts += block.fused_const_pairs as u64;
                self.stats.total_eliminated_nops += block.eliminated_nops as u64;
                let res = (
                    block.ops.clone(),
                    block.exit,
                    block.end_pc,
                    block.guest_insns,
                    block.ends_with_control_flow,
                );
                self.blocks.insert(key, block);
                res
            }
        };

        let mut interpreted_insns = 0u64;
        for op in &ops {
            if machine.ee.halted {
                break;
            }
            eval_ir_op(machine, *op, &mut interpreted_insns);
        }

        match exit {
            BlockExit::Fallthrough => machine.ee.pc = end_pc,
            BlockExit::SlowControlFlow => {}
            BlockExit::Jump {
                target_pc,
                link_reg,
                link_pc,
                delay_op,
            } => {
                if let Some(lreg) = link_reg {
                    machine.ee.set_gpr_i32(lreg as usize, link_pc as i32);
                }
                if let Some(ds) = delay_op {
                    eval_ir_op(machine, ds, &mut interpreted_insns);
                }
                machine.ee.pc = target_pc;
            }
            BlockExit::JumpReg {
                reg,
                link_reg,
                link_pc,
                delay_op,
            } => {
                let tgt = machine.ee.gpr_u32(reg as usize);
                if let Some(lreg) = link_reg {
                    machine.ee.set_gpr_i32(lreg as usize, link_pc as i32);
                }
                if let Some(ds) = delay_op {
                    eval_ir_op(machine, ds, &mut interpreted_insns);
                }
                machine.ee.pc = tgt;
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
                let taken = match cond {
                    BranchCond::Eq => {
                        machine.ee.gpr_u64(rs as usize) == machine.ee.gpr_u64(rt as usize)
                    }
                    BranchCond::Ne => {
                        machine.ee.gpr_u64(rs as usize) != machine.ee.gpr_u64(rt as usize)
                    }
                    BranchCond::Ltz => machine.ee.gpr_i64(rs as usize) < 0,
                    BranchCond::Gez => machine.ee.gpr_i64(rs as usize) >= 0,
                    BranchCond::Lez => machine.ee.gpr_i64(rs as usize) <= 0,
                    BranchCond::Gtz => machine.ee.gpr_i64(rs as usize) > 0,
                    BranchCond::FpuFalse => (machine.ee.fcr31 & (1 << 23)) == 0,
                    BranchCond::FpuTrue => (machine.ee.fcr31 & (1 << 23)) != 0,
                };
                if (!likely || taken)
                    && let Some(ds) = delay_op
                {
                    eval_ir_op(machine, ds, &mut interpreted_insns);
                }
                machine.ee.pc = if taken { taken_pc } else { fallthrough_pc };
            }
        }

        let ir_insns = (guest_insns as u64).saturating_sub(interpreted_insns);
        if ir_insns > 0 {
            machine.ee.insns_executed += ir_insns;
            machine.ee.cop0[9] = machine.ee.cop0[9].wrapping_add(ir_insns as u32);
            machine.scheduler.advance(ir_insns);
            machine.pump_events();
        }
        if !ends_with_control_flow {
            machine.ee.pc = end_pc;
        }

        self.stats.guest_insns_executed += guest_insns as u64;
        guest_insns
    }
}

fn eval_ir_op(machine: &mut Ps2Machine, op: IrOp, interpreted_insns: &mut u64) {
    match op {
        IrOp::Const32 { dst, value } => machine.ee.set_gpr_i32(dst as usize, value),
        IrOp::AddI32 { dst, src, imm } => {
            let v = machine.ee.gpr_i32(src as usize).wrapping_add(imm);
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::Add32 { dst, lhs, rhs } => {
            let v = machine
                .ee
                .gpr_i32(lhs as usize)
                .wrapping_add(machine.ee.gpr_i32(rhs as usize));
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::Sub32 { dst, lhs, rhs } => {
            let v = machine
                .ee
                .gpr_i32(lhs as usize)
                .wrapping_sub(machine.ee.gpr_i32(rhs as usize));
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::Add64 { dst, lhs, rhs } => {
            let v = machine
                .ee
                .gpr_u64(lhs as usize)
                .wrapping_add(machine.ee.gpr_u64(rhs as usize));
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Sub64 { dst, lhs, rhs } => {
            let v = machine
                .ee
                .gpr_u64(lhs as usize)
                .wrapping_sub(machine.ee.gpr_u64(rhs as usize));
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::And64 { dst, lhs, rhs } => {
            let v = machine.ee.gpr_u64(lhs as usize) & machine.ee.gpr_u64(rhs as usize);
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Or64 { dst, lhs, rhs } => {
            let v = machine.ee.gpr_u64(lhs as usize) | machine.ee.gpr_u64(rhs as usize);
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Xor64 { dst, lhs, rhs } => {
            let v = machine.ee.gpr_u64(lhs as usize) ^ machine.ee.gpr_u64(rhs as usize);
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::OrI64 { dst, src, imm } => {
            let v = machine.ee.gpr_u64(src as usize) | imm;
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::AndI64 { dst, src, imm } => {
            let v = machine.ee.gpr_u64(src as usize) & imm;
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Shl32 { dst, src, shamt } => {
            let v = machine.ee.gpr_u32(src as usize).wrapping_shl(shamt as u32) as i32;
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::Shr32 { dst, src, shamt } => {
            let v = machine.ee.gpr_u32(src as usize).wrapping_shr(shamt as u32) as i32;
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::Sar32 { dst, src, shamt } => {
            let v = machine.ee.gpr_i32(src as usize).wrapping_shr(shamt as u32);
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::DShl32 { dst, src, shamt } => {
            let v = machine
                .ee
                .gpr_u64(src as usize)
                .wrapping_shl((shamt as u32) + 32);
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::DAddI64 { dst, src, imm } => {
            let v = machine
                .ee
                .gpr_u64(src as usize)
                .wrapping_add((imm as i64) as u64);
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::DShl { dst, src, shamt } => {
            let v = machine.ee.gpr_u64(src as usize).wrapping_shl(shamt as u32);
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::DShr { dst, src, shamt } => {
            let v = machine.ee.gpr_u64(src as usize).wrapping_shr(shamt as u32);
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::DSar { dst, src, shamt } => {
            let v = machine.ee.gpr_i64(src as usize).wrapping_shr(shamt as u32) as u64;
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Div { lhs, rhs } => {
            let num = machine.ee.gpr_i32(lhs as usize);
            let den = machine.ee.gpr_i32(rhs as usize);
            if den == 0 {
                machine.ee.lo = if num >= 0 { u64::MAX } else { 1 };
                machine.ee.hi = num as i64 as u64;
            } else if num == i32::MIN && den == -1 {
                machine.ee.lo = i32::MIN as i64 as u64;
                machine.ee.hi = 0;
            } else {
                machine.ee.lo = (num / den) as i64 as u64;
                machine.ee.hi = (num % den) as i64 as u64;
            }
        }
        IrOp::Divu { lhs, rhs } => {
            let num = machine.ee.gpr_u32(lhs as usize);
            let den = machine.ee.gpr_u32(rhs as usize);
            if let Some(q) = num.checked_div(den) {
                machine.ee.lo = (q as i32) as i64 as u64;
                machine.ee.hi = ((num % den) as i32) as i64 as u64;
            } else {
                machine.ee.lo = u64::MAX;
                machine.ee.hi = (num as i32) as i64 as u64;
            }
        }
        IrOp::Paddw { dst, lhs, rhs } => {
            let a = machine.ee.gpr[lhs as usize].to_le_bytes();
            let b = machine.ee.gpr[rhs as usize].to_le_bytes();
            let mut out = [0u8; 16];
            for i in 0..4 {
                let av = u32::from_le_bytes([a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3]]);
                let bv = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                out[i * 4..i * 4 + 4].copy_from_slice(&av.wrapping_add(bv).to_le_bytes());
            }
            machine
                .ee
                .set_gpr_u128(dst as usize, u128::from_le_bytes(out));
        }
        IrOp::Psubw { dst, lhs, rhs } => {
            let a = machine.ee.gpr[lhs as usize].to_le_bytes();
            let b = machine.ee.gpr[rhs as usize].to_le_bytes();
            let mut out = [0u8; 16];
            for i in 0..4 {
                let av = u32::from_le_bytes([a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3]]);
                let bv = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                out[i * 4..i * 4 + 4].copy_from_slice(&av.wrapping_sub(bv).to_le_bytes());
            }
            machine
                .ee
                .set_gpr_u128(dst as usize, u128::from_le_bytes(out));
        }
        IrOp::Pand { dst, lhs, rhs } => {
            let v = machine.ee.gpr[lhs as usize] & machine.ee.gpr[rhs as usize];
            machine.ee.set_gpr_u128(dst as usize, v);
        }
        IrOp::Por { dst, lhs, rhs } => {
            let v = machine.ee.gpr[lhs as usize] | machine.ee.gpr[rhs as usize];
            machine.ee.set_gpr_u128(dst as usize, v);
        }
        IrOp::Pxor { dst, lhs, rhs } => {
            let v = machine.ee.gpr[lhs as usize] ^ machine.ee.gpr[rhs as usize];
            machine.ee.set_gpr_u128(dst as usize, v);
        }
        IrOp::MmiVec2 { kind, dst, rs, rt } => {
            let a = machine.ee.gpr[rs as usize].to_le_bytes();
            let b = machine.ee.gpr[rt as usize].to_le_bytes();
            let mut out = [0u8; 16];
            match kind {
                MmiVec2Kind::Pnor => {
                    let v = !(machine.ee.gpr[rs as usize] | machine.ee.gpr[rt as usize]);
                    machine.ee.set_gpr_u128(dst as usize, v);
                    return;
                }
                MmiVec2Kind::Paddh => {
                    for i in 0..8 {
                        let av = u16::from_le_bytes([a[i * 2], a[i * 2 + 1]]);
                        let bv = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
                        out[i * 2..i * 2 + 2].copy_from_slice(&av.wrapping_add(bv).to_le_bytes());
                    }
                }
                MmiVec2Kind::Psubh => {
                    for i in 0..8 {
                        let av = u16::from_le_bytes([a[i * 2], a[i * 2 + 1]]);
                        let bv = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
                        out[i * 2..i * 2 + 2].copy_from_slice(&av.wrapping_sub(bv).to_le_bytes());
                    }
                }
                MmiVec2Kind::Paddb => {
                    for i in 0..16 {
                        out[i] = a[i].wrapping_add(b[i]);
                    }
                }
                MmiVec2Kind::Psubb => {
                    for i in 0..16 {
                        out[i] = a[i].wrapping_sub(b[i]);
                    }
                }
                MmiVec2Kind::Pcpyld => {
                    out[0..8].copy_from_slice(&b[0..8]);
                    out[8..16].copy_from_slice(&a[0..8]);
                }
                MmiVec2Kind::Pcpyud => {
                    out[0..8].copy_from_slice(&a[8..16]);
                    out[8..16].copy_from_slice(&b[8..16]);
                }
                MmiVec2Kind::Pextlw => {
                    out[0..4].copy_from_slice(&b[0..4]);
                    out[4..8].copy_from_slice(&a[0..4]);
                    out[8..12].copy_from_slice(&b[4..8]);
                    out[12..16].copy_from_slice(&a[4..8]);
                }
                MmiVec2Kind::Pextuw => {
                    out[0..4].copy_from_slice(&b[8..12]);
                    out[4..8].copy_from_slice(&a[8..12]);
                    out[8..12].copy_from_slice(&b[12..16]);
                    out[12..16].copy_from_slice(&a[12..16]);
                }
                MmiVec2Kind::Pextlh => {
                    for i in 0..4 {
                        out[i * 4..i * 4 + 2].copy_from_slice(&b[i * 2..i * 2 + 2]);
                        out[i * 4 + 2..i * 4 + 4].copy_from_slice(&a[i * 2..i * 2 + 2]);
                    }
                }
                MmiVec2Kind::Pextuh => {
                    for i in 0..4 {
                        out[i * 4..i * 4 + 2].copy_from_slice(&b[8 + i * 2..8 + i * 2 + 2]);
                        out[i * 4 + 2..i * 4 + 4].copy_from_slice(&a[8 + i * 2..8 + i * 2 + 2]);
                    }
                }
                MmiVec2Kind::Pextlb => {
                    for i in 0..8 {
                        out[i * 2] = b[i];
                        out[i * 2 + 1] = a[i];
                    }
                }
                MmiVec2Kind::Pextub => {
                    for i in 0..8 {
                        out[i * 2] = b[8 + i];
                        out[i * 2 + 1] = a[8 + i];
                    }
                }
            }
            machine
                .ee
                .set_gpr_u128(dst as usize, u128::from_le_bytes(out));
        }
        IrOp::MmiShift { kind, dst, src, sh } => {
            let b = machine.ee.gpr[src as usize].to_le_bytes();
            let mut out = [0u8; 16];
            match kind {
                MmiShiftKind::Psllw | MmiShiftKind::Psrlw | MmiShiftKind::Psraw => {
                    for i in 0..4 {
                        let v = u32::from_le_bytes([
                            b[i * 4],
                            b[i * 4 + 1],
                            b[i * 4 + 2],
                            b[i * 4 + 3],
                        ]);
                        let r = match kind {
                            MmiShiftKind::Psllw => v.wrapping_shl(sh as u32),
                            MmiShiftKind::Psrlw => v.wrapping_shr(sh as u32),
                            _ => ((v as i32).wrapping_shr(sh as u32)) as u32,
                        };
                        out[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
                    }
                }
                MmiShiftKind::Psllh | MmiShiftKind::Psrlh | MmiShiftKind::Psrah => {
                    for i in 0..8 {
                        let v = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
                        let r = match kind {
                            MmiShiftKind::Psllh => v.wrapping_shl(sh as u32),
                            MmiShiftKind::Psrlh => v.wrapping_shr(sh as u32),
                            _ => ((v as i16).wrapping_shr(sh as u32)) as u16,
                        };
                        out[i * 2..i * 2 + 2].copy_from_slice(&r.to_le_bytes());
                    }
                }
            }
            machine
                .ee
                .set_gpr_u128(dst as usize, u128::from_le_bytes(out));
        }
        IrOp::MmiMul {
            kind,
            dst,
            lhs,
            rhs,
        } => match kind {
            MmiMulKind::Mfhi1 => machine.ee.set_gpr_u64(dst as usize, machine.ee.hi1),
            MmiMulKind::Mflo1 => machine.ee.set_gpr_u64(dst as usize, machine.ee.lo1),
            MmiMulKind::Mthi1 => machine.ee.hi1 = machine.ee.gpr_u64(lhs as usize),
            MmiMulKind::Mtlo1 => machine.ee.lo1 = machine.ee.gpr_u64(lhs as usize),
            MmiMulKind::Mult1 => {
                let prod = (machine.ee.gpr_i32(lhs as usize) as i64)
                    .wrapping_mul(machine.ee.gpr_i32(rhs as usize) as i64);
                machine.ee.lo1 = (prod as i32) as i64 as u64;
                machine.ee.hi1 = ((prod >> 32) as i32) as i64 as u64;
                machine.ee.set_gpr_u64(dst as usize, machine.ee.lo1);
            }
            MmiMulKind::Multu1 => {
                let prod = (machine.ee.gpr_u32(lhs as usize) as u64)
                    .wrapping_mul(machine.ee.gpr_u32(rhs as usize) as u64);
                machine.ee.lo1 = (prod as i32) as i64 as u64;
                machine.ee.hi1 = ((prod >> 32) as i32) as i64 as u64;
                machine.ee.set_gpr_u64(dst as usize, machine.ee.lo1);
            }
            MmiMulKind::Madd | MmiMulKind::Madd1 => {
                let (hi, lo) = if matches!(kind, MmiMulKind::Madd) {
                    (machine.ee.hi, machine.ee.lo)
                } else {
                    (machine.ee.hi1, machine.ee.lo1)
                };
                let acc = ((hi as i32 as i64) << 32) | (lo as u32 as u64 as i64);
                let prod = (machine.ee.gpr_i32(lhs as usize) as i64)
                    .wrapping_mul(machine.ee.gpr_i32(rhs as usize) as i64);
                let res = acc.wrapping_add(prod);
                let nlo = (res as i32) as i64 as u64;
                let nhi = ((res >> 32) as i32) as i64 as u64;
                if matches!(kind, MmiMulKind::Madd) {
                    machine.ee.lo = nlo;
                    machine.ee.hi = nhi;
                } else {
                    machine.ee.lo1 = nlo;
                    machine.ee.hi1 = nhi;
                }
                machine.ee.set_gpr_u64(dst as usize, nlo);
            }
            MmiMulKind::Maddu | MmiMulKind::Maddu1 => {
                let (hi, lo) = if matches!(kind, MmiMulKind::Maddu) {
                    (machine.ee.hi, machine.ee.lo)
                } else {
                    (machine.ee.hi1, machine.ee.lo1)
                };
                let acc = ((hi as u32 as u64) << 32) | (lo as u32 as u64);
                let prod = (machine.ee.gpr_u32(lhs as usize) as u64)
                    .wrapping_mul(machine.ee.gpr_u32(rhs as usize) as u64);
                let res = acc.wrapping_add(prod);
                let nlo = (res as i32) as i64 as u64;
                let nhi = ((res >> 32) as i32) as i64 as u64;
                if matches!(kind, MmiMulKind::Maddu) {
                    machine.ee.lo = nlo;
                    machine.ee.hi = nhi;
                } else {
                    machine.ee.lo1 = nlo;
                    machine.ee.hi1 = nhi;
                }
                machine.ee.set_gpr_u64(dst as usize, nlo);
            }
        },
        IrOp::Slt { dst, lhs, rhs } => {
            let v = u64::from(machine.ee.gpr_i64(lhs as usize) < machine.ee.gpr_i64(rhs as usize));
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Sltu { dst, lhs, rhs } => {
            let v = u64::from(machine.ee.gpr_u64(lhs as usize) < machine.ee.gpr_u64(rhs as usize));
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Slti { dst, src, imm } => {
            let v = u64::from(machine.ee.gpr_i64(src as usize) < (imm as i64));
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Sltiu { dst, src, imm } => {
            let v = u64::from(machine.ee.gpr_u64(src as usize) < (imm as i64) as u64);
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Mfc1 { rt, fs } => {
            machine
                .ee
                .set_gpr_i32(rt as usize, machine.ee.fpr[fs as usize].to_bits() as i32);
        }
        IrOp::Mtc1 { rt, fs } => {
            machine.ee.fpr[fs as usize] = f32::from_bits(machine.ee.gpr_u32(rt as usize));
        }
        IrOp::FAddS { fd, fs, ft } => {
            machine.ee.fpr[fd as usize] = machine.ee.fpr[fs as usize] + machine.ee.fpr[ft as usize];
        }
        IrOp::FSubS { fd, fs, ft } => {
            machine.ee.fpr[fd as usize] = machine.ee.fpr[fs as usize] - machine.ee.fpr[ft as usize];
        }
        IrOp::FMulS { fd, fs, ft } => {
            machine.ee.fpr[fd as usize] = machine.ee.fpr[fs as usize] * machine.ee.fpr[ft as usize];
        }
        IrOp::FDivS { fd, fs, ft } => {
            machine.ee.fpr[fd as usize] = machine.ee.fpr[fs as usize] / machine.ee.fpr[ft as usize];
        }
        IrOp::FSqrtS { fd, ft } => {
            machine.ee.fpr[fd as usize] = machine.ee.fpr[ft as usize].abs().sqrt();
        }
        IrOp::FAbsS { fd, fs } => {
            machine.ee.fpr[fd as usize] = machine.ee.fpr[fs as usize].abs();
        }
        IrOp::FMovS { fd, fs } => {
            machine.ee.fpr[fd as usize] = machine.ee.fpr[fs as usize];
        }
        IrOp::FNegS { fd, fs } => {
            machine.ee.fpr[fd as usize] = -machine.ee.fpr[fs as usize];
        }
        IrOp::FMaxS { fd, fs, ft } => {
            machine.ee.fpr[fd as usize] =
                machine.ee.fpr[fs as usize].max(machine.ee.fpr[ft as usize]);
        }
        IrOp::FMinS { fd, fs, ft } => {
            machine.ee.fpr[fd as usize] =
                machine.ee.fpr[fs as usize].min(machine.ee.fpr[ft as usize]);
        }
        IrOp::FAddAS { fs, ft } => {
            machine.ee.fpu_acc = machine.ee.fpr[fs as usize] + machine.ee.fpr[ft as usize];
        }
        IrOp::FSubAS { fs, ft } => {
            machine.ee.fpu_acc = machine.ee.fpr[fs as usize] - machine.ee.fpr[ft as usize];
        }
        IrOp::FMulAS { fs, ft } => {
            machine.ee.fpu_acc = machine.ee.fpr[fs as usize] * machine.ee.fpr[ft as usize];
        }
        IrOp::FMaddS { fd, fs, ft } => {
            machine.ee.fpr[fd as usize] =
                machine.ee.fpu_acc + machine.ee.fpr[fs as usize] * machine.ee.fpr[ft as usize];
        }
        IrOp::FMsubS { fd, fs, ft } => {
            machine.ee.fpr[fd as usize] =
                machine.ee.fpu_acc - machine.ee.fpr[fs as usize] * machine.ee.fpr[ft as usize];
        }
        IrOp::FMaddAS { fs, ft } => {
            machine.ee.fpu_acc += machine.ee.fpr[fs as usize] * machine.ee.fpr[ft as usize];
        }
        IrOp::FMsubAS { fs, ft } => {
            machine.ee.fpu_acc -= machine.ee.fpr[fs as usize] * machine.ee.fpr[ft as usize];
        }
        IrOp::FCvtSW { fd, fs } => {
            machine.ee.fpr[fd as usize] = (machine.ee.fpr[fs as usize].to_bits() as i32) as f32;
        }
        IrOp::FCvtWS { fd, fs } => {
            machine.ee.fpr[fd as usize] =
                f32::from_bits((machine.ee.fpr[fs as usize] as i32) as u32);
        }
        IrOp::FCmpEqS { fs, ft } => {
            if machine.ee.fpr[fs as usize] == machine.ee.fpr[ft as usize] {
                machine.ee.fcr31 |= 1 << 23;
            } else {
                machine.ee.fcr31 &= !(1 << 23);
            }
        }
        IrOp::FCmpLtS { fs, ft } => {
            if machine.ee.fpr[fs as usize] < machine.ee.fpr[ft as usize] {
                machine.ee.fcr31 |= 1 << 23;
            } else {
                machine.ee.fcr31 &= !(1 << 23);
            }
        }
        IrOp::FCmpLeS { fs, ft } => {
            if machine.ee.fpr[fs as usize] <= machine.ee.fpr[ft as usize] {
                machine.ee.fcr31 |= 1 << 23;
            } else {
                machine.ee.fcr31 &= !(1 << 23);
            }
        }
        IrOp::XorI64 { dst, src, imm } => {
            let v = machine.ee.gpr_u64(src as usize) ^ imm;
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Nor64 { dst, lhs, rhs } => {
            let v = !(machine.ee.gpr_u64(lhs as usize) | machine.ee.gpr_u64(rhs as usize));
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Movz { dst, src, cond } => {
            if machine.ee.gpr_u64(cond as usize) == 0 {
                let v = machine.ee.gpr_u64(src as usize);
                machine.ee.set_gpr_u64(dst as usize, v);
            }
        }
        IrOp::Movn { dst, src, cond } => {
            if machine.ee.gpr_u64(cond as usize) != 0 {
                let v = machine.ee.gpr_u64(src as usize);
                machine.ee.set_gpr_u64(dst as usize, v);
            }
        }
        IrOp::ShlV32 {
            dst,
            src,
            shamt_reg,
        } => {
            let sh = machine.ee.gpr_u32(shamt_reg as usize) & 31;
            let v = machine.ee.gpr_u32(src as usize).wrapping_shl(sh) as i32;
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::ShrV32 {
            dst,
            src,
            shamt_reg,
        } => {
            let sh = machine.ee.gpr_u32(shamt_reg as usize) & 31;
            let v = machine.ee.gpr_u32(src as usize).wrapping_shr(sh) as i32;
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::SarV32 {
            dst,
            src,
            shamt_reg,
        } => {
            let sh = machine.ee.gpr_u32(shamt_reg as usize) & 31;
            let v = machine.ee.gpr_i32(src as usize).wrapping_shr(sh);
            machine.ee.set_gpr_i32(dst as usize, v);
        }
        IrOp::Mult { dst, lhs, rhs } => {
            let prod = (machine.ee.gpr_i32(lhs as usize) as i64)
                .wrapping_mul(machine.ee.gpr_i32(rhs as usize) as i64);
            machine.ee.lo = (prod as i32) as i64 as u64;
            machine.ee.hi = ((prod >> 32) as i32) as i64 as u64;
            if dst != 0 {
                machine.ee.set_gpr_u64(dst as usize, machine.ee.lo);
            }
        }
        IrOp::Multu { dst, lhs, rhs } => {
            let prod = (machine.ee.gpr_u32(lhs as usize) as u64)
                .wrapping_mul(machine.ee.gpr_u32(rhs as usize) as u64);
            machine.ee.lo = (prod as i32) as i64 as u64;
            machine.ee.hi = ((prod >> 32) as i32) as i64 as u64;
            if dst != 0 {
                machine.ee.set_gpr_u64(dst as usize, machine.ee.lo);
            }
        }
        IrOp::Mfhi { dst } => {
            let v = machine.ee.hi;
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Mflo { dst } => {
            let v = machine.ee.lo;
            machine.ee.set_gpr_u64(dst as usize, v);
        }
        IrOp::Mthi { src } => {
            machine.ee.hi = machine.ee.gpr_u64(src as usize);
        }
        IrOp::Mtlo { src } => {
            machine.ee.lo = machine.ee.gpr_u64(src as usize);
        }
        IrOp::Qmfc2 { rt, rd } => {
            if rt != 0 {
                let qw = machine.vu0.vf_as_u128(rd as usize);
                machine.ee.set_gpr_u128(rt as usize, qw);
            }
        }
        IrOp::Qmtc2 { rt, rd } => {
            let qw = machine.ee.gpr[rt as usize];
            machine.vu0.set_vf_u128(rd as usize, qw);
        }
        IrOp::Vu0Macro { word } => {
            machine.vu0.exec_macro(word);
        }
        IrOp::Mfc0 { rt, rd } => {
            machine.ee.set_gpr_u64(
                rt as usize,
                (machine.ee.cop0[rd as usize] as i32 as i64) as u64,
            );
        }
        IrOp::MmiPack { kind, dst, rs, rt } => {
            let a = machine.ee.gpr[rs as usize].to_le_bytes();
            let b = machine.ee.gpr[rt as usize].to_le_bytes();
            let mut out = [0u8; 16];
            match kind {
                MmiPackKind::Ppacw => {
                    out[0..4].copy_from_slice(&b[0..4]);
                    out[4..8].copy_from_slice(&b[8..12]);
                    out[8..12].copy_from_slice(&a[0..4]);
                    out[12..16].copy_from_slice(&a[8..12]);
                }
                MmiPackKind::Ppach => {
                    for i in 0..4 {
                        out[i * 2..i * 2 + 2].copy_from_slice(&b[i * 4..i * 4 + 2]);
                        out[8 + i * 2..8 + i * 2 + 2].copy_from_slice(&a[i * 4..i * 4 + 2]);
                    }
                }
                MmiPackKind::Ppacb => {
                    for i in 0..8 {
                        out[i] = b[i * 2];
                        out[8 + i] = a[i * 2];
                    }
                }
                MmiPackKind::Pinteh => {
                    for i in 0..4 {
                        out[i * 4..i * 4 + 2].copy_from_slice(&b[i * 4..i * 4 + 2]);
                        out[i * 4 + 2..i * 4 + 4].copy_from_slice(&a[i * 4..i * 4 + 2]);
                    }
                }
            }
            machine
                .ee
                .set_gpr_u128(dst as usize, u128::from_le_bytes(out));
        }
        IrOp::MmiShuffle { kind, dst, rt } => {
            let b = machine.ee.gpr[rt as usize].to_le_bytes();
            let mut out = [0u8; 16];
            match kind {
                MmiShuffleKind::Prevh => {
                    for lane in 0..2 {
                        let base = lane * 8;
                        for i in 0..4 {
                            let src = base + (3 - i) * 2;
                            out[base + i * 2..base + i * 2 + 2].copy_from_slice(&b[src..src + 2]);
                        }
                    }
                }
                MmiShuffleKind::Pcpyh => {
                    for i in 0..4 {
                        out[i * 2..i * 2 + 2].copy_from_slice(&b[0..2]);
                        out[8 + i * 2..8 + i * 2 + 2].copy_from_slice(&b[8..10]);
                    }
                }
                MmiShuffleKind::Pexeh => {
                    out.copy_from_slice(&b);
                    out[0..2].copy_from_slice(&b[4..6]);
                    out[4..6].copy_from_slice(&b[0..2]);
                    out[8..10].copy_from_slice(&b[12..14]);
                    out[12..14].copy_from_slice(&b[8..10]);
                }
                MmiShuffleKind::Pexch => {
                    out.copy_from_slice(&b);
                    out[2..4].copy_from_slice(&b[4..6]);
                    out[4..6].copy_from_slice(&b[2..4]);
                    out[10..12].copy_from_slice(&b[12..14]);
                    out[12..14].copy_from_slice(&b[10..12]);
                }
                MmiShuffleKind::Pexew => {
                    out.copy_from_slice(&b);
                    out[0..4].copy_from_slice(&b[8..12]);
                    out[8..12].copy_from_slice(&b[0..4]);
                }
                MmiShuffleKind::Pexcw => {
                    out.copy_from_slice(&b);
                    out[4..8].copy_from_slice(&b[8..12]);
                    out[8..12].copy_from_slice(&b[4..8]);
                }
                MmiShuffleKind::Prot3w => {
                    out[0..4].copy_from_slice(&b[4..8]);
                    out[4..8].copy_from_slice(&b[8..12]);
                    out[8..12].copy_from_slice(&b[0..4]);
                    out[12..16].copy_from_slice(&b[12..16]);
                }
            }
            machine
                .ee
                .set_gpr_u128(dst as usize, u128::from_le_bytes(out));
        }
        IrOp::Qfsrv { dst, rs, rt } => {
            let sh = machine.ee.sa & 0x7F;
            let res = if sh == 0 {
                machine.ee.gpr[rt as usize]
            } else {
                (machine.ee.gpr[rt as usize] >> sh) | (machine.ee.gpr[rs as usize] << (128 - sh))
            };
            machine.ee.set_gpr_u128(dst as usize, res);
        }
        IrOp::Lw { pc, .. }
        | IrOp::Sw { pc, .. }
        | IrOp::Ld { pc, .. }
        | IrOp::Sd { pc, .. }
        | IrOp::Ldl { pc, .. }
        | IrOp::Ldr { pc, .. }
        | IrOp::Sdl { pc, .. }
        | IrOp::Sdr { pc, .. }
        | IrOp::Lq { pc, .. }
        | IrOp::Sq { pc, .. }
        | IrOp::Lqc2 { pc, .. }
        | IrOp::Sqc2 { pc, .. }
        | IrOp::Lb { pc, .. }
        | IrOp::Lbu { pc, .. }
        | IrOp::Lh { pc, .. }
        | IrOp::Lhu { pc, .. }
        | IrOp::Lwu { pc, .. }
        | IrOp::Sb { pc, .. }
        | IrOp::Sh { pc, .. }
        | IrOp::Lwc1 { pc, .. }
        | IrOp::Swc1 { pc, .. }
        | IrOp::InterpretOne { pc } => {
            machine.ee.pc = pc;
            machine.step();
            *interpreted_insns += 1;
            if machine.ee.delay_slot_target.is_some() {
                machine.step();
                *interpreted_insns += 1;
            }
        }
    }
}
