//! Block cache & Micro-IR evaluator for differential verification against the reference interpreter.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use ps2_core::Ps2Machine;

use crate::ir::{BlockExit, BranchCond, CompiledBlock, IrOp, compile_block};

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
                };
                if let Some(ds) = delay_op {
                    eval_ir_op(machine, ds, &mut interpreted_insns);
                }
                machine.ee.pc = if taken { taken_pc } else { fallthrough_pc };
            }
        }

        let ir_insns = (guest_insns as u64).saturating_sub(interpreted_insns);
        if ir_insns > 0 {
            machine.ee.insns_executed += ir_insns;
            machine.scheduler.advance(ir_insns);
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
        IrOp::Lw { pc, .. }
        | IrOp::Sw { pc, .. }
        | IrOp::Ld { pc, .. }
        | IrOp::Sd { pc, .. }
        | IrOp::Lq { pc, .. }
        | IrOp::Sq { pc, .. }
        | IrOp::Lwc1 { pc, .. }
        | IrOp::Swc1 { pc, .. }
        | IrOp::InterpretOne { pc } => {
            machine.ee.pc = pc;
            machine.step();
            *interpreted_insns += 1;
        }
    }
}
