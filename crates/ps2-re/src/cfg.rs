//! Control Flow Graph (CFG), function discovery, and cross-reference (XREF) builder.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use ps2_core::MemoryMap;

use crate::disasm::{DecodedInsn, InsnCategory, decode_insn};

/// Single basic block inside a function's Control Flow Graph.
#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: usize,
    pub start_addr: u32,
    pub end_addr: u32,
    pub insns: Vec<DecodedInsn>,
    pub successors: Vec<u32>,
}

/// Discovered function with CFG basic blocks, outgoing calls, callers, and syscalls.
#[derive(Debug, Clone)]
pub struct FunctionInfo {
    pub name: String,
    pub start_addr: u32,
    pub end_addr: u32,
    pub blocks: Vec<BasicBlock>,
    pub calls_out: Vec<u32>,
    pub callers: Vec<u32>,
    pub syscalls: Vec<u8>,
}

impl FunctionInfo {
    pub fn insn_count(&self) -> usize {
        self.blocks.iter().map(|b| b.insns.len()).sum()
    }
}

/// Builds a delay-slot-aware Control Flow Graph for a function over `[start_addr, end_addr)`.
pub fn build_function_cfg(
    mem: &MemoryMap,
    name: String,
    start_addr: u32,
    max_end_addr: u32,
) -> FunctionInfo {
    let mut raw_insns = Vec::new();
    let mut pc = start_addr & !3;
    let limit = max_end_addr.min(start_addr.saturating_add(16 * 1024));

    let mut calls_out = BTreeSet::new();
    let mut syscalls = BTreeSet::new();
    let mut last_v1_const: Option<u8> = None;

    while pc < limit {
        let word = mem.fetch_u32(pc);
        let insn = decode_insn(pc, word);

        // Track `addiu $v1, $zero, N` right before `syscall` to identify syscall IDs statically.
        let op = (word >> 26) & 0x3F;
        let rs = (word >> 21) & 0x1F;
        let rt = (word >> 16) & 0x1F;
        if (op == 0x09 || op == 0x0D) && rs == 0 && rt == 3 {
            last_v1_const = Some((word & 0xFF) as u8);
        } else if insn.category == InsnCategory::Syscall
            && insn.mnemonic == "syscall"
            && let Some(code) = last_v1_const
        {
            syscalls.insert(code);
        }

        if insn.category == InsnCategory::Call
            && let Some(tgt) = insn.target
        {
            calls_out.insert(tgt);
        }

        let is_return = insn.category == InsnCategory::Return;
        let has_delay = insn.has_delay_slot;
        raw_insns.push(insn);
        pc = pc.wrapping_add(4);

        if is_return {
            if has_delay && pc < limit {
                let ds = decode_insn(pc, mem.fetch_u32(pc));
                raw_insns.push(ds);
                pc = pc.wrapping_add(4);
            }
            // If we're at or past any known internal branch target, stop scanning
            break;
        }
    }

    let end_addr = pc;

    // Identify block leader addresses
    let mut leaders = BTreeSet::new();
    leaders.insert(start_addr & !3);
    for (idx, insn) in raw_insns.iter().enumerate() {
        if matches!(
            insn.category,
            InsnCategory::Branch | InsnCategory::Jump | InsnCategory::Return
        ) {
            if let Some(tgt) = insn.target
                && tgt >= start_addr
                && tgt < end_addr
            {
                leaders.insert(tgt);
            }
            // Leader after the delay slot
            let after_idx = if insn.has_delay_slot {
                idx + 2
            } else {
                idx + 1
            };
            if let Some(next_insn) = raw_insns.get(after_idx) {
                leaders.insert(next_insn.pc);
            }
        }
    }

    let leader_list: Vec<u32> = leaders.into_iter().collect();
    let mut blocks = Vec::with_capacity(leader_list.len());

    for (id, &b_start) in leader_list.iter().enumerate() {
        let b_end = leader_list.get(id + 1).copied().unwrap_or(end_addr);
        let insns: Vec<DecodedInsn> = raw_insns
            .iter()
            .filter(|i| i.pc >= b_start && i.pc < b_end)
            .cloned()
            .collect();

        let mut successors = Vec::new();
        // Check branch/jump instruction (either last or second-to-last if delay slot is present)
        let term = if insns.len() >= 2 && insns[insns.len() - 2].has_delay_slot {
            Some(&insns[insns.len() - 2])
        } else {
            insns.last()
        };

        if let Some(t) = term {
            match t.category {
                InsnCategory::Branch => {
                    if let Some(tgt) = t.target {
                        successors.push(tgt);
                    }
                    if b_end < end_addr {
                        successors.push(b_end);
                    }
                }
                InsnCategory::Jump => {
                    if let Some(tgt) = t.target {
                        successors.push(tgt);
                    }
                }
                InsnCategory::Return => {}
                _ => {
                    if b_end < end_addr {
                        successors.push(b_end);
                    }
                }
            }
        }

        blocks.push(BasicBlock {
            id,
            start_addr: b_start,
            end_addr: b_end,
            insns,
            successors,
        });
    }

    FunctionInfo {
        name,
        start_addr: start_addr & !3,
        end_addr,
        blocks,
        calls_out: calls_out.into_iter().collect(),
        callers: Vec::new(),
        syscalls: syscalls.into_iter().collect(),
    }
}

/// Populates reverse call cross-references (`callers`) across all discovered functions.
pub fn populate_xrefs(functions: &mut [FunctionInfo]) {
    let mut caller_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for f in functions.iter() {
        for &target in &f.calls_out {
            caller_map.entry(target).or_default().push(f.start_addr);
        }
    }
    for f in functions.iter_mut() {
        if let Some(callers) = caller_map.remove(&f.start_addr) {
            f.callers = callers;
        }
    }
}
