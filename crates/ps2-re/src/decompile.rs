//! Structured R5900 → C-like pseudocode decompiler with constant propagation,
//! structured `do { ... } while (...)` loop reconstruction, hardware MMIO naming,
//! EE syscall lifting, and symbol resolution.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

use ps2_core::{GPR_NAMES, syscall_name};

use crate::cfg::FunctionInfo;
use crate::disasm::hw_register_name;

#[inline]
fn rname(idx: usize) -> &'static str {
    GPR_NAMES[idx & 31]
}

/// Decompiles a discovered function into structured C-like pseudocode.
pub fn decompile_function(func: &FunctionInfo, symbols: &BTreeMap<u32, String>) -> String {
    let empty_strings = BTreeMap::new();
    decompile_function_with_strings(func, symbols, &empty_strings)
}

/// Decompiles a discovered function with inline string literal resolution for `LUI + ADDIU/ORI` addresses.
pub fn decompile_function_with_strings(
    func: &FunctionInfo,
    symbols: &BTreeMap<u32, String>,
    strings: &BTreeMap<u32, String>,
) -> String {
    let mut out = String::with_capacity(2048);

    let _ = writeln!(
        out,
        "// Function: {} @ 0x{:08X}..0x{:08X} ({} bytes, {} basic blocks, {} insns)",
        func.name,
        func.start_addr,
        func.end_addr,
        func.end_addr.saturating_sub(func.start_addr),
        func.blocks.len(),
        func.insn_count()
    );
    if !func.callers.is_empty() {
        let callers: Vec<String> = func
            .callers
            .iter()
            .map(|a| {
                symbols
                    .get(a)
                    .cloned()
                    .unwrap_or_else(|| format!("sub_{a:08X}"))
            })
            .collect();
        let _ = writeln!(out, "// XREFs (callers): {}", callers.join(", "));
    }
    if !func.syscalls.is_empty() {
        let scs: Vec<String> = func
            .syscalls
            .iter()
            .map(|&c| format!("{}(0x{c:02X})", syscall_name(c)))
            .collect();
        let _ = writeln!(out, "// EE Syscalls: {}", scs.join(", "));
    }
    let _ = writeln!(out, "void {}(void) {{", func.name);

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let self_back_edge = block.successors.contains(&block.start_addr);
        if self_back_edge {
            let _ = writeln!(out, "    do {{ // loop @ 0x{:08X}", block.start_addr);
        } else if b_idx > 0 || func.blocks.len() > 1 {
            let _ = writeln!(out, "loc_{:08X}:", block.start_addr);
        }

        let indent = if self_back_edge { "        " } else { "    " };
        let mut known_const: [Option<u64>; 32] = [None; 32];
        known_const[0] = Some(0);
        let mut loop_cond: Option<String> = None;

        for insn in &block.insns {
            let w = insn.word;
            if w == 0 {
                continue;
            }
            let op = (w >> 26) & 0x3F;
            let rs = ((w >> 21) & 0x1F) as usize;
            let rt = ((w >> 16) & 0x1F) as usize;
            let rd = ((w >> 11) & 0x1F) as usize;
            let sa = (w >> 6) & 0x1F;
            let funct = w & 0x3F;
            let imm16 = (w & 0xFFFF) as u16;
            let simm16 = imm16 as i16;

            match op {
                0x0F if rt != 0 => {
                    let v = ((imm16 as i32) << 16) as i64 as u64;
                    known_const[rt] = Some(v);
                    let _ = writeln!(
                        out,
                        "{indent}{} = 0x{:08X};",
                        rname(rt),
                        (imm16 as u32) << 16
                    );
                }
                0x08 | 0x09 if rt != 0 => {
                    if rs == 0 {
                        let v = (simm16 as i64) as u64;
                        known_const[rt] = Some(v);
                        let _ = writeln!(out, "{indent}{} = {simm16};", rname(rt));
                    } else if rs == 29 && rt == 29 {
                        if simm16 < 0 {
                            let _ =
                                writeln!(out, "{indent}// stack frame alloc ({} bytes)", -simm16);
                        } else {
                            let _ =
                                writeln!(out, "{indent}// stack frame release ({simm16} bytes)");
                        }
                    } else if let Some(base) = known_const[rs] {
                        let v = (base as i32).wrapping_add(simm16 as i32) as i64 as u64;
                        known_const[rt] = Some(v);
                        let addr32 = v as u32;
                        if let Some(s) = strings.get(&addr32) {
                            let _ =
                                writeln!(out, "{indent}{} = {:?}; // 0x{addr32:08X}", rname(rt), s);
                        } else if let Some(hw) = hw_register_name(addr32) {
                            let _ =
                                writeln!(out, "{indent}{} = &{hw}; // 0x{addr32:08X}", rname(rt));
                        } else {
                            let _ = writeln!(out, "{indent}{} = 0x{addr32:08X};", rname(rt));
                        }
                    } else {
                        known_const[rt] = None;
                        if simm16 >= 0 {
                            let _ =
                                writeln!(out, "{indent}{} = {} + {simm16};", rname(rt), rname(rs));
                        } else {
                            let _ = writeln!(
                                out,
                                "{indent}{} = {} - {};",
                                rname(rt),
                                rname(rs),
                                -simm16
                            );
                        }
                    }
                }
                0x0D if rt != 0 => {
                    if let Some(base) = known_const[rs] {
                        let v = base | (imm16 as u64);
                        known_const[rt] = Some(v);
                        let addr32 = v as u32;
                        if let Some(s) = strings.get(&addr32) {
                            let _ =
                                writeln!(out, "{indent}{} = {:?}; // 0x{addr32:08X}", rname(rt), s);
                        } else if let Some(hw) = hw_register_name(addr32) {
                            let _ =
                                writeln!(out, "{indent}{} = &{hw}; // 0x{addr32:08X}", rname(rt));
                        } else {
                            let _ = writeln!(out, "{indent}{} = 0x{v:X};", rname(rt));
                        }
                    } else {
                        known_const[rt] = None;
                        let _ =
                            writeln!(out, "{indent}{} = {} | 0x{imm16:X};", rname(rt), rname(rs));
                    }
                }
                0x0C if rt != 0 => {
                    known_const[rt] = known_const[rs].map(|v| v & (imm16 as u64));
                    let _ = writeln!(out, "{indent}{} = {} & 0x{imm16:X};", rname(rt), rname(rs));
                }
                0x00 => match funct {
                    0x00 if rd != 0 => {
                        known_const[rd] =
                            known_const[rt].map(|v| ((v as u32) << sa) as i32 as i64 as u64);
                        let _ = writeln!(out, "{indent}{} = {} << {sa};", rname(rd), rname(rt));
                    }
                    0x08 => {
                        if rs == 31 {
                            let _ = writeln!(out, "{indent}return;");
                        } else {
                            let _ = writeln!(out, "{indent}goto *{};", rname(rs));
                        }
                    }
                    0x0C => {
                        let code = known_const[3].map(|v| (v & 0xFF) as u8).unwrap_or(0);
                        let name = syscall_name(code);
                        let _ = writeln!(
                            out,
                            "{indent}ee_syscall_{name}(a0, a1, a2, a3); // v1 = 0x{code:02X}"
                        );
                    }
                    0x20 | 0x21 if rd != 0 => {
                        known_const[rd] = None;
                        let _ = writeln!(
                            out,
                            "{indent}{} = {} + {};",
                            rname(rd),
                            rname(rs),
                            rname(rt)
                        );
                    }
                    0x22 | 0x23 if rd != 0 => {
                        known_const[rd] = None;
                        let _ = writeln!(
                            out,
                            "{indent}{} = {} - {};",
                            rname(rd),
                            rname(rs),
                            rname(rt)
                        );
                    }
                    0x24 if rd != 0 => {
                        known_const[rd] = None;
                        let _ = writeln!(
                            out,
                            "{indent}{} = {} & {};",
                            rname(rd),
                            rname(rs),
                            rname(rt)
                        );
                    }
                    0x25 if rd != 0 => {
                        if let (Some(a), Some(b)) = (known_const[rs], known_const[rt]) {
                            let v = a | b;
                            known_const[rd] = Some(v);
                            let _ = writeln!(out, "{indent}{} = 0x{v:016X}ULL;", rname(rd));
                        } else {
                            known_const[rd] = None;
                            let _ = writeln!(
                                out,
                                "{indent}{} = {} | {};",
                                rname(rd),
                                rname(rs),
                                rname(rt)
                            );
                        }
                    }
                    0x3C if rd != 0 => {
                        known_const[rd] = known_const[rt].map(|v| v.wrapping_shl(sa + 32));
                        let _ = writeln!(
                            out,
                            "{indent}{} = ((u64){}) << {};",
                            rname(rd),
                            rname(rt),
                            sa + 32
                        );
                    }
                    _ => {
                        if rd != 0 {
                            known_const[rd] = None;
                        }
                        let _ = writeln!(out, "{indent}/* {} {} */", insn.mnemonic, insn.operands);
                    }
                },
                0x02 => {
                    if let Some(tgt) = insn.target {
                        if self_back_edge && tgt == block.start_addr {
                            loop_cond = Some("true".to_string());
                        } else {
                            let _ = writeln!(out, "{indent}goto loc_{tgt:08X};");
                        }
                    }
                }
                0x03 => {
                    if let Some(tgt) = insn.target {
                        let callee = symbols
                            .get(&tgt)
                            .cloned()
                            .unwrap_or_else(|| format!("sub_{tgt:08X}"));
                        let _ = writeln!(out, "{indent}{callee}();");
                    }
                }
                0x04 => {
                    if let Some(tgt) = insn.target {
                        if self_back_edge && tgt == block.start_addr {
                            loop_cond = Some(format!("{} == {}", rname(rs), rname(rt)));
                        } else {
                            let _ = writeln!(
                                out,
                                "{indent}if ({} == {}) goto loc_{tgt:08X};",
                                rname(rs),
                                rname(rt)
                            );
                        }
                    }
                }
                0x05 => {
                    if let Some(tgt) = insn.target {
                        if self_back_edge && tgt == block.start_addr {
                            loop_cond = Some(format!("{} != {}", rname(rs), rname(rt)));
                        } else {
                            let _ = writeln!(
                                out,
                                "{indent}if ({} != {}) goto loc_{tgt:08X};",
                                rname(rs),
                                rname(rt)
                            );
                        }
                    }
                }
                0x23 | 0x37 if rt != 0 => {
                    known_const[rt] = None;
                    let ty = if op == 0x37 { "u64" } else { "u32" };
                    if rs == 29 && rt == 31 {
                        let _ = writeln!(out, "{indent}// restore saved ra");
                    } else if let Some(base) = known_const[rs] {
                        let eff = (base as u32).wrapping_add(simm16 as i32 as u32);
                        if let Some(hw) = hw_register_name(eff) {
                            let _ = writeln!(
                                out,
                                "{indent}{} = {hw}; // *(volatile {ty}*)0x{eff:08X}",
                                rname(rt)
                            );
                        } else {
                            let _ = writeln!(out, "{indent}{} = *({ty}*)0x{eff:08X};", rname(rt));
                        }
                    } else {
                        let _ = writeln!(
                            out,
                            "{indent}{} = *({ty}*)({} + 0x{:X});",
                            rname(rt),
                            rname(rs),
                            simm16
                        );
                    }
                }
                0x2B | 0x3F => {
                    let ty = if op == 0x3F { "u64" } else { "u32" };
                    if rs == 29 && rt == 31 {
                        let _ = writeln!(out, "{indent}// save ra on stack");
                    } else if let Some(base) = known_const[rs] {
                        let eff = (base as u32).wrapping_add(simm16 as i32 as u32);
                        let val_repr = known_const[rt]
                            .map(|v| format!("0x{v:X}"))
                            .unwrap_or_else(|| rname(rt).to_string());
                        if let Some(hw) = hw_register_name(eff) {
                            let _ = writeln!(
                                out,
                                "{indent}{hw} = {val_repr}; // *(volatile {ty}*)0x{eff:08X}"
                            );
                        } else {
                            let _ = writeln!(out, "{indent}*({ty}*)0x{eff:08X} = {val_repr};");
                        }
                    } else {
                        let _ = writeln!(
                            out,
                            "{indent}*({ty}*)({} + 0x{:X}) = {};",
                            rname(rs),
                            simm16,
                            rname(rt)
                        );
                    }
                }
                _ => {
                    let _ = writeln!(out, "{indent}/* {} {} */", insn.mnemonic, insn.operands);
                }
            }
        }

        if self_back_edge {
            let cond = loop_cond.unwrap_or_else(|| "true".to_string());
            let _ = writeln!(out, "    }} while ({cond});");
        }
    }

    let _ = writeln!(out, "}}");
    out
}
