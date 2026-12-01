//! Integrated ELF & BIOS Reverse Engineering analyzer (functions, symbols, XREFs, strings).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use ps2_core::{BiosInfo, ElfImage, MemoryMap};

use crate::cfg::{FunctionInfo, build_function_cfg, populate_xrefs};
use crate::decompile::decompile_function;
use crate::disasm::{InsnCategory, decode_insn};

/// Extracted ASCII string from a loaded image or BIOS ROM.
#[derive(Debug, Clone)]
pub struct ExtractedString {
    pub addr: u32,
    pub text: String,
}

/// Complete reverse-engineering report for a loaded PS2 ELF or BIOS ROM.
#[derive(Debug, Clone, Default)]
pub struct AnalysisReport {
    pub symbol_map: BTreeMap<u32, String>,
    pub functions: Vec<FunctionInfo>,
    pub strings: Vec<ExtractedString>,
    pub bios_info: Option<BiosInfo>,
}

impl AnalysisReport {
    /// Analyzes a loaded PS2 ELF image in `mem`, discovering functions, CFGs, XREFs, and strings.
    pub fn analyze_elf(elf: &ElfImage, mem: &MemoryMap) -> Self {
        let mut symbol_map = BTreeMap::new();
        let mut fn_entries: BTreeMap<u32, (String, Option<u32>)> = BTreeMap::new();

        // 1. Seed from ELF `.symtab`
        for sym in &elf.symbols {
            symbol_map.insert(sym.addr, sym.name.clone());
            if sym.is_function {
                let end = if sym.size > 0 {
                    Some(sym.addr.saturating_add(sym.size))
                } else {
                    None
                };
                fn_entries.insert(sym.addr, (sym.name.clone(), end));
            }
        }

        // 2. Always include ELF entry point
        fn_entries
            .entry(elf.entry_point)
            .or_insert_with(|| ("_start".to_string(), None));
        symbol_map
            .entry(elf.entry_point)
            .or_insert_with(|| "_start".to_string());

        // 3. Scan executable segments for `JAL` targets to catch stripped functions
        let mut code_end_limit = elf.entry_point.saturating_add(4096);
        let mut discovered_targets = BTreeSet::new();
        for seg in &elf.segments {
            if (seg.flags & 1) != 0 {
                // PF_X
                let start = seg.vaddr & !3;
                let end = start.saturating_add(seg.mem_size as u32);
                code_end_limit = code_end_limit.max(end);
                let mut pc = start;
                while pc < end {
                    let insn = decode_insn(pc, mem.fetch_u32(pc));
                    if insn.category == InsnCategory::Call
                        && let Some(tgt) = insn.target
                        && tgt >= start
                        && tgt < end
                    {
                        discovered_targets.insert(tgt);
                    }
                    pc = pc.wrapping_add(4);
                }
            }
        }

        for tgt in discovered_targets {
            fn_entries
                .entry(tgt)
                .or_insert_with(|| (format!("sub_{tgt:08X}"), None));
            symbol_map
                .entry(tgt)
                .or_insert_with(|| format!("sub_{tgt:08X}"));
        }

        // 4. Build CFGs for every discovered function
        let sorted_addrs: Vec<u32> = fn_entries.keys().copied().collect();
        let mut functions = Vec::with_capacity(sorted_addrs.len());
        for (i, &start) in sorted_addrs.iter().enumerate() {
            let (name, explicit_end) = &fn_entries[&start];
            let next_fn = sorted_addrs.get(i + 1).copied().unwrap_or(code_end_limit);
            let max_end = explicit_end.unwrap_or(next_fn).min(next_fn);
            let max_end = if max_end <= start {
                start.saturating_add(256)
            } else {
                max_end
            };
            functions.push(build_function_cfg(mem, name.clone(), start, max_end));
        }

        populate_xrefs(&mut functions);

        // 5. Extract printable ASCII strings from loaded segments
        let mut strings = Vec::new();
        for seg in &elf.segments {
            if let Some(slice) = mem.read_slice(seg.vaddr, seg.mem_size.min(64 * 1024)) {
                extract_ascii_strings(seg.vaddr, slice, 4, 256, &mut strings);
            }
        }

        Self {
            symbol_map,
            functions,
            strings,
            bios_info: None,
        }
    }

    /// Analyzes a PS2 BIOS ROM image (`ROMDIR` + reset vector CFG + strings).
    pub fn analyze_bios(bios: &BiosInfo, mem: &MemoryMap) -> Self {
        let mut symbol_map = BTreeMap::new();
        symbol_map.insert(0xBFC0_0000, "bios_reset_vector".to_string());

        let reset_fn = build_function_cfg(
            mem,
            "bios_reset_vector".to_string(),
            0xBFC0_0000,
            0xBFC0_0400,
        );
        let mut strings = Vec::new();
        extract_ascii_strings(
            0x1FC0_0000,
            &mem.bios()[..mem.bios().len().min(256 * 1024)],
            6,
            256,
            &mut strings,
        );

        Self {
            symbol_map,
            functions: vec![reset_fn],
            strings,
            bios_info: Some(bios.clone()),
        }
    }

    /// Finds a function containing `addr` (or nearest starting before `addr`).
    pub fn function_at(&self, addr: u32) -> Option<&FunctionInfo> {
        self.functions
            .iter()
            .find(|f| addr >= f.start_addr && addr < f.end_addr)
    }

    /// Decompiles the function matching `name_or_hex` (e.g. `render_frame` or `0x00100080`).
    pub fn decompile_by_query(&self, query: &str) -> Option<String> {
        let func = if let Some(hex) = query
            .strip_prefix("0x")
            .or_else(|| query.strip_prefix("0X"))
        {
            let addr = u32::from_str_radix(hex, 16).ok()?;
            self.function_at(addr)
                .or_else(|| self.functions.iter().find(|f| f.start_addr == addr))?
        } else {
            self.functions.iter().find(|f| f.name == query)?
        };
        Some(decompile_function(func, &self.symbol_map))
    }

    /// Decompiles a specific function by index.
    pub fn decompile_index(&self, idx: usize) -> Option<String> {
        let func = self.functions.get(idx)?;
        Some(decompile_function(func, &self.symbol_map))
    }
}

fn extract_ascii_strings(
    base_addr: u32,
    bytes: &[u8],
    min_len: usize,
    max_items: usize,
    out: &mut Vec<ExtractedString>,
) {
    let mut start: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if out.len() >= max_items {
            break;
        }
        let printable = (0x20..=0x7E).contains(&b);
        if printable {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take()
            && i - s >= min_len
            && let Ok(text) = std::str::from_utf8(&bytes[s..i])
        {
            out.push(ExtractedString {
                addr: base_addr.wrapping_add(s as u32),
                text: text.to_string(),
            });
        }
    }
}
