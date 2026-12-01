//! Integrated PlayStation 2 reverse-engineering & decompilation engine:
//! R5900 disassembler, delay-slot-aware CFG builder, XREF tracker, C-like pseudocode
//! decompiler, and ELF/BIOS `ROMDIR` static analyzer.

#![forbid(unsafe_code)]

pub mod analyzer;
pub mod cfg;
pub mod decompile;
pub mod disasm;

pub use analyzer::{AnalysisReport, ExtractedString};
pub use cfg::{BasicBlock, FunctionInfo, build_function_cfg, populate_xrefs};
pub use decompile::{decompile_function, decompile_function_with_strings};
pub use disasm::{DecodedInsn, InsnCategory, decode_insn, hw_register_name};
