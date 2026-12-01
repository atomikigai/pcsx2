//! MIPS R5900 (EE + MMI + COP0 + COP1 FPU) disassembler with PS2 hardware annotations.

#![forbid(unsafe_code)]

use ps2_core::GPR_NAMES;

/// High-level semantic category of a decoded R5900 instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsnCategory {
    Alu,
    Branch,
    Jump,
    Call,
    Return,
    Load,
    Store,
    Mmi,
    Fpu,
    Cop0,
    Syscall,
    Nop,
    Unknown,
}

/// Decoded R5900 instruction with resolved target and semantic category.
#[derive(Debug, Clone)]
pub struct DecodedInsn {
    pub pc: u32,
    pub word: u32,
    pub mnemonic: &'static str,
    pub operands: String,
    pub category: InsnCategory,
    pub target: Option<u32>,
    pub has_delay_slot: bool,
}

impl DecodedInsn {
    /// Formats a clean disassembly line (`00100000: 0C040008  jal 0x00100020`).
    pub fn format_line(&self) -> String {
        if self.operands.is_empty() {
            format!("{:08X}: {:08X}  {}", self.pc, self.word, self.mnemonic)
        } else {
            format!(
                "{:08X}: {:08X}  {:<8} {}",
                self.pc, self.word, self.mnemonic, self.operands
            )
        }
    }
}

#[inline]
fn reg(idx: usize) -> &'static str {
    GPR_NAMES[idx & 31]
}

/// Resolves well-known PS2 EE MMIO & GS privileged register addresses to symbolic names.
pub fn hw_register_name(addr: u32) -> Option<&'static str> {
    match addr {
        0x1000_0000 => Some("T0_COUNT"),
        0x1000_0010 => Some("T0_MODE"),
        0x1000_0020 => Some("T0_COMP"),
        0x1000_3000 => Some("GIF_CTRL"),
        0x1000_3010 => Some("GIF_MODE"),
        0x1000_3020 => Some("GIF_STAT"),
        0x1000_6000 => Some("GIF_FIFO"),
        0x1000_8000 => Some("D0_CHCR_VIF0"),
        0x1000_9000 => Some("D1_CHCR_VIF1"),
        0x1000_A000 => Some("D2_CHCR_GIF"),
        0x1000_A010 => Some("D2_MADR_GIF"),
        0x1000_A020 => Some("D2_QWC_GIF"),
        0x1000_A030 => Some("D2_TADR_GIF"),
        0x1000_E000 => Some("D_CTRL"),
        0x1000_E010 => Some("D_STAT"),
        0x1000_F000 => Some("INTC_STAT"),
        0x1000_F010 => Some("INTC_MASK"),
        0x1000_F200 => Some("SIF_MSCOM"),
        0x1000_F210 => Some("SIF_SMCOM"),
        0x1000_F220 => Some("SIF_MSFLG"),
        0x1000_F230 => Some("SIF_SMFLG"),
        0x1200_0000 => Some("GS_PMODE"),
        0x1200_0020 => Some("GS_SMODE2"),
        0x1200_0070 => Some("GS_DISPFB1"),
        0x1200_0080 => Some("GS_DISPLAY1"),
        0x1200_0090 => Some("GS_DISPFB2"),
        0x1200_00A0 => Some("GS_DISPLAY2"),
        0x1200_00E0 => Some("GS_BGCOLOR"),
        0x1200_1000 => Some("GS_CSR"),
        0x1200_1010 => Some("GS_IMR"),
        0x1200_1040 => Some("GS_BUSDIR"),
        0x1200_1080 => Some("GS_SIGLBLID"),
        _ => None,
    }
}

/// Decodes a single 32-bit R5900 instruction word at `pc`.
pub fn decode_insn(pc: u32, word: u32) -> DecodedInsn {
    if word == 0 {
        return DecodedInsn {
            pc,
            word,
            mnemonic: "nop",
            operands: String::new(),
            category: InsnCategory::Nop,
            target: None,
            has_delay_slot: false,
        };
    }

    let op = (word >> 26) & 0x3F;
    let rs = ((word >> 21) & 0x1F) as usize;
    let rt = ((word >> 16) & 0x1F) as usize;
    let rd = ((word >> 11) & 0x1F) as usize;
    let sa = (word >> 6) & 0x1F;
    let funct = word & 0x3F;
    let imm16 = (word & 0xFFFF) as u16;
    let simm16 = imm16 as i16;
    let next_pc = pc.wrapping_add(4);
    let btarget = next_pc.wrapping_add(((simm16 as i32) << 2) as u32);
    let jtarget = (next_pc & 0xF000_0000) | ((word & 0x03FF_FFFF) << 2);

    let mk = |mnemonic, operands, category, target, has_delay_slot| DecodedInsn {
        pc,
        word,
        mnemonic,
        operands,
        category,
        target,
        has_delay_slot,
    };

    match op {
        0x00 => match funct {
            0x00 => mk(
                "sll",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x02 => mk(
                "srl",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x03 => mk(
                "sra",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x04 => mk(
                "sllv",
                format!("${}, ${}, ${}", reg(rd), reg(rt), reg(rs)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x06 => mk(
                "srlv",
                format!("${}, ${}, ${}", reg(rd), reg(rt), reg(rs)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x07 => mk(
                "srav",
                format!("${}, ${}, ${}", reg(rd), reg(rt), reg(rs)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x08 => {
                let cat = if rs == 31 {
                    InsnCategory::Return
                } else {
                    InsnCategory::Jump
                };
                mk("jr", format!("${}", reg(rs)), cat, None, true)
            }
            0x09 => mk(
                "jalr",
                format!("${}, ${}", reg(rd), reg(rs)),
                InsnCategory::Call,
                None,
                true,
            ),
            0x0A => mk(
                "movz",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x0B => mk(
                "movn",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x0C => mk("syscall", String::new(), InsnCategory::Syscall, None, false),
            0x0D => mk("break", String::new(), InsnCategory::Syscall, None, false),
            0x0F => mk("sync", String::new(), InsnCategory::Cop0, None, false),
            0x10 => mk(
                "mfhi",
                format!("${}", reg(rd)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x11 => mk(
                "mthi",
                format!("${}", reg(rs)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x12 => mk(
                "mflo",
                format!("${}", reg(rd)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x13 => mk(
                "mtlo",
                format!("${}", reg(rs)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x18 => mk(
                "mult",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x19 => mk(
                "multu",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x1A => mk(
                "div",
                format!("${}, ${}", reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x1B => mk(
                "divu",
                format!("${}, ${}", reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x20 => mk(
                "add",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x21 => mk(
                "addu",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x22 => mk(
                "sub",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x23 => mk(
                "subu",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x24 => mk(
                "and",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x25 => mk(
                "or",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x26 => mk(
                "xor",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x27 => mk(
                "nor",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x2A => mk(
                "slt",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x2B => mk(
                "sltu",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x2C => mk(
                "dadd",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x2D => mk(
                "daddu",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x2E => mk(
                "dsub",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x2F => mk(
                "dsubu",
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x38 => mk(
                "dsll",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x3A => mk(
                "dsrl",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x3B => mk(
                "dsra",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x3C => mk(
                "dsll32",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x3E => mk(
                "dsrl32",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            0x3F => mk(
                "dsra32",
                format!("${}, ${}, {}", reg(rd), reg(rt), sa),
                InsnCategory::Alu,
                None,
                false,
            ),
            _ => mk(
                "special?",
                format!("0x{word:08X}"),
                InsnCategory::Unknown,
                None,
                false,
            ),
        },
        0x01 => match rt {
            0x00 => mk(
                "bltz",
                format!("${}, 0x{btarget:08X}", reg(rs)),
                InsnCategory::Branch,
                Some(btarget),
                true,
            ),
            0x01 => mk(
                "bgez",
                format!("${}, 0x{btarget:08X}", reg(rs)),
                InsnCategory::Branch,
                Some(btarget),
                true,
            ),
            0x02 => mk(
                "bltzl",
                format!("${}, 0x{btarget:08X}", reg(rs)),
                InsnCategory::Branch,
                Some(btarget),
                true,
            ),
            0x03 => mk(
                "bgezl",
                format!("${}, 0x{btarget:08X}", reg(rs)),
                InsnCategory::Branch,
                Some(btarget),
                true,
            ),
            0x10 => mk(
                "bltzal",
                format!("${}, 0x{btarget:08X}", reg(rs)),
                InsnCategory::Call,
                Some(btarget),
                true,
            ),
            0x11 => mk(
                "bgezal",
                format!("${}, 0x{btarget:08X}", reg(rs)),
                InsnCategory::Call,
                Some(btarget),
                true,
            ),
            _ => mk(
                "regimm?",
                format!("0x{word:08X}"),
                InsnCategory::Unknown,
                None,
                false,
            ),
        },
        0x02 => mk(
            "j",
            format!("0x{jtarget:08X}"),
            InsnCategory::Jump,
            Some(jtarget),
            true,
        ),
        0x03 => mk(
            "jal",
            format!("0x{jtarget:08X}"),
            InsnCategory::Call,
            Some(jtarget),
            true,
        ),
        0x04 => mk(
            "beq",
            format!("${}, ${}, 0x{btarget:08X}", reg(rs), reg(rt)),
            InsnCategory::Branch,
            Some(btarget),
            true,
        ),
        0x05 => mk(
            "bne",
            format!("${}, ${}, 0x{btarget:08X}", reg(rs), reg(rt)),
            InsnCategory::Branch,
            Some(btarget),
            true,
        ),
        0x06 => mk(
            "blez",
            format!("${}, 0x{btarget:08X}", reg(rs)),
            InsnCategory::Branch,
            Some(btarget),
            true,
        ),
        0x07 => mk(
            "bgtz",
            format!("${}, 0x{btarget:08X}", reg(rs)),
            InsnCategory::Branch,
            Some(btarget),
            true,
        ),
        0x08 => mk(
            "addi",
            format!("${}, ${}, {}", reg(rt), reg(rs), simm16),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x09 => mk(
            "addiu",
            format!("${}, ${}, {}", reg(rt), reg(rs), simm16),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x0A => mk(
            "slti",
            format!("${}, ${}, {}", reg(rt), reg(rs), simm16),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x0B => mk(
            "sltiu",
            format!("${}, ${}, {}", reg(rt), reg(rs), simm16),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x0C => mk(
            "andi",
            format!("${}, ${}, 0x{imm16:04X}", reg(rt), reg(rs)),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x0D => mk(
            "ori",
            format!("${}, ${}, 0x{imm16:04X}", reg(rt), reg(rs)),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x0E => mk(
            "xori",
            format!("${}, ${}, 0x{imm16:04X}", reg(rt), reg(rs)),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x0F => mk(
            "lui",
            format!("${}, 0x{imm16:04X}", reg(rt)),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x10 => match rs {
            0x00 => mk(
                "mfc0",
                format!("${}, cop0_{rd}", reg(rt)),
                InsnCategory::Cop0,
                None,
                false,
            ),
            0x04 => mk(
                "mtc0",
                format!("${}, cop0_{rd}", reg(rt)),
                InsnCategory::Cop0,
                None,
                false,
            ),
            0x10 => match funct {
                0x18 => mk("eret", String::new(), InsnCategory::Return, None, false),
                0x38 => mk("ei", String::new(), InsnCategory::Cop0, None, false),
                0x39 => mk("di", String::new(), InsnCategory::Cop0, None, false),
                _ => mk(
                    "cop0",
                    format!("0x{word:08X}"),
                    InsnCategory::Cop0,
                    None,
                    false,
                ),
            },
            _ => mk(
                "cop0",
                format!("0x{word:08X}"),
                InsnCategory::Cop0,
                None,
                false,
            ),
        },
        0x11 => match rs {
            0x00 => mk(
                "mfc1",
                format!("${}, $f{rd}", reg(rt)),
                InsnCategory::Fpu,
                None,
                false,
            ),
            0x04 => mk(
                "mtc1",
                format!("${}, $f{rd}", reg(rt)),
                InsnCategory::Fpu,
                None,
                false,
            ),
            0x08 => {
                let mn = if (rt & 1) != 0 { "bc1t" } else { "bc1f" };
                mk(
                    mn,
                    format!("0x{btarget:08X}"),
                    InsnCategory::Branch,
                    Some(btarget),
                    true,
                )
            }
            0x10 => {
                let mn = match funct {
                    0x00 => "add.s",
                    0x01 => "sub.s",
                    0x02 => "mul.s",
                    0x03 => "div.s",
                    0x04 => "sqrt.s",
                    0x1C => "madd.s",
                    0x24 => "cvt.w.s",
                    0x32 => "c.eq.s",
                    0x34 => "c.lt.s",
                    _ => "fpu.s",
                };
                mk(
                    mn,
                    format!("$f{sa}, $f{rd}, $f{rt}"),
                    InsnCategory::Fpu,
                    None,
                    false,
                )
            }
            0x14 if funct == 0x20 => mk(
                "cvt.s.w",
                format!("$f{sa}, $f{rd}"),
                InsnCategory::Fpu,
                None,
                false,
            ),
            _ => mk(
                "cop1",
                format!("0x{word:08X}"),
                InsnCategory::Fpu,
                None,
                false,
            ),
        },
        0x14 => mk(
            "beql",
            format!("${}, ${}, 0x{btarget:08X}", reg(rs), reg(rt)),
            InsnCategory::Branch,
            Some(btarget),
            true,
        ),
        0x15 => mk(
            "bnel",
            format!("${}, ${}, 0x{btarget:08X}", reg(rs), reg(rt)),
            InsnCategory::Branch,
            Some(btarget),
            true,
        ),
        0x18 => mk(
            "daddi",
            format!("${}, ${}, {}", reg(rt), reg(rs), simm16),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x19 => mk(
            "daddiu",
            format!("${}, ${}, {}", reg(rt), reg(rs), simm16),
            InsnCategory::Alu,
            None,
            false,
        ),
        0x1C => {
            let mn = match (funct, sa) {
                (0x04, _) => "plzcw",
                (0x08, 0x00) => "paddw",
                (0x08, 0x01) => "psubw",
                (0x08, 0x12) => "pextlw",
                (0x09, 0x0E) => "pcpyld",
                (0x09, 0x12) => "pand",
                (0x09, 0x13) => "pxor",
                (0x10, _) => "mfhi1",
                (0x12, _) => "mflo1",
                (0x18, _) => "mult1",
                (0x28, 0x12) => "pextuw",
                (0x29, 0x0E) => "pcpyud",
                (0x29, 0x12) => "por",
                (0x29, 0x13) => "pnor",
                _ => "mmi",
            };
            mk(
                mn,
                format!("${}, ${}, ${}", reg(rd), reg(rs), reg(rt)),
                InsnCategory::Mmi,
                None,
                false,
            )
        }
        0x1E => mk(
            "lq",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x1F => mk(
            "sq",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Store,
            None,
            false,
        ),
        0x20 => mk(
            "lb",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x21 => mk(
            "lh",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x23 => mk(
            "lw",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x24 => mk(
            "lbu",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x25 => mk(
            "lhu",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x27 => mk(
            "lwu",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x28 => mk(
            "sb",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Store,
            None,
            false,
        ),
        0x29 => mk(
            "sh",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Store,
            None,
            false,
        ),
        0x2B => mk(
            "sw",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Store,
            None,
            false,
        ),
        0x2F => mk(
            "cache",
            format!("0x{rt:X}, {simm16}(${})", reg(rs)),
            InsnCategory::Cop0,
            None,
            false,
        ),
        0x31 => mk(
            "lwc1",
            format!("$f{rt}, {simm16}(${})", reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x37 => mk(
            "ld",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Load,
            None,
            false,
        ),
        0x39 => mk(
            "swc1",
            format!("$f{rt}, {simm16}(${})", reg(rs)),
            InsnCategory::Store,
            None,
            false,
        ),
        0x3F => mk(
            "sd",
            format!("${}, {simm16}(${})", reg(rt), reg(rs)),
            InsnCategory::Store,
            None,
            false,
        ),
        _ => mk(
            "dw",
            format!("0x{word:08X}"),
            InsnCategory::Unknown,
            None,
            false,
        ),
    }
}
