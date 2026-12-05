//! PS2-specific linear Micro-IR, R5900 block lifter, native branch lowering, and
//! constant-folding optimizer.

#![forbid(unsafe_code)]

use ps2_core::MemoryMap;

/// Branch condition for native Tier-2 control-flow lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchCond {
    Eq,
    Ne,
    Ltz,
    Gez,
    Lez,
    Gtz,
    /// COP1 FPU condition false (`BC1F`: `(fcr31 & (1 << 23)) == 0`).
    FpuFalse,
    /// COP1 FPU condition true (`BC1T`: `(fcr31 & (1 << 23)) != 0`).
    FpuTrue,
}

/// Terminal control-flow transition at the end of a compiled basic block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockExit {
    /// Block ended at `max_insns` without a branch; continue at `end_pc`.
    Fallthrough,
    /// Unconditional `J` or `JAL` (optional `$ra` link write + delay slot op).
    Jump {
        target_pc: u32,
        link_reg: Option<u8>,
        link_pc: u32,
        delay_op: Option<IrOp>,
    },
    /// Indirect register jump `JR` or `JALR`.
    JumpReg {
        reg: u8,
        link_reg: Option<u8>,
        link_pc: u32,
        delay_op: Option<IrOp>,
    },
    /// Conditional branch (`BEQ/BNE/BLTZ/BGEZ/BLEZ/BGTZ/BC1F/BC1T` + `*L` likely variants)
    /// with native delay slot (nullified when `likely && !taken`).
    CondBranch {
        cond: BranchCond,
        rs: u8,
        rt: u8,
        taken_pc: u32,
        fallthrough_pc: u32,
        delay_op: Option<IrOp>,
        likely: bool,
    },
    /// Control flow was handled via `IrOp::InterpretOne` (e.g. `SYSCALL`, `BREAK`, `ERET`, branch-likely).
    SlowControlFlow,
}

/// 128-bit EE MMI binary vector operations compiled natively in SSE2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmiVec2Kind {
    Pnor,
    Paddh,
    Psubh,
    Paddb,
    Psubb,
    Pcpyld,
    Pcpyud,
    Pextlw,
    Pextuw,
    Pextlh,
    Pextuh,
    Pextlb,
    Pextub,
}

/// 128-bit EE MMI immediate shift operations compiled natively in SSE2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmiShiftKind {
    Psllw,
    Psrlw,
    Psraw,
    Psllh,
    Psrlh,
    Psrah,
}

/// R5900 MMI multiply / pipeline-1 HI1/LO1 operations compiled natively in x86_64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmiMulKind {
    Mult1,
    Multu1,
    Madd,
    Maddu,
    Madd1,
    Maddu1,
    Mfhi1,
    Mflo1,
    Mthi1,
    Mtlo1,
}

/// 128-bit EE MMI pack operations compiled natively in SSE2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmiPackKind {
    Ppacw,
    Ppach,
    Ppacb,
    Pinteh,
}

/// 128-bit EE MMI unary halfword/word shuffle operations compiled natively in SSE2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmiShuffleKind {
    Prevh,
    Pcpyh,
    Pexeh,
    Pexch,
    Pexew,
    Pexcw,
    Prot3w,
}

/// Compact Micro-IR operations designed for direct bare-metal lowering to x86_64/SSE2-AVX2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrOp {
    /// Load sign-extended 32-bit immediate into GPR `dst` (fuses `LUI + ORI/ADDIU`).
    Const32 {
        dst: u8,
        value: i32,
    },
    /// 32-bit sign-extended add immediate.
    AddI32 {
        dst: u8,
        src: u8,
        imm: i32,
    },
    /// 32-bit sign-extended register add.
    Add32 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 32-bit sign-extended register sub.
    Sub32 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit register add (`DADD`/`DADDU`).
    Add64 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit register sub (`DSUB`/`DSUBU`).
    Sub64 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit bitwise AND.
    And64 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit bitwise OR.
    Or64 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit bitwise XOR.
    Xor64 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit bitwise OR immediate.
    OrI64 {
        dst: u8,
        src: u8,
        imm: u64,
    },
    /// 64-bit bitwise AND immediate.
    AndI64 {
        dst: u8,
        src: u8,
        imm: u64,
    },
    /// 32-bit logical shift left (`SLL`).
    Shl32 {
        dst: u8,
        src: u8,
        shamt: u8,
    },
    /// 32-bit logical shift right (`SRL`).
    Shr32 {
        dst: u8,
        src: u8,
        shamt: u8,
    },
    /// 32-bit arithmetic shift right (`SRA`).
    Sar32 {
        dst: u8,
        src: u8,
        shamt: u8,
    },
    /// 64-bit logical shift left by `32 + shamt` (`DSLL32`).
    DShl32 {
        dst: u8,
        src: u8,
        shamt: u8,
    },
    /// 64-bit add immediate (`DADDI`/`DADDIU`).
    DAddI64 {
        dst: u8,
        src: u8,
        imm: i32,
    },
    /// 64-bit logical/arithmetic shifts (`DSLL`, `DSRL`, `DSRA`, `DSRL32`, `DSRA32`).
    DShl {
        dst: u8,
        src: u8,
        shamt: u8,
    },
    DShr {
        dst: u8,
        src: u8,
        shamt: u8,
    },
    DSar {
        dst: u8,
        src: u8,
        shamt: u8,
    },
    /// Signed & unsigned 32-bit integer division (`DIV`/`DIVU`, writing `LO`/`HI`).
    Div {
        lhs: u8,
        rhs: u8,
    },
    Divu {
        lhs: u8,
        rhs: u8,
    },
    /// Fastmem-eligible 32-bit zero-extended load (`LWU`).
    Lwu {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    /// Fastmem-eligible 32-bit sign-extended load (`LW`).
    Lw {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    /// Fastmem-eligible 32-bit store (`SW`).
    Sw {
        pc: u32,
        src: u8,
        base: u8,
        offset: i16,
    },
    /// Fastmem-eligible 64-bit load (`LD`).
    Ld {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    /// Fastmem-eligible 64-bit store (`SD`).
    Sd {
        pc: u32,
        src: u8,
        base: u8,
        offset: i16,
    },
    /// Fastmem-eligible 128-bit quadword load (`LQ`, SSE2 `movdqu`).
    Lq {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    /// Fastmem-eligible 128-bit quadword store (`SQ`, SSE2 `movdqu`).
    Sq {
        pc: u32,
        src: u8,
        base: u8,
        offset: i16,
    },
    /// 128-bit EE MMI 4×32-bit lane add (`PADDW` -> SSE2 `paddd`).
    Paddw {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 128-bit EE MMI 4×32-bit lane sub (`PSUBW` -> SSE2 `psubd`).
    Psubw {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 128-bit EE MMI bitwise AND (`PAND` -> SSE2 `pand`).
    Pand {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 128-bit EE MMI bitwise OR (`POR` -> SSE2 `por`).
    Por {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 128-bit EE MMI bitwise XOR (`PXOR` -> SSE2 `pxor`).
    Pxor {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 128-bit EE MMI binary vector op (`PNOR`, `PADDH`, `PSUBH`, `PADDB`, `PSUBB`, `PCPYLD/UD`, `PEXT*`).
    MmiVec2 {
        kind: MmiVec2Kind,
        dst: u8,
        rs: u8,
        rt: u8,
    },
    /// 128-bit EE MMI immediate shift (`PSLLW/PSRLW/PSRAW`, `PSLLH/PSRLH/PSRAH`).
    MmiShift {
        kind: MmiShiftKind,
        dst: u8,
        src: u8,
        sh: u8,
    },
    /// R5900 MMI pipeline-1 multiply / MADD / HI1-LO1 move.
    MmiMul {
        kind: MmiMulKind,
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit signed less-than (`SLT` -> `cmp` + `setl`).
    Slt {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit unsigned less-than (`SLTU` -> `cmp` + `setb`).
    Sltu {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// 64-bit signed less-than immediate (`SLTI`).
    Slti {
        dst: u8,
        src: u8,
        imm: i32,
    },
    /// 64-bit unsigned less-than sign-extended immediate (`SLTIU`).
    Sltiu {
        dst: u8,
        src: u8,
        imm: i32,
    },
    /// COP1 move from FPU (`MFC1`, sign-extended 32->64).
    Mfc1 {
        rt: u8,
        fs: u8,
    },
    /// COP1 move to FPU (`MTC1`).
    Mtc1 {
        rt: u8,
        fs: u8,
    },
    /// COP1 scalar FP32 add (`ADD.S` -> SSE `addss`).
    FAddS {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    /// COP1 scalar FP32 sub (`SUB.S` -> SSE `subss`).
    FSubS {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    /// COP1 scalar FP32 mul (`MUL.S` -> SSE `mulss`).
    FMulS {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    /// COP1 scalar FP32 div (`DIV.S` -> SSE `divss`).
    FDivS {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    /// COP1 scalar FP32 sqrt of `|ft|` (`SQRT.S` -> mask sign + SSE `sqrtss`).
    FSqrtS {
        fd: u8,
        ft: u8,
    },
    /// COP1 scalar FP32 abs (`ABS.S`).
    FAbsS {
        fd: u8,
        fs: u8,
    },
    /// COP1 scalar FP32 move (`MOV.S`).
    FMovS {
        fd: u8,
        fs: u8,
    },
    /// COP1 scalar FP32 negate (`NEG.S`).
    FNegS {
        fd: u8,
        fs: u8,
    },
    /// COP1 scalar FP32 max (`MAX.S` -> SSE `maxss`).
    FMaxS {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    /// COP1 scalar FP32 min (`MIN.S` -> SSE `minss`).
    FMinS {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    /// COP1 FPU accumulator ops (`ADDA.S`, `SUBA.S`, `MULA.S`, `MADD.S`, `MSUB.S`, `MADDA.S`, `MSUBA.S`).
    FAddAS {
        fs: u8,
        ft: u8,
    },
    FSubAS {
        fs: u8,
        ft: u8,
    },
    FMulAS {
        fs: u8,
        ft: u8,
    },
    FMaddS {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    FMsubS {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    FMaddAS {
        fs: u8,
        ft: u8,
    },
    FMsubAS {
        fs: u8,
        ft: u8,
    },
    /// COP1 integer/float conversions (`CVT.S.W`, `CVT.W.S`).
    FCvtSW {
        fd: u8,
        fs: u8,
    },
    FCvtWS {
        fd: u8,
        fs: u8,
    },
    /// COP1 comparisons setting `FCR31` bit 23 (`C.EQ.S`, `C.LT.S`, `C.LE.S`).
    FCmpEqS {
        fs: u8,
        ft: u8,
    },
    FCmpLtS {
        fs: u8,
        ft: u8,
    },
    FCmpLeS {
        fs: u8,
        ft: u8,
    },
    /// Fastmem-eligible 32-bit FPU load (`LWC1`).
    Lwc1 {
        pc: u32,
        ft: u8,
        base: u8,
        offset: i16,
    },
    /// Fastmem-eligible 32-bit FPU store (`SWC1`).
    Swc1 {
        pc: u32,
        ft: u8,
        base: u8,
        offset: i16,
    },
    /// 64-bit bitwise XOR immediate (`XORI`).
    XorI64 {
        dst: u8,
        src: u8,
        imm: u64,
    },
    /// 64-bit bitwise NOR (`NOR`).
    Nor64 {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    /// Conditional move if `rt == 0` (`MOVZ`).
    Movz {
        dst: u8,
        src: u8,
        cond: u8,
    },
    /// Conditional move if `rt != 0` (`MOVN`).
    Movn {
        dst: u8,
        src: u8,
        cond: u8,
    },
    /// 32-bit variable shifts (`SLLV`, `SRLV`, `SRAV`).
    ShlV32 {
        dst: u8,
        src: u8,
        shamt_reg: u8,
    },
    ShrV32 {
        dst: u8,
        src: u8,
        shamt_reg: u8,
    },
    SarV32 {
        dst: u8,
        src: u8,
        shamt_reg: u8,
    },
    /// Signed/unsigned 32×32->64 multiply (`MULT`/`MULTU`, R5900 also writes `lo` to `rd` if `rd != 0`).
    Mult {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    Multu {
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    Mfhi {
        dst: u8,
    },
    Mflo {
        dst: u8,
    },
    Mthi {
        src: u8,
    },
    Mtlo {
        src: u8,
    },
    /// Fastmem-eligible byte & halfword loads/stores (`LB`, `LBU`, `LH`, `LHU`, `SB`, `SH`).
    Lb {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    Lbu {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    Lh {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    Lhu {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    Sb {
        pc: u32,
        src: u8,
        base: u8,
        offset: i16,
    },
    Sh {
        pc: u32,
        src: u8,
        base: u8,
        offset: i16,
    },
    /// 128-bit VU0 vector load (`LQC2 ft, offset(base)`).
    Lqc2 {
        pc: u32,
        ft: u8,
        base: u8,
        offset: i16,
    },
    /// 128-bit VU0 vector store (`SQC2 ft, offset(base)`).
    Sqc2 {
        pc: u32,
        ft: u8,
        base: u8,
        offset: i16,
    },
    /// 128-bit move from VU0 VF register to EE GPR (`QMFC2 rt, rd`).
    Qmfc2 {
        rt: u8,
        rd: u8,
    },
    /// 128-bit move from EE GPR to VU0 VF register (`QMTC2 rt, rd`).
    Qmtc2 {
        rt: u8,
        rd: u8,
    },
    /// Native SSE2 VU0 COP2 macro-mode vector instruction (`opcode 0x12, rs >= 0x10`).
    Vu0Macro {
        word: u32,
    },
    /// Read COP0 register (`MFC0 $rt, $rd`) natively without breaking JIT block chaining.
    Mfc0 {
        rt: u8,
        rd: u8,
    },
    /// 128-bit EE MMI pack (`PPACW`, `PPACH`, `PPACB`).
    MmiPack {
        kind: MmiPackKind,
        dst: u8,
        rs: u8,
        rt: u8,
    },
    /// 128-bit EE MMI unary shuffle (`PREVH`, `PCPYH`, `PEXEH`, `PEXCH`, `PEXEW`, `PEXCW`, `PROT3W`).
    MmiShuffle {
        kind: MmiShuffleKind,
        dst: u8,
        rt: u8,
    },
    /// 128-bit funnel shift right variable (`QFSRV rd, rs, rt` using `ee.sa`).
    Qfsrv {
        dst: u8,
        rs: u8,
        rt: u8,
    },
    /// 64-bit unaligned little-endian loads/stores (`LDL`/`LDR`/`SDL`/`SDR`).
    Ldl {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    Ldr {
        pc: u32,
        dst: u8,
        base: u8,
        offset: i16,
    },
    Sdl {
        pc: u32,
        src: u8,
        base: u8,
        offset: i16,
    },
    Sdr {
        pc: u32,
        src: u8,
        base: u8,
        offset: i16,
    },
    /// Fallback: execute one architectural R5900 instruction at `pc` via interpreter.
    InterpretOne {
        pc: u32,
    },
}

/// Compiled basic block in Micro-IR with optimization metrics and native terminator.
#[derive(Debug, Clone)]
pub struct CompiledBlock {
    pub start_pc: u32,
    pub end_pc: u32,
    pub guest_insns: u32,
    pub ops: Vec<IrOp>,
    pub exit: BlockExit,
    pub fused_const_pairs: u32,
    pub eliminated_nops: u32,
    pub ends_with_control_flow: bool,
    pub has_sys_fallback: bool,
    pub executions: u64,
}

/// Lifts a single non-control-flow instruction into an `IrOp` (`None` if `NOP`/`PREF`/`SYNC`).
fn lift_simple_insn(pc: u32, word: u32) -> Option<IrOp> {
    if word == 0 {
        return None;
    }
    let op = (word >> 26) & 0x3F;
    let rs = ((word >> 21) & 0x1F) as u8;
    let rt = ((word >> 16) & 0x1F) as u8;
    let rd = ((word >> 11) & 0x1F) as u8;
    let sa = ((word >> 6) & 0x1F) as u8;
    let funct = word & 0x3F;
    if op == 0x33 || (op == 0x00 && funct == 0x0F) {
        return None;
    }
    let imm16 = (word & 0xFFFF) as u16;
    let simm16 = imm16 as i16;

    let ir = match op {
        0x0F if rt != 0 => IrOp::Const32 {
            dst: rt,
            value: ((imm16 as u32) << 16) as i32,
        },
        0x08 | 0x09 if rt != 0 => {
            if rs == 0 {
                IrOp::Const32 {
                    dst: rt,
                    value: simm16 as i32,
                }
            } else {
                IrOp::AddI32 {
                    dst: rt,
                    src: rs,
                    imm: simm16 as i32,
                }
            }
        }
        0x0A if rt != 0 => IrOp::Slti {
            dst: rt,
            src: rs,
            imm: simm16 as i32,
        },
        0x0B if rt != 0 => IrOp::Sltiu {
            dst: rt,
            src: rs,
            imm: simm16 as i32,
        },
        0x0C if rt != 0 => IrOp::AndI64 {
            dst: rt,
            src: rs,
            imm: imm16 as u64,
        },
        0x0D if rt != 0 => IrOp::OrI64 {
            dst: rt,
            src: rs,
            imm: imm16 as u64,
        },
        0x0E if rt != 0 => IrOp::XorI64 {
            dst: rt,
            src: rs,
            imm: imm16 as u64,
        },
        0x00 => match funct {
            0x00 if rd != 0 => IrOp::Shl32 {
                dst: rd,
                src: rt,
                shamt: sa,
            },
            0x02 if rd != 0 => IrOp::Shr32 {
                dst: rd,
                src: rt,
                shamt: sa,
            },
            0x03 if rd != 0 => IrOp::Sar32 {
                dst: rd,
                src: rt,
                shamt: sa,
            },
            0x04 if rd != 0 => IrOp::ShlV32 {
                dst: rd,
                src: rt,
                shamt_reg: rs,
            },
            0x06 if rd != 0 => IrOp::ShrV32 {
                dst: rd,
                src: rt,
                shamt_reg: rs,
            },
            0x07 if rd != 0 => IrOp::SarV32 {
                dst: rd,
                src: rt,
                shamt_reg: rs,
            },
            0x0A if rd != 0 => IrOp::Movz {
                dst: rd,
                src: rs,
                cond: rt,
            },
            0x0B if rd != 0 => IrOp::Movn {
                dst: rd,
                src: rs,
                cond: rt,
            },
            0x10 if rd != 0 => IrOp::Mfhi { dst: rd },
            0x11 => IrOp::Mthi { src: rs },
            0x12 if rd != 0 => IrOp::Mflo { dst: rd },
            0x13 => IrOp::Mtlo { src: rs },
            0x18 => IrOp::Mult {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x19 => IrOp::Multu {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x1A => IrOp::Div { lhs: rs, rhs: rt },
            0x1B => IrOp::Divu { lhs: rs, rhs: rt },
            0x20 | 0x21 if rd != 0 => IrOp::Add32 {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x22 | 0x23 if rd != 0 => IrOp::Sub32 {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x24 if rd != 0 => IrOp::And64 {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x25 if rd != 0 => IrOp::Or64 {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x26 if rd != 0 => IrOp::Xor64 {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x27 if rd != 0 => IrOp::Nor64 {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x2A if rd != 0 => IrOp::Slt {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x2B if rd != 0 => IrOp::Sltu {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x2C | 0x2D if rd != 0 => IrOp::Add64 {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x2E | 0x2F if rd != 0 => IrOp::Sub64 {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            0x38 if rd != 0 => IrOp::DShl {
                dst: rd,
                src: rt,
                shamt: sa,
            },
            0x3A if rd != 0 => IrOp::DShr {
                dst: rd,
                src: rt,
                shamt: sa,
            },
            0x3B if rd != 0 => IrOp::DSar {
                dst: rd,
                src: rt,
                shamt: sa,
            },
            0x3C if rd != 0 => IrOp::DShl32 {
                dst: rd,
                src: rt,
                shamt: sa,
            },
            0x3E if rd != 0 => IrOp::DShr {
                dst: rd,
                src: rt,
                shamt: sa + 32,
            },
            0x3F if rd != 0 => IrOp::DSar {
                dst: rd,
                src: rt,
                shamt: sa + 32,
            },
            _ => IrOp::InterpretOne { pc },
        },
        0x10 if rs == 0x00 => {
            if rt == 0 {
                return None;
            }
            IrOp::Mfc0 { rt, rd }
        }
        0x11 => match rs {
            0x00 if rt != 0 => IrOp::Mfc1 { rt, fs: rd },
            0x04 => IrOp::Mtc1 { rt, fs: rd },
            0x10 => match funct {
                0x00 => IrOp::FAddS {
                    fd: sa,
                    fs: rd,
                    ft: rt,
                },
                0x01 => IrOp::FSubS {
                    fd: sa,
                    fs: rd,
                    ft: rt,
                },
                0x02 => IrOp::FMulS {
                    fd: sa,
                    fs: rd,
                    ft: rt,
                },
                0x03 => IrOp::FDivS {
                    fd: sa,
                    fs: rd,
                    ft: rt,
                },
                0x04 => IrOp::FSqrtS { fd: sa, ft: rt },
                0x05 => IrOp::FAbsS { fd: sa, fs: rd },
                0x06 => IrOp::FMovS { fd: sa, fs: rd },
                0x07 => IrOp::FNegS { fd: sa, fs: rd },
                0x18 => IrOp::FAddAS { fs: rd, ft: rt },
                0x19 => IrOp::FSubAS { fs: rd, ft: rt },
                0x1A => IrOp::FMulAS { fs: rd, ft: rt },
                0x1C => IrOp::FMaddS {
                    fd: sa,
                    fs: rd,
                    ft: rt,
                },
                0x1D => IrOp::FMsubS {
                    fd: sa,
                    fs: rd,
                    ft: rt,
                },
                0x1E => IrOp::FMaddAS { fs: rd, ft: rt },
                0x1F => IrOp::FMsubAS { fs: rd, ft: rt },
                0x24 => IrOp::FCvtWS { fd: sa, fs: rd },
                0x28 => IrOp::FMaxS {
                    fd: sa,
                    fs: rd,
                    ft: rt,
                },
                0x29 => IrOp::FMinS {
                    fd: sa,
                    fs: rd,
                    ft: rt,
                },
                0x32 => IrOp::FCmpEqS { fs: rd, ft: rt },
                0x34 => IrOp::FCmpLtS { fs: rd, ft: rt },
                0x36 => IrOp::FCmpLeS { fs: rd, ft: rt },
                _ => IrOp::InterpretOne { pc },
            },
            0x14 if funct == 0x20 => IrOp::FCvtSW { fd: sa, fs: rd },
            _ => IrOp::InterpretOne { pc },
        },
        0x12 => match rs {
            0x01 if rt != 0 => IrOp::Qmfc2 { rt, rd },
            0x05 => IrOp::Qmtc2 { rt, rd },
            0x06 if rd == 0 || (rd >= 16 && !matches!(rd, 16 | 21 | 22)) => return None, // CTC2 to RO/unused VU0 ctrl reg is NOP
            0x10..=0x1F if (word & 0x7FF) == 0x3BF => return None, // VWAITQ is NOP in synchronous VU0 macro mode
            0x10..=0x1F if crate::vu_jit::is_vu0_macro_native(word) => IrOp::Vu0Macro { word },
            _ => IrOp::InterpretOne { pc },
        },
        0x18 | 0x19 if rt != 0 => IrOp::DAddI64 {
            dst: rt,
            src: rs,
            imm: simm16 as i32,
        },
        0x1A if rt != 0 => IrOp::Ldl {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x1B if rt != 0 => IrOp::Ldr {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x1C => match (funct, sa) {
            (0x00, _) => IrOp::MmiMul {
                kind: MmiMulKind::Madd,
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x01, _) => IrOp::MmiMul {
                kind: MmiMulKind::Maddu,
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x10, _) if rd != 0 => IrOp::MmiMul {
                kind: MmiMulKind::Mfhi1,
                dst: rd,
                lhs: 0,
                rhs: 0,
            },
            (0x11, _) => IrOp::MmiMul {
                kind: MmiMulKind::Mthi1,
                dst: 0,
                lhs: rs,
                rhs: 0,
            },
            (0x12, _) if rd != 0 => IrOp::MmiMul {
                kind: MmiMulKind::Mflo1,
                dst: rd,
                lhs: 0,
                rhs: 0,
            },
            (0x13, _) => IrOp::MmiMul {
                kind: MmiMulKind::Mtlo1,
                dst: 0,
                lhs: rs,
                rhs: 0,
            },
            (0x18, _) => IrOp::MmiMul {
                kind: MmiMulKind::Mult1,
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x19, _) => IrOp::MmiMul {
                kind: MmiMulKind::Multu1,
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x20, _) => IrOp::MmiMul {
                kind: MmiMulKind::Madd1,
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x21, _) => IrOp::MmiMul {
                kind: MmiMulKind::Maddu1,
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x08, 0x00) if rd != 0 => IrOp::Paddw {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x08, 0x01) if rd != 0 => IrOp::Psubw {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x08, 0x04) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Paddh,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x05) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Psubh,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x08) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Paddb,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x09) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Psubb,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x12) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pextlw,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x16) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pextlh,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x1A) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pextlb,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x13) if rd != 0 => IrOp::MmiPack {
                kind: MmiPackKind::Ppacw,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x17) if rd != 0 => IrOp::MmiPack {
                kind: MmiPackKind::Ppach,
                dst: rd,
                rs,
                rt,
            },
            (0x08, 0x1B) if rd != 0 => IrOp::MmiPack {
                kind: MmiPackKind::Ppacb,
                dst: rd,
                rs,
                rt,
            },
            (0x28, 0x12) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pextuw,
                dst: rd,
                rs,
                rt,
            },
            (0x28, 0x16) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pextuh,
                dst: rd,
                rs,
                rt,
            },
            (0x28, 0x1A) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pextub,
                dst: rd,
                rs,
                rt,
            },
            (0x28, 0x1B) if rd != 0 => IrOp::Qfsrv { dst: rd, rs, rt },
            (0x09, 0x0E) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pcpyld,
                dst: rd,
                rs,
                rt,
            },
            (0x09, 0x12) if rd != 0 => IrOp::Pand {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x09, 0x13) if rd != 0 => IrOp::Pxor {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x09, 0x1A) if rd != 0 => IrOp::MmiShuffle {
                kind: MmiShuffleKind::Pexeh,
                dst: rd,
                rt,
            },
            (0x09, 0x1B) if rd != 0 => IrOp::MmiShuffle {
                kind: MmiShuffleKind::Prevh,
                dst: rd,
                rt,
            },
            (0x09, 0x1E) if rd != 0 => IrOp::MmiShuffle {
                kind: MmiShuffleKind::Pexew,
                dst: rd,
                rt,
            },
            (0x09, 0x1F) if rd != 0 => IrOp::MmiShuffle {
                kind: MmiShuffleKind::Prot3w,
                dst: rd,
                rt,
            },
            (0x29, 0x0A) if rd != 0 => IrOp::MmiPack {
                kind: MmiPackKind::Pinteh,
                dst: rd,
                rs,
                rt,
            },
            (0x29, 0x0E) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pcpyud,
                dst: rd,
                rs,
                rt,
            },
            (0x29, 0x12) if rd != 0 => IrOp::Por {
                dst: rd,
                lhs: rs,
                rhs: rt,
            },
            (0x29, 0x13) if rd != 0 => IrOp::MmiVec2 {
                kind: MmiVec2Kind::Pnor,
                dst: rd,
                rs,
                rt,
            },
            (0x29, 0x1A) if rd != 0 => IrOp::MmiShuffle {
                kind: MmiShuffleKind::Pexch,
                dst: rd,
                rt,
            },
            (0x29, 0x1B) if rd != 0 => IrOp::MmiShuffle {
                kind: MmiShuffleKind::Pcpyh,
                dst: rd,
                rt,
            },
            (0x29, 0x1E) if rd != 0 => IrOp::MmiShuffle {
                kind: MmiShuffleKind::Pexcw,
                dst: rd,
                rt,
            },
            (0x34, _) if rd != 0 => IrOp::MmiShift {
                kind: MmiShiftKind::Psllh,
                dst: rd,
                src: rt,
                sh: sa & 0xF,
            },
            (0x36, _) if rd != 0 => IrOp::MmiShift {
                kind: MmiShiftKind::Psrlh,
                dst: rd,
                src: rt,
                sh: sa & 0xF,
            },
            (0x37, _) if rd != 0 => IrOp::MmiShift {
                kind: MmiShiftKind::Psrah,
                dst: rd,
                src: rt,
                sh: sa & 0xF,
            },
            (0x3C, _) if rd != 0 => IrOp::MmiShift {
                kind: MmiShiftKind::Psllw,
                dst: rd,
                src: rt,
                sh: sa & 0x1F,
            },
            (0x3E, _) if rd != 0 => IrOp::MmiShift {
                kind: MmiShiftKind::Psrlw,
                dst: rd,
                src: rt,
                sh: sa & 0x1F,
            },
            (0x3F, _) if rd != 0 => IrOp::MmiShift {
                kind: MmiShiftKind::Psraw,
                dst: rd,
                src: rt,
                sh: sa & 0x1F,
            },
            _ => IrOp::InterpretOne { pc },
        },
        0x1E if rt != 0 => IrOp::Lq {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x1F => IrOp::Sq {
            pc,
            src: rt,
            base: rs,
            offset: simm16,
        },
        0x20 if rt != 0 => IrOp::Lb {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x21 if rt != 0 => IrOp::Lh {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x23 if rt != 0 => IrOp::Lw {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x24 if rt != 0 => IrOp::Lbu {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x25 if rt != 0 => IrOp::Lhu {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x27 if rt != 0 => IrOp::Lwu {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x28 => IrOp::Sb {
            pc,
            src: rt,
            base: rs,
            offset: simm16,
        },
        0x29 => IrOp::Sh {
            pc,
            src: rt,
            base: rs,
            offset: simm16,
        },
        0x2B => IrOp::Sw {
            pc,
            src: rt,
            base: rs,
            offset: simm16,
        },
        0x2C => IrOp::Sdl {
            pc,
            src: rt,
            base: rs,
            offset: simm16,
        },
        0x2D => IrOp::Sdr {
            pc,
            src: rt,
            base: rs,
            offset: simm16,
        },
        0x31 => IrOp::Lwc1 {
            pc,
            ft: rt,
            base: rs,
            offset: simm16,
        },
        0x36 => IrOp::Lqc2 {
            pc,
            ft: rt,
            base: rs,
            offset: simm16,
        },
        0x39 => IrOp::Swc1 {
            pc,
            ft: rt,
            base: rs,
            offset: simm16,
        },
        0x3E => IrOp::Sqc2 {
            pc,
            ft: rt,
            base: rs,
            offset: simm16,
        },
        0x37 if rt != 0 => IrOp::Ld {
            pc,
            dst: rt,
            base: rs,
            offset: simm16,
        },
        0x3F => IrOp::Sd {
            pc,
            src: rt,
            base: rs,
            offset: simm16,
        },
        0x2F if !matches!(rt, 0x07 | 0x0B) => return None, // D-cache writeback/invalidate is NOP on unified RAM
        _ => IrOp::InterpretOne { pc },
    };
    Some(ir)
}

/// Lifts a single R5900 basic block starting at `start_pc` into optimized Tier-2 Micro-IR.
pub fn compile_block(mem: &MemoryMap, start_pc: u32, max_insns: usize) -> CompiledBlock {
    let mut pc = start_pc & !3;
    let mut ops = Vec::with_capacity(32);
    let mut guest_insns = 0u32;
    let mut eliminated_nops = 0u32;
    let mut fused_const_pairs = 0u32;
    let mut ends_with_control_flow = false;
    let mut has_sys_fallback = false;
    let mut exit = BlockExit::Fallthrough;

    let mut pending_lui: Option<(u8, u32, usize)> = None;
    let is_sys_op = |w: u32| -> bool {
        let o = (w >> 26) & 0x3F;
        let rs_bits = (w >> 21) & 0x1F;
        // CACHE (0x2F) or mutating COP0 ops (MTC0/TLB*/ERET); MFC0 (rs==0) is read-only!
        o == 0x2F || (o == 0x10 && rs_bits != 0)
    };

    while (guest_insns as usize) < max_insns {
        let word = mem.fetch_u32(pc);
        guest_insns += 1;

        let op = (word >> 26) & 0x3F;
        let rs = ((word >> 21) & 0x1F) as u8;
        let rt = ((word >> 16) & 0x1F) as u8;
        let rd = ((word >> 11) & 0x1F) as u8;
        let funct = word & 0x3F;
        let imm16 = (word & 0xFFFF) as u16;
        let simm16 = imm16 as i16;
        let next_seq = pc.wrapping_add(4);
        let btarget = next_seq.wrapping_add(((simm16 as i32) << 2) as u32);
        let jtarget = (next_seq & 0xF000_0000) | ((word & 0x03FF_FFFF) << 2);

        // Native branch & jump terminators (zero C trampoline overhead!)
        let native_exit = match op {
            0x02 => Some(BlockExit::Jump {
                target_pc: jtarget,
                link_reg: None,
                link_pc: 0,
                delay_op: None,
            }),
            0x03 => Some(BlockExit::Jump {
                target_pc: jtarget,
                link_reg: Some(31),
                link_pc: pc.wrapping_add(8),
                delay_op: None,
            }),
            0x00 if funct == 0x08 => Some(BlockExit::JumpReg {
                reg: rs,
                link_reg: None,
                link_pc: 0,
                delay_op: None,
            }),
            0x00 if funct == 0x09 => Some(BlockExit::JumpReg {
                reg: rs,
                link_reg: if rd != 0 { Some(rd) } else { None },
                link_pc: pc.wrapping_add(8),
                delay_op: None,
            }),
            0x04 | 0x14 => Some(BlockExit::CondBranch {
                cond: BranchCond::Eq,
                rs,
                rt,
                taken_pc: btarget,
                fallthrough_pc: pc.wrapping_add(8),
                delay_op: None,
                likely: op == 0x14,
            }),
            0x05 | 0x15 => Some(BlockExit::CondBranch {
                cond: BranchCond::Ne,
                rs,
                rt,
                taken_pc: btarget,
                fallthrough_pc: pc.wrapping_add(8),
                delay_op: None,
                likely: op == 0x15,
            }),
            0x06 | 0x16 => Some(BlockExit::CondBranch {
                cond: BranchCond::Lez,
                rs,
                rt: 0,
                taken_pc: btarget,
                fallthrough_pc: pc.wrapping_add(8),
                delay_op: None,
                likely: op == 0x16,
            }),
            0x07 | 0x17 => Some(BlockExit::CondBranch {
                cond: BranchCond::Gtz,
                rs,
                rt: 0,
                taken_pc: btarget,
                fallthrough_pc: pc.wrapping_add(8),
                delay_op: None,
                likely: op == 0x17,
            }),
            0x01 if matches!(rt, 0x00 | 0x02) => Some(BlockExit::CondBranch {
                cond: BranchCond::Ltz,
                rs,
                rt: 0,
                taken_pc: btarget,
                fallthrough_pc: pc.wrapping_add(8),
                delay_op: None,
                likely: rt == 0x02,
            }),
            0x01 if matches!(rt, 0x01 | 0x03) => Some(BlockExit::CondBranch {
                cond: BranchCond::Gez,
                rs,
                rt: 0,
                taken_pc: btarget,
                fallthrough_pc: pc.wrapping_add(8),
                delay_op: None,
                likely: rt == 0x03,
            }),
            0x11 if rs == 0x08 && matches!(rt, 0x00 | 0x02) => Some(BlockExit::CondBranch {
                cond: BranchCond::FpuFalse,
                rs: 0,
                rt: 0,
                taken_pc: btarget,
                fallthrough_pc: pc.wrapping_add(8),
                delay_op: None,
                likely: rt == 0x02,
            }),
            0x11 if rs == 0x08 && matches!(rt, 0x01 | 0x03) => Some(BlockExit::CondBranch {
                cond: BranchCond::FpuTrue,
                rs: 0,
                rt: 0,
                taken_pc: btarget,
                fallthrough_pc: pc.wrapping_add(8),
                delay_op: None,
                likely: rt == 0x03,
            }),
            _ => None,
        };

        if let Some(mut term) = native_exit {
            ends_with_control_flow = true;
            let ds_pc = next_seq;
            let ds_word = mem.fetch_u32(ds_pc);
            let ds_op = lift_simple_insn(ds_pc, ds_word);
            if matches!(ds_op, Some(IrOp::InterpretOne { .. })) && is_sys_op(ds_word) {
                has_sys_fallback = true;
            }
            if ds_op.is_none() {
                eliminated_nops += 1;
            }
            guest_insns += 1;
            pc = pc.wrapping_add(8);

            match &mut term {
                BlockExit::Jump { delay_op, .. }
                | BlockExit::JumpReg { delay_op, .. }
                | BlockExit::CondBranch { delay_op, .. } => *delay_op = ds_op,
                _ => {}
            }
            exit = term;
            break;
        }

        // Non-native control flow (SYSCALL, BREAK, ERET, REGIMM-link)
        let is_slow_cf = matches!(op, 0x01 | 0x14..=0x17)
            || (op == 0x11 && rs == 0x08)
            || (op == 0x00 && matches!(funct, 0x0C | 0x0D))
            || (op == 0x10 && rs == 0x10 && funct == 0x18);

        if is_slow_cf {
            ends_with_control_flow = true;
            has_sys_fallback = true;
            exit = BlockExit::SlowControlFlow;
            ops.push(IrOp::InterpretOne { pc });
            pc = pc.wrapping_add(4);
            break;
        }

        if word == 0 || op == 0x33 || (op == 0x00 && funct == 0x0F) {
            eliminated_nops += 1;
            pending_lui = None;
            pc = pc.wrapping_add(4);
            continue;
        }

        // LUI + ORI / ADDIU constant fusion
        if let Some((lui_reg, hi_val, op_idx)) = pending_lui.take() {
            if op == 0x0D && rs == lui_reg && rt == lui_reg && rt != 0 {
                let combined = (hi_val | (imm16 as u32)) as i32;
                ops[op_idx] = IrOp::Const32 {
                    dst: rt,
                    value: combined,
                };
                fused_const_pairs += 1;
                pc = pc.wrapping_add(4);
                continue;
            }
            if op == 0x09 && rs == lui_reg && rt == lui_reg && rt != 0 {
                let combined = (hi_val as i32).wrapping_add(simm16 as i32);
                ops[op_idx] = IrOp::Const32 {
                    dst: rt,
                    value: combined,
                };
                fused_const_pairs += 1;
                pc = pc.wrapping_add(4);
                continue;
            }
        }

        if let Some(ir_op) = lift_simple_insn(pc, word) {
            if matches!(ir_op, IrOp::InterpretOne { .. }) && is_sys_op(word) {
                has_sys_fallback = true;
            }
            if op == 0x0F && rt != 0 {
                let hi = (imm16 as u32) << 16;
                pending_lui = Some((rt, hi, ops.len()));
            }
            ops.push(ir_op);
        }

        pc = pc.wrapping_add(4);
    }

    CompiledBlock {
        start_pc: start_pc & !3,
        end_pc: pc,
        guest_insns,
        ops,
        exit,
        fused_const_pairs,
        eliminated_nops,
        ends_with_control_flow,
        has_sys_fallback,
        executions: 0,
    }
}
