//! Bare-metal x86_64 + SSE2 machine-code emitter (100% safe Rust byte generation).
//!
//! Register ABI inside compiled PS2 EE basic blocks (System V AMD64):
//! - `rbx`: `*mut JitRuntimeCtx`
//! - `r12`: `*mut u128` (`ee.gpr[0..32]`, stride 16 bytes)
//! - `r13`: `*mut u8` (fastmem direct pointer to 32 MiB EE Main RAM)
//! - `r14`: `*mut Ps2Machine`
//! - `r15`: `extern "C" fn(*mut Ps2Machine, u32)` (slow-path interpreter helper)
//! - `rax`, `rcx`, `rdx`, `rsi`, `rdi`, `r8`, `r9`: scratch registers
//! - `xmm0`, `xmm1`: 128-bit SIMD scratch for EE `LQ`/`SQ` and MMI (`PADDW`, `PSUBW`, `PAND`, `POR`, `PXOR`)

#![forbid(unsafe_code)]

/// x86_64 general-purpose register encoding (`0..15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg64 {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg64 {
    #[inline]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
}

/// Forward jump patch handle for short/near branches.
#[derive(Debug, Clone, Copy)]
pub struct PatchRel32 {
    disp_offset: usize,
}

impl PatchRel32 {
    #[inline]
    pub const fn disp_offset(&self) -> usize {
        self.disp_offset
    }
}

/// x86_64 condition codes for `jcc rel32` (`0F 8x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Jcc {
    B = 0x82,  // unsigned <
    Ae = 0x83, // unsigned >=
    E = 0x84,  // ==
    Ne = 0x85, // !=
    L = 0x8C,  // signed <
    Ge = 0x8D, // signed >=
    Le = 0x8E, // signed <=
    G = 0x8F,  // signed >
}

/// Lightweight bare-metal x86_64 instruction encoder.
#[derive(Default)]
pub struct X86Emitter {
    buf: Vec<u8>,
}

impl X86Emitter {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    fn emit(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline]
    fn emit_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40 | (u8::from(w) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if byte != 0x40 {
            self.emit(byte);
        }
    }

    #[inline]
    fn modrm(&mut self, mode: u8, reg: u8, rm: u8) {
        self.emit(((mode & 3) << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    /// Emits a base-relative ModR/M operand with the shortest valid displacement.
    fn emit_mem_disp(&mut self, reg_field: u8, base: Reg64, disp: i32) {
        let base_lo = base.lo();
        let mode = if disp == 0 && base_lo != 5 {
            0
        } else if i8::try_from(disp).is_ok() {
            1
        } else {
            2
        };
        self.modrm(mode, reg_field, base_lo);
        if base_lo == 4 {
            self.emit(0x24); // RSP or R12: SIB with no index
        }
        match mode {
            1 => self.emit(disp as u8),
            2 => self.emit_i32(disp),
            _ => {} // RBP and R13 need a displacement even when it is zero.
        }
    }

    /// Emits `[base + index]` ModR/M + SIB (scale=1, no displacement).
    fn emit_mem_base_index(&mut self, reg_field: u8, base: Reg64, index: Reg64) {
        debug_assert!(index != Reg64::Rsp, "RSP cannot be SIB index");
        if base.lo() == 5 {
            // RBP/R13 requires disp8=0 with SIB
            self.modrm(1, reg_field, 4);
            self.emit(((index.lo()) << 3) | base.lo());
            self.emit(0);
        } else {
            self.modrm(0, reg_field, 4);
            self.emit(((index.lo()) << 3) | base.lo());
        }
    }

    pub fn push(&mut self, r: Reg64) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0x50 + r.lo());
    }

    pub fn pop(&mut self, r: Reg64) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0x58 + r.lo());
    }

    pub fn ret(&mut self) {
        self.emit(0xC3);
    }

    /// `mov dst, src` (64-bit)
    pub fn mov_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x89);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `mov dst, imm64`
    pub fn mov_ri64(&mut self, dst: Reg64, imm: u64) {
        // Neither short encoding clobbers EFLAGS, including for a zero value.
        if let Ok(low) = u32::try_from(imm) {
            self.mov_ri32(dst, low);
            return;
        }
        self.rex(true, 0, 0, dst.hi());
        if let Ok(signed) = i32::try_from(imm as i64) {
            self.emit(0xC7);
            self.modrm(3, 0, dst.lo());
            self.emit_i32(signed);
        } else {
            self.emit(0xB8 + dst.lo());
            self.emit_u64(imm);
        }
    }

    /// `mov dst32, imm32` (zero-extends to 64 bits)
    pub fn mov_ri32(&mut self, dst: Reg64, imm: u32) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xB8 + dst.lo());
        self.emit_u32(imm);
    }

    /// `movsxd dst64, src32` (sign-extends 32-bit register to 64 bits — MIPS 32-bit semantics!)
    pub fn movsxd_rr(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x63);
        self.modrm(3, dst.lo(), src.lo());
    }

    /// `mov dst64, [base + disp32]`
    pub fn load64(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x8B);
        self.emit_mem_disp(dst.lo(), base, disp);
    }

    /// `mov [base + disp32], src64`
    pub fn store64(&mut self, base: Reg64, disp: i32, src: Reg64) {
        self.rex(true, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.emit_mem_disp(src.lo(), base, disp);
    }

    /// `mov dst32, [base + disp32]` (zero-extends to 64 bits)
    pub fn load32(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x8B);
        self.emit_mem_disp(dst.lo(), base, disp);
    }

    /// `mov [base + disp32], src32`
    pub fn store32(&mut self, base: Reg64, disp: i32, src: Reg64) {
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.emit_mem_disp(src.lo(), base, disp);
    }

    /// `mov dword ptr [base + disp32], imm32`
    pub fn store32_imm(&mut self, base: Reg64, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC7);
        self.emit_mem_disp(0, base, disp);
        self.emit_u32(imm);
    }

    /// `movsxd dst64, dword ptr [base + index]` (fastmem 32-bit sign-extended load!)
    pub fn load32_sx_indexed(&mut self, dst: Reg64, base: Reg64, index: Reg64) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x63);
        self.emit_mem_base_index(dst.lo(), base, index);
    }

    /// `mov dword ptr [base + index], src32` (fastmem 32-bit store!)
    pub fn store32_indexed(&mut self, base: Reg64, index: Reg64, src: Reg64) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.emit_mem_base_index(src.lo(), base, index);
    }

    /// `mov dst64, qword ptr [base + index]` (fastmem 64-bit load!)
    pub fn load64_indexed(&mut self, dst: Reg64, base: Reg64, index: Reg64) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x8B);
        self.emit_mem_base_index(dst.lo(), base, index);
    }

    /// `mov qword ptr [base + index], src64` (fastmem 64-bit store!)
    pub fn store64_indexed(&mut self, base: Reg64, index: Reg64, src: Reg64) {
        self.rex(true, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.emit_mem_base_index(src.lo(), base, index);
    }

    /// `add dst32, src32`
    pub fn add_rr32(&mut self, dst: Reg64, src: Reg64) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x01);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `sub dst32, src32`
    pub fn sub_rr32(&mut self, dst: Reg64, src: Reg64) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x29);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// ALU group immediates support a sign-extended byte for the common small constants.
    fn emit_alu_imm32(&mut self, subop: u8, dst: Reg64, imm: u32) {
        self.rex(false, 0, 0, dst.hi());
        if let Ok(short) = i8::try_from(imm as i32) {
            self.emit(0x83);
            self.modrm(3, subop, dst.lo());
            self.emit(short as u8);
        } else {
            self.emit(0x81);
            self.modrm(3, subop, dst.lo());
            self.emit_u32(imm);
        }
    }

    /// `add dst32, imm32`
    pub fn add_ri32(&mut self, dst: Reg64, imm: i32) {
        self.emit_alu_imm32(0, dst, imm as u32);
    }

    /// `lea dst32, [base + disp]`
    pub fn lea32(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x8D);
        self.emit_mem_disp(dst.lo(), base, disp);
    }

    /// `add dst64, src64`
    pub fn add_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x01);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `sub dst64, src64`
    pub fn sub_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x29);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `and dst64, src64`
    pub fn and_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x21);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `or dst64, src64`
    pub fn or_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x09);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `xor dst64, src64`
    pub fn xor_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x31);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `and dst32, imm32`
    pub fn and_ri32(&mut self, dst: Reg64, imm: u32) {
        self.emit_alu_imm32(4, dst, imm);
    }

    /// `cmp dst32, imm32`
    pub fn cmp_ri32(&mut self, dst: Reg64, imm: u32) {
        self.emit_alu_imm32(7, dst, imm);
    }

    /// `cmp lhs32, rhs32`
    pub fn cmp_rr32(&mut self, lhs: Reg64, rhs: Reg64) {
        self.rex(false, rhs.hi(), 0, lhs.hi());
        self.emit(0x39);
        self.modrm(3, rhs.lo(), lhs.lo());
    }

    /// `cmp lhs64, rhs64`
    pub fn cmp_rr64(&mut self, lhs: Reg64, rhs: Reg64) {
        self.rex(true, rhs.hi(), 0, lhs.hi());
        self.emit(0x39);
        self.modrm(3, rhs.lo(), lhs.lo());
    }

    /// `test lhs64, rhs64`
    pub fn test_rr64(&mut self, lhs: Reg64, rhs: Reg64) {
        self.rex(true, rhs.hi(), 0, lhs.hi());
        self.emit(0x85);
        self.modrm(3, rhs.lo(), lhs.lo());
    }

    /// `sub dst32, imm32`
    pub fn sub_ri32(&mut self, dst: Reg64, imm: u32) {
        self.emit_alu_imm32(5, dst, imm);
    }

    /// `jcc rel32` (forward conditional branch)
    pub fn jcc_rel32(&mut self, cc: Jcc) -> PatchRel32 {
        self.emit(0x0F);
        self.emit(cc as u8);
        let disp_offset = self.buf.len();
        self.emit_i32(0);
        PatchRel32 { disp_offset }
    }

    /// `jmp target_pos` (backward or known-offset jump inside current block)
    pub fn jmp_to(&mut self, target_pos: usize) {
        self.emit(0xE9);
        let next_rip = (self.buf.len() + 4) as isize;
        let rel = (target_pos as isize - next_rip) as i32;
        self.emit_i32(rel);
    }

    /// `jcc target_pos` (conditional backward or known-offset jump inside current block)
    pub fn jcc_to(&mut self, cc: Jcc, target_pos: usize) {
        // Only resolved back edges can shrink. Forward links keep a rel32
        // patch slot until their final destination is known.
        if let Ok(disp) = i8::try_from(target_pos as isize - (self.pos() + 2) as isize) {
            self.emit(cc as u8 - 0x10);
            self.emit(disp as u8);
            return;
        }
        self.emit(0x0F);
        self.emit(cc as u8);
        let next_rip = (self.buf.len() + 4) as isize;
        let rel = (target_pos as isize - next_rip) as i32;
        self.emit_i32(rel);
    }

    /// `jcc rel32` targeting an absolute offset inside the shared `ExecCodeCache`
    /// (enables direct native cross-block chaining between distinct compiled PS2 blocks!).
    pub fn jcc_abs_cache_offset(
        &mut self,
        cc: Jcc,
        block_base_offset: usize,
        target_cache_offset: usize,
    ) {
        self.emit(0x0F);
        self.emit(cc as u8);
        let next_rip = (block_base_offset + self.buf.len() + 4) as isize;
        let rel = (target_cache_offset as isize - next_rip) as i32;
        self.emit_i32(rel);
    }

    /// `jmp rel32` targeting an absolute offset inside the shared `ExecCodeCache`
    /// (used for returning from out-of-line cold slow-path stubs back to hot blocks).
    pub fn jmp_abs_cache_offset(&mut self, block_base_offset: usize, target_cache_offset: usize) {
        self.emit(0xE9);
        let next_rip = (block_base_offset + self.buf.len() + 4) as isize;
        let rel = (target_cache_offset as isize - next_rip) as i32;
        self.emit_i32(rel);
    }

    /// `shl dst32, imm8`
    pub fn shl_ri32(&mut self, dst: Reg64, shamt: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm(3, 4, dst.lo());
        self.emit(shamt & 31);
    }

    /// `shr dst32, imm8`
    pub fn shr_ri32(&mut self, dst: Reg64, shamt: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm(3, 5, dst.lo());
        self.emit(shamt & 31);
    }

    /// `sar dst32, imm8`
    pub fn sar_ri32(&mut self, dst: Reg64, shamt: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm(3, 7, dst.lo());
        self.emit(shamt & 31);
    }

    /// `shl dst64, imm8`
    pub fn shl_ri64(&mut self, dst: Reg64, shamt: u8) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm(3, 4, dst.lo());
        self.emit(shamt & 63);
    }

    /// `call r64`
    pub fn call_r64(&mut self, target: Reg64) {
        self.rex(false, 0, 0, target.hi());
        self.emit(0xFF);
        self.modrm(3, 2, target.lo());
    }

    /// `jae rel32` (unsigned `>=` forward branch)
    pub fn jae_rel32(&mut self) -> PatchRel32 {
        self.emit(0x0F);
        self.emit(0x83);
        let disp_offset = self.buf.len();
        self.emit_i32(0);
        PatchRel32 { disp_offset }
    }

    /// `jmp rel32` (unconditional forward jump)
    pub fn jmp_rel32(&mut self) -> PatchRel32 {
        self.emit(0xE9);
        let disp_offset = self.buf.len();
        self.emit_i32(0);
        PatchRel32 { disp_offset }
    }

    /// Patches a forward `rel32` jump to target the current emitter cursor.
    pub fn patch_here(&mut self, patch: PatchRel32) {
        let target = self.buf.len() as isize;
        let next_rip = (patch.disp_offset + 4) as isize;
        let rel = (target - next_rip) as i32;
        self.buf[patch.disp_offset..patch.disp_offset + 4].copy_from_slice(&rel.to_le_bytes());
    }

    // === 128-bit SSE2 SIMD instructions (EE LQ/SQ & MMI PADDW/PSUBW/PAND/POR/PXOR) ===

    /// `movq xmm, r64` (zero-extends 64-bit GPR into lower 64 bits of 128-bit XMM register!)
    pub fn movq_xmm_r64(&mut self, xmm: u8, src: Reg64) {
        self.emit(0x66);
        self.rex(true, (xmm >> 3) & 1, 0, src.hi());
        self.emit(0x0F);
        self.emit(0x6E);
        self.modrm(3, xmm & 7, src.lo());
    }

    /// `movdqu xmm, [base + disp32]`
    pub fn movdqu_load(&mut self, xmm: u8, base: Reg64, disp: i32) {
        self.emit(0xF3);
        self.rex(false, (xmm >> 3) & 1, 0, base.hi());
        self.emit(0x0F);
        self.emit(0x6F);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `movdqu [base + disp32], xmm`
    pub fn movdqu_store(&mut self, base: Reg64, disp: i32, xmm: u8) {
        self.emit(0xF3);
        self.rex(false, (xmm >> 3) & 1, 0, base.hi());
        self.emit(0x0F);
        self.emit(0x7F);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `movdqu xmm, [base + index]` (fastmem 128-bit EE `LQ`!)
    pub fn movdqu_load_indexed(&mut self, xmm: u8, base: Reg64, index: Reg64) {
        self.emit(0xF3);
        self.rex(false, (xmm >> 3) & 1, index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x6F);
        self.emit_mem_base_index(xmm & 7, base, index);
    }

    /// `movdqu [base + index], xmm` (fastmem 128-bit EE `SQ`!)
    pub fn movdqu_store_indexed(&mut self, base: Reg64, index: Reg64, xmm: u8) {
        self.emit(0xF3);
        self.rex(false, (xmm >> 3) & 1, index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x7F);
        self.emit_mem_base_index(xmm & 7, base, index);
    }

    /// `paddd xmm_dst, xmm_src` (4×32-bit SIMD add -> PS2 EE `PADDW`)
    pub fn paddd_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xFE);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `psubd xmm_dst, xmm_src` (4×32-bit SIMD sub -> PS2 EE `PSUBW`)
    pub fn psubd_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xFA);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `pand xmm_dst, xmm_src` (128-bit SIMD AND -> PS2 EE `PAND`)
    pub fn pand_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xDB);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `por xmm_dst, xmm_src` (128-bit SIMD OR -> PS2 EE `POR`)
    pub fn por_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xEB);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `pxor xmm_dst, xmm_src` (128-bit SIMD XOR -> PS2 EE `PXOR`)
    pub fn pxor_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xEF);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `paddw xmm_dst, xmm_src` (8×16-bit SIMD add -> PS2 EE `PADDH`)
    pub fn paddw_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xFD);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `psubw xmm_dst, xmm_src` (8×16-bit SIMD sub -> PS2 EE `PSUBH`)
    pub fn psubw_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xF9);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `paddb xmm_dst, xmm_src` (16×8-bit SIMD add -> PS2 EE `PADDB`)
    pub fn paddb_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xFC);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `psubb xmm_dst, xmm_src` (16×8-bit SIMD sub -> PS2 EE `PSUBB`)
    pub fn psubb_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0xF8);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `pcmpeqd xmm_dst, xmm_src` (4×32-bit equality mask -> `PCEQW` / all-ones for `PNOR`)
    pub fn pcmpeqd_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x76);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `punpckldq xmm_dst, xmm_src` -> `PEXTLW` (`dst = rt, src = rs`)
    pub fn punpckldq_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x62);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `punpckhdq xmm_dst, xmm_src` -> `PEXTUW` (`dst = rt, src = rs`)
    pub fn punpckhdq_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x6A);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `punpcklwd xmm_dst, xmm_src` -> `PEXTLH` (`dst = rt, src = rs`)
    pub fn punpcklwd_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x61);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `punpckhwd xmm_dst, xmm_src` -> `PEXTUH` (`dst = rt, src = rs`)
    pub fn punpckhwd_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x69);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `punpcklbw xmm_dst, xmm_src` -> `PEXTLB` (`dst = rt, src = rs`)
    pub fn punpcklbw_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x60);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `punpckhbw xmm_dst, xmm_src` -> `PEXTUB` (`dst = rt, src = rs`)
    pub fn punpckhbw_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x68);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `punpcklqdq xmm_dst, xmm_src` -> `PCPYLD` (`dst = rt, src = rs`)
    pub fn punpcklqdq_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x6C);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `punpckhqdq xmm_dst, xmm_src` -> `PCPYUD` (`dst = rs, src = rt`)
    pub fn punpckhqdq_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x6D);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `pslld/psrld/psrad xmm, imm8` (`subop`: 6=pslld, 2=psrld, 4=psrad)
    pub fn pshift_d_imm(&mut self, xmm: u8, subop: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x72);
        self.modrm(3, subop & 7, xmm & 7);
        self.emit(imm8);
    }

    /// `psllw/psrlw/psraw xmm, imm8` (`subop`: 6=psllw, 2=psrlw, 4=psraw)
    pub fn pshift_w_imm(&mut self, xmm: u8, subop: u8, imm8: u8) {
        self.emit(0x66);
        self.emit(0x0F);
        self.emit(0x71);
        self.modrm(3, subop & 7, xmm & 7);
        self.emit(imm8);
    }

    /// `pshuflw xmm_dst, xmm_src, imm8`
    pub fn pshuflw_rri(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit(0xF2);
        if (dst | src) >= 8 {
            self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        }
        self.emit(0x0F);
        self.emit(0x70);
        self.modrm(3, dst & 7, src & 7);
        self.emit(imm8);
    }

    /// `pshufhw xmm_dst, xmm_src, imm8`
    pub fn pshufhw_rri(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit(0xF3);
        if (dst | src) >= 8 {
            self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        }
        self.emit(0x0F);
        self.emit(0x70);
        self.modrm(3, dst & 7, src & 7);
        self.emit(imm8);
    }

    /// `pshufd xmm_dst, xmm_src, imm8`
    pub fn pshufd_rri(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit(0x66);
        if (dst | src) >= 8 {
            self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        }
        self.emit(0x0F);
        self.emit(0x70);
        self.modrm(3, dst & 7, src & 7);
        self.emit(imm8);
    }

    /// `packssdw xmm_dst, xmm_src`
    pub fn packssdw_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        if (dst | src) >= 8 {
            self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        }
        self.emit(0x0F);
        self.emit(0x6B);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `packsswb xmm_dst, xmm_src`
    pub fn packsswb_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x63);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `pmovmskb dst32, xmm`
    pub fn pmovmskb_r32_xmm(&mut self, dst: Reg64, src: u8) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0xD7);
        self.modrm(3, dst.lo(), src & 7);
    }

    /// `packuswb xmm_dst, xmm_src`
    pub fn packuswb_rr(&mut self, dst: u8, src: u8) {
        self.emit(0x66);
        if (dst | src) >= 8 {
            self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        }
        self.emit(0x0F);
        self.emit(0x67);
        self.modrm(3, dst & 7, src & 7);
    }

    // === 128-bit SSE FP32 vector instructions (PS2 VU0/VU1 native VLIW JIT) ===

    /// `movups xmm, [base + disp32]`
    pub fn movups_load(&mut self, xmm: u8, base: Reg64, disp: i32) {
        self.rex(false, (xmm >> 3) & 1, 0, base.hi());
        self.emit(0x0F);
        self.emit(0x10);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `movups [base + disp32], xmm`
    pub fn movups_store(&mut self, base: Reg64, disp: i32, xmm: u8) {
        self.rex(false, (xmm >> 3) & 1, 0, base.hi());
        self.emit(0x0F);
        self.emit(0x11);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `movups xmm, [base + index]`
    pub fn movups_load_indexed(&mut self, xmm: u8, base: Reg64, index: Reg64) {
        self.rex(false, (xmm >> 3) & 1, index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x10);
        self.emit_mem_base_index(xmm & 7, base, index);
    }

    /// `movups [base + index], xmm`
    pub fn movups_store_indexed(&mut self, base: Reg64, index: Reg64, xmm: u8) {
        self.rex(false, (xmm >> 3) & 1, index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x11);
        self.emit_mem_base_index(xmm & 7, base, index);
    }

    /// `addps xmm_dst, xmm_src` (4×FP32 add)
    pub fn addps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x58);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `subps xmm_dst, xmm_src` (4×FP32 sub)
    pub fn subps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x5C);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `mulps xmm_dst, xmm_src` (4×FP32 mul)
    pub fn mulps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x59);
        self.modrm(3, dst & 7, src & 7);
    }

    /// Three-operand VEX.128 encoding for packed FP32 arithmetic (0F opcode map).
    pub(crate) fn avx_ps_rrr(&mut self, opcode: u8, dst: u8, lhs: u8, rhs: u8) {
        let r = (!dst & 8) << 4;
        let vvvv = (!lhs & 0xF) << 3;
        if rhs < 8 {
            self.buf.extend_from_slice(&[0xc5, r | vvvv, opcode]);
        } else {
            self.buf.extend_from_slice(&[0xc4, r | 0x41, vvvv, opcode]);
        }
        self.modrm(3, dst & 7, rhs & 7);
    }

    /// Three-operand VEX.128 packed FP32 arithmetic with a memory source.
    pub(crate) fn avx_ps_rrm(&mut self, opcode: u8, dst: u8, lhs: u8, base: Reg64, disp: i32) {
        let r = (!dst & 8) << 4;
        let b = (base.hi() ^ 1) << 5;
        let vvvv = (!lhs & 0xf) << 3;
        self.buf
            .extend_from_slice(&[0xc4, r | b | 0x41, vvvv, opcode]);
        self.emit_mem_disp(dst & 7, base, disp);
    }

    /// Two-operand SSE encoding for packed FP32 arithmetic (0F opcode map).
    pub(crate) fn sse_ps_rr(&mut self, opcode: u8, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.buf.extend_from_slice(&[0x0f, opcode]);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `shufps xmm_dst, xmm_src, imm8` (lane broadcast for VU `.x/.y/.z/.w` ops)
    pub fn shufps_rri(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit(0x0F);
        self.emit(0xC6);
        self.modrm(3, dst & 7, src & 7);
        self.emit(imm8);
    }

    /// `blendps xmm_dst, xmm_src, imm8` (SSE4.1 1-cycle masked 4×f32 lane blend!)
    pub fn blendps_rri(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit(0x66);
        if dst >= 8 || src >= 8 {
            self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        }
        self.emit(0x0F);
        self.emit(0x3A);
        self.emit(0x0C);
        self.modrm(3, dst & 7, src & 7);
        self.emit(imm8);
    }

    /// `movzx dst32, word ptr [base + disp32]` (loads 16-bit VU VI register)
    pub fn load16_zx(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.emit_mem_disp(dst.lo(), base, disp);
    }

    /// `movzx dst32, src16`
    pub fn movzx_rr16(&mut self, dst: Reg64, src: Reg64) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm(3, dst.lo(), src.lo());
    }

    /// `movsx dst32, src16`
    pub fn movsx_rr16(&mut self, dst: Reg64, src: Reg64) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm(3, dst.lo(), src.lo());
    }

    /// `add dst16, 1`
    pub fn add_one16(&mut self, dst: Reg64) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.emit(0x83);
        self.modrm(3, 0, dst.lo());
        self.emit(1);
    }

    /// `mov word ptr [base + disp32], src16` (stores 16-bit VU VI register)
    pub fn store16(&mut self, base: Reg64, disp: i32, src: Reg64) {
        self.emit(0x66);
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.emit_mem_disp(src.lo(), base, disp);
    }

    // === M7: Integer comparison & EE COP1 scalar SSE FP32 instructions ===

    /// `setl al` (sets AL = 1 if signed `<`, else 0)
    pub fn setl_al(&mut self) {
        self.buf.extend_from_slice(&[0x0F, 0x9C, 0xC0]);
    }

    /// `setb al` (sets AL = 1 if unsigned `<`, else 0)
    pub fn setb_al(&mut self) {
        self.buf.extend_from_slice(&[0x0F, 0x92, 0xC0]);
    }

    /// `movzx eax, al` (zero-extends AL into 64-bit RAX)
    pub fn movzx_eax_al(&mut self) {
        self.buf.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    }

    /// `xor dst32, imm32`
    pub fn xor_ri32(&mut self, dst: Reg64, imm: u32) {
        self.emit_alu_imm32(6, dst, imm);
    }

    /// `movsxd dst64, dword ptr [base + disp32]`
    pub fn load32_sx(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x63);
        self.emit_mem_disp(dst.lo(), base, disp);
    }

    /// `mov dst32, dword ptr [base + index]` (fastmem 32-bit zero-extended load)
    pub fn load32_indexed(&mut self, dst: Reg64, base: Reg64, index: Reg64) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x8B);
        self.emit_mem_base_index(dst.lo(), base, index);
    }

    /// `movd xmm, src32`
    pub fn movd_xmm_r32(&mut self, xmm: u8, src: Reg64) {
        self.emit(0x66);
        self.rex(false, (xmm >> 3) & 1, 0, src.hi());
        self.emit(0x0F);
        self.emit(0x6E);
        self.modrm(3, xmm & 7, src.lo());
    }

    /// `movss xmm, dword ptr [base + disp32]`
    pub fn movss_load(&mut self, xmm: u8, base: Reg64, disp: i32) {
        self.emit(0xF3);
        self.rex(false, (xmm >> 3) & 1, 0, base.hi());
        self.emit(0x0F);
        self.emit(0x10);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `vbroadcastss xmm, [base + disp]` (AVX, VEX.128.66.0F38.W0)
    pub fn vbroadcastss_load(&mut self, xmm: u8, base: Reg64, disp: i32) {
        // VEX encodes the register extension bits inverted.
        let prefix = 0xe2 ^ (((xmm >> 3) & 1) << 7) ^ (base.hi() << 5);
        self.buf.extend_from_slice(&[0xc4, prefix, 0x79, 0x18]);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `movss dword ptr [base + disp32], xmm`
    pub fn movss_store(&mut self, base: Reg64, disp: i32, xmm: u8) {
        self.emit(0xF3);
        self.rex(false, (xmm >> 3) & 1, 0, base.hi());
        self.emit(0x0F);
        self.emit(0x11);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `addss xmm_dst, xmm_src`
    pub fn addss_rr(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(0x58);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `subss xmm_dst, xmm_src`
    pub fn subss_rr(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(0x5C);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `mulss xmm_dst, xmm_src`
    pub fn mulss_rr(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(0x59);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `divss xmm_dst, xmm_src`
    pub fn divss_rr(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(0x5E);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `sqrtss xmm_dst, xmm_src`
    pub fn sqrtss_rr(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(0x51);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `maxss xmm_dst, xmm_src`
    pub fn maxss_rr(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(0x5F);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `minss xmm_dst, xmm_src`
    pub fn minss_rr(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.emit(0x0F);
        self.emit(0x5D);
        self.modrm(3, dst & 7, src & 7);
    }

    // === M8: Bitwise NOT, CMOV, variable shifts, 64-bit IMUL, and 8/16-bit fastmem ===

    /// `mov dst32, src32` (zero-extends 32-bit `src` into 64-bit `dst`)
    pub fn mov_rr32(&mut self, dst: Reg64, src: Reg64) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x89);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `not dst64`
    pub fn not64(&mut self, dst: Reg64) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm(3, 2, dst.lo());
    }

    /// `cmovz dst64, src64`
    pub fn cmovz_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x44);
        self.modrm(3, dst.lo(), src.lo());
    }

    /// `cmovnz dst64, src64`
    pub fn cmovnz_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x45);
        self.modrm(3, dst.lo(), src.lo());
    }

    /// `shl dst32, cl`
    pub fn shl32_cl(&mut self, dst: Reg64) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm(3, 4, dst.lo());
    }

    /// `shr dst32, cl`
    pub fn shr32_cl(&mut self, dst: Reg64) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm(3, 5, dst.lo());
    }

    /// `sar dst32, cl`
    pub fn sar32_cl(&mut self, dst: Reg64) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm(3, 7, dst.lo());
    }

    /// `shl dst64, cl`
    pub fn shl64_cl(&mut self, dst: Reg64) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm(3, 4, dst.lo());
    }

    /// `shr dst64, cl`
    pub fn shr64_cl(&mut self, dst: Reg64) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm(3, 5, dst.lo());
    }

    /// `shrd dst64, src64, cl` — shifts `dst` right by `cl & 63`, shifting in low bits of `src`
    pub fn shrd64_cl(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x0F);
        self.emit(0xAD);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `shr dst64, imm8`
    pub fn shr64_imm(&mut self, dst: Reg64, imm: u8) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm(3, 5, dst.lo());
        self.emit(imm);
    }

    /// `imul dst64, src64`
    pub fn imul_rr64(&mut self, dst: Reg64, src: Reg64) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xAF);
        self.modrm(3, dst.lo(), src.lo());
    }

    /// `movsx dst64, byte ptr [base + index]` (fastmem `LB`)
    pub fn load8_sx_indexed(&mut self, dst: Reg64, base: Reg64, index: Reg64) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xBE);
        self.emit_mem_base_index(dst.lo(), base, index);
    }

    /// `movzx dst32, byte ptr [base + index]` (fastmem `LBU`)
    pub fn load8_zx_indexed(&mut self, dst: Reg64, base: Reg64, index: Reg64) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.emit_mem_base_index(dst.lo(), base, index);
    }

    /// `movsx dst64, word ptr [base + index]` (fastmem `LH`)
    pub fn load16_sx_indexed(&mut self, dst: Reg64, base: Reg64, index: Reg64) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.emit_mem_base_index(dst.lo(), base, index);
    }

    /// `movzx dst32, word ptr [base + index]` (fastmem `LHU`)
    pub fn load16_zx_indexed(&mut self, dst: Reg64, base: Reg64, index: Reg64) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.emit_mem_base_index(dst.lo(), base, index);
    }

    /// `mov byte ptr [base + index], src8` (fastmem `SB`; pass `Rax`/`Rcx`/`Rdx` for `src`)
    pub fn store8_indexed(&mut self, base: Reg64, index: Reg64, src: Reg64) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x88);
        self.emit_mem_base_index(src.lo(), base, index);
    }

    /// `mov word ptr [base + index], src16` (fastmem `SH`)
    pub fn store16_indexed(&mut self, base: Reg64, index: Reg64, src: Reg64) {
        self.emit(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.emit_mem_base_index(src.lo(), base, index);
    }

    // === M9: COP1 SSE conversions, comparisons & FCR31 bit ops ===

    /// `ucomiss xmm_lhs, xmm_rhs`
    pub fn ucomiss_rr(&mut self, lhs: u8, rhs: u8) {
        self.emit(0x0F);
        self.emit(0x2E);
        self.modrm(3, lhs & 7, rhs & 7);
    }

    /// `cvtsi2ss xmm, src32` (`CVT.S.W`)
    pub fn cvtsi2ss_xmm_r32(&mut self, xmm: u8, src: Reg64) {
        self.emit(0xF3);
        self.rex(false, (xmm >> 3) & 1, 0, src.hi());
        self.emit(0x0F);
        self.emit(0x2A);
        self.modrm(3, xmm & 7, src.lo());
    }

    /// `cvttss2si dst32, xmm` (`CVT.W.S`)
    pub fn cvttss2si_r32_xmm(&mut self, dst: Reg64, xmm: u8) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, (xmm >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x2C);
        self.modrm(3, dst.lo(), xmm & 7);
    }

    /// `sete al`
    pub fn sete_al(&mut self) {
        self.buf.extend_from_slice(&[0x0F, 0x94, 0xC0]);
    }

    /// `setbe al`
    pub fn setbe_al(&mut self) {
        self.buf.extend_from_slice(&[0x0F, 0x96, 0xC0]);
    }

    /// `setnp cl` (1 if not unordered / not NaN)
    pub fn setnp_cl(&mut self) {
        self.buf.extend_from_slice(&[0x0F, 0x9B, 0xC1]);
    }

    /// `movzx ecx, cl`
    pub fn movzx_ecx_cl(&mut self) {
        self.buf.extend_from_slice(&[0x0F, 0xB6, 0xC9]);
    }

    /// `and dst32, src32`
    pub fn and_rr32(&mut self, dst: Reg64, src: Reg64) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x21);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `or dst32, src32`
    pub fn or_rr32(&mut self, dst: Reg64, src: Reg64) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x09);
        self.modrm(3, src.lo(), dst.lo());
    }

    /// `test dst32, imm32`
    pub fn test_ri32(&mut self, dst: Reg64, imm: u32) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm(3, 0, dst.lo());
        self.emit_u32(imm);
    }

    /// `shl dst32, imm8`
    pub fn shl32_imm8(&mut self, dst: Reg64, imm: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm(3, 4, dst.lo());
        self.emit(imm);
    }

    // === M10: 64-bit shifts & signed/unsigned 32-bit integer division ===

    /// `shl dst64, imm8`
    pub fn shl64_imm(&mut self, dst: Reg64, imm: u8) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm(3, 4, dst.lo());
        self.emit(imm);
    }

    /// `sar dst64, imm8`
    pub fn sar64_imm(&mut self, dst: Reg64, imm: u8) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm(3, 7, dst.lo());
        self.emit(imm);
    }

    /// `cdq` (sign-extends `eax` into `edx:eax` before `idiv`)
    pub fn cdq(&mut self) {
        self.emit(0x99);
    }

    /// `xor edx, edx` (zero-extends `eax` into `edx:eax` before `div`)
    pub fn xor_edx_edx(&mut self) {
        self.buf.extend_from_slice(&[0x31, 0xD2]);
    }

    /// `idiv r32` (signed divide `edx:eax` by `r32` -> quotient `eax`, remainder `edx`)
    pub fn idiv_r32(&mut self, src: Reg64) {
        self.rex(false, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm(3, 7, src.lo());
    }

    /// `div r32` (unsigned divide `edx:eax` by `r32` -> quotient `eax`, remainder `edx`)
    pub fn div_r32(&mut self, src: Reg64) {
        self.rex(false, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm(3, 6, src.lo());
    }

    // === Additional SSE2 / 16-bit helpers for full Native VU1 VLIW JIT ===

    /// `movaps xmm_dst, xmm_src`
    pub fn movaps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x28);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `movlps [base + disp32], xmm` (stores low 2 FP32 lanes `.xy`)
    pub fn movlps_store(&mut self, base: Reg64, disp: i32, xmm: u8) {
        self.rex(false, (xmm >> 3) & 1, 0, base.hi());
        self.emit(0x0F);
        self.emit(0x13);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `movhps [base + disp32], xmm` (stores high 2 FP32 lanes `.zw`)
    pub fn movhps_store(&mut self, base: Reg64, disp: i32, xmm: u8) {
        self.rex(false, (xmm >> 3) & 1, 0, base.hi());
        self.emit(0x0F);
        self.emit(0x17);
        self.emit_mem_disp(xmm & 7, base, disp);
    }

    /// `movhlps xmm_dst, xmm_src` (moves lanes 2,3 of `src` into lanes 0,1 of `dst`)
    pub fn movhlps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x12);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `maxps xmm_dst, xmm_src` (4×FP32 lane-wise maximum)
    pub fn maxps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x5F);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `minps xmm_dst, xmm_src` (4×FP32 lane-wise minimum)
    pub fn minps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x5D);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `andps xmm_dst, xmm_src` (bitwise AND across 4 lanes — e.g. `ABS` sign-bit clear)
    pub fn andps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x54);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `cvttps2dq xmm_dst, xmm_src` (4×FP32 -> 4×i32 truncate, PS2 `FTOI0/4/12/15`)
    pub fn cvttps2dq_rr(&mut self, dst: u8, src: u8) {
        self.emit(0xF3);
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x5B);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `cvtdq2ps xmm_dst, xmm_src` (4×i32 -> 4×FP32, PS2 `ITOF0/4/12/15`)
    pub fn cvtdq2ps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x5B);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `movd dst32, xmm` (extracts lane 0 bits into GP register — PS2 `MTIR`)
    pub fn movd_r32_xmm(&mut self, dst: Reg64, xmm: u8) {
        self.emit(0x66);
        self.rex(false, (xmm >> 3) & 1, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x7E);
        self.modrm(3, xmm & 7, dst.lo());
    }

    /// `pextrd dst32, xmm, lane` (SSE4.1 integer lane extraction).
    pub fn pextrd_r32_xmm(&mut self, dst: Reg64, xmm: u8, lane: u8) {
        self.emit(0x66);
        self.rex(false, (xmm >> 3) & 1, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x3A);
        self.emit(0x16);
        self.modrm(3, xmm & 7, dst.lo());
        self.emit(lane);
    }

    /// `movsx dst32, word ptr [base + disp32]` (loads sign-extended 16-bit VU VI register)
    pub fn load16_sx(&mut self, dst: Reg64, base: Reg64, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.emit_mem_disp(dst.lo(), base, disp);
    }

    /// `xorps xmm_dst, xmm_src`
    pub fn xorps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x57);
        self.modrm(3, dst & 7, src & 7);
    }

    /// `jmp r64` (indirect jump into compiled block body for inline L1 dispatch chaining)
    pub fn jmp_r64(&mut self, target: Reg64) {
        self.rex(false, 0, 0, target.hi());
        self.emit(0xFF);
        self.modrm(3, 4, target.lo());
    }

    /// `or dst32, imm32`
    pub fn or_ri32(&mut self, dst: Reg64, imm: u32) {
        self.emit_alu_imm32(1, dst, imm);
    }

    /// `mov byte ptr [base + disp32], src8`
    pub fn store8(&mut self, base: Reg64, disp: i32, src: Reg64) {
        // Force REX when src is RSP/RBP/RSI/RDI (4..7) or extended (8..15) so low byte is encoded!
        if src.lo() >= 4 || src.hi() != 0 || base.hi() != 0 {
            self.emit(0x40 | (src.hi() << 2) | base.hi());
        }
        self.emit(0x88);
        self.emit_mem_disp(src.lo(), base, disp);
    }

    /// `cmpeqps xmm_dst, xmm_src` (4×FP32 `==` compare producing all-1s/0s lane masks)
    pub fn cmpeqps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0xC2);
        self.modrm(3, dst & 7, src & 7);
        self.emit(0x00); // EQ
    }

    /// `cmpltps xmm_dst, xmm_src` (4×FP32 `<` compare producing all-1s/0s lane masks)
    pub fn cmpltps_rr(&mut self, dst: u8, src: u8) {
        self.rex(false, (dst >> 3) & 1, 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0xC2);
        self.modrm(3, dst & 7, src & 7);
        self.emit(0x01); // LT
    }

    /// `movmskps dst32, xmm_src` (extracts 4 sign bits of XMM lanes into bits 0..3 of `dst32`)
    pub fn movmskps_r32_xmm(&mut self, dst: Reg64, src: u8) {
        self.rex(false, dst.hi(), 0, (src >> 3) & 1);
        self.emit(0x0F);
        self.emit(0x50);
        self.modrm(3, dst.lo(), src & 7);
    }
}
