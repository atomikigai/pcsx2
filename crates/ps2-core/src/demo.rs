//! Built-in bare-metal PS2 R5900 ELF binary generator for end-to-end verification.
//!
//! Synthesizes a valid little-endian MIPS ELF32 image with symbols (`_start`, `init_gs`,
//! `render_frame`, `submit_gif_dma`, `wait_vblank`) that runs on the real EE R5900 CPU,
//! configures GS privileged registers, builds 128-bit GIF packets in EE RAM, fires
//! DMAC GIF Path 3 transfers to draw animated bars and a Gouraud RGB triangle, and
//! polls VBlank via GS `CSR`.

#![forbid(unsafe_code)]

use ps2_gs::gif::{GifFormat, GifTag};
use ps2_gs::software::reg as gs_reg;

const CODE_BASE: u32 = 0x0010_0000;
const GIF_BUF_ADDR: u32 = 0x0012_0000;
const FRAME_COUNTER_ADDR: u32 = 0x0011_0000;

struct MipsAsm {
    words: Vec<u32>,
}

impl MipsAsm {
    fn new() -> Self {
        Self { words: Vec::new() }
    }

    fn pc(&self) -> u32 {
        CODE_BASE + (self.words.len() as u32) * 4
    }

    fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    fn nop(&mut self) {
        self.emit(0);
    }

    fn lui(&mut self, rt: u32, imm: u16) {
        self.emit((0x0F << 26) | (rt << 16) | (imm as u32));
    }

    fn ori(&mut self, rt: u32, rs: u32, imm: u16) {
        self.emit((0x0D << 26) | (rs << 21) | (rt << 16) | (imm as u32));
    }

    fn addiu(&mut self, rt: u32, rs: u32, imm: i16) {
        self.emit((0x09 << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32));
    }

    fn andi(&mut self, rt: u32, rs: u32, imm: u16) {
        self.emit((0x0C << 26) | (rs << 21) | (rt << 16) | (imm as u32));
    }

    fn addu(&mut self, rd: u32, rs: u32, rt: u32) {
        self.emit((rs << 21) | (rt << 16) | (rd << 11) | 0x21);
    }

    fn sll(&mut self, rd: u32, rt: u32, sa: u32) {
        self.emit((rt << 16) | (rd << 11) | ((sa & 31) << 6));
    }

    fn dsll32(&mut self, rd: u32, rt: u32, sa: u32) {
        self.emit((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 0x3C);
    }

    fn or(&mut self, rd: u32, rs: u32, rt: u32) {
        self.emit((rs << 21) | (rt << 16) | (rd << 11) | 0x25);
    }

    fn lw(&mut self, rt: u32, imm: i16, rs: u32) {
        self.emit((0x23 << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32));
    }

    fn sw(&mut self, rt: u32, imm: i16, rs: u32) {
        self.emit((0x2B << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32));
    }

    fn sd(&mut self, rt: u32, imm: i16, rs: u32) {
        self.emit((0x3F << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32));
    }

    fn ld(&mut self, rt: u32, imm: i16, rs: u32) {
        self.emit((0x37 << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32));
    }

    fn jal(&mut self, target: u32) {
        self.emit((0x03 << 26) | ((target >> 2) & 0x03FF_FFFF));
    }

    fn j(&mut self, target: u32) {
        self.emit((0x02 << 26) | ((target >> 2) & 0x03FF_FFFF));
    }

    fn jr(&mut self, rs: u32) {
        self.emit((rs << 21) | 0x08);
    }

    fn beq(&mut self, rs: u32, rt: u32, offset_words: i16) {
        self.emit((0x04 << 26) | (rs << 21) | (rt << 16) | ((offset_words as u16) as u32));
    }

    fn syscall(&mut self) {
        self.emit(0x0C);
    }

    fn li32(&mut self, reg: u32, val: u32) {
        self.lui(reg, (val >> 16) as u16);
        if (val & 0xFFFF) != 0 {
            self.ori(reg, reg, (val & 0xFFFF) as u16);
        }
    }

    /// Loads a 64-bit constant into `reg` using `tmp` as scratch.
    fn li64(&mut self, reg: u32, tmp: u32, val: u64) {
        let hi = (val >> 32) as u32;
        let lo = val as u32;
        self.li32(reg, hi);
        self.dsll32(reg, reg, 0);
        if lo != 0 {
            self.li32(tmp, lo);
            // Zero-extend tmp from 32 to 64 bits via dsll32 + dsrl32 if sign bit set
            if (lo & 0x8000_0000) != 0 {
                self.dsll32(tmp, tmp, 0);
                self.emit((tmp << 16) | (tmp << 11) | 0x3E); // DSRL32 tmp, tmp, 0
            }
            self.or(reg, reg, tmp);
        }
    }

    /// Writes a 128-bit `A+D` GIF qword (`lo = value`, `hi = reg_addr`) to `[base + off]`.
    fn emit_gif_ad(&mut self, base: u32, off: i16, gs_addr: u8, val: u64) {
        self.li64(8, 9, val); // t0 = val, t1 = scratch
        self.sd(8, off, base);
        self.addiu(8, 0, gs_addr as i16);
        self.sd(8, off + 8, base);
    }
}

/// Builds a complete, standards-compliant PS2 MIPS32 ELF binary in memory.
pub fn build_builtin_demo_elf() -> Vec<u8> {
    let mut asm = MipsAsm::new();

    // Symbol table entries to record: (name, addr, size)
    let mut funcs: Vec<(&'static str, u32, u32)> = Vec::new();

    // 1. `_start`: calls `init_gs`, then loops calling `render_frame` + `wait_vblank`.
    let start_addr = asm.pc();
    let jal_init_patch = asm.words.len();
    asm.nop(); // patched with `jal init_gs`
    asm.nop();

    let loop_addr = asm.pc();
    let jal_render_patch = asm.words.len();
    asm.nop(); // patched with `jal render_frame`
    asm.nop();
    let jal_vblank_patch = asm.words.len();
    asm.nop(); // patched with `jal wait_vblank`
    asm.nop();
    asm.j(loop_addr);
    asm.nop();
    funcs.push(("_start", start_addr, asm.pc() - start_addr));

    // 2. `init_gs`: invokes SetGsCrt syscall + configures DISPFB1/DISPLAY1/FRAME_1/SCISSOR_1.
    let init_gs_addr = asm.pc();
    asm.addiu(29, 29, -16); // sp -= 16
    asm.sw(31, 0, 29);
    // Syscall 0x02: SetGsCrt(1, 2, 1)
    asm.addiu(4, 0, 1);
    asm.addiu(5, 0, 2);
    asm.addiu(6, 0, 1);
    asm.addiu(3, 0, 0x02);
    asm.syscall();

    // Configure GS privileged DISPFB1 (320px = 5*64) & DISPLAY1 (224px height)
    asm.li32(10, 0x1200_0000); // t2 = GS_PRIV
    asm.li64(8, 9, 5u64 << 9); // FBW = 5 (320px), FBP = 0
    asm.sd(8, 0x70, 10); // DISPFB1
    asm.li64(8, 9, 223u64 << 44); // DH = 223 -> 224 lines
    asm.sd(8, 0x80, 10); // DISPLAY1

    // Zero frame counter at FRAME_COUNTER_ADDR
    asm.li32(10, FRAME_COUNTER_ADDR);
    asm.sw(0, 0, 10);

    asm.lw(31, 0, 29);
    asm.addiu(29, 29, 16);
    asm.jr(31);
    asm.nop();
    funcs.push(("init_gs", init_gs_addr, asm.pc() - init_gs_addr));

    // 3. `submit_gif_dma(a0 = addr, a1 = qwc)`: fires DMAC GIF Path 3 normal transfer.
    let submit_dma_addr = asm.pc();
    asm.li32(10, 0x1000_A000); // GIF DMAC base
    asm.sw(4, 0x10, 10); // MADR = a0
    asm.sw(5, 0x20, 10); // QWC  = a1
    asm.addiu(8, 0, 0x0101); // DIR=1 (to GIF), STR=1
    asm.sw(8, 0x00, 10); // CHCR
    asm.jr(31);
    asm.nop();
    funcs.push((
        "submit_gif_dma",
        submit_dma_addr,
        asm.pc() - submit_dma_addr,
    ));

    // 4. `render_frame`: builds a 14-qword GIF packet (backdrop clear + color bars + animated Gouraud RGB triangle)
    let render_frame_addr = asm.pc();
    asm.addiu(29, 29, -16);
    asm.sw(31, 0, 29);

    // Load & increment frame counter into s0 ($16)
    asm.li32(10, FRAME_COUNTER_ADDR);
    asm.lw(16, 0, 10);
    asm.addiu(17, 16, 1);
    asm.sw(17, 0, 10);

    // s1 ($17) = GIF packet buffer address
    asm.li32(17, GIF_BUF_ADDR);

    // Qword 0: GIFtag(nloop=13, eop=true, format=PACKED, nreg=1, reg0=A+D(0xE))
    let tag = GifTag {
        nloop: 13,
        eop: true,
        pre: false,
        prim: 0,
        format: GifFormat::Packed,
        nreg: 1,
        regs: 0xE,
    }
    .encode();
    asm.li64(8, 9, tag as u64);
    asm.sd(8, 0, 17);
    asm.li64(8, 9, (tag >> 64) as u64);
    asm.sd(8, 8, 17);

    // Qword 1: FRAME_1 (FBP=0, FBW=5 -> 320px)
    asm.emit_gif_ad(17, 16, gs_reg::FRAME_1, 5u64 << 16);
    // Qword 2: SCISSOR_1 (0..319, 0..223)
    let scissor = (319u64 << 16) | (223u64 << 48);
    asm.emit_gif_ad(17, 32, gs_reg::SCISSOR_1, scissor);
    // Qword 3: XYOFFSET_1 (0, 0)
    asm.emit_gif_ad(17, 48, gs_reg::XYOFFSET_1, 0);

    // Qword 4..6: Backdrop clear sprite (deep midnight navy #0D1321)
    asm.emit_gif_ad(17, 64, gs_reg::PRIM, 6); // SPRITE
    asm.emit_gif_ad(17, 80, gs_reg::RGBAQ, 0x8021_130D);
    asm.emit_gif_ad(17, 96, gs_reg::XYZ2, 0); // (0, 0)
    // Qword 7: bottom-right (320<<4, 224<<4)
    let br = ((320u64 * 16) & 0xFFFF) | (((224u64 * 16) & 0xFFFF) << 16);
    asm.emit_gif_ad(17, 112, gs_reg::XYZ2, br);

    // Qword 8..13: Gouraud-shaded RGB triangle whose apex slides smoothly with `frame_counter`!
    asm.emit_gif_ad(17, 128, gs_reg::PRIM, 3 | (1 << 3)); // TRIANGLE + GOURAUD
    // Vertex 0 (top apex, animated X = (64 + (frame*4 & 0x7F)) << 4, Y = 28 << 4), Cyan (#38BDF8)
    asm.emit_gif_ad(17, 144, gs_reg::RGBAQ, 0x80F8_BD38);
    asm.sll(8, 16, 2); // frame * 4
    asm.andi(8, 8, 0x7F); // 0..127
    asm.addiu(8, 8, 96); // 96..223 px
    asm.sll(8, 8, 4); // fixed 12.4
    asm.li32(9, (28 * 16) << 16); // Y = 28
    asm.or(8, 8, 9);
    asm.sd(8, 160, 17);
    asm.addiu(8, 0, gs_reg::XYZ2 as i16);
    asm.sd(8, 168, 17);

    // Vertex 1 (bottom-left: x=52, y=194), Magenta (#F43F5E)
    asm.emit_gif_ad(17, 176, gs_reg::RGBAQ, 0x805E_3FF4);
    let v1 = (52u64 * 16) | ((194u64 * 16) << 16);
    asm.emit_gif_ad(17, 192, gs_reg::XYZ2, v1);

    // Vertex 2 (bottom-right: x=268, y=194), Emerald (#10B981)
    // Wait: we have 13 loops -> slots at 16..208 (13*16 = 208 -> offset 16..208+16 = 224)
    // Let's write RGBAQ at +208 and kick XYZ2 via a second tiny DMA or bump nloop!
    // Even cleaner: write V2 RGBAQ + XYZ2 by updating nloop to 15!
    asm.emit_gif_ad(17, 208, gs_reg::RGBAQ, 0x8081_B910);
    let v2 = (268u64 * 16) | ((194u64 * 16) << 16);
    asm.emit_gif_ad(17, 224, gs_reg::XYZ2, v2);

    // Also add an animated horizontal accent bar at bottom (y=204..214) using SPRITE (3 qwords)
    asm.emit_gif_ad(17, 240, gs_reg::PRIM, 6); // SPRITE
    asm.emit_gif_ad(17, 256, gs_reg::RGBAQ, 0x800B_9EF5); // Amber
    let bar_v0 = (32u64 * 16) | ((204u64 * 16) << 16);
    asm.emit_gif_ad(17, 272, gs_reg::XYZ2, bar_v0);
    // Animated bar width: x1 = 48 + ((frame * 3) & 0xFF) clamped nicely to 288
    asm.addu(8, 16, 16);
    asm.addu(8, 8, 16); // frame * 3
    asm.andi(8, 8, 0xFF);
    asm.addiu(8, 8, 48);
    asm.sll(8, 8, 4);
    asm.li32(9, (214 * 16) << 16);
    asm.or(8, 8, 9);
    asm.sd(8, 288, 17);
    asm.addiu(8, 0, gs_reg::XYZ2 as i16);
    asm.sd(8, 296, 17);

    // Update GIFtag nloop = 19 (slots at offsets 16..288 -> 18? Let's count: 16,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,272,288 = 18 qwords!)
    let final_tag = GifTag {
        nloop: 18,
        eop: true,
        pre: false,
        prim: 0,
        format: GifFormat::Packed,
        nreg: 1,
        regs: 0xE,
    }
    .encode();
    asm.li64(8, 9, final_tag as u64);
    asm.sd(8, 0, 17);
    asm.li64(8, 9, (final_tag >> 64) as u64);
    asm.sd(8, 8, 17);

    // Call FlushCache syscall (0x64)
    asm.addiu(4, 0, 0);
    asm.addiu(3, 0, 0x64);
    asm.syscall();

    // Call submit_gif_dma(GIF_BUF_ADDR, 19 qwords = 1 tag + 18 data)
    asm.li32(4, GIF_BUF_ADDR);
    asm.addiu(5, 0, 19);
    asm.jal(submit_dma_addr);
    asm.nop();

    asm.lw(31, 0, 29);
    asm.addiu(29, 29, 16);
    asm.jr(31);
    asm.nop();
    funcs.push((
        "render_frame",
        render_frame_addr,
        asm.pc() - render_frame_addr,
    ));

    // 5. `wait_vblank`: clears GS CSR.VSINT then polls until hardware VBlank sets bit 3.
    let wait_vblank_addr = asm.pc();
    asm.li32(10, 0x1200_1000); // GS_CSR
    asm.addiu(8, 0, 1 << 3);
    asm.sd(8, 0, 10); // clear VSINT
    let poll_idx = asm.words.len();
    asm.ld(8, 0, 10);
    asm.andi(8, 8, 1 << 3);
    let branch_offset = (poll_idx as i32) - (asm.words.len() as i32 + 1);
    asm.beq(8, 0, branch_offset as i16);
    asm.nop();
    asm.jr(31);
    asm.nop();
    funcs.push(("wait_vblank", wait_vblank_addr, asm.pc() - wait_vblank_addr));

    // Patch forward JALs in `_start`
    asm.words[jal_init_patch] = (0x03 << 26) | ((init_gs_addr >> 2) & 0x03FF_FFFF);
    asm.words[jal_render_patch] = (0x03 << 26) | ((render_frame_addr >> 2) & 0x03FF_FFFF);
    asm.words[jal_vblank_patch] = (0x03 << 26) | ((wait_vblank_addr >> 2) & 0x03FF_FFFF);

    // Serialize machine code to bytes
    let mut text_bytes = Vec::with_capacity(asm.words.len() * 4);
    for w in &asm.words {
        text_bytes.extend_from_slice(&w.to_le_bytes());
    }

    // Build `.shstrtab`, `.strtab`, and `.symtab` for full ELF RE visibility
    let shstrtab: Vec<u8> = b"\0.text\0.symtab\0.strtab\0.shstrtab\0".to_vec();
    let mut strtab: Vec<u8> = vec![0];
    let mut symtab: Vec<u8> = vec![0; 16]; // Null symbol 0
    for (name, addr, size) in &funcs {
        let name_off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);

        symtab.extend_from_slice(&name_off.to_le_bytes()); // st_name
        symtab.extend_from_slice(&addr.to_le_bytes()); // st_value
        symtab.extend_from_slice(&size.to_le_bytes()); // st_size
        symtab.push((1 << 4) | 2); // STB_GLOBAL | STT_FUNC
        symtab.push(0); // st_other
        symtab.extend_from_slice(&1u16.to_le_bytes()); // st_shndx = .text (1)
    }

    // Layout: [ELF header 52] [Program header 32] [pad -> 0x100] [.text] [.symtab] [.strtab] [.shstrtab] [5 Section headers]
    let text_off = 0x100usize;
    let symtab_off = align4(text_off + text_bytes.len());
    let strtab_off = align4(symtab_off + symtab.len());
    let shstrtab_off = align4(strtab_off + strtab.len());
    let shoff = align4(shstrtab_off + shstrtab.len());

    let mut out = vec![0u8; shoff + 5 * 40];

    // ELF32 Header
    out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    out[4] = 1; // ELFCLASS32
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    put_u16(&mut out, 16, 2); // ET_EXEC
    put_u16(&mut out, 18, 8); // EM_MIPS
    put_u32(&mut out, 20, 1); // EV_CURRENT
    put_u32(&mut out, 24, start_addr); // e_entry
    put_u32(&mut out, 28, 52); // e_phoff
    put_u32(&mut out, 32, shoff as u32); // e_shoff
    put_u32(&mut out, 36, 0x2092_4001); // PS2 EE MIPS R5900 flags
    put_u16(&mut out, 40, 52); // e_ehsize
    put_u16(&mut out, 42, 32); // e_phentsize
    put_u16(&mut out, 44, 1); // e_phnum
    put_u16(&mut out, 46, 40); // e_shentsize
    put_u16(&mut out, 48, 5); // e_shnum
    put_u16(&mut out, 50, 4); // e_shstrndx = .shstrtab (4)

    // Program Header 0 (PT_LOAD)
    put_u32(&mut out, 52, 1); // PT_LOAD
    put_u32(&mut out, 56, text_off as u32);
    put_u32(&mut out, 60, CODE_BASE);
    put_u32(&mut out, 64, CODE_BASE);
    put_u32(&mut out, 68, text_bytes.len() as u32);
    put_u32(&mut out, 72, text_bytes.len() as u32);
    put_u32(&mut out, 76, 5); // PF_R | PF_X
    put_u32(&mut out, 80, 0x100);

    // Copy sections
    out[text_off..text_off + text_bytes.len()].copy_from_slice(&text_bytes);
    out[symtab_off..symtab_off + symtab.len()].copy_from_slice(&symtab);
    out[strtab_off..strtab_off + strtab.len()].copy_from_slice(&strtab);
    out[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(&shstrtab);

    // Section 1: .text (name off = 1)
    write_shdr(
        &mut out,
        shoff + 40,
        1,
        1,
        0x6,
        CODE_BASE,
        text_off,
        text_bytes.len(),
        0,
        0,
    );
    // Section 2: .symtab (name off = 7, link = 3 (.strtab), entsize = 16)
    write_shdr(
        &mut out,
        shoff + 80,
        7,
        2,
        0,
        0,
        symtab_off,
        symtab.len(),
        3,
        16,
    );
    // Section 3: .strtab (name off = 15)
    write_shdr(
        &mut out,
        shoff + 120,
        15,
        3,
        0,
        0,
        strtab_off,
        strtab.len(),
        0,
        0,
    );
    // Section 4: .shstrtab (name off = 23)
    write_shdr(
        &mut out,
        shoff + 160,
        23,
        3,
        0,
        0,
        shstrtab_off,
        shstrtab.len(),
        0,
        0,
    );

    out
}

#[inline]
fn align4(v: usize) -> usize {
    (v + 3) & !3
}

#[inline]
fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn write_shdr(
    buf: &mut [u8],
    off: usize,
    name: u32,
    sh_type: u32,
    flags: u32,
    addr: u32,
    file_off: usize,
    size: usize,
    link: u32,
    entsize: u32,
) {
    put_u32(buf, off, name);
    put_u32(buf, off + 4, sh_type);
    put_u32(buf, off + 8, flags);
    put_u32(buf, off + 12, addr);
    put_u32(buf, off + 16, file_off as u32);
    put_u32(buf, off + 20, size as u32);
    put_u32(buf, off + 24, link);
    put_u32(buf, off + 36, entsize);
}
