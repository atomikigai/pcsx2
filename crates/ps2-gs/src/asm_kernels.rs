//! Bare-metal x86-64 AVX2 assembly kernels for GS VRAM swizzle upload,
//! paletted texture decode (`vpgatherdd`), and 2-vertex packed GIF unpacking.
//!
//! AVX2 kernels use the System V AMD64 ABI with runtime feature detection.
//! Gouraud color packing uses baseline SSE2 on x86-64 and safe Rust elsewhere.

#![allow(unsafe_code)]

// The external kernels use ELF directives and the System V register ABI.
// Windows builds of the Vulkan backend use the portable paths below.
#[cfg(all(target_arch = "x86_64", not(windows)))]
use core::arch::global_asm;

/// Convert four interpolated GS channels together. Each channel is a convex
/// combination of bytes, so truncation to i32 is defined even at rounded edges.
#[inline(always)]
pub(crate) fn pack_gouraud(rgba: [f32; 4]) -> [u8; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::__m128;
        let packed: u32;
        // SAFETY: SSE2 is baseline on x86-64. Both types have 128 bits, all
        // patterns valid. Only the declared registers are read or modified.
        unsafe {
            core::arch::asm!(
                "cvttps2dq {v}, {v}",
                "packssdw {v}, {v}",
                "packuswb {v}, {v}",
                "movd {out:e}, {v}",
                v = inout(xmm_reg) core::mem::transmute::<[f32; 4], __m128>(rgba) => _,
                out = lateout(reg) packed,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        packed.to_le_bytes()
    }
    #[cfg(not(target_arch = "x86_64"))]
    rgba.map(|c| c as u8)
}

#[cfg(all(target_arch = "x86_64", not(windows)))]
global_asm!(
    r#"
    .section .rodata
    .align 16
.Lpsmt8_shuf_even:
    .byte 0, 4, 8, 12,  2, 6, 10, 14,  0x80, 0x80, 0x80, 0x80,  0x80, 0x80, 0x80, 0x80
.Lpsmt8_shuf_odd:
    .byte 1, 5, 9, 13,  3, 7, 11, 15,  0x80, 0x80, 0x80, 0x80,  0x80, 0x80, 0x80, 0x80
.Lpsmt4_shuf:
    .byte 0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15
.Lpsmt4_mask_0f:
    .byte 15,15,15,15, 15,15,15,15, 15,15,15,15, 15,15,15,15

    .section .text

    // void ps2_gs_swizzle_psmct16_block_avx2(u8 *blk, const u8 *src, usize y_mod8)
    // rdi = blk (256 bytes), rsi = src (32 bytes = 16 pixels), rdx = y & 7
    .globl ps2_gs_swizzle_psmct16_block_avx2
    .type ps2_gs_swizzle_psmct16_block_avx2, @function
    .align 16
ps2_gs_swizzle_psmct16_block_avx2:
    mov eax, edx
    and eax, 6
    shl eax, 5
    and edx, 1
    shl edx, 3
    add rax, rdx
    add rdi, rax
    vmovdqu xmm0, xmmword ptr [rsi]
    vmovdqu xmm1, xmmword ptr [rsi + 16]
    vpunpcklwd xmm2, xmm0, xmm1
    vpunpckhwd xmm3, xmm0, xmm1
    vmovq qword ptr [rdi], xmm2
    vpextrq qword ptr [rdi + 16], xmm2, 1
    vmovq qword ptr [rdi + 32], xmm3
    vpextrq qword ptr [rdi + 48], xmm3, 1
    ret
    .size ps2_gs_swizzle_psmct16_block_avx2, .-ps2_gs_swizzle_psmct16_block_avx2

    // void ps2_gs_swizzle_psmt8_block_x86(u8 *blk, const u8 *src, const u8 *col_row)
    // rdi = blk (256B), rsi = src (16B), rdx = col_row (16B)
    .globl ps2_gs_swizzle_psmt8_block_x86
    .type ps2_gs_swizzle_psmt8_block_x86, @function
    .align 16
ps2_gs_swizzle_psmt8_block_x86:
    movzx eax, byte ptr [rdx]
    movzx ecx, byte ptr [rsi]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 1]
    movzx ecx, byte ptr [rsi + 1]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 2]
    movzx ecx, byte ptr [rsi + 2]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 3]
    movzx ecx, byte ptr [rsi + 3]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 4]
    movzx ecx, byte ptr [rsi + 4]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 5]
    movzx ecx, byte ptr [rsi + 5]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 6]
    movzx ecx, byte ptr [rsi + 6]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 7]
    movzx ecx, byte ptr [rsi + 7]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 8]
    movzx ecx, byte ptr [rsi + 8]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 9]
    movzx ecx, byte ptr [rsi + 9]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 10]
    movzx ecx, byte ptr [rsi + 10]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 11]
    movzx ecx, byte ptr [rsi + 11]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 12]
    movzx ecx, byte ptr [rsi + 12]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 13]
    movzx ecx, byte ptr [rsi + 13]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 14]
    movzx ecx, byte ptr [rsi + 14]
    mov byte ptr [rdi + rax], cl
    movzx eax, byte ptr [rdx + 15]
    movzx ecx, byte ptr [rsi + 15]
    mov byte ptr [rdi + rax], cl
    ret
    .size ps2_gs_swizzle_psmt8_block_x86, .-ps2_gs_swizzle_psmt8_block_x86

    // void ps2_gs_decode_psmt8_block_avx2(u32 *dst, const u8 *blk, usize y_mod16, const u32 *pal)
    // rdi = dst (64 bytes = 16 RGBA u32s), rsi = blk (256B), rdx = y & 15, rcx = palette (256 u32s)
    .globl ps2_gs_decode_psmt8_block_avx2
    .type ps2_gs_decode_psmt8_block_avx2, @function
    .align 16
ps2_gs_decode_psmt8_block_avx2:
    mov eax, edx
    and eax, 12
    shl eax, 4
    mov r8d, edx
    and r8d, 1
    shl r8d, 3
    add rax, r8
    add rsi, rax

    // Load 4 x 64-bit chunks from the 64-byte column
    vmovq xmm0, qword ptr [rsi]
    vpinsrq xmm0, xmm0, qword ptr [rsi + 16], 1
    vmovq xmm1, qword ptr [rsi + 32]
    vpinsrq xmm1, xmm1, qword ptr [rsi + 48], 1

    // swap = ((y >> 1) ^ (y >> 2)) & 1
    mov eax, edx
    shr eax, 1
    mov r8d, edx
    shr r8d, 2
    xor eax, r8d
    test eax, 1
    jz .Lpsmt8_noswap
    vmovdqa xmm2, xmm0
    vmovdqa xmm0, xmm1
    vmovdqa xmm1, xmm2
.Lpsmt8_noswap:
    test edx, 2
    jnz .Lpsmt8_odd
    vmovdqa xmm4, xmmword ptr [rip + .Lpsmt8_shuf_even]
    jmp .Lpsmt8_shuf
.Lpsmt8_odd:
    vmovdqa xmm4, xmmword ptr [rip + .Lpsmt8_shuf_odd]
.Lpsmt8_shuf:
    vpshufb xmm0, xmm0, xmm4
    vpshufb xmm1, xmm1, xmm4
    vpunpckldq xmm2, xmm0, xmm1

    vpmovzxbd ymm0, xmm2
    vpsrldq xmm2, xmm2, 8
    vpmovzxbd ymm1, xmm2

    vpcmpeqd ymm4, ymm4, ymm4
    vpgatherdd ymm3, dword ptr [rcx + ymm0 * 4], ymm4
    vpcmpeqd ymm5, ymm5, ymm5
    vpgatherdd ymm2, dword ptr [rcx + ymm1 * 4], ymm5

    vmovdqu ymmword ptr [rdi], ymm3
    vmovdqu ymmword ptr [rdi + 32], ymm2
    vzeroupper
    ret
    .size ps2_gs_decode_psmt8_block_avx2, .-ps2_gs_decode_psmt8_block_avx2

    // void ps2_gs_decode_psmt4_block_avx2(u32 *dst, const u8 *blk, usize y_mod16, const u32 *pal)
    // rdi = dst (128 bytes = 32 RGBA u32s), rsi = blk (256B), rdx = y & 15, rcx = palette (16 u32s)
    .globl ps2_gs_decode_psmt4_block_avx2
    .type ps2_gs_decode_psmt4_block_avx2, @function
    .align 16
ps2_gs_decode_psmt4_block_avx2:
    mov eax, edx
    and eax, 12
    shl eax, 4
    mov r8d, edx
    and r8d, 1
    shl r8d, 3
    add rax, r8
    add rsi, rax

    vmovq xmm0, qword ptr [rsi]
    vpinsrq xmm0, xmm0, qword ptr [rsi + 16], 1
    vmovq xmm1, qword ptr [rsi + 32]
    vpinsrq xmm1, xmm1, qword ptr [rsi + 48], 1

    mov eax, edx
    shr eax, 1
    mov r8d, edx
    shr r8d, 2
    xor eax, r8d
    test eax, 1
    jz .Lpsmt4_noswap
    vmovdqa xmm2, xmm0
    vmovdqa xmm0, xmm1
    vmovdqa xmm1, xmm2
.Lpsmt4_noswap:
    vmovdqa xmm4, xmmword ptr [rip + .Lpsmt4_shuf]
    vpshufb xmm0, xmm0, xmm4
    vpshufb xmm1, xmm1, xmm4
    vpunpckldq xmm2, xmm0, xmm1
    vpunpckhdq xmm3, xmm0, xmm1

    test edx, 2
    jz .Lpsmt4_lo_nib
    vpsrlw xmm2, xmm2, 4
    vpsrlw xmm3, xmm3, 4
.Lpsmt4_lo_nib:
    vmovdqa xmm5, xmmword ptr [rip + .Lpsmt4_mask_0f]
    vpand xmm2, xmm2, xmm5
    vpand xmm3, xmm3, xmm5

    vpmovzxbd ymm0, xmm2
    vpsrldq xmm2, xmm2, 8
    vpmovzxbd ymm1, xmm2
    vpcmpeqd ymm4, ymm4, ymm4
    vpgatherdd ymm6, dword ptr [rcx + ymm0 * 4], ymm4
    vpcmpeqd ymm5, ymm5, ymm5
    vpgatherdd ymm7, dword ptr [rcx + ymm1 * 4], ymm5
    vmovdqu ymmword ptr [rdi], ymm6
    vmovdqu ymmword ptr [rdi + 32], ymm7

    vpmovzxbd ymm0, xmm3
    vpsrldq xmm3, xmm3, 8
    vpmovzxbd ymm1, xmm3
    vpcmpeqd ymm4, ymm4, ymm4
    vpgatherdd ymm6, dword ptr [rcx + ymm0 * 4], ymm4
    vpcmpeqd ymm5, ymm5, ymm5
    vpgatherdd ymm7, dword ptr [rcx + ymm1 * 4], ymm5
    vmovdqu ymmword ptr [rdi + 64], ymm6
    vmovdqu ymmword ptr [rdi + 96], ymm7

    vzeroupper
    ret
    .size ps2_gs_decode_psmt4_block_avx2, .-ps2_gs_decode_psmt4_block_avx2
"#
);

#[cfg(all(target_arch = "x86_64", not(windows)))]
unsafe extern "C" {
    fn ps2_gs_swizzle_psmct16_block_avx2(blk: *mut u8, src: *const u8, y_mod8: usize);
    fn ps2_gs_swizzle_psmt8_block_x86(blk: *mut u8, src: *const u8, col_row: *const u8);
    fn ps2_gs_decode_psmt8_block_avx2(
        dst: *mut u32,
        blk: *const u8,
        y_mod16: usize,
        pal: *const u32,
    );
    fn ps2_gs_decode_psmt4_block_avx2(
        dst: *mut u32,
        blk: *const u8,
        y_mod16: usize,
        pal: *const u32,
    );
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Swizzles 16 linear `PSMCT16` pixels (32 bytes) into a 256-byte VRAM block.
#[inline(always)]
pub(crate) fn swizzle_psmct16_block(
    blk: &mut [u8; 256],
    src: &[u8; 32],
    y_mod8: usize,
    col_row: &[u8; 16],
) {
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    if has_avx2() {
        // SAFETY: `blk` is 256 bytes, `src` is 32 bytes, `y_mod8 < 8`, AVX2 checked once.
        unsafe {
            ps2_gs_swizzle_psmct16_block_avx2(blk.as_mut_ptr(), src.as_ptr(), y_mod8 & 7);
        }
        return;
    }
    let _ = y_mod8;
    for i in 0..16 {
        let off = (col_row[i] as usize) << 1;
        blk[off] = src[i * 2];
        blk[off + 1] = src[i * 2 + 1];
    }
}

/// Swizzles 16 linear `PSMT8` pixels (16 bytes) into a 256-byte VRAM block.
#[inline(always)]
pub(crate) fn swizzle_psmt8_block(blk: &mut [u8; 256], src: &[u8; 16], col_row: &[u8; 16]) {
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    {
        // SAFETY: `blk` is 256 bytes (every `col_row[i]` is `u8` < 256), `src` & `col_row` are 16 bytes.
        unsafe {
            ps2_gs_swizzle_psmt8_block_x86(blk.as_mut_ptr(), src.as_ptr(), col_row.as_ptr());
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(windows))))]
    for i in 0..16 {
        blk[col_row[i] as usize] = src[i];
    }
}

/// Decodes 16 swizzled `PSMT8` texels from a 256-byte VRAM block into 64 bytes of RGBA8888.
#[inline(always)]
pub(crate) fn decode_psmt8_block(
    dst: &mut [u8; 64],
    blk: &[u8; 256],
    y_mod16: usize,
    col_row: &[u8; 16],
    palette: &[[u8; 4]; 256],
) {
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    if has_avx2() {
        // SAFETY: `dst` is 64 bytes (16 u32s), `blk` is 256 bytes, `palette` has 256 `[u8; 4]` entries.
        unsafe {
            ps2_gs_decode_psmt8_block_avx2(
                dst.as_mut_ptr().cast::<u32>(),
                blk.as_ptr(),
                y_mod16 & 15,
                palette.as_ptr().cast::<u32>(),
            );
        }
        return;
    }
    let _ = y_mod16;
    for i in 0..16 {
        let p = palette[blk[col_row[i] as usize] as usize];
        dst[i * 4..i * 4 + 4].copy_from_slice(&p);
    }
}

/// Decodes 32 swizzled `PSMT4` texels from a 256-byte VRAM block into 128 bytes of RGBA8888.
#[inline(always)]
pub(crate) fn decode_psmt4_block(
    dst: &mut [u8; 128],
    blk: &[u8; 256],
    y_mod16: usize,
    col_row: &[u16; 32],
    palette: &[[u8; 4]; 256],
) {
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    if has_avx2() {
        // SAFETY: `dst` is 128 bytes (32 u32s), `blk` is 256 bytes, indices masked to 0..15 < 256.
        unsafe {
            ps2_gs_decode_psmt4_block_avx2(
                dst.as_mut_ptr().cast::<u32>(),
                blk.as_ptr(),
                y_mod16 & 15,
                palette.as_ptr().cast::<u32>(),
            );
        }
        return;
    }
    let _ = y_mod16;
    for i in 0..32 {
        let nib = col_row[i] as usize;
        let byte = blk[nib >> 1];
        let idx = if (nib & 1) != 0 {
            (byte >> 4) as usize
        } else {
            (byte & 0x0F) as usize
        };
        dst[i * 4..i * 4 + 4].copy_from_slice(&palette[idx]);
    }
}
