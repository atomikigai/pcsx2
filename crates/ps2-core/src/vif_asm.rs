//! Bare-metal x86-64 AVX2 assembly kernels for VIF0/VIF1 bulk `UNPACK` formats
//! (`V4-16`, `V4-8`, `V3-16`, `V3-32`), decoding up to 2 qwords (32 bytes) per
//! vector instruction with zero per-element bounds checks.

#![allow(unsafe_code)]

#[cfg(target_arch = "x86_64")]
use core::arch::global_asm;

#[cfg(target_arch = "x86_64")]
global_asm!(
    r#"
    .section .rodata
    .align 16
.Lvif_xyz_mask:
    .long 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0x00000000

    .section .text

    // void ps2_vif_unpack_v4_16_avx2(u8 *dst, const u8 *src, usize count, u32 usn)
    // rdi = dst (count * 16B), rsi = src (count * 8B), rdx = count, ecx = usn
    .globl ps2_vif_unpack_v4_16_avx2
    .type ps2_vif_unpack_v4_16_avx2, @function
    .align 16
ps2_vif_unpack_v4_16_avx2:
    test rdx, rdx
    jz .Lv4_16_done
    test ecx, ecx
    jz .Lv4_16_signed
.Lv4_16_usn_loop:
    cmp rdx, 2
    jb .Lv4_16_usn_tail
    vpmovzxwd ymm0, xmmword ptr [rsi]
    vmovdqu ymmword ptr [rdi], ymm0
    add rsi, 16
    add rdi, 32
    sub rdx, 2
    jnz .Lv4_16_usn_loop
    vzeroupper
    ret
.Lv4_16_usn_tail:
    vpmovzxwd xmm0, qword ptr [rsi]
    vmovdqu xmmword ptr [rdi], xmm0
    vzeroupper
    ret
.Lv4_16_signed:
    cmp rdx, 2
    jb .Lv4_16_sgn_tail
    vpmovsxwd ymm0, xmmword ptr [rsi]
    vmovdqu ymmword ptr [rdi], ymm0
    add rsi, 16
    add rdi, 32
    sub rdx, 2
    jnz .Lv4_16_signed
    vzeroupper
    ret
.Lv4_16_sgn_tail:
    vpmovsxwd xmm0, qword ptr [rsi]
    vmovdqu xmmword ptr [rdi], xmm0
    vzeroupper
.Lv4_16_done:
    ret
    .size ps2_vif_unpack_v4_16_avx2, .-ps2_vif_unpack_v4_16_avx2

    // void ps2_vif_unpack_v4_8_avx2(u8 *dst, const u8 *src, usize count, u32 usn)
    // rdi = dst (count * 16B), rsi = src (count * 4B), rdx = count, ecx = usn
    .globl ps2_vif_unpack_v4_8_avx2
    .type ps2_vif_unpack_v4_8_avx2, @function
    .align 16
ps2_vif_unpack_v4_8_avx2:
    test rdx, rdx
    jz .Lv4_8_done
    test ecx, ecx
    jz .Lv4_8_signed
.Lv4_8_usn_loop:
    cmp rdx, 2
    jb .Lv4_8_usn_tail
    vpmovzxbd ymm0, qword ptr [rsi]
    vmovdqu ymmword ptr [rdi], ymm0
    add rsi, 8
    add rdi, 32
    sub rdx, 2
    jnz .Lv4_8_usn_loop
    vzeroupper
    ret
.Lv4_8_usn_tail:
    vpmovzxbd xmm0, dword ptr [rsi]
    vmovdqu xmmword ptr [rdi], xmm0
    vzeroupper
    ret
.Lv4_8_signed:
    cmp rdx, 2
    jb .Lv4_8_sgn_tail
    vpmovsxbd ymm0, qword ptr [rsi]
    vmovdqu ymmword ptr [rdi], ymm0
    add rsi, 8
    add rdi, 32
    sub rdx, 2
    jnz .Lv4_8_signed
    vzeroupper
    ret
.Lv4_8_sgn_tail:
    vpmovsxbd xmm0, dword ptr [rsi]
    vmovdqu xmmword ptr [rdi], xmm0
    vzeroupper
.Lv4_8_done:
    ret
    .size ps2_vif_unpack_v4_8_avx2, .-ps2_vif_unpack_v4_8_avx2

    // void ps2_vif_unpack_v3_16_avx2(u8 *dst, const u8 *src, usize count, u32 usn)
    // rdi = dst (count * 16B), rsi = src (count * 6B), rdx = count, ecx = usn
    .globl ps2_vif_unpack_v3_16_avx2
    .type ps2_vif_unpack_v3_16_avx2, @function
    .align 16
ps2_vif_unpack_v3_16_avx2:
    test rdx, rdx
    jz .Lv3_16_done
    vmovdqa xmm2, xmmword ptr [rip + .Lvif_xyz_mask]
    test ecx, ecx
    jz .Lv3_16_signed
.Lv3_16_usn_loop:
    cmp rdx, 2
    jb .Lv3_16_usn_last
    vpmovzxwd xmm0, qword ptr [rsi]
    vpand xmm0, xmm0, xmm2
    vmovdqu xmmword ptr [rdi], xmm0
    add rsi, 6
    add rdi, 16
    dec rdx
    jmp .Lv3_16_usn_loop
.Lv3_16_usn_last:
    movzx eax, word ptr [rsi]
    mov dword ptr [rdi], eax
    movzx eax, word ptr [rsi + 2]
    mov dword ptr [rdi + 4], eax
    movzx eax, word ptr [rsi + 4]
    mov dword ptr [rdi + 8], eax
    mov dword ptr [rdi + 12], 0
    ret
.Lv3_16_signed:
    cmp rdx, 2
    jb .Lv3_16_sgn_last
    vpmovsxwd xmm0, qword ptr [rsi]
    vpand xmm0, xmm0, xmm2
    vmovdqu xmmword ptr [rdi], xmm0
    add rsi, 6
    add rdi, 16
    dec rdx
    jmp .Lv3_16_signed
.Lv3_16_sgn_last:
    movsx eax, word ptr [rsi]
    mov dword ptr [rdi], eax
    movsx eax, word ptr [rsi + 2]
    mov dword ptr [rdi + 4], eax
    movsx eax, word ptr [rsi + 4]
    mov dword ptr [rdi + 8], eax
    mov dword ptr [rdi + 12], 0
.Lv3_16_done:
    ret
    .size ps2_vif_unpack_v3_16_avx2, .-ps2_vif_unpack_v3_16_avx2

    // void ps2_vif_unpack_v3_32_avx2(u8 *dst, const u8 *src, usize count)
    // rdi = dst (count * 16B), rsi = src (count * 12B), rdx = count
    .globl ps2_vif_unpack_v3_32_avx2
    .type ps2_vif_unpack_v3_32_avx2, @function
    .align 16
ps2_vif_unpack_v3_32_avx2:
    test rdx, rdx
    jz .Lv3_32_done
    vmovdqa xmm2, xmmword ptr [rip + .Lvif_xyz_mask]
.Lv3_32_loop:
    cmp rdx, 2
    jb .Lv3_32_last
    vmovdqu xmm0, xmmword ptr [rsi]
    vpand xmm0, xmm0, xmm2
    vmovdqu xmmword ptr [rdi], xmm0
    add rsi, 12
    add rdi, 16
    dec rdx
    jmp .Lv3_32_loop
.Lv3_32_last:
    mov rax, qword ptr [rsi]
    mov qword ptr [rdi], rax
    mov eax, dword ptr [rsi + 8]
    mov dword ptr [rdi + 8], eax
    mov dword ptr [rdi + 12], 0
.Lv3_32_done:
    ret
    .size ps2_vif_unpack_v3_32_avx2, .-ps2_vif_unpack_v3_32_avx2
"#
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn ps2_vif_unpack_v4_16_avx2(dst: *mut u8, src: *const u8, count: usize, usn: u32);
    fn ps2_vif_unpack_v4_8_avx2(dst: *mut u8, src: *const u8, count: usize, usn: u32);
    fn ps2_vif_unpack_v3_16_avx2(dst: *mut u8, src: *const u8, count: usize, usn: u32);
    fn ps2_vif_unpack_v3_32_avx2(dst: *mut u8, src: *const u8, count: usize);
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[inline]
pub(crate) fn unpack_v4_16(dst: &mut [u8], src: &[u8], count: usize, usn: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= count * 16 && src.len() >= count * 8 {
        // SAFETY: slice lengths verified above; AVX2 feature verified once.
        unsafe {
            ps2_vif_unpack_v4_16_avx2(dst.as_mut_ptr(), src.as_ptr(), count, u32::from(usn));
        }
        return true;
    }
    let _ = (dst, src, count, usn);
    false
}

#[inline]
pub(crate) fn unpack_v4_8(dst: &mut [u8], src: &[u8], count: usize, usn: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= count * 16 && src.len() >= count * 4 {
        // SAFETY: slice lengths verified above; AVX2 feature verified once.
        unsafe {
            ps2_vif_unpack_v4_8_avx2(dst.as_mut_ptr(), src.as_ptr(), count, u32::from(usn));
        }
        return true;
    }
    let _ = (dst, src, count, usn);
    false
}

#[inline]
pub(crate) fn unpack_v3_16(dst: &mut [u8], src: &[u8], count: usize, usn: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= count * 16 && src.len() >= count * 6 {
        // SAFETY: slice lengths verified above; AVX2 feature verified once.
        unsafe {
            ps2_vif_unpack_v3_16_avx2(dst.as_mut_ptr(), src.as_ptr(), count, u32::from(usn));
        }
        return true;
    }
    let _ = (dst, src, count, usn);
    false
}

#[inline]
pub(crate) fn unpack_v3_32(dst: &mut [u8], src: &[u8], count: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= count * 16 && src.len() >= count * 12 {
        // SAFETY: slice lengths verified above; AVX2 feature verified once.
        unsafe {
            ps2_vif_unpack_v3_32_avx2(dst.as_mut_ptr(), src.as_ptr(), count);
        }
        return true;
    }
    let _ = (dst, src, count);
    false
}
