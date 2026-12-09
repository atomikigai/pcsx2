//! Decoding for PACKED GIF tags containing ST, RGBAQ and XYZF2 or XYZ2.

use crate::software::FastVert;

pub(crate) fn append<const XYZF: bool>(
    out: &mut Vec<FastVert>,
    input: &[[[u8; 16]; 3]],
    offset: (i32, i32),
    fog: u8,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        // SAFETY: SSE4.1 is available on this host.
        return x86::append::<XYZF>(out, input, offset, fog);
    }

    let mut kicks = 0;
    out.extend(input.iter().map(|[st, color, xyz]| {
        let st = st.as_chunks::<4>().0;
        let xyz = xyz.as_chunks::<4>().0;
        let x = i32::from(u16::from_le_bytes([xyz[0][0], xyz[0][1]]));
        let y = i32::from(u16::from_le_bytes([xyz[1][0], xyz[1][1]]));
        let z = u32::from_le_bytes(xyz[2]);
        let kick = u8::from(xyz[3][1] & 0x80 == 0);
        kicks += u64::from(kick);
        FastVert {
            fx: ((x - offset.0) as f32) * 0.0625,
            fy: ((y - offset.1) as f32) * 0.0625,
            z: if XYZF { (z >> 4) & 0x00ff_ffff } else { z },
            rgba: [color[0], color[4], color[8], color[12]],
            s: f32::from_le_bytes(st[0]),
            t: f32::from_le_bytes(st[1]),
            q: f32::from_le_bytes(st[2]),
            fog: if XYZF {
                (u16::from_le_bytes([xyz[3][0], xyz[3][1]]) >> 4) as u8
            } else {
                fog
            },
            kick,
            _pad: [0; 2],
        }
    }));
    kicks
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    #![allow(unsafe_code)]

    use std::arch::x86_64::*;

    use super::FastVert;

    pub(super) fn append<const XYZF: bool>(
        out: &mut Vec<FastVert>,
        input: &[[[u8; 16]; 3]],
        offset: (i32, i32),
        fog: u8,
    ) -> u64 {
        if crate::asm_kernels::has_avx2() {
            // SAFETY: AVX2 implies SSE4.1 and VEX encodings (no AVX-SSE transition penalties).
            unsafe { append_avx2::<XYZF>(out, input, offset, fog) }
        } else {
            // SAFETY: The shared entry point checks SSE4.1.
            unsafe { append_sse41::<XYZF>(out, input, offset, fog) }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn append_avx2<const XYZF: bool>(
        out: &mut Vec<FastVert>,
        input: &[[[u8; 16]; 3]],
        offset: (i32, i32),
        fog: u8,
    ) -> u64 {
        const {
            assert!(std::mem::size_of::<FastVert>() == 32);
            assert!(std::mem::offset_of!(FastVert, s) == 16);
            assert!(std::mem::offset_of!(FastVert, fog) == 28);
        }
        let offsets = _mm_setr_epi32(offset.0, offset.1, 0, 0);
        let xy_mask = _mm_setr_epi32(0xffff, 0xffff, 0, 0);
        let z24_mask = _mm_set1_epi32(0x00ff_ffff);
        let rgba_shuffle =
            _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12);
        let scale = _mm_set1_ps(0.0625);
        let mut kicks = 0u64;
        let start = out.len();
        out.reserve(input.len());
        let mut dst = out.spare_capacity_mut().as_mut_ptr().cast::<__m128i>();
        let mut i = 0usize;
        let n = input.len();
        while i + 2 <= n {
            // SAFETY: `i + 1 < n` and `reserve(n)` guaranteed 2 contiguous 32-byte output slots.
            unsafe {
                let [st0, col0, xyz0] = input.get_unchecked(i);
                let [st1, col1, xyz1] = input.get_unchecked(i + 1);

                let vxyz0 = _mm_loadu_si128(xyz0.as_ptr().cast());
                let vxyz1 = _mm_loadu_si128(xyz1.as_ptr().cast());
                let vcol0 = _mm_shuffle_epi8(_mm_loadu_si128(col0.as_ptr().cast()), rgba_shuffle);
                let vcol1 = _mm_shuffle_epi8(_mm_loadu_si128(col1.as_ptr().cast()), rgba_shuffle);

                let xy0 = _mm_castps_si128(_mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_sub_epi32(_mm_and_si128(vxyz0, xy_mask), offsets)),
                    scale,
                ));
                let xy1 = _mm_castps_si128(_mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_sub_epi32(_mm_and_si128(vxyz1, xy_mask), offsets)),
                    scale,
                ));

                let hi0 = _mm_extract_epi32::<3>(vxyz0) as u32;
                let hi1 = _mm_extract_epi32::<3>(vxyz1) as u32;
                let k0 = ((hi0 >> 15) & 1) ^ 1;
                let k1 = ((hi1 >> 15) & 1) ^ 1;
                kicks += u64::from(k0 + k1);

                let f0 = if XYZF {
                    (hi0 >> 4) & 0xff
                } else {
                    u32::from(fog)
                };
                let f1 = if XYZF {
                    (hi1 >> 4) & 0xff
                } else {
                    u32::from(fog)
                };

                let z0 = if XYZF {
                    _mm_and_si128(_mm_srli_epi32::<4>(vxyz0), z24_mask)
                } else {
                    vxyz0
                };
                let z1 = if XYZF {
                    _mm_and_si128(_mm_srli_epi32::<4>(vxyz1), z24_mask)
                } else {
                    vxyz1
                };

                let xyc0 = _mm_or_si128(_mm_blend_epi16::<0x30>(xy0, z0), vcol0);
                let xyc1 = _mm_or_si128(_mm_blend_epi16::<0x30>(xy1, z1), vcol1);
                let stq0 = _mm_insert_epi32::<3>(
                    _mm_loadu_si128(st0.as_ptr().cast()),
                    (f0 | (k0 << 8)) as i32,
                );
                let stq1 = _mm_insert_epi32::<3>(
                    _mm_loadu_si128(st1.as_ptr().cast()),
                    (f1 | (k1 << 8)) as i32,
                );

                _mm_storeu_si128(dst, xyc0);
                _mm_storeu_si128(dst.add(1), stq0);
                _mm_storeu_si128(dst.add(2), xyc1);
                _mm_storeu_si128(dst.add(3), stq1);
                dst = dst.add(4);
            }
            i += 2;
        }
        if i < n {
            // SAFETY: `i < n` and 1 trailing 32-byte slot remains.
            unsafe {
                let [st, color, xyz] = input.get_unchecked(i);
                let xyz = _mm_loadu_si128(xyz.as_ptr().cast());
                let color = _mm_shuffle_epi8(_mm_loadu_si128(color.as_ptr().cast()), rgba_shuffle);
                let xy = _mm_sub_epi32(_mm_and_si128(xyz, xy_mask), offsets);
                let xy = _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(xy), scale));
                let xyz_hi = _mm_extract_epi32::<3>(xyz) as u32;
                let kick = ((xyz_hi >> 15) & 1) ^ 1;
                kicks += u64::from(kick);
                let fog = if XYZF {
                    (xyz_hi >> 4) & 0xff
                } else {
                    u32::from(fog)
                };
                let z = if XYZF {
                    _mm_and_si128(_mm_srli_epi32::<4>(xyz), z24_mask)
                } else {
                    xyz
                };
                let xy_color = _mm_or_si128(_mm_blend_epi16::<0x30>(xy, z), color);
                let stq = _mm_insert_epi32::<3>(
                    _mm_loadu_si128(st.as_ptr().cast()),
                    (fog | (kick << 8)) as i32,
                );
                _mm_storeu_si128(dst, xy_color);
                _mm_storeu_si128(dst.add(1), stq);
            }
        }
        // SAFETY: reserve guaranteed capacity for the fully initialized slots above.
        unsafe { out.set_len(start + n) };
        kicks
    }

    #[target_feature(enable = "sse4.1")]
    unsafe fn append_sse41<const XYZF: bool>(
        out: &mut Vec<FastVert>,
        input: &[[[u8; 16]; 3]],
        offset: (i32, i32),
        fog: u8,
    ) -> u64 {
        const {
            assert!(std::mem::size_of::<FastVert>() == 32);
            assert!(std::mem::offset_of!(FastVert, s) == 16);
            assert!(std::mem::offset_of!(FastVert, fog) == 28);
        }
        let offsets = _mm_setr_epi32(offset.0, offset.1, 0, 0);
        let xy_mask = _mm_setr_epi32(0xffff, 0xffff, 0, 0);
        let rgba_shuffle =
            _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12);
        let scale = _mm_set1_ps(0.0625);
        let mut kicks = 0;
        let start = out.len();
        out.reserve(input.len());
        for ([st, color, xyz], slot) in input.iter().zip(out.spare_capacity_mut()) {
            // SAFETY: All three inputs contain 16 bytes. Each output slot holds
            // one 32-byte FastVert, and the unaligned stores initialize it completely.
            unsafe {
                let xyz = _mm_loadu_si128(xyz.as_ptr().cast());
                let color = _mm_shuffle_epi8(_mm_loadu_si128(color.as_ptr().cast()), rgba_shuffle);
                let xy = _mm_sub_epi32(_mm_and_si128(xyz, xy_mask), offsets);
                let xy = _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(xy), scale));
                let xyz_hi = _mm_extract_epi32::<3>(xyz) as u32;
                let kick = ((xyz_hi >> 15) & 1) ^ 1;
                kicks += u64::from(kick);
                let fog = if XYZF {
                    (xyz_hi >> 4) & 0xff
                } else {
                    u32::from(fog)
                };
                let z = if XYZF {
                    _mm_and_si128(_mm_srli_epi32::<4>(xyz), _mm_set1_epi32(0x00ff_ffff))
                } else {
                    xyz
                };
                let xy_color = _mm_or_si128(_mm_blend_epi16::<0x30>(xy, z), color);
                let stq = _mm_insert_epi32::<3>(
                    _mm_loadu_si128(st.as_ptr().cast()),
                    (fog | (kick << 8)) as i32,
                );
                let out = slot.as_mut_ptr().cast::<__m128i>();
                _mm_storeu_si128(out, xy_color);
                _mm_storeu_si128(out.add(1), stq);
            }
        }
        // SAFETY: reserve guaranteed capacity for the fully initialized slots above.
        unsafe { out.set_len(start + input.len()) };
        kicks
    }
}
