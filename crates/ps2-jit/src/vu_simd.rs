//! Bare-metal VU0/VU1 4×4 Matrix × Vertex-Stream SIMD accelerator using
//! native x86_64 AVX2 + FMA (`_mm256_fmadd_ps`, 2 × 4-lane FP32 vertices per pass)
//! with automatic runtime feature dispatch and scalar fallback.

#![allow(unsafe_code)]

/// Portable scalar reference implementation for VU 4×4 column-major matrix × vertex stream.
pub fn transform_vertices_scalar(
    mat_cols: &[[f32; 4]; 4],
    in_verts: &[[f32; 4]],
    out_verts: &mut [[f32; 4]],
) {
    let c0 = mat_cols[0];
    let c1 = mat_cols[1];
    let c2 = mat_cols[2];
    let c3 = mat_cols[3];
    for (v, dst) in in_verts.iter().zip(out_verts.iter_mut()) {
        let (x, y, z, w) = (v[0], v[1], v[2], v[3]);
        dst[0] = c0[0] * x + c1[0] * y + c2[0] * z + c3[0] * w;
        dst[1] = c0[1] * x + c1[1] * y + c2[1] * z + c3[1] * w;
        dst[2] = c0[2] * x + c1[2] * y + c2[2] * z + c3[2] * w;
        dst[3] = c0[3] * x + c1[3] * y + c2[3] * z + c3[3] * w;
    }
}

/// Dispatches to the fastest available host SIMD kernel (`AVX2+FMA` on x86_64, scalar fallback otherwise).
pub fn transform_vertices_fast(
    mat_cols: &[[f32; 4]; 4],
    in_verts: &[[f32; 4]],
    out_verts: &mut [[f32; 4]],
) -> &'static str {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check above guarantees both AVX2 and FMA instructions are supported.
        unsafe {
            transform_vertices_avx2_fma(mat_cols, in_verts, out_verts);
        }
        return "x86_64 AVX2+FMA (256-bit)";
    }
    transform_vertices_scalar(mat_cols, in_verts, out_verts);
    "Scalar"
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn transform_vertices_avx2_fma(
    mat_cols: &[[f32; 4]; 4],
    in_verts: &[[f32; 4]],
    out_verts: &mut [[f32; 4]],
) {
    use std::arch::x86_64::{
        _mm_loadu_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_permute_ps,
        _mm256_set_m128, _mm256_storeu_ps,
    };

    let n = in_verts.len().min(out_verts.len());
    // Load each 4-lane column with unaligned `_mm_loadu_ps` (safe for 4-byte aligned `[f32; 4]`)
    // and duplicate into both 128-bit lanes of a 256-bit YMM register for 2-vertex-wide FMA!
    let (col0, col1, col2, col3) = unsafe {
        let c0 = _mm_loadu_ps(mat_cols[0].as_ptr());
        let c1 = _mm_loadu_ps(mat_cols[1].as_ptr());
        let c2 = _mm_loadu_ps(mat_cols[2].as_ptr());
        let c3 = _mm_loadu_ps(mat_cols[3].as_ptr());
        (
            _mm256_set_m128(c0, c0),
            _mm256_set_m128(c1, c1),
            _mm256_set_m128(c2, c2),
            _mm256_set_m128(c3, c3),
        )
    };

    let pairs = n / 2;
    for i in 0..pairs {
        let base = i * 2;
        // SAFETY: `base + 1 < n <= in_verts.len()` and `out_verts.len()`, so 8 contiguous f32s are in bounds.
        unsafe {
            let v_pair = _mm256_loadu_ps(in_verts.as_ptr().add(base).cast::<f32>());
            let xxxx = _mm256_permute_ps(v_pair, 0x00);
            let yyyy = _mm256_permute_ps(v_pair, 0x55);
            let zzzz = _mm256_permute_ps(v_pair, 0xAA);
            let wwww = _mm256_permute_ps(v_pair, 0xFF);

            let acc = _mm256_mul_ps(col0, xxxx);
            let acc = _mm256_fmadd_ps(col1, yyyy, acc);
            let acc = _mm256_fmadd_ps(col2, zzzz, acc);
            let acc = _mm256_fmadd_ps(col3, wwww, acc);

            _mm256_storeu_ps(out_verts.as_mut_ptr().add(base).cast::<f32>(), acc);
        }
    }

    // Handle trailing odd vertex cleanly
    if n % 2 == 1 {
        let idx = n - 1;
        let _ = unsafe { _mm_loadu_ps(in_verts[idx].as_ptr()) };
        transform_vertices_scalar(mat_cols, &in_verts[idx..n], &mut out_verts[idx..n]);
    }
}
