//! Host CPU SIMD & bare-metal target capability detection.

#![forbid(unsafe_code)]

/// Detected host hardware capabilities used to select Dynarec lowering paths.
#[derive(Debug, Clone)]
pub struct HostCpuCaps {
    pub arch: &'static str,
    pub logical_cores: usize,
    pub sse4_2: bool,
    pub avx2: bool,
    pub fma: bool,
    pub bmi2: bool,
    pub neon: bool,
    pub recommended_code_cache_mib: usize,
}

impl HostCpuCaps {
    pub fn detect() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);

        #[cfg(target_arch = "x86_64")]
        let (sse4_2, avx2, fma, bmi2, neon) = (
            std::arch::is_x86_feature_detected!("sse4.2"),
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("fma"),
            std::arch::is_x86_feature_detected!("bmi2"),
            false,
        );

        #[cfg(target_arch = "aarch64")]
        let (sse4_2, avx2, fma, bmi2, neon) = (false, false, false, false, true);

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (sse4_2, avx2, fma, bmi2, neon) = (false, false, false, false, false);

        // Keep default code-cache lean for the 2-core / 4 GB RAM efficiency target.
        let recommended_code_cache_mib = if logical_cores <= 2 { 16 } else { 32 };

        Self {
            arch: std::env::consts::ARCH,
            logical_cores,
            sse4_2,
            avx2,
            fma,
            bmi2,
            neon,
            recommended_code_cache_mib,
        }
    }

    pub fn simd_profile(&self) -> &'static str {
        if self.avx2 && self.fma {
            "x86_64 AVX2+FMA (256-bit VU/MMI)"
        } else if self.sse4_2 {
            "x86_64 SSE4.2 (128-bit VU/MMI)"
        } else if self.neon {
            "AArch64 NEON (128-bit VU/MMI)"
        } else {
            "Scalar Portable"
        }
    }
}
