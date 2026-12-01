//! Bare-metal PS2 dynamic recompiler (Dynarec): host SIMD probe, PS2-tailored
//! Micro-IR with constant folding, W^X `mmap` code cache, x86_64/SSE2 native
//! machine-code emitter, and fastmem direct EE RAM lowering.

pub mod cache;
pub mod code_buffer;
pub mod host;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub mod iop_jit;
pub mod ir;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub mod native;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub mod vu_jit;
pub mod vu_simd;
pub mod x86_emitter;

pub use cache::{BlockCache, JitStats};
pub use code_buffer::ExecCodeCache;
pub use host::HostCpuCaps;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub use iop_jit::{IopJitStats, IopNativeJit};
pub use ir::{CompiledBlock, IrOp, compile_block};
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub use native::{NativeJit, NativeJitStats};
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub use vu_jit::{Vu1NativeJit, VuJitStats};
pub use vu_simd::{transform_vertices_fast, transform_vertices_scalar};
