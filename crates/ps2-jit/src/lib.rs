//! Bare-metal PS2 dynamic recompiler (Dynarec): host SIMD probe, PS2-tailored
//! Micro-IR with constant folding, W^X `mmap` code cache, x86_64/SSE2 native
//! machine-code emitter, and fastmem direct EE RAM lowering.

pub mod cache;
pub mod code_buffer;
pub mod host;
pub mod ir;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub mod native;
pub mod vu_simd;
pub mod x86_emitter;

pub use cache::{BlockCache, JitStats};
pub use code_buffer::ExecCodeCache;
pub use host::HostCpuCaps;
pub use ir::{CompiledBlock, IrOp, compile_block};
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub use native::{NativeJit, NativeJitStats};
pub use vu_simd::{transform_vertices_fast, transform_vertices_scalar};
