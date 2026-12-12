//! Graphics Synthesizer (GS) subsystem: GIF packet decoder, bare-metal software
//! rasterizer, exact `PSMCT32`/`PSMCT16` VRAM swizzle, draw-call capture for reverse
//! engineering, and native Vulkan (`ash`) backend discovery + GPU renderer.

mod asm_kernels;
mod fsr;
pub mod gif;
pub use fsr::FsrMode;
pub mod hud_overlay;
pub mod mtgs;
mod packed_vertex;
pub mod software;
pub mod swizzle;
pub mod vulkan;
pub mod vulkan_renderer;

pub use gif::{GifFormat, GifTag};
pub use hud_overlay::{HostResourceMonitor, HudTelemetry, draw_hud_overlay};
pub use mtgs::{GsCommandSink, MAX_FRAMES_IN_FLIGHT, MtgsFrameDone, MtgsProducer, MtgsRenderMode};
pub use software::{
    Alpha1State, Clamp1State, DeinterlaceMode, DrawCallRecord, FastVert, GsPrivilegedRegs, GsState,
    GsStats, PrimKind, Test1State, Tex0State, Tex1State, Vertex, ZBuf1State,
};
pub use swizzle::{
    addr_psmct16, addr_psmct32, swizzle_psmct16, swizzle_psmct32, unswizzle_psmct16,
    unswizzle_psmct32,
};
pub use vulkan::{VulkanBackendInfo, VulkanDeviceKind, VulkanDeviceSummary, probe_vulkan};
#[cfg(unix)]
pub use vulkan_renderer::DmabufExport;
pub use vulkan_renderer::{
    AspectRatio, ColorTargetFormat, DRM_FORMAT_ABGR8888, DRM_FORMAT_ARGB8888, GpuPreference,
    UpscaleConfig, VulkanGsRenderer, VulkanRendererStats,
};
