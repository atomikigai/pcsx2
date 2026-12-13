//! Native Vulkan (`ash`) Hardware GS Graphics Pipeline with compiled SPIR-V shaders,
//! native `R8G8B8A8_UNORM` or zero-swizzle `B8G8R8A8_UNORM` color targets,
//! `D32_SFLOAT` hardware Z-buffer, hardware alpha blending, GPU texture sampling
//! (`VkSampler` + `VkDescriptorSet` + FNV-1a cache), Linux DMA-BUF zero-copy export
//! (`VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`), persistently mapped
//! vertex buffers, and deterministic RAII teardown.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::MaybeUninit;
#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
use std::ptr;
use std::sync::Mutex;
use std::time::Instant;

use crate::FsrMode;
use ash::vk;
mod history;
mod temporal;

#[cfg(target_os = "linux")]
mod present;
#[cfg(target_os = "linux")]
pub use present::WaylandTarget;

use crate::software::{DrawCallRecord, FastVert, GsState, MAX_TEX_DIM, PrimKind, Vertex};

/// Serializes one-time Vulkan instance/device/pipeline setup across threads so multi-threaded
/// callers (e.g. parallel integration tests) do not hit NVIDIA ICD pipeline-compiler deadlocks.
static VK_INIT_LOCK: Mutex<()> = Mutex::new(());

const VERT_SPV: &[u8] = include_bytes!("../shaders/gs_prim.vert.spv");
const CLUT_VERT_SPV: &[u8] = include_bytes!("../shaders/gs_clut.vert.spv");
const FRAG_SPV: &[u8] = include_bytes!("../shaders/gs_prim.frag.spv");
const FSR_QUAD_VERT_SPV: &[u8] = include_bytes!("../shaders/fsr_quad.vert.spv");
const FSR_EASU_FRAG_SPV: &[u8] = include_bytes!("../shaders/fsr_easu.frag.spv");
const FSR_RCAS_FRAG_SPV: &[u8] = include_bytes!("../shaders/fsr_rcas.frag.spv");
const MAX_GPU_VERTICES: usize = 524_288;
/// Slot zero is reserved for manual uploads. The rest cache GS textures.
const MAX_TEX_SLOTS: usize = 2048;
// Retain at most 16 MiB of evicted images. Their contents are never cache hits.
const SPARE_IMAGES: usize = 64;
const MAX_SPARE_BYTES: u64 = 256 * 1024;
/// Maximum simultaneous native GPU offscreen render targets (reflections, bloom, motion blur).
const MAX_RTT_SLOTS: usize = 16;
// Bit 0 selects linear minification, bits 1..2 select repeat U/V.
// Bit 3 requests linear magnification without anisotropic filtering.
const LINEAR_MAGNIFICATION: usize = 8;
const SAMPLER_VARIANTS: usize = 16;
const BLEND_VARIANTS: usize = 24;
// (comparison, write enable) for color draws. Index 2 is also used by the
// final opaque scanout pass, which must leave the scene depth intact.
const NO_DEPTH: usize = 2;
const DEPTH_MODES: [(vk::CompareOp, bool); 6] = [
    (vk::CompareOp::GREATER_OR_EQUAL, true),
    (vk::CompareOp::GREATER_OR_EQUAL, false),
    (vk::CompareOp::ALWAYS, false),
    (vk::CompareOp::GREATER, true),
    (vk::CompareOp::GREATER, false),
    (vk::CompareOp::ALWAYS, true),
];
const DEPTH_ONLY_PIPELINE: usize = DEPTH_MODES.len() * BLEND_VARIANTS;
const CLUT_ALPHA_PIPELINE: usize = DEPTH_ONLY_PIPELINE + 3;
const PIPELINE_VARIANTS: usize = CLUT_ALPHA_PIPELINE + 1;
const GS_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);
/// Persistently mapped texture upload staging ring buffer (8 MiB = 2× 1024×1024 or 32× 256×256 per submit).
const TEX_STAGING_BYTES: usize = 8 * 1024 * 1024;

type FrameTexKey = (usize, usize, u8, u8, u8, u8, u32, u32, u32, u64, u64);

struct TexSlotImage {
    width: u32,
    height: u32,
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    alloc_bytes: u64,
    initialized: bool,
}

struct TexSlot {
    hash: Option<u64>,
    last_used_frame: u64,
    gpu: Option<TexSlotImage>,
    image_set: vk::DescriptorSet,
}

struct GpuRttImage {
    width: u32,
    height: u32,
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    depth_image: vk::Image,
    depth_mem: vk::DeviceMemory,
    depth_view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    alloc_bytes: u64,
    initialized: bool,
    last_layout: vk::ImageLayout,
}

struct GpuRttSlot {
    fb_base_bytes: Option<usize>,
    fb_psm: u8,
    last_used_frame: u64,
    gpu: Option<GpuRttImage>,
    image_set: vk::DescriptorSet,
}

/// Frames the CPU may record ahead of the GPU.
const FRAMES_IN_FLIGHT: usize = 2;

/// Per-frame GPU resources written by the CPU while the other slot may still execute.
struct FrameSlot {
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    /// A submission signals `fence` and has not been waited on yet.
    pending: bool,
    /// Bytes of output pixels this slot copies to its readback buffer, unread so far.
    readback_len: Option<usize>,
    vbuf: vk::Buffer,
    vbuf_mem: vk::DeviceMemory,
    vbuf_mapped: *mut GpuVertex,
    tex_staging_buf: vk::Buffer,
    tex_staging_mem: vk::DeviceMemory,
    tex_staging_mapped: *mut u8,
}

struct FeedbackImage {
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    alloc_bytes: u64,
    image_set: vk::DescriptorSet,
    /// True once the image holds a snapshot and rests in `SHADER_READ_ONLY_OPTIMAL`, so
    /// partial snapshots can keep the texels outside the copied rectangle.
    ready: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TexBinding {
    Cache(usize),
    Rtt(usize),
    GreenAlpha { target: usize, palette: usize },
    DepthIndex { palette: usize, clear: u8 },
    Feedback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RenderTarget {
    MainFb,
    MainDepth,
    DepthAlpha(u8),
    DepthMask { target: usize, clear: u8 },
    AlphaMask { target: usize, source: usize },
    Rtt(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct DepthStorage {
    base: usize,
    psm: u8,
    stride: u32,
}

impl DepthStorage {
    fn from_draw(dc: &DrawCallRecord) -> Self {
        Self {
            base: dc.zbuf_1.zbp_bytes,
            psm: dc.zbuf_1.psm,
            stride: dc.fb_width,
        }
    }
}

#[derive(Clone, Copy, Default)]
enum DepthUsage {
    #[default]
    None,
    Uniform(DepthStorage),
    Mixed,
}

impl DepthUsage {
    fn record(&mut self, dc: &DrawCallRecord) {
        if !dc.test_1.zte || dc.test_1.ztst == 0 || (dc.test_1.ztst == 1 && dc.zbuf_1.zmsk) {
            return;
        }
        let depth = DepthStorage::from_draw(dc);
        match *self {
            Self::None => *self = Self::Uniform(depth),
            Self::Uniform(previous) if previous != depth => *self = Self::Mixed,
            _ => {}
        }
    }

    fn aliases(self, dc: &DrawCallRecord) -> bool {
        matches!(self, Self::Uniform(depth) if depth == DepthStorage::from_draw(dc))
    }
}

// Some games shuffle Z16 into the high half of RGBA32, copy its alpha
// through a Z <= 0xffff test, then use that byte as a PSMT8H palette index.
// Only fold the sequence when all three sources match the live targets.
fn depth_alpha_lookup(
    dc: &DrawCallRecord,
    prior: &[DrawCallRecord],
    depth: DepthUsage,
) -> Option<u8> {
    if dc.prim != PrimKind::Sprite
        || !dc.alpha_blend
        || dc.alpha_1.a != dc.alpha_1.b
        || dc.alpha_1.d != 1
        || dc.fb_mask != 0
        || !dc.tex0.tcc
        || dc.tex0.tfx != 0
        || dc.vertices[1].rgba[3] != 128
        || !dc.zbuf_1.zmsk
        || (dc.test_1.ate && dc.test_1.afail != 1)
    {
        return None;
    }
    depth_copy_clear(prior, depth, dc.fb_base_bytes, dc.tex0.tbp0_bytes)
}

// A full-screen textured sprite may replace the Z indices with its own
// alpha plane. Ignore the trailing empty-scissor copies of that sprite.
fn alpha_mask_source(prior: &[DrawCallRecord], mask: &DrawCallRecord) -> Option<usize> {
    let i = prior.iter().rposition(|d| d.scissor != (0, 0, 0, 0))?;
    let d = &prior[i];
    let [start, end, _] = d.vertices;
    (d.fb_base_bytes == mask.tex0.tbp0_bytes
        && d.fb_width == mask.tex0.tbw_px
        && d.fb_mask == 0x00ff_ffff
        && d.fb_psm == 0
        && d.prim == PrimKind::Sprite
        && d.textured
        && !d.alpha_blend
        && d.tex0.psm == 0x13
        && d.tex0.tcc
        && d.tex0.tfx == 0
        && d.zbuf_1.zmsk
        && d.test_1.ztst == 2
        && end.z == 0xff_ffff
        && !d.test_1.ate
        && !d.test_1.date
        && (start.x, start.y, start.u, start.v) == (0, 0, 0., 0.)
        && end.x == d.fb_width as i32
        && end.y > 0
        && d.scissor.0 == 0
        && d.scissor.1 == 0
        && d.scissor.2 >= end.x - 1
        && d.scissor.3 >= end.y - 1
        && mask.fb_width * 2 == d.fb_width
        && mask.vertices[1].y * 2 == end.y
        && (end.u, end.v) == (1., 1.)
        && end.rgba[3] == 255)
        .then_some(i)
}

fn depth_copy_clear(
    prior: &[DrawCallRecord],
    depth: DepthUsage,
    color_base: usize,
    index_base: usize,
) -> Option<u8> {
    let copy = prior.last()?;
    if copy.prim != PrimKind::Sprite
        || !copy.textured
        || copy.tex0.psm != 0
        || copy.tex0.tbp0_bytes != color_base
        || copy.fb_base_bytes != index_base
        || copy.fb_mask != 0x00ff_ffff
        || !copy.test_1.zte
        || copy.test_1.ztst != 2
        || !copy.zbuf_1.zmsk
        || copy.vertices[1].z != 0xffff
        || !depth.aliases(copy)
    {
        return None;
    }
    let mut earlier = prior
        .iter()
        .rev()
        .skip_while(|d| d.state_seq == copy.state_seq);
    let fill = earlier.next()?;
    if fill.prim != PrimKind::Sprite
        || fill.textured
        || fill.fb_base_bytes != copy.fb_base_bytes
        || fill.fb_mask != copy.fb_mask
        || fill.alpha_blend
        || !fill.zbuf_1.zmsk
    {
        return None;
    }
    earlier
        .skip_while(|d| d.state_seq == fill.state_seq)
        .take_while(|d| {
            d.prim == PrimKind::Sprite
                && d.textured
                && d.tex0.psm == 0x32
                && d.fb_psm == 2
                && d.fb_mask == 0x3fff
        })
        .any(|d| d.tex0.tbp0_bytes == copy.zbuf_1.zbp_bytes && d.fb_base_bytes == color_base)
        .then_some(fill.vertices[1].rgba[3])
}

/// Most Wanted measures the visible sky by clearing sixteen rows of alpha
/// and drawing them again at Z=0. Three filtered copies halve each dimension
/// before a final sample fills all 256 alpha entries of a PSMT8 palette.
/// Match the actual producer, including the two strips that can share a CLUT.
fn clut_alpha_probe(dc: &DrawCallRecord, prior: &[DrawCallRecord]) -> Option<(usize, i32, i32)> {
    let blend = dc.alpha_1;
    if dc.prim != PrimKind::TriStrip
        || dc.tex0.psm != 0x13
        || dc.tex0.tfx != 0
        || !dc.tex0.tcc
        || dc.fog_enable
        || !dc.alpha_blend
        || (blend.a, blend.b, blend.c, blend.d) != (0, 2, 0, 1)
        || !dc.test_1.zte
        || dc.test_1.ztst != 2
        || !dc.zbuf_1.zmsk
        || dc.fb_mask != 0
    {
        return None;
    }
    let strips = prior
        .iter()
        .rev()
        .take(4)
        .take_while(|d| {
            d.prim == PrimKind::TriStrip
                && d.textured
                && d.tex0.cbp_bytes == dc.tex0.cbp_bytes
                && d.clut_id == dc.clut_id
                && d.fb_base_bytes == dc.fb_base_bytes
        })
        .count();
    let end = prior.len() - strips;
    let ops = prior.get(end.checked_sub(6)?..end)?;
    let [clear, test, half, quarter, eighth, fill] = ops else {
        return None;
    };
    let [a, b, _] = test.vertices;
    let rect = |d: &DrawCallRecord| {
        let [v, w, _] = d.vertices;
        (v.x, v.y, w.x, w.y)
    };
    let tmp = half.fb_base_bytes;
    if fill.fb_base_bytes != dc.tex0.cbp_bytes
        || clear.fb_base_bytes != dc.fb_base_bytes
        || test.fb_base_bytes != dc.fb_base_bytes
        || clear.textured
        || test.textured
        || clear.test_1.ztst != 1
        || test.test_1.ztst != 2
        || clear.vertices[1].rgba[3] != 0
        || b.rgba[3] != 128
        || b.z != 0
        || b.x - a.x != 16
        || b.y - a.y != 16
        || rect(clear) != rect(test)
        || half.tex0.tbp0_bytes != dc.fb_base_bytes
        || quarter.fb_base_bytes != tmp
        || eighth.fb_base_bytes != tmp
        || [quarter, eighth, fill]
            .iter()
            .any(|d| d.tex0.tbp0_bytes != tmp)
        || rect(half) != (0, 0, 8, 8)
        || rect(quarter) != (16, 0, 20, 4)
        || rect(eighth) != (32, 0, 34, 2)
        || rect(fill) != (0, 0, 16, 16)
        || ops.iter().any(|d| {
            d.prim != PrimKind::Sprite
                || d.fb_mask != 0x00ff_ffff
                || d.fb_psm != 0
                || d.alpha_blend
                || !d.zbuf_1.zmsk
                || !d.test_1.zte
        })
        || ops[2..].iter().any(|d| !d.textured || d.tex0.psm != 0)
    {
        return None;
    }
    Some((end, a.x, a.y))
}

fn depth_alpha_test(dc: &DrawCallRecord) -> bool {
    let test = dc.test_1;
    test.ate && test.afail != 2 && test.atst != 1 && (test.atst != 5 || test.aref != 0)
}

// In PSMCT16, shifting a sprite right by eight pixels aliases RG onto BA.
// A 0x3fff frame mask packs to 0x00ff in 16-bit mode, copying only G to A.
// Fold this shuffle into the subsequent PSMT8H lookup on the 32-bit image.
fn green_alpha_lookup(dc: &DrawCallRecord, prior: &[DrawCallRecord]) -> bool {
    let a = dc.alpha_1;
    if dc.prim != PrimKind::Sprite
        || dc.fb_mask != 0xff00_0000
        || !dc.alpha_blend
        || (a.a, a.b, a.c) != (1, 2, 0)
        || !matches!(a.d, 1 | 2)
        || !dc.tex0.tcc
        || dc.tex0.tfx > 1
    {
        return false;
    }
    let base = dc.tex0.tbp0_bytes;
    prior
        .iter()
        .rev()
        .find(|p| p.fb_base_bytes == base)
        .is_some_and(|p| {
            p.prim == PrimKind::Sprite
                && p.fb_psm == 2
                && p.fb_mask == 0x3fff
                && p.textured
                && p.tex0.psm == 2
                && p.tex0.tbp0_bytes == base
                && p.fb_width == dc.tex0.tbw_px
                && p.tex0.tfx == 1
                && !p.alpha_blend
                && (p.vertices[0].fx - p.vertices[0].u * p.tex0.width as f32).round() == 8.0
        })
}

#[derive(Debug, Clone, Copy)]
struct PendingTexUpload {
    slot_idx: usize,
    buf_offset: u64,
    width: u32,
    height: u32,
}

/// Linux DRM FourCC for `R8G8B8A8` (`DRM_FORMAT_ABGR8888`, `'A','B','2','4'`).
pub const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");
/// Linux DRM FourCC for `B8G8R8A8` (`DRM_FORMAT_ARGB8888`, `'A','R','2','4'`).
pub const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");

/// Hardware color attachment format for `VulkanGsRenderer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorTargetFormat {
    /// Standard `VK_FORMAT_R8G8B8A8_UNORM`.
    Rgba8888,
    /// Native compositor/GPUI `VK_FORMAT_B8G8R8A8_UNORM` (zero CPU channel swizzle).
    Bgra8888,
}

impl ColorTargetFormat {
    const fn vk_format(self) -> vk::Format {
        match self {
            Self::Rgba8888 => vk::Format::R8G8B8A8_UNORM,
            Self::Bgra8888 => vk::Format::B8G8R8A8_UNORM,
        }
    }

    #[cfg(unix)]
    const fn drm_fourcc(self) -> u32 {
        match self {
            Self::Rgba8888 => DRM_FORMAT_ABGR8888,
            Self::Bgra8888 => DRM_FORMAT_ARGB8888,
        }
    }
}

/// Exported zero-copy Linux DMA-BUF descriptor backed directly by Vulkan GPU VRAM.
#[cfg(unix)]
#[derive(Debug)]
pub struct DmabufExport {
    pub fd: OwnedFd,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub size_bytes: u64,
    pub drm_fourcc: u32,
}

/// Interleaved GPU vertex consumed by `gs_prim.vert.spv`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuVertex {
    pos_ndc: [f32; 3],
    rgba: [u8; 4],
    stq: [f32; 3],
    fog_and_tex: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<GpuVertex>() == 32);

impl GpuVertex {
    #[inline]
    fn fog_and_tex(fog: u8, tex_mode: u8, fog_enabled: bool) -> [u8; 4] {
        [if fog_enabled { fog } else { 255 }, tex_mode, 0, 0]
    }
}

/// Only the prefix written during this frame may be read for feedback bounds.
struct FrameVertices<'a> {
    slots: &'a mut [MaybeUninit<GpuVertex>],
    len: usize,
}

impl FrameVertices<'_> {
    #[inline]
    fn push(&mut self, vertex: GpuVertex) {
        self.slots[self.len].write(vertex);
        self.len += 1;
    }

    fn since(&self, start: usize) -> &[GpuVertex] {
        // SAFETY: push and emit_fast_verts_batch advance len only after writing
        // every field. The host owns the frame slot until submission.
        unsafe { self.slots[start..self.len].assume_init_ref() }
    }
}

#[inline(always)]
fn fast_fmin(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn fast_fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline]
fn valid_triangle(x: [f32; 3], y: [f32; 3], z: [u32; 3], overlay: bool) -> bool {
    // Screen overlays can extend past the drawing area. Vulkan clips them
    // while preserving the interpolated UVs of the full primitive.
    let span = |[a, b, c]: [f32; 3]| fast_fmax(fast_fmax(a, b), c) - fast_fmin(fast_fmin(a, b), c);
    (overlay && z[0] == z[1] && z[1] == z[2]) || (span(x) <= 2048.0 && span(y) <= 2048.0)
}

#[inline]
fn visible_triangle([a, b, c]: &[Vertex; 3], overlay: bool) -> bool {
    valid_triangle(
        [a.fx, b.fx, c.fx],
        [a.fy, b.fy, c.fy],
        [a.z, b.z, c.z],
        overlay,
    )
}

// GS depth increases towards the camera. Keep that order in D32_SFLOAT.
// A single power-of-two scale preserves every 24-bit value, including the
// distant geometry that collapsed when clamping 1 - z to 0.9999.
#[inline]
fn gs_depth(z: u32) -> f32 {
    z as f32 * (1.0 / 4_294_967_296.0)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_fast_verts_batch(
    vbuf_local: &mut FrameVertices<'_>,
    fvs: &[FastVert],
    prim: PrimKind,
    inv_w2: f32,
    inv_h2: f32,
    uv_sx: f32,
    uv_sy: f32,
    z_active: bool,
    painter_z: f32,
    tex_mode: u8,
    gouraud: bool,
    fog_enable: bool,
    overlay: bool,
) {
    #[inline(always)]
    fn emit_fv(
        fv: FastVert,
        inv_w2: f32,
        inv_h2: f32,
        uv_sx: f32,
        uv_sy: f32,
        z_active: bool,
        painter_z: f32,
        tex_mode: u8,
        fog_enable: bool,
    ) -> GpuVertex {
        let z = if z_active { gs_depth(fv.z) } else { painter_z };
        let stq2 = if fv.q.is_finite() && fv.q.abs() > 1e-7 {
            fv.q
        } else {
            1.0
        };
        GpuVertex {
            pos_ndc: [fv.fx * inv_w2 - 1.0, fv.fy * inv_h2 - 1.0, z],
            rgba: fv.rgba,
            stq: [fv.s * uv_sx, fv.t * uv_sy, stq2],
            fog_and_tex: GpuVertex::fog_and_tex(fv.fog, tex_mode, fog_enable),
        }
    }

    // Expand each strip/fan vertex only once. Reserve complete triangles so a
    // full frame never leaves a partial primitive in the Vulkan vertex buffer.
    let start = vbuf_local.len;
    let limit = (MAX_GPU_VERTICES - 3).saturating_sub(start) / 3;
    let triangles = match prim {
        PrimKind::Triangle => fvs.len() / 3,
        PrimKind::TriStrip | PrimKind::TriFan => fvs.len().saturating_sub(2),
        _ => return,
    }
    .min(limit);
    if triangles == 0 {
        return;
    }
    let (dst, _) = vbuf_local.slots[start..start + triangles * 3].as_chunks_mut::<3>();
    let mut written = 0;
    let convert = |v| {
        emit_fv(
            v, inv_w2, inv_h2, uv_sx, uv_sy, z_active, painter_z, tex_mode, fog_enable,
        )
    };
    let visible = |a: &FastVert, b: &FastVert, c: &FastVert| {
        c.kick != 0
            && valid_triangle(
                [a.fx, b.fx, c.fx],
                [a.fy, b.fy, c.fy],
                [a.z, b.z, c.z],
                overlay,
            )
    };
    let mut emit = |mut a: GpuVertex, mut b: GpuVertex, c: GpuVertex| {
        if !gouraud {
            a.rgba = c.rgba;
            b.rgba = c.rgba;
        }
        let out = &mut dst[written];
        out[0].write(a);
        out[1].write(b);
        out[2].write(c);
        written += 1;
        written == triangles
    };
    if prim == PrimKind::Triangle {
        for &[a, b, c] in fvs.as_chunks::<3>().0 {
            if visible(&a, &b, &c) && emit(convert(a), convert(b), convert(c)) {
                break;
            }
        }
    } else {
        let mut a = &fvs[0];
        let mut b = &fvs[1];
        let mut ga = convert(*a);
        let mut gb = convert(*b);
        for c in &fvs[2..] {
            let gc = convert(*c);
            if visible(a, b, c) && emit(ga, gb, gc) {
                break;
            }
            // ADC suppresses the kick but still advances the vertex queue.
            if prim == PrimKind::TriStrip {
                a = b;
                ga = gb;
            }
            b = c;
            gb = gc;
        }
    }
    vbuf_local.len = start + written * 3;
}

enum BatchOp {
    Draw {
        scissor: vk::Rect2D,
        tex: TexBinding,
        sampler_idx: usize,
        pipe_idx: usize,
        fix_alpha_bits: u32,
        push_words: [u32; 12],
        first_vertex: u32,
        vertex_count: u32,
    },
    ClearDepth {
        rect: vk::Rect2D,
        depth: f32,
    },
}

struct PassChunk {
    target: RenderTarget,
    snapshot_main_fb: bool,
    /// Normalized `[u0, v0, u1, v1]` union of the feedback texels sampled from this
    /// chunk's snapshot (`None` = nothing sampled yet). `snap_full` forces a full copy.
    snap_rect: Option<[f32; 4]>,
    snap_full: bool,
    sampled_rtts: u16,
    op_start: usize,
    op_len: usize,
}

/// Shape of the displayed image, independent of the GS pixel grid.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum AspectRatio {
    #[default]
    Standard,
    Widescreen,
    /// The game itself is already configured to generate anamorphic 16:9.
    NativeWidescreen,
}

impl AspectRatio {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "4:3" => Some(Self::Standard),
            "16:9" => Some(Self::Widescreen),
            "16:9 nativo" | "16:9-native" => Some(Self::NativeWidescreen),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "4:3",
            Self::Widescreen => "16:9",
            Self::NativeWidescreen => "16:9 nativo",
        }
    }
}

/// Configuration for internal 3D resolution scaling and optional FSR.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpscaleConfig {
    /// Internal GS 3D rasterization scale multiplier (`1..=4`, default `1`).
    pub internal_scale: u32,
    /// Smooth magnified opaque 3D textures when the internal resolution exceeds 1×.
    pub smooth_3d_textures: bool,
    /// Optional explicit output resolution `(width, height)` (e.g. `Some((1920, 1080))`).
    /// Without a target, FSR enlarges by up to 1.5×. Off preserves internal resolution.
    pub output_resolution: Option<(u32, u32)>,
    /// An explicit display ratio overrides the shape implied by --output-res.
    pub aspect_ratio: Option<AspectRatio>,
    /// Requested upscaler. The actual provider is reported in the renderer statistics.
    pub fsr: FsrMode,
    /// FSR RCAS sharpening strength (`0.0..=1.0`, default `0.8`).
    pub fsr_sharpness: f32,
}

impl Default for UpscaleConfig {
    fn default() -> Self {
        Self {
            internal_scale: 1,
            smooth_3d_textures: false,
            output_resolution: None,
            aspect_ratio: None,
            fsr: FsrMode::Off,
            fsr_sharpness: 0.8,
        }
    }
}

impl UpscaleConfig {
    pub fn display_ratio(&self) -> (u32, u32) {
        match self.aspect_ratio {
            Some(AspectRatio::Standard) => (4, 3),
            Some(AspectRatio::Widescreen | AspectRatio::NativeWidescreen) => (16, 9),
            None => self
                .output_resolution
                .filter(|&(w, h)| w > 0 && h > 0)
                .unwrap_or((4, 3)),
        }
    }
}

struct FsrPassTarget {
    width: u32,
    height: u32,
    out_image: vk::Image,
    out_mem: vk::DeviceMemory,
    out_view: vk::ImageView,
    out_fb: vk::Framebuffer,
    alloc_bytes: u64,
}

/// Target Vulkan GPU selection preference.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum GpuPreference {
    /// Automatic selection (prefers Discrete GPU > Integrated GPU > Virtual > CPU).
    #[default]
    Auto,
    /// Prefer an integrated GPU (e.g. Intel UHD Graphics 770 / AMD Radeon iGPU).
    Integrated,
    /// Prefer a discrete GPU (e.g. NVIDIA GeForce RTX 5060 Ti).
    Discrete,
    /// Match a specific GPU by case-insensitive substring of its Vulkan `deviceName`.
    Match(String),
}

impl GpuPreference {
    /// Parses `"auto"`, `"igpu"`/`"integrated"`, `"dgpu"`/`"discrete"`, or a name substring.
    pub fn parse(s: &str) -> Self {
        let t = s.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("auto") {
            Self::Auto
        } else if t.eq_ignore_ascii_case("igpu") || t.eq_ignore_ascii_case("integrated") {
            Self::Integrated
        } else if t.eq_ignore_ascii_case("dgpu") || t.eq_ignore_ascii_case("discrete") {
            Self::Discrete
        } else {
            Self::Match(t.to_string())
        }
    }

    /// Reads `PS2_GPU` environment variable (`auto|igpu|dgpu|<substr>`), defaulting to `Auto`.
    pub fn from_env() -> Self {
        std::env::var("PS2_GPU")
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }
}

/// Runtime metrics from the native Vulkan (`ash`) Hardware GS renderer.
#[derive(Debug, Clone)]
pub struct VulkanRendererStats {
    pub device_name: String,
    pub device_kind: String,
    pub vendor_id: u32,
    pub vram_total_mib: u64,
    pub width: u32,
    pub height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub internal_scale: u32,
    pub fsr: FsrMode,
    pub native_bgra: bool,
    pub dmabuf_capable: bool,
    pub frames_submitted: u64,
    pub gpu_triangles_drawn: u64,
    pub texture_uploads: u64,
    pub texture_cache_hits: u64,
    pub cached_textures: u32,
    pub frame_unique_textures: u32,
    /// Captured draws kept for shared depth after dropping their color targets.
    pub frame_depth_only_draws: u32,
    pub last_submit_us: u64,
    pub last_prep_us: u64,
    /// Time the last frame blocked on GPU fences. With two frames in flight this is the
    /// stall left after overlapping CPU work, not the GPU execution time.
    pub last_gpu_us: u64,
    pub vram_bytes_allocated: u64,
}

/// Native Vulkan (`ash`) Hardware GS Renderer backed by real GPU graphics pipelines,
/// Z-buffer, hardware alpha/additive blending, LRU multi-texture VRAM cache,
/// hardware filter/wrap samplers, and optional DMA-BUF export.
pub struct VulkanGsRenderer {
    #[cfg(target_os = "linux")]
    presenter: Option<present::Presenter>,
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    temporal_supported: bool,
    temporal: Option<temporal::Temporal>,
    requested: FsrMode,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    /// Current frame-slot aliases of `frames[frame_slot]` (command buffer, fence, vertex and
    /// texture staging buffers). Two slots let the CPU build frame N+1 while the GPU runs N.
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    frames: [FrameSlot; FRAMES_IN_FLIGHT],
    frame_slot: usize,
    /// Microseconds the current frame spent blocked on GPU fences.
    frame_wait_us: u64,

    // Color & Depth attachments + optional DMA-BUF zero-copy exporter
    mem_props: vk::PhysicalDeviceMemoryProperties,
    color_format: ColorTargetFormat,
    color_alloc_size: u64,
    #[cfg(unix)]
    ext_mem_fd: Option<ash::khr::external_memory_fd::Device>,
    image: vk::Image,
    image_mem: vk::DeviceMemory,
    image_view: vk::ImageView,
    depth_image: vk::Image,
    depth_mem: vk::DeviceMemory,
    depth_view: vk::ImageView,
    depth_set: vk::DescriptorSet,

    // Multi-texture LRU GPU cache of exact-size VkImages.
    tex_slots: Vec<TexSlot>,
    rtt_slots: Vec<GpuRttSlot>,
    feedback: FeedbackImage,
    tex_hash_map: HashMap<u64, usize>,
    tex_samplers: [vk::Sampler; SAMPLER_VARIANTS],
    sampler_sets: [vk::DescriptorSet; SAMPLER_VARIANTS],
    tex_staging_buf: vk::Buffer,
    tex_staging_mapped: *mut u8,
    tex_decode_scratch: Vec<u8>,
    // Aliases must still match the resident content after slot reuse.
    frame_tex_map: HashMap<FrameTexKey, (usize, u64)>,
    call_slot_scratch: Vec<TexBinding>,
    draw_targets_scratch: Vec<RenderTarget>,
    filtered_indices_scratch: Vec<u32>,
    main_indices_scratch: Vec<u32>,
    main_targets_scratch: Vec<RenderTarget>,
    leaf_buckets_scratch: [Vec<u32>; MAX_RTT_SLOTS],
    comp_buckets_scratch: [Vec<u32>; MAX_RTT_SLOTS],
    pass_chunks_scratch: Vec<PassChunk>,
    batch_ops_scratch: Vec<BatchOp>,
    pending_uploads_scratch: Vec<PendingTexUpload>,
    last_synced_uploads: u64,
    frame_counter: u64,

    // Descriptors & Graphics Pipelines
    desc_set_layouts: [vk::DescriptorSetLayout; 2],
    desc_pool: vk::DescriptorPool,
    render_pass: vk::RenderPass,
    render_pass_load: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    pipeline_layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; PIPELINE_VARIANTS],

    // Internal resolution scaling and post-processing
    upscale: UpscaleConfig,
    gs_width: u32,
    gs_height: u32,
    fsr_render_pass: vk::RenderPass,
    fsr_pipeline_layout: vk::PipelineLayout,
    fsr_easu_pipeline: vk::Pipeline,
    fsr_rcas_pipeline: vk::Pipeline,
    fsr_src_ds: vk::DescriptorSet,
    fsr_targets: Option<FsrPassTarget>,

    // Persistently mapped Vertex & Readback/Staging buffers
    vbuf: vk::Buffer,
    vbuf_mapped: *mut GpuVertex,

    staging_buf: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_mapped: *mut u8,
    staging_size: usize,
    /// Second readback buffer so frame slot 1 can copy its output while slot 0's copy is
    /// still unread (`render_scene_pipelined`). Same size as `staging_buf`.
    staging2_buf: vk::Buffer,
    staging2_mem: vk::DeviceMemory,
    staging2_mapped: *mut u8,
    /// Set by `render_scene_pipelined`: record the readback without waiting for it.
    async_readback: bool,

    pub stats: VulkanRendererStats,
}

// SAFETY: `VulkanGsRenderer` exclusively owns all Vulkan handles and persistent `vkMapMemory`
// host pointers (`vbuf_mapped`, `staging_mapped`, `tex_staging_mapped`) with no shared interior
// mutability; moving ownership to a dedicated MTGS worker thread is sound.
unsafe impl Send for VulkanGsRenderer {}

impl VulkanGsRenderer {
    /// Initializes a native Vulkan device with standard `R8G8B8A8_UNORM` output.
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        Self::new_with_format(width, height, ColorTargetFormat::Rgba8888)
    }

    /// Initializes a native Vulkan device with zero-swizzle `B8G8R8A8_UNORM` output
    /// matching GPUI / Wayland / X11 compositor pixel layout directly on the GPU.
    pub fn new_bgra(width: u32, height: u32) -> Result<Self, String> {
        Self::new_with_format(width, height, ColorTargetFormat::Bgra8888)
    }

    /// Initializes a native Vulkan device, textured + alpha-blended graphics pipeline
    /// (`gs_prim.vert/frag.spv`), `D32_SFLOAT` Z-buffer, texture sampler/descriptor set,
    /// optional Linux DMA-BUF zero-copy exportable color target, and persistently mapped buffers.
    pub fn new_with_format(
        width: u32,
        height: u32,
        color_format: ColorTargetFormat,
    ) -> Result<Self, String> {
        Self::new_with_gpu(width, height, color_format, GpuPreference::from_env())
    }

    /// Initializes a native Vulkan renderer explicitly targeting `gpu_pref` (`Auto`, `Integrated`,
    /// `Discrete`, or a substring match against `VkPhysicalDeviceProperties::deviceName`).
    pub fn new_with_gpu(
        width: u32,
        height: u32,
        color_format: ColorTargetFormat,
        gpu_pref: GpuPreference,
    ) -> Result<Self, String> {
        Self::initialize(
            width,
            height,
            color_format,
            gpu_pref,
            #[cfg(target_os = "linux")]
            None,
        )
    }

    #[cfg(target_os = "linux")]
    pub fn new_wayland(
        width: u32,
        height: u32,
        gpu_pref: GpuPreference,
        target: WaylandTarget,
    ) -> Result<Self, String> {
        Self::initialize(
            width,
            height,
            ColorTargetFormat::Bgra8888,
            gpu_pref,
            Some(target),
        )
    }

    pub fn presents_directly(&self) -> bool {
        #[cfg(target_os = "linux")]
        return self.presenter.is_some();
        #[cfg(not(target_os = "linux"))]
        false
    }

    fn initialize(
        width: u32,
        height: u32,
        color_format: ColorTargetFormat,
        gpu_pref: GpuPreference,
        #[cfg(target_os = "linux")] target: Option<WaylandTarget>,
    ) -> Result<Self, String> {
        let _init_guard = VK_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let width = width.max(64);
        let height = height.max(64);
        let frame_bytes = (width as usize) * (height as usize) * 4;
        let vbuf_bytes = MAX_GPU_VERTICES * std::mem::size_of::<GpuVertex>();
        let vk_color_fmt = color_format.vk_format();

        // SAFETY: Loads `libvulkan.so.1`; kept alive in `self._entry` until `Drop`.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan load: {e}"))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"ps2-gs-vulkan")
            .engine_name(c"pcsx2-rs")
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        #[cfg(target_os = "linux")]
        let surface_exts = [
            ash::khr::surface::NAME.as_ptr(),
            ash::khr::wayland_surface::NAME.as_ptr(),
        ];
        #[cfg(target_os = "linux")]
        let inst_info = if target.is_some() {
            inst_info.enabled_extension_names(&surface_exts)
        } else {
            inst_info
        };

        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|e| format!("vkCreateInstance: {e}"))?;
        let phys_list = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
        let (phys, device_name, device_kind, vendor_id, vram_total_mib, queue_family_index) =
            select_physical_device(&instance, &phys_list, &gpu_pref).ok_or_else(|| {
                unsafe { instance.destroy_instance(None) };
                "no Vulkan device with graphics+transfer queue found".to_string()
            })?;

        // Probe Linux DMA-BUF external memory extensions (`VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`)
        let dmabuf_capable = {
            #[cfg(unix)]
            {
                device_supports_dmabuf(&instance, phys)
            }
            #[cfg(not(unix))]
            {
                false
            }
        };
        #[cfg(unix)]
        let mut enabled_exts: Vec<*const std::ffi::c_char> = Vec::new();
        #[cfg(not(unix))]
        let enabled_exts = [];
        #[cfg(target_os = "linux")]
        if target.is_some() {
            enabled_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        #[cfg(unix)]
        if dmabuf_capable {
            enabled_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            enabled_exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }

        let phys_features = unsafe { instance.get_physical_device_features(phys) };
        let aniso_supported = phys_features.sampler_anisotropy != 0;
        let mut available = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let supports_12 = unsafe { instance.get_physical_device_properties(phys) }.api_version
            >= vk::API_VERSION_1_2;
        if supports_12 {
            unsafe {
                instance.get_physical_device_features2(
                    phys,
                    &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut available),
                )
            };
        }
        let queue_flags = unsafe { instance.get_physical_device_queue_family_properties(phys) }
            [queue_family_index as usize]
            .queue_flags;
        let temporal_supported = supports_12
            && queue_flags.contains(vk::QueueFlags::COMPUTE)
            && phys_features.shader_storage_image_extended_formats != 0
            && phys_features.shader_storage_image_write_without_format != 0;
        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(aniso_supported)
            .shader_storage_image_extended_formats(
                phys_features.shader_storage_image_extended_formats != 0,
            )
            .shader_storage_image_write_without_format(
                phys_features.shader_storage_image_write_without_format != 0,
            )
            .shader_storage_image_read_without_format(
                phys_features.shader_storage_image_read_without_format != 0,
            )
            .shader_image_gather_extended(phys_features.shader_image_gather_extended != 0)
            .shader_int16(phys_features.shader_int16 != 0);
        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];
        let mut dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&enabled_exts)
            .enabled_features(&enabled_features);
        if temporal_supported {
            dev_info = dev_info.push_next(&mut available);
        }
        let device = unsafe { instance.create_device(phys, &dev_info, None) }.map_err(|e| {
            unsafe { instance.destroy_instance(None) };
            format!("vkCreateDevice: {e}")
        })?;
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        #[cfg(unix)]
        let ext_mem_fd = if dmabuf_capable {
            Some(ash::khr::external_memory_fd::Device::new(
                &instance, &device,
            ))
        } else {
            None
        };

        // 1. Color (optionally DMA-BUF exportable) & Depth targets
        let (image, image_mem, color_bytes) = create_device_image(
            &device,
            &mem_props,
            width,
            height,
            vk_color_fmt,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            dmabuf_capable,
        )?;
        let image_view =
            create_image_view(&device, image, vk_color_fmt, vk::ImageAspectFlags::COLOR)?;
        let (depth_image, depth_mem, depth_bytes) = create_device_image(
            &device,
            &mem_props,
            width,
            height,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            false,
        )?;
        let depth_view = create_image_view(
            &device,
            depth_image,
            vk::Format::D32_SFLOAT,
            vk::ImageAspectFlags::DEPTH,
        )?;

        // 2. Multi-texture LRU pool, shared samplers, and 8 MiB staging ring
        let mut tex_samplers = [vk::Sampler::null(); SAMPLER_VARIANTS];
        for (idx, slot) in tex_samplers.iter_mut().enumerate() {
            let smooth_magnification = idx >= LINEAR_MAGNIFICATION && idx & 1 == 0;
            let anisotropic = aniso_supported && idx < LINEAR_MAGNIFICATION && idx & 1 != 0;
            let filter = if (idx & 1) != 0 {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            };
            let mode_u = if (idx & 2) != 0 {
                vk::SamplerAddressMode::REPEAT
            } else {
                vk::SamplerAddressMode::CLAMP_TO_EDGE
            };
            let mode_v = if (idx & 4) != 0 {
                vk::SamplerAddressMode::REPEAT
            } else {
                vk::SamplerAddressMode::CLAMP_TO_EDGE
            };
            let s_info = vk::SamplerCreateInfo::default()
                .mag_filter(if smooth_magnification {
                    vk::Filter::LINEAR
                } else {
                    filter
                })
                .min_filter(filter)
                // A positive LOD selects minification while still sampling mip level zero.
                .max_lod(if smooth_magnification { 0.25 } else { 0.0 })
                .address_mode_u(mode_u)
                .address_mode_v(mode_v)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .anisotropy_enable(anisotropic)
                .max_anisotropy(if anisotropic { 8.0 } else { 1.0 });
            *slot = unsafe { device.create_sampler(&s_info, None) }
                .map_err(|e| format!("vkCreateSampler({idx}): {e}"))?;
        }
        let (tex_staging_buf, tex_staging_mem, tex_staging_mapped, tex_stg_bytes) =
            create_host_buffer(
                &device,
                &mem_props,
                TEX_STAGING_BYTES,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;
        let (tex_staging_buf2, tex_staging_mem2, tex_staging_mapped2, tex_stg_bytes2) =
            create_host_buffer(
                &device,
                &mem_props,
                TEX_STAGING_BYTES,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                false,
            )?;

        let create_layout = |descriptor_type| {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(descriptor_type)
                .descriptor_count(1)
                .stage_flags(GS_STAGES)];
            unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
            .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))
        };
        let layouts = [
            create_layout(vk::DescriptorType::SAMPLED_IMAGE)?,
            create_layout(vk::DescriptorType::SAMPLER)?,
        ];
        // One set per texture, RTT, feedback image, or upscaler source.
        let image_count = MAX_TEX_SLOTS + SPARE_IMAGES + MAX_RTT_SLOTS + 3;
        let total_desc_sets = image_count + SAMPLER_VARIANTS;
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: image_count as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: SAMPLER_VARIANTS as u32,
            },
        ];
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_desc_sets as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;
        let mut alloc_layouts = vec![layouts[0]; total_desc_sets];
        alloc_layouts[image_count..].fill(layouts[1]);
        let all_desc_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&alloc_layouts),
            )
        }
        .map_err(|e| format!("vkAllocateDescriptorSets: {e}"))?;

        let (image_sets, shared_sampler_sets) = all_desc_sets.split_at(image_count);
        let mut sampler_sets = [vk::DescriptorSet::null(); SAMPLER_VARIANTS];
        sampler_sets.copy_from_slice(shared_sampler_sets);
        for (&set, &sampler) in sampler_sets.iter().zip(&tex_samplers) {
            write_descriptor(
                &device,
                set,
                vk::DescriptorType::SAMPLER,
                vk::DescriptorImageInfo::default().sampler(sampler),
            );
        }
        let (texture_sets, target_sets) = image_sets.split_at(MAX_TEX_SLOTS + SPARE_IMAGES);
        let tex_slots = texture_sets
            .iter()
            .map(|&image_set| TexSlot {
                hash: None,
                last_used_frame: 0,
                gpu: None,
                image_set,
            })
            .collect();
        let rtt_slots = target_sets[..MAX_RTT_SLOTS]
            .iter()
            .map(|&image_set| GpuRttSlot {
                fb_base_bytes: None,
                fb_psm: 0,
                last_used_frame: 0,
                gpu: None,
                image_set,
            })
            .collect();
        let feedback_image_set = target_sets[MAX_RTT_SLOTS];
        let (fb_copy_img, fb_copy_mem, fb_copy_bytes) = create_device_image(
            &device,
            &mem_props,
            width,
            height,
            vk_color_fmt,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            false,
        )?;
        let fb_copy_view = create_image_view(
            &device,
            fb_copy_img,
            vk_color_fmt,
            vk::ImageAspectFlags::COLOR,
        )?;
        bind_sampled_image(&device, fb_copy_view, feedback_image_set);
        let feedback = FeedbackImage {
            image: fb_copy_img,
            mem: fb_copy_mem,
            view: fb_copy_view,
            alloc_bytes: fb_copy_bytes,
            image_set: feedback_image_set,
            ready: false,
        };
        let fsr_src_ds = target_sets[MAX_RTT_SLOTS + 1];
        let depth_set = target_sets[MAX_RTT_SLOTS + 2];
        bind_sampled_image(&device, depth_view, depth_set);
        bind_sampled_image(&device, image_view, fsr_src_ds);

        // 3. RenderPasses (CLEAR for initial pass, LOAD for resumed/persistent passes) + Framebuffer
        let attachments = [
            vk::AttachmentDescription::default()
                .format(vk_color_fmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let load_attachments = [
            vk::AttachmentDescription::default()
                .format(vk_color_fmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let dep = [vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            )
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            )];
        let render_pass = unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpass)
                    .dependencies(&dep),
                None,
            )
        }
        .map_err(|e| format!("vkCreateRenderPass: {e}"))?;
        let render_pass_load = unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&load_attachments)
                    .subpasses(&subpass)
                    .dependencies(&dep),
                None,
            )
        }
        .map_err(|e| format!("vkCreateRenderPass(load): {e}"))?;

        let fb_views = [image_view, depth_view];
        let framebuffer = unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&fb_views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )
        }
        .map_err(|e| format!("vkCreateFramebuffer: {e}"))?;

        // 4. Graphics Pipeline (textured + Gouraud + hardware alpha blending + Z-buffer)
        let vert_mod = create_shader_module(&device, VERT_SPV)?;
        let clut_vert_mod = create_shader_module(&device, CLUT_VERT_SPV)?;
        let frag_mod = create_shader_module(&device, FRAG_SPV)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_mod)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(c"main"),
        ];

        let binding_desc = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<GpuVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attr_desc = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(std::mem::offset_of!(GpuVertex, pos_ndc) as u32),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R8G8B8A8_UINT)
                .offset(std::mem::offset_of!(GpuVertex, rgba) as u32),
            vk::VertexInputAttributeDescription::default()
                .location(2)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(std::mem::offset_of!(GpuVertex, stq) as u32),
            vk::VertexInputAttributeDescription::default()
                .location(3)
                .binding(0)
                .format(vk::Format::R8G8B8A8_UINT)
                .offset(std::mem::offset_of!(GpuVertex, fog_and_tex) as u32),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding_desc)
            .vertex_attribute_descriptions(&attr_desc);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        }];
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewport)
            .scissors(&scissor);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_states = DEPTH_MODES.map(|(compare, write)| {
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(write || compare != vk::CompareOp::ALWAYS)
                .depth_write_enable(write)
                .depth_compare_op(compare)
        });
        // Full PS2 GS hardware blend + destination-alpha (`Ad`) pipeline variants.
        // PS2 GS ALPHA_1 only blends RGB; framebuffer alpha receives `src.a` directly unless
        // masked by `FRAME.FBMSK` upper byte (`0xFF00_0000`). A final 1-triangle alpha=1.0
        // pass guarantees opaque scanout for Wayland/GPUI compositors and DMA-BUF export.
        let rgb_mask =
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B;
        let rgba_mask = rgb_mask | vk::ColorComponentFlags::A;
        let a_mask = vk::ColorComponentFlags::A;
        let blend_atts = [
            // 0: Opaque RGBA (ABE=0, alpha unmasked)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgba_mask)
                .blend_enable(false)],
            // 1: Opaque RGB-only (ABE=0, FBMSK masks alpha -> preserves DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(false)],
            // 2: SrcAlpha Mix RGBA (Cs*As + Cd*(1-As), writes src.a to DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgba_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 3: SrcAlpha Mix RGB-only (preserves DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 4: SrcAlpha Additive (Cs*As + Cd, writes src.a to DST_ALPHA for HUD mask passes!)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgba_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 5: SrcAlpha Reverse-Subtract (Cd - Cs*As, RGB-only) for ALPHA_1 (a=2, b=0, d=1)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::REVERSE_SUBTRACT)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 6: DstAlpha Additive (Cs*Ad + Cd, RGB-only) for ALPHA_1 (a=0, b=2, c=1, d=1) reflections
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::DST_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 7: DstAlpha Mix (Cs*Ad + Cd*(1-Ad), RGB-only) for ALPHA_1 (a=0, b=1, c=1, d=1) circular masks
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::DST_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 8: DstAlpha InvMix (Cs*(1-Ad) + Cd*Ad, RGB-only) for ALPHA_1 (a=1, b=0, c=1, d=0)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::DST_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 9: Multiplicative SrcAlpha (Cd*As, RGB-only) for ALPHA_1 (a=1, b=2, c=0|2, d=2)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ZERO)
                .dst_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 10: Multiplicative InvSrcAlpha (Cd*(1-As), RGB-only) for ALPHA_1 (a=2, b=1, c=0|2, d=1)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ZERO)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 11: Alpha-only write (FBMSK=0x00FFFFFF stencil/mask passes & final scanout opaque pass)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(a_mask)
                .blend_enable(false)],
            // 12: Fix Mix RGBA (Cs*FIX + Cd*(1-FIX), writes src.a to DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgba_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 13: Fix Mix RGB-only (Cs*FIX + Cd*(1-FIX), preserves DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 14: Fix Additive RGBA (Cs*FIX + Cd, writes src.a to DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgba_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 15: Fix Additive RGB-only (Cs*FIX + Cd, preserves DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 16: Fix Reverse-Subtract (Cd - Cs*FIX, RGB-only)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::REVERSE_SUBTRACT)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 17: Fix Multiplicative (Cd*FIX, RGB-only)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ZERO)
                .dst_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 18: Fix Inv-Multiplicative (Cd*(1-FIX), RGB-only)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ZERO)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 19: SrcAlpha Additive RGB-only (Cs*As + Cd, preserves DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 20: Fix Reverse-Subtract RGBA ((Cd - Cs)*FIX, writes src.a to DST_ALPHA) for ALPHA_1 (a=1, b=0, c=2, d=2)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgba_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .color_blend_op(vk::BlendOp::REVERSE_SUBTRACT)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 21: Fix Reverse-Subtract RGB-only ((Cd - Cs)*FIX, preserves DST_ALPHA)
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::CONSTANT_ALPHA)
                .color_blend_op(vk::BlendOp::REVERSE_SUBTRACT)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
            // 22: Cd + Cd*As. The shader replicates As into source RGB.
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgb_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::DST_COLOR)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)],
            // 23: Cs*Ad + Cd with an unmasked alpha channel.
            [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(rgba_mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::DST_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)],
        ];
        let color_blend_states: [vk::PipelineColorBlendStateCreateInfo<'_>; BLEND_VARIANTS] =
            std::array::from_fn(|i| {
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts[i])
            });

        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
        ];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let push_ranges = [vk::PushConstantRange {
            stage_flags: GS_STAGES,
            offset: 0,
            size: 48,
        }];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[layouts[0], layouts[1], layouts[0]])
                    .push_constant_ranges(&push_ranges),
                None,
            )
        }
        .map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;

        let no_color_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::empty())];
        let no_color = vk::PipelineColorBlendStateCreateInfo::default().attachments(&no_color_att);
        let depth_only_states = [
            vk::CompareOp::ALWAYS,
            vk::CompareOp::GREATER_OR_EQUAL,
            vk::CompareOp::GREATER,
        ]
        .map(|compare| {
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(compare)
        });
        let clut_stages = [stages[0].module(clut_vert_mod), stages[1]];
        let mut pipe_infos: Vec<_> = depth_states
            .iter()
            .flat_map(|depth| color_blend_states.iter().map(move |blend| (depth, blend)))
            .chain(depth_only_states.iter().map(|depth| (depth, &no_color)))
            .map(|(depth, blend)| {
                vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&input_assembly)
                    .viewport_state(&viewport_state)
                    .rasterization_state(&rasterizer)
                    .multisample_state(&multisampling)
                    .depth_stencil_state(depth)
                    .color_blend_state(blend)
                    .dynamic_state(&dynamic_state)
                    .layout(pipeline_layout)
                    .render_pass(render_pass)
                    .subpass(0)
            })
            .collect();

        // Read-only GEQUAL depth, additive source alpha. Keep the ordinary
        // shaders free of any extra texture access or dynamic branching.
        pipe_infos.push(pipe_infos[BLEND_VARIANTS + 4].stages(&clut_stages));
        let created_pipes = unsafe {
            device
                .create_graphics_pipelines(vk::PipelineCache::null(), &pipe_infos, None)
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))?
        };
        let mut pipelines = [vk::Pipeline::null(); PIPELINE_VARIANTS];
        pipelines.copy_from_slice(&created_pipes);
        unsafe {
            device.destroy_shader_module(vert_mod, None);
            device.destroy_shader_module(clut_vert_mod, None);
            device.destroy_shader_module(frag_mod, None);
        }

        // 4b. AMD FidelityFX Super Resolution 1.0 (EASU + RCAS) RenderPass & Pipelines
        let fsr_att = [vk::AttachmentDescription::default()
            .format(vk_color_fmt)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let fsr_color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let fsr_subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&fsr_color_ref)];
        let fsr_dep = [vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER,
            )
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)];
        let fsr_render_pass = unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&fsr_att)
                    .subpasses(&fsr_subpass)
                    .dependencies(&fsr_dep),
                None,
            )
        }
        .map_err(|e| format!("vkCreateRenderPass(fsr): {e}"))?;
        let fsr_push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 32,
        }];
        let fsr_pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&fsr_push_ranges),
                None,
            )
        }
        .map_err(|e| format!("vkCreatePipelineLayout(fsr): {e}"))?;
        let fsr_vert_mod = create_shader_module(&device, FSR_QUAD_VERT_SPV)?;
        let fsr_easu_mod = create_shader_module(&device, FSR_EASU_FRAG_SPV)?;
        let fsr_rcas_mod = create_shader_module(&device, FSR_RCAS_FRAG_SPV)?;
        let fsr_easu_stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(fsr_vert_mod)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fsr_easu_mod)
                .name(c"main"),
        ];
        let fsr_rcas_stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(fsr_vert_mod)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fsr_rcas_mod)
                .name(c"main"),
        ];
        let fsr_empty_vi = vk::PipelineVertexInputStateCreateInfo::default();
        let fsr_dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let fsr_dyn = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&fsr_dyn_states);
        let fsr_blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(rgba_mask)
            .blend_enable(false)];
        let fsr_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&fsr_blend_att);
        let fsr_pipe_infos = [
            vk::GraphicsPipelineCreateInfo::default()
                .stages(&fsr_easu_stages)
                .vertex_input_state(&fsr_empty_vi)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling)
                .color_blend_state(&fsr_blend)
                .dynamic_state(&fsr_dyn)
                .layout(fsr_pipeline_layout)
                .render_pass(fsr_render_pass)
                .subpass(0),
            vk::GraphicsPipelineCreateInfo::default()
                .stages(&fsr_rcas_stages)
                .vertex_input_state(&fsr_empty_vi)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling)
                .color_blend_state(&fsr_blend)
                .dynamic_state(&fsr_dyn)
                .layout(fsr_pipeline_layout)
                .render_pass(fsr_render_pass)
                .subpass(0),
        ];
        let fsr_pipes = unsafe {
            device
                .create_graphics_pipelines(vk::PipelineCache::null(), &fsr_pipe_infos, None)
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines(fsr): {e}"))?
        };
        let fsr_easu_pipeline = fsr_pipes[0];
        let fsr_rcas_pipeline = fsr_pipes[1];
        unsafe {
            device.destroy_shader_module(fsr_vert_mod, None);
            device.destroy_shader_module(fsr_easu_mod, None);
            device.destroy_shader_module(fsr_rcas_mod, None);
        }

        // 5. Persistently mapped Vertex & Readback/Staging buffers
        let (vbuf, vbuf_mem, vbuf_ptr, vbuf_alloc_bytes) = create_host_buffer(
            &device,
            &mem_props,
            vbuf_bytes,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            true,
        )?;
        let (vbuf2, vbuf_mem2, vbuf_ptr2, vbuf_alloc_bytes2) = create_host_buffer(
            &device,
            &mem_props,
            vbuf_bytes,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            true,
        )?;
        let (staging_buf, staging_mem, staging_mapped, staging_alloc_bytes) = create_host_buffer(
            &device,
            &mem_props,
            frame_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;
        let (staging2_buf, staging2_mem, staging2_mapped, _) = create_host_buffer(
            &device,
            &mem_props,
            frame_bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;

        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| format!("vkCreateCommandPool: {e}"))?;
        let cmd_buf = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(FRAMES_IN_FLIGHT as u32),
            )
        }
        .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?;
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("vkCreateFence: {e}"))?;
        let fence2 = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("vkCreateFence: {e}"))?;
        let frames = [
            FrameSlot {
                cmd_buf: cmd_buf[0],
                fence,
                pending: false,
                readback_len: None,
                vbuf,
                vbuf_mem,
                vbuf_mapped: vbuf_ptr.cast::<GpuVertex>(),
                tex_staging_buf,
                tex_staging_mem,
                tex_staging_mapped,
            },
            FrameSlot {
                cmd_buf: cmd_buf[1],
                fence: fence2,
                pending: false,
                readback_len: None,
                vbuf: vbuf2,
                vbuf_mem: vbuf_mem2,
                vbuf_mapped: vbuf_ptr2.cast::<GpuVertex>(),
                tex_staging_buf: tex_staging_buf2,
                tex_staging_mem: tex_staging_mem2,
                tex_staging_mapped: tex_staging_mapped2,
            },
        ];
        let cmd_buf = cmd_buf[0];

        let mut renderer = Self {
            #[cfg(target_os = "linux")]
            presenter: None,
            _entry: entry,
            instance,
            physical: phys,
            temporal_supported,
            temporal: None,
            requested: FsrMode::Off,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
            frames,
            frame_slot: 0,
            frame_wait_us: 0,
            mem_props,
            color_format,
            color_alloc_size: color_bytes,
            #[cfg(unix)]
            ext_mem_fd,
            image,
            image_mem,
            image_view,
            depth_image,
            depth_mem,
            depth_view,
            depth_set,
            tex_slots,
            rtt_slots,
            feedback,
            tex_hash_map: HashMap::with_capacity(MAX_TEX_SLOTS),
            tex_samplers,
            sampler_sets,
            tex_staging_buf,
            tex_staging_mapped,
            tex_decode_scratch: Vec::with_capacity(256 * 256 * 4),
            frame_tex_map: HashMap::with_capacity(64),
            call_slot_scratch: Vec::with_capacity(1024),
            draw_targets_scratch: Vec::with_capacity(1024),
            filtered_indices_scratch: Vec::with_capacity(1024),
            main_indices_scratch: Vec::with_capacity(4096),
            main_targets_scratch: Vec::with_capacity(4096),
            leaf_buckets_scratch: std::array::from_fn(|_| Vec::new()),
            comp_buckets_scratch: std::array::from_fn(|_| Vec::new()),
            pass_chunks_scratch: Vec::with_capacity(64),
            batch_ops_scratch: Vec::with_capacity(4096),
            pending_uploads_scratch: Vec::with_capacity(32),
            last_synced_uploads: 0,
            frame_counter: 0,
            desc_set_layouts: layouts,
            desc_pool,
            render_pass,
            render_pass_load,
            framebuffer,
            pipeline_layout,
            pipelines,
            upscale: UpscaleConfig::default(),
            gs_width: width,
            gs_height: height,
            fsr_render_pass,
            fsr_pipeline_layout,
            fsr_easu_pipeline,
            fsr_rcas_pipeline,
            fsr_src_ds,
            fsr_targets: None,
            vbuf,
            vbuf_mapped: vbuf_ptr.cast::<GpuVertex>(),
            staging_buf,
            staging_mem,
            staging_mapped,
            staging_size: frame_bytes,
            staging2_buf,
            staging2_mem,
            staging2_mapped,
            async_readback: false,
            stats: VulkanRendererStats {
                device_name,
                device_kind,
                vendor_id,
                vram_total_mib,
                width,
                height,
                output_width: width,
                output_height: height,
                internal_scale: 1,
                fsr: FsrMode::Off,
                native_bgra: color_format == ColorTargetFormat::Bgra8888,
                dmabuf_capable,
                frames_submitted: 0,
                gpu_triangles_drawn: 0,
                texture_uploads: 0,
                texture_cache_hits: 0,
                cached_textures: 0,
                frame_unique_textures: 0,
                frame_depth_only_draws: 0,
                last_submit_us: 0,
                last_prep_us: 0,
                last_gpu_us: 0,
                vram_bytes_allocated: color_bytes
                    + depth_bytes
                    + fb_copy_bytes
                    + tex_stg_bytes
                    + tex_stg_bytes2
                    + vbuf_alloc_bytes
                    + vbuf_alloc_bytes2
                    + staging_alloc_bytes,
            },
        };

        // From here on a fallible step can run Drop, which takes the same lock.
        drop(_init_guard);
        // Initialize slot 0 to SHADER_READ_ONLY_OPTIMAL with default 4×4 white texels once.
        let white = vec![0xFFu8; 4 * 4 * 4];
        renderer.upload_texture_rgba(4, 4, &white)?;
        #[cfg(target_os = "linux")]
        if let Some(target) = target {
            renderer.presenter = Some(present::Presenter::new(
                &renderer,
                phys,
                queue_family_index,
                target,
            )?);
        }
        Ok(renderer)
    }

    /// Exports a zero-copy Linux DMA-BUF file descriptor backed directly by the GPU color target
    /// (`VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`), allowing Wayland/DRM/wgpu
    /// compositors to sample the rendered PS2 framebuffer directly from VRAM without CPU readback.
    #[cfg(unix)]
    pub fn export_dmabuf(&self) -> Result<DmabufExport, String> {
        let Some(ext) = &self.ext_mem_fd else {
            return Err(
                "Vulkan device does not support DMA-BUF external memory export".to_string(),
            );
        };
        let get_info = vk::MemoryGetFdInfoKHR::default()
            .memory(self.image_mem)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        // SAFETY: `self.image_mem` was allocated with `ExportMemoryAllocateInfo(DMA_BUF_EXT)`
        // and the returned raw FD is immediately wrapped in RAII `OwnedFd`.
        let raw_fd = unsafe { ext.get_memory_fd(&get_info) }
            .map_err(|e| format!("vkGetMemoryFdKHR(DMA_BUF_EXT): {e}"))?;
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        Ok(DmabufExport {
            fd,
            width: self.stats.width,
            height: self.stats.height,
            stride: self.stats.width * 4,
            size_bytes: self.color_alloc_size,
            drm_fourcc: self.color_format.drm_fourcc(),
        })
    }

    /// Returns the configured hardware color target format (`RGBA8888` or zero-swizzle `BGRA8888`).
    pub const fn color_format(&self) -> ColorTargetFormat {
        self.color_format
    }

    /// Configures internal 3D resolution scaling and optional FidelityFX upscaling.
    pub fn set_upscale_config(&mut self, mut cfg: UpscaleConfig) {
        cfg.internal_scale = cfg.internal_scale.clamp(1, 4);
        cfg.fsr_sharpness = cfg.fsr_sharpness.clamp(0.0, 1.0);
        if let Some((ow, oh)) = cfg.output_resolution {
            cfg.output_resolution = Some((ow.clamp(64, 3840), oh.clamp(64, 2160)));
        }
        self.upscale = cfg;
        self.stats.internal_scale = cfg.internal_scale;
    }

    /// Returns the active internal resolution scaling and requested FSR configuration.
    pub const fn upscale_config(&self) -> UpscaleConfig {
        self.upscale
    }

    /// A state load or reset breaks temporal continuity even at constant resolution.
    pub fn reset_upscale_history(&mut self) {
        if let Some(t) = &mut self.temporal {
            t.reset();
        }
        for frame in &mut self.frames {
            frame.readback_len = None;
        }
    }

    /// Final output framebuffer width in pixels (accounting for internal scale & FSR output resolution).
    pub const fn output_width(&self) -> u32 {
        self.stats.output_width
    }

    /// Final output framebuffer height in pixels (accounting for internal scale & FSR output resolution).
    pub const fn output_height(&self) -> u32 {
        self.stats.output_height
    }

    /// Synchronizes the set of texture hashes resident in Vulkan GPU VRAM into `gs` so
    /// mid-frame VRAM overwrites skip redundant CPU RGBA decoding for already-cached textures.
    pub fn sync_resident_hashes(&mut self, gs: &mut GsState) {
        if self.last_synced_uploads == self.stats.texture_uploads {
            return;
        }
        self.last_synced_uploads = self.stats.texture_uploads;
        gs.clear_gpu_tex_hashes();
        for &h in self.tex_hash_map.keys() {
            gs.register_gpu_tex_hash(h);
        }
    }

    /// Collects all resident GPU texture hashes into `out` whenever new uploads occurred since
    /// the last call (used by MTGS worker threads to feed hash hints back to the EE thread).
    pub fn collect_resident_hashes(&mut self, out: &mut Vec<u64>) -> bool {
        if self.last_synced_uploads == self.stats.texture_uploads {
            return false;
        }
        self.last_synced_uploads = self.stats.texture_uploads;
        out.clear();
        out.extend(self.tex_hash_map.keys().copied());
        true
    }

    /// Blocks until frame slot `idx` finishes on the GPU. Returns the microseconds spent waiting.
    fn wait_frame_slot(&mut self, idx: usize) -> Result<u64, String> {
        if !self.frames[idx].pending {
            return Ok(0);
        }
        let t = Instant::now();
        let fence = self.frames[idx].fence;
        unsafe {
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences: {e}"))?;
            self.device
                .reset_fences(&[fence])
                .map_err(|e| format!("vkResetFences: {e}"))?;
        }
        self.frames[idx].pending = false;
        let us = t.elapsed().as_micros() as u64;
        self.frame_wait_us += us;
        Ok(us)
    }

    /// Waits for every in-flight frame. Required before destroying or re-describing resources
    /// (images, descriptor sets) that a pending submission may still reference.
    fn wait_gpu_idle(&mut self) -> Result<(), String> {
        for idx in 0..FRAMES_IN_FLIGHT {
            self.wait_frame_slot(idx)?;
        }
        Ok(())
    }

    /// Switches to the next frame slot, waiting only for the submission that last used it.
    fn begin_frame_slot(&mut self) -> Result<(), String> {
        self.frame_wait_us = 0;
        self.frame_slot = (self.frame_slot + 1) % FRAMES_IN_FLIGHT;
        self.wait_frame_slot(self.frame_slot)?;
        let f = &self.frames[self.frame_slot];
        self.cmd_buf = f.cmd_buf;
        self.fence = f.fence;
        self.vbuf = f.vbuf;
        self.vbuf_mapped = f.vbuf_mapped;
        self.tex_staging_buf = f.tex_staging_buf;
        self.tex_staging_mapped = f.tex_staging_mapped;
        Ok(())
    }

    /// Ensures texture slot `slot_idx` owns a `VkImage` + `VkImageView` of exact dimensions
    /// `(width, height)` and updates its sampled-image descriptor.
    fn ensure_slot_image(
        &mut self,
        slot_idx: usize,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let w = width.clamp(1, MAX_TEX_DIM);
        let h = height.clamp(1, MAX_TEX_DIM);
        if let Some(gpu) = &self.tex_slots[slot_idx].gpu
            && gpu.width == w
            && gpu.height == h
        {
            return Ok(());
        }

        // Destroy previous image if dimensions changed; in-flight frames may still sample it.
        if self.tex_slots[slot_idx].gpu.is_some() {
            self.wait_gpu_idle()?;
        }
        if let Some(old) = self.tex_slots[slot_idx].gpu.take() {
            unsafe {
                self.device.destroy_image_view(old.view, None);
                self.device.destroy_image(old.image, None);
                self.device.free_memory(old.mem, None);
            }
            self.stats.vram_bytes_allocated = self
                .stats
                .vram_bytes_allocated
                .saturating_sub(old.alloc_bytes);
        }

        let (image, mem, alloc_bytes) = create_device_image(
            &self.device,
            &self.mem_props,
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            false,
        )?;
        let view = create_image_view(
            &self.device,
            image,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::COLOR,
        )?;

        bind_sampled_image(&self.device, view, self.tex_slots[slot_idx].image_set);

        self.tex_slots[slot_idx].gpu = Some(TexSlotImage {
            width: w,
            height: h,
            image,
            mem,
            view,
            alloc_bytes,
            initialized: false,
        });
        self.stats.vram_bytes_allocated += alloc_bytes;
        Ok(())
    }

    /// Keep logical eviction independent of the physical allocation. The EE
    /// relies on the resident hash set when snapshotting overwritten textures.
    fn acquire_lru_slot(&mut self, hash: u64, frame_id: u64, w: u32, h: u32) -> Option<usize> {
        // Initial allocation is dense. Eviction always replaces one entry.
        let next = self.tex_hash_map.len() + 1;
        let victim = if next < MAX_TEX_SLOTS {
            next
        } else {
            self.tex_slots[..MAX_TEX_SLOTS]
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, slot)| slot.last_used_frame != frame_id)
                .min_by_key(|(_, slot)| slot.last_used_frame)?
                .0
        };
        let (active, spares) = self.tex_slots.split_at_mut(MAX_TEX_SLOTS);
        let slot = &mut active[victim];
        if let Some(old_hash) = slot.hash.take() {
            self.tex_hash_map.remove(&old_hash);
            // Move each image together with its descriptor. Only cold slots
            // go into the pool, so no in-flight frame can reference a spare.
            if frame_id.wrapping_sub(slot.last_used_frame) >= FRAMES_IN_FLIGHT as u64
                && let Some(old) = &slot.gpu
                && (old.width, old.height) != (w, h)
                && old.alloc_bytes <= MAX_SPARE_BYTES
            {
                let spare = spares.iter_mut().min_by_key(|s| match &s.gpu {
                    Some(g) if (g.width, g.height) == (w, h) => (0, 0),
                    None => (1, 0),
                    _ => (2, s.last_used_frame),
                });
                if let Some(spare) = spare {
                    std::mem::swap(slot, spare);
                }
            }
        }
        slot.hash = Some(hash);
        slot.last_used_frame = frame_id;
        self.tex_hash_map.insert(hash, victim);
        self.stats.cached_textures = self.tex_hash_map.len() as u32;
        Some(victim)
    }

    /// Records `TRANSFER_DST` barriers, `vkCmdCopyBufferToImage`, and `SHADER_READ_ONLY` barriers
    /// for all queued texture uploads into the currently recording command buffer.
    fn record_pending_uploads(&mut self, uploads: &[PendingTexUpload]) {
        if uploads.is_empty() {
            return;
        }
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let mut to_dst_barriers = Vec::with_capacity(uploads.len());
        let mut to_read_barriers = Vec::with_capacity(uploads.len());
        for up in uploads {
            let Some(gpu) = self.tex_slots[up.slot_idx].gpu.as_ref() else {
                continue;
            };
            let old_layout = if gpu.initialized {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            };
            to_dst_barriers.push(
                vk::ImageMemoryBarrier::default()
                    .old_layout(old_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .image(gpu.image)
                    .subresource_range(range),
            );
            to_read_barriers.push(
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .image(gpu.image)
                    .subresource_range(range),
            );
        }

        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst_barriers,
            );
            for up in uploads {
                let Some(gpu) = self.tex_slots[up.slot_idx].gpu.as_mut() else {
                    continue;
                };
                let region = [vk::BufferImageCopy {
                    buffer_offset: up.buf_offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    image_extent: vk::Extent3D {
                        width: up.width,
                        height: up.height,
                        depth: 1,
                    },
                }];
                self.device.cmd_copy_buffer_to_image(
                    self.cmd_buf,
                    self.tex_staging_buf,
                    gpu.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
                gpu.initialized = true;
            }
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_read_barriers,
            );
        }
        self.stats.texture_uploads += uploads.len() as u64;
    }

    /// Submits and waits on a standalone batch of texture uploads (used by `upload_texture_rgba`
    /// or when a single frame exceeds the 8 MiB staging ring buffer).
    fn flush_uploads_now(&mut self, uploads: &[PendingTexUpload]) -> Result<(), String> {
        if uploads.is_empty() {
            return Ok(());
        }
        self.submit_transfer(|renderer| renderer.record_pending_uploads(uploads))
    }

    fn submit_transfer(&mut self, record: impl FnOnce(&mut Self)) -> Result<(), String> {
        self.wait_frame_slot(self.frame_slot)?;
        unsafe {
            self.device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e}"))?;
            self.device
                .begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_command_buffer: {e}"))?;
        }
        record(self);
        unsafe {
            self.device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| format!("end_command_buffer: {e}"))?;
            let cbs = [self.cmd_buf];
            let submits = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submits, self.fence)
                .map_err(|e| format!("vkQueueSubmit(tex): {e}"))?;
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences(tex): {e}"))?;
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("vkResetFences(tex): {e}"))?;
        }
        Ok(())
    }

    /// Uploads a decoded RGBA8888 texture (up to `1024×1024`) into the default GPU texture slot (slot 0).
    pub fn upload_texture_rgba(
        &mut self,
        src_w: u32,
        src_h: u32,
        rgba: &[u8],
    ) -> Result<(), String> {
        let w = src_w.clamp(1, MAX_TEX_DIM);
        let h = src_h.clamp(1, MAX_TEX_DIM);
        self.wait_gpu_idle()?;
        self.ensure_slot_image(0, w, h)?;
        let byte_len = (w as usize) * (h as usize) * 4;
        let copy_len = byte_len.min(rgba.len()).min(TEX_STAGING_BYTES);
        // SAFETY: `tex_staging_mapped` is `TEX_STAGING_BYTES` bytes and no GPU work is in flight.
        unsafe {
            ptr::copy_nonoverlapping(rgba.as_ptr(), self.tex_staging_mapped, copy_len);
            if copy_len < byte_len {
                ptr::write_bytes(
                    self.tex_staging_mapped.add(copy_len),
                    0xFF,
                    byte_len - copy_len,
                );
            }
        }
        self.flush_uploads_now(&[PendingTexUpload {
            slot_idx: 0,
            buf_offset: 0,
            width: w,
            height: h,
        }])
    }

    /// Dynamically resizes the Vulkan color/depth render targets, framebuffer, and readback
    /// Resizes the main GPU color/depth attachments and readback staging buffer to match
    /// internal scaled resolution (`render_w × render_h`) and optional FSR output dimensions
    /// (`out_w × out_h`) without rebuilding graphics pipelines.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        let width = width.clamp(1, 2560);
        let height = height.clamp(1, 2160);
        let mode = self.upscale.fsr;
        let (out_w, out_h) = self.upscale.output_resolution.unwrap_or_else(|| {
            if mode.enabled() {
                let scale = (1.5f32)
                    .min(2160.0 / height as f32)
                    .min(3840.0 / width as f32);
                (
                    (width as f32 * scale).round() as u32,
                    (height as f32 * scale).round() as u32,
                )
            } else {
                (width, height)
            }
        });
        let out_w = out_w.clamp(1, 3840);
        let out_h = out_h.clamp(1, 2160);
        let output_changed = (out_w, out_h) != (self.stats.output_width, self.stats.output_height);
        let needed_staging =
            (width as usize * height as usize).max(out_w as usize * out_h as usize) * 4;

        let main_changed = width != self.stats.width || height != self.stats.height;
        let fsr_changed = mode != self.requested || output_changed;
        let staging_changed = needed_staging > self.staging_size;

        self.stats.output_width = out_w;
        self.stats.output_height = out_h;
        self.stats.internal_scale = self.upscale.internal_scale;

        if !main_changed && !fsr_changed && !staging_changed {
            return Ok(());
        }
        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|e| format!("resize wait: {e}"))?;
        }
        if let Some(old) = self.temporal.take() {
            self.stats.vram_bytes_allocated -= old.bytes();
        }
        let vk_color_fmt = self.color_format.vk_format();

        if main_changed {
            let export_dmabuf = self.stats.dmabuf_capable;
            let (new_image, new_image_mem, new_color_bytes) = create_device_image(
                &self.device,
                &self.mem_props,
                width,
                height,
                vk_color_fmt,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                export_dmabuf,
            )?;
            let new_image_view = create_image_view(
                &self.device,
                new_image,
                vk_color_fmt,
                vk::ImageAspectFlags::COLOR,
            )?;
            let (new_depth_image, new_depth_mem, _new_depth_bytes) = create_device_image(
                &self.device,
                &self.mem_props,
                width,
                height,
                vk::Format::D32_SFLOAT,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                false,
            )?;
            let new_depth_view = create_image_view(
                &self.device,
                new_depth_image,
                vk::Format::D32_SFLOAT,
                vk::ImageAspectFlags::DEPTH,
            )?;
            let fb_attachments = [new_image_view, new_depth_view];
            let new_framebuffer = unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(self.render_pass)
                        .attachments(&fb_attachments)
                        .width(width)
                        .height(height)
                        .layers(1),
                    None,
                )
            }
            .map_err(|e| format!("vkCreateFramebuffer(resize): {e}"))?;

            let (new_fb_copy_img, new_fb_copy_mem, new_fb_copy_bytes) = create_device_image(
                &self.device,
                &self.mem_props,
                width,
                height,
                vk_color_fmt,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                false,
            )?;
            let new_fb_copy_view = create_image_view(
                &self.device,
                new_fb_copy_img,
                vk_color_fmt,
                vk::ImageAspectFlags::COLOR,
            )?;
            bind_sampled_image(&self.device, new_fb_copy_view, self.feedback.image_set);
            bind_sampled_image(&self.device, new_image_view, self.fsr_src_ds);
            bind_sampled_image(&self.device, new_depth_view, self.depth_set);

            unsafe {
                self.device.destroy_framebuffer(self.framebuffer, None);
                self.device.destroy_image_view(self.image_view, None);
                self.device.destroy_image(self.image, None);
                self.device.free_memory(self.image_mem, None);
                self.device.destroy_image_view(self.depth_view, None);
                self.device.destroy_image(self.depth_image, None);
                self.device.free_memory(self.depth_mem, None);
                self.device.destroy_image_view(self.feedback.view, None);
                self.device.destroy_image(self.feedback.image, None);
                self.device.free_memory(self.feedback.mem, None);
            }

            self.image = new_image;
            self.image_mem = new_image_mem;
            self.image_view = new_image_view;
            self.color_alloc_size = new_color_bytes;
            self.depth_image = new_depth_image;
            self.depth_mem = new_depth_mem;
            self.depth_view = new_depth_view;
            self.feedback.image = new_fb_copy_img;
            self.feedback.mem = new_fb_copy_mem;
            self.feedback.view = new_fb_copy_view;
            self.feedback.alloc_bytes = new_fb_copy_bytes;
            self.feedback.ready = false;
            self.framebuffer = new_framebuffer;
            self.stats.width = width;
            self.stats.height = height;
        }

        self.stats.fsr = mode;
        if mode.temporal() {
            match temporal::Temporal::new(self, [width, height], [out_w, out_h]) {
                Ok(t) => {
                    self.stats.fsr = t.mode();
                    self.stats.vram_bytes_allocated += t.bytes();
                    self.temporal = Some(t);
                }
                Err(e) => {
                    eprintln!("[fsr] requested={} active=1 ({e})", mode as u8);
                    self.stats.fsr = FsrMode::Spatial;
                }
            }
        }
        let need_spatial =
            self.temporal.is_none() && (mode.enabled() || (out_w, out_h) != (width, height));
        if (!need_spatial
            || self
                .fsr_targets
                .as_ref()
                .is_some_and(|t| (t.width, t.height) != (out_w, out_h)))
            && let Some(old) = self.fsr_targets.take()
        {
            unsafe {
                self.device.destroy_framebuffer(old.out_fb, None);
                self.device.destroy_image_view(old.out_view, None);
                self.device.destroy_image(old.out_image, None);
                self.device.free_memory(old.out_mem, None);
            }
            self.stats.vram_bytes_allocated -= old.alloc_bytes;
        }
        if need_spatial && self.fsr_targets.is_none() {
            let (out_image, out_mem, out_bytes) = create_device_image(
                &self.device,
                &self.mem_props,
                out_w,
                out_h,
                vk_color_fmt,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                false,
            )?;
            let out_view = create_image_view(
                &self.device,
                out_image,
                vk_color_fmt,
                vk::ImageAspectFlags::COLOR,
            )
            .inspect_err(|_| unsafe {
                self.device.destroy_image(out_image, None);
                self.device.free_memory(out_mem, None);
            })?;
            let out_att = [out_view];
            let out_fb = unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(self.fsr_render_pass)
                        .attachments(&out_att)
                        .width(out_w)
                        .height(out_h)
                        .layers(1),
                    None,
                )
            }
            .map_err(|e| {
                unsafe {
                    self.device.destroy_image_view(out_view, None);
                    self.device.destroy_image(out_image, None);
                    self.device.free_memory(out_mem, None);
                }
                format!("vkCreateFramebuffer(fsr_out): {e}")
            })?;
            let target = FsrPassTarget {
                width: out_w,
                height: out_h,
                out_image,
                out_mem,
                out_view,
                out_fb,
                alloc_bytes: out_bytes,
            };
            self.stats.vram_bytes_allocated += target.alloc_bytes;
            self.fsr_targets = Some(target);
        }
        self.requested = mode;
        if main_changed || fsr_changed {
            for frame in &mut self.frames {
                frame.readback_len = None;
            }
        }

        if staging_changed {
            let (new_staging_buf, new_staging_mem, new_staging_mapped, _new_stg_bytes) =
                create_host_buffer(
                    &self.device,
                    &self.mem_props,
                    needed_staging,
                    vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    true,
                )?;
            unsafe {
                self.device.unmap_memory(self.staging_mem);
                self.device.destroy_buffer(self.staging_buf, None);
                self.device.free_memory(self.staging_mem, None);
            }
            self.staging_buf = new_staging_buf;
            self.staging_mem = new_staging_mem;
            self.staging_mapped = new_staging_mapped;
            self.staging_size = needed_staging;
            let (buf2, mem2, mapped2, _) = create_host_buffer(
                &self.device,
                &self.mem_props,
                needed_staging,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;
            unsafe {
                self.device.unmap_memory(self.staging2_mem);
                self.device.destroy_buffer(self.staging2_buf, None);
                self.device.free_memory(self.staging2_mem, None);
            }
            self.staging2_buf = buf2;
            self.staging2_mem = mem2;
            self.staging2_mapped = mapped2;
            // Unread pipelined frames pointed into the old buffers.
            for f in &mut self.frames {
                f.readback_len = None;
            }
        }
        Ok(())
    }

    /// Ensures offscreen RTT slot `rtt_idx` owns a color + depth `VkImage` + `VkFramebuffer`
    /// of dimensions `(width, height)` and updates its sampled-image descriptor.
    fn ensure_rtt_slot_image(
        &mut self,
        rtt_idx: usize,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let w = width.clamp(16, MAX_TEX_DIM);
        let h = height.clamp(16, MAX_TEX_DIM);
        if let Some(gpu) = &self.rtt_slots[rtt_idx].gpu
            && gpu.width == w
            && gpu.height == h
        {
            return Ok(());
        }
        if self.rtt_slots[rtt_idx].gpu.is_some() {
            self.wait_gpu_idle()?;
        }
        if let Some(old) = self.rtt_slots[rtt_idx].gpu.take() {
            unsafe {
                self.device.destroy_framebuffer(old.framebuffer, None);
                self.device.destroy_image_view(old.depth_view, None);
                self.device.destroy_image(old.depth_image, None);
                self.device.free_memory(old.depth_mem, None);
                self.device.destroy_image_view(old.view, None);
                self.device.destroy_image(old.image, None);
                self.device.free_memory(old.mem, None);
            }
            self.stats.vram_bytes_allocated = self
                .stats
                .vram_bytes_allocated
                .saturating_sub(old.alloc_bytes);
        }
        let vk_color_fmt = self.color_format.vk_format();
        let (image, mem, c_bytes) = create_device_image(
            &self.device,
            &self.mem_props,
            w,
            h,
            vk_color_fmt,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            false,
        )?;
        let view = create_image_view(
            &self.device,
            image,
            vk_color_fmt,
            vk::ImageAspectFlags::COLOR,
        )?;
        let (depth_image, depth_mem, d_bytes) = create_device_image(
            &self.device,
            &self.mem_props,
            w,
            h,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            false,
        )?;
        let depth_view = create_image_view(
            &self.device,
            depth_image,
            vk::Format::D32_SFLOAT,
            vk::ImageAspectFlags::DEPTH,
        )?;
        let fb_views = [view, depth_view];
        let framebuffer = unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.render_pass)
                    .attachments(&fb_views)
                    .width(w)
                    .height(h)
                    .layers(1),
                None,
            )
        }
        .map_err(|e| format!("vkCreateFramebuffer(rtt {rtt_idx}): {e}"))?;

        bind_sampled_image(&self.device, view, self.rtt_slots[rtt_idx].image_set);
        let alloc_bytes = c_bytes + d_bytes;
        self.rtt_slots[rtt_idx].gpu = Some(GpuRttImage {
            width: w,
            height: h,
            image,
            mem,
            view,
            depth_image,
            depth_mem,
            depth_view,
            framebuffer,
            alloc_bytes,
            initialized: false,
            last_layout: vk::ImageLayout::UNDEFINED,
        });
        self.stats.vram_bytes_allocated += alloc_bytes;
        Ok(())
    }

    fn acquire_rtt_slot(&mut self, fb_base: usize, fb_psm: u8, frame_id: u64) -> Option<usize> {
        if let Some(idx) = self
            .rtt_slots
            .iter()
            .position(|s| s.fb_base_bytes == Some(fb_base) && s.fb_psm == fb_psm)
        {
            self.rtt_slots[idx].fb_psm = fb_psm;
            self.rtt_slots[idx].last_used_frame = frame_id;
            return Some(idx);
        }
        if let Some(idx) = self
            .rtt_slots
            .iter()
            .position(|s| s.fb_base_bytes.is_none())
        {
            self.rtt_slots[idx].fb_base_bytes = Some(fb_base);
            self.rtt_slots[idx].fb_psm = fb_psm;
            self.rtt_slots[idx].last_used_frame = frame_id;
            if let Some(gpu) = &mut self.rtt_slots[idx].gpu {
                gpu.initialized = false;
                gpu.last_layout = vk::ImageLayout::UNDEFINED;
            }
            return Some(idx);
        }
        let mut best: Option<(usize, u64)> = None;
        for (idx, slot) in self.rtt_slots.iter().enumerate() {
            if slot.last_used_frame == frame_id {
                continue;
            }
            if best.is_none_or(|(_, f)| slot.last_used_frame < f) {
                best = Some((idx, slot.last_used_frame));
            }
        }
        let (victim, _) = best?;
        self.rtt_slots[victim].fb_base_bytes = Some(fb_base);
        self.rtt_slots[victim].fb_psm = fb_psm;
        self.rtt_slots[victim].last_used_frame = frame_id;
        if let Some(gpu) = &mut self.rtt_slots[victim].gpu {
            gpu.initialized = false;
            gpu.last_layout = vk::ImageLayout::UNDEFINED;
        }
        Some(victim)
    }

    #[allow(clippy::too_many_arguments)]
    fn cmd_image_barrier(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
    ) {
        let barrier = [vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: if image == self.depth_image {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::COLOR
                },
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
        }
    }

    /// Rebuild targets in draw order without acquiring a swapchain image
    /// or returning an outstanding readback from the previous timeline.
    pub(crate) fn restore_targets(&mut self, gs: &GsState) -> Result<(), String> {
        for frame in &mut self.frames {
            frame.readback_len = None;
        }
        if gs.presentable_draw_calls().is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        let presenter = self.presenter.take();
        let result = self.render_scene(gs, None);
        #[cfg(target_os = "linux")]
        {
            self.presenter = presenter;
        }
        result.map(|_| ())
    }

    /// Like `render_scene` with a readback, but returns the previous frame's pixels in `out`
    /// (empty on the first frame or after a resize) so the GPU never stalls the caller.
    /// Adds one frame of latency; intended for presentation paths that copy to the UI.
    pub fn render_scene_pipelined(
        &mut self,
        gs: &GsState,
        out: &mut Vec<u8>,
    ) -> Result<u32, String> {
        self.async_readback = true;
        let res = self.render_scene(gs, Some(out));
        self.async_readback = false;
        res
    }

    /// Delivers the newest frame still held back by `render_scene_pipelined` (for pauses and
    /// single steps). Returns `false` when nothing is pending.
    pub fn flush_pipelined_readback(&mut self, out: &mut Vec<u8>) -> Result<bool, String> {
        let slot = self.frame_slot;
        let Some(len) = self.frames[slot].readback_len.take() else {
            return Ok(false);
        };
        self.wait_frame_slot(slot)?;
        self.copy_completed_readback(slot, out, len);
        Ok(true)
    }

    /// Renders an entire `GsState` scene: dynamically adapts to resolution changes, executes
    /// live offscreen GPU render-to-texture passes (reflections, bloom, motion blur) and main-FB
    /// feedback passes in chronological order, resolves textured draws through the 512-slot LRU
    /// VRAM texture cache, and batches everything into ONE `vkQueueSubmit`.
    pub fn render_scene(
        &mut self,
        gs: &GsState,
        out_rgba: Option<&mut Vec<u8>>,
    ) -> Result<u32, String> {
        let t_scene = Instant::now();
        let gs_w = gs.fb_width.max(1);
        let gs_h = gs.fb_height.max(1);
        self.gs_width = gs_w;
        self.gs_height = gs_h;
        let scale = self.upscale.internal_scale.clamp(1, 4);
        self.resize(gs_w.saturating_mul(scale), gs_h.saturating_mul(scale))?;
        self.begin_frame_slot()?;
        self.frame_counter = self.frame_counter.wrapping_add(1);
        let frame_id = self.frame_counter;

        let raw_calls = gs.presentable_draw_calls();

        // Single-pass discovery over `raw_calls`: counts primary FB hits, collects offscreen RTT
        // candidates, AND records the compact `<= 64`-edge `(consumer_fb, src_tbp0, tex_psm, w, h)`
        // dependency graph so transitive liveness + coalescing run in O(edges) instead of 13 scans!
        struct RttCand {
            fb_base: usize,
            fb_psm: u8,
            fb_width: u32,
            max_sc_y: u32,
            valid_draws: u32,
            sampled_dims: Option<(u32, u32)>,
            live: bool,
        }
        #[derive(Clone, Copy)]
        struct RttEdge {
            consumer_fb: usize,
            consumer_psm: u8,
            src_tbp: usize,
            tex_psm: u8,
            w: u32,
            h: u32,
        }

        let is_color_psm = |p: u8| matches!(p, 0x00 | 0x01 | 0x02 | 0x0A);
        let psm_class_matches = |fb_psm: u8, tex_psm: u8| -> bool {
            let fb16 = matches!(fb_psm, 0x02 | 0x0A);
            let tex16 = matches!(tex_psm, 0x02 | 0x0A);
            is_color_psm(tex_psm) && fb16 == tex16
        };

        let mut disp_cnt = 0usize;
        let mut fb_cnt = 0usize;
        let disp_base = gs.disp_base_bytes;
        let fb_base = gs.fb_base_bytes;
        let mut disp_depth = DepthUsage::None;
        let mut fb_depth = DepthUsage::None;

        let mut swap_fbs: [usize; 4] = [usize::MAX; 4];
        let mut swap_fb_len = 0usize;
        let mut push_swap = |base: usize| {
            if swap_fb_len < swap_fbs.len() && !swap_fbs[..swap_fb_len].contains(&base) {
                swap_fbs[swap_fb_len] = base;
                swap_fb_len += 1;
            }
        };
        if let Some(d) = disp_base {
            push_swap(d);
        }
        push_swap(fb_base);
        for seen in gs.seen_disp_fbs().into_iter().flatten() {
            push_swap(seen);
        }

        let mut rtt_cands: Vec<RttCand> = Vec::with_capacity(16);
        let mut edges: Vec<RttEdge> = Vec::with_capacity(32);
        let mut last_fb = usize::MAX;
        let mut last_cand_idx: Option<usize> = None;
        let mut last_edge_key = (usize::MAX, usize::MAX, 0xFFu8, 0xFFu8);
        // State-sequence batch cache: consecutive draws in a GIFtag share identical GS state!
        let mut prev_disc_seq = u32::MAX;
        let mut prev_disc_disp = false;
        let mut prev_disc_fb = false;
        let mut prev_disc_cand: Option<usize> = None;

        for (raw_i, dc) in raw_calls.iter().enumerate() {
            if dc.state_seq == prev_disc_seq && prev_disc_seq != u32::MAX {
                let w_cnt = (dc.fast_vert_len.saturating_sub(2).max(1)) as usize;
                if prev_disc_disp {
                    disp_cnt += w_cnt;
                }
                if prev_disc_fb {
                    fb_cnt += w_cnt;
                }
                if let Some(ci) = prev_disc_cand {
                    rtt_cands[ci].valid_draws += w_cnt as u32;
                }
                continue;
            }
            prev_disc_seq = dc.state_seq;
            let w_cnt = (dc.fast_vert_len.saturating_sub(2).max(1)) as usize;
            let fb = dc.fb_base_bytes;
            prev_disc_disp = disp_base == Some(fb);
            if prev_disc_disp {
                disp_cnt += w_cnt;
                disp_depth.record(dc);
            }
            prev_disc_fb = fb == fb_base;
            if prev_disc_fb {
                fb_cnt += w_cnt;
                fb_depth.record(dc);
            }
            prev_disc_cand = None;

            let green = dc.textured
                && !dc.texture_uploaded
                && dc.tex0.psm == 0x1b
                && green_alpha_lookup(dc, &raw_calls[..raw_i]);
            let source_psm = if green { 0 } else { dc.tex0.psm };
            if dc.textured
                && !dc.texture_uploaded
                && is_color_psm(source_psm)
                && dc.tex0.tbp0_bytes != fb
            {
                let ek = (fb, dc.tex0.tbp0_bytes, source_psm, dc.fb_psm);
                if ek != last_edge_key {
                    last_edge_key = ek;
                    if edges.len() < 128
                        && !edges.iter().any(|e| {
                            e.consumer_fb == ek.0
                                && e.src_tbp == ek.1
                                && e.tex_psm == ek.2
                                && e.consumer_psm == ek.3
                        })
                    {
                        edges.push(RttEdge {
                            consumer_fb: fb,
                            consumer_psm: dc.fb_psm,
                            src_tbp: dc.tex0.tbp0_bytes,
                            tex_psm: source_psm,
                            w: dc.tex0.width.clamp(16, MAX_TEX_DIM),
                            h: dc.tex0.height.clamp(16, MAX_TEX_DIM),
                        });
                    }
                }
            }

            if swap_fbs[..swap_fb_len].contains(&fb) {
                continue;
            }
            if dc.fb_mask == 0xFFFF_FFFF {
                continue;
            }
            if dc.textured && matches!(dc.tex0.psm, 0x30 | 0x31 | 0x32 | 0x3A) {
                continue;
            }
            let sc_y = (dc.scissor.3 + 1).max(1) as u32;
            // A cubemap face and a later bloom pass can reuse the same GS pages.
            // Keep incompatible pixel formats in separate images and dependency chains.
            if fb == last_fb
                && let Some(ci) = last_cand_idx
                && psm_class_matches(rtt_cands[ci].fb_psm, dc.fb_psm)
            {
                let c = &mut rtt_cands[ci];
                c.valid_draws += 1;
                if sc_y > c.max_sc_y {
                    c.max_sc_y = sc_y;
                }
                prev_disc_cand = Some(ci);
            } else if let Some(ci) = rtt_cands
                .iter()
                .position(|c| c.fb_base == fb && psm_class_matches(c.fb_psm, dc.fb_psm))
            {
                let c = &mut rtt_cands[ci];
                c.valid_draws += 1;
                if sc_y > c.max_sc_y {
                    c.max_sc_y = sc_y;
                }
                last_fb = fb;
                last_cand_idx = Some(ci);
                prev_disc_cand = Some(ci);
            } else if rtt_cands.len() < 32 {
                let ci = rtt_cands.len();
                rtt_cands.push(RttCand {
                    fb_base: fb,
                    fb_psm: dc.fb_psm,
                    fb_width: dc.fb_width.clamp(64, MAX_TEX_DIM),
                    max_sc_y: sc_y,
                    valid_draws: 1,
                    sampled_dims: None,
                    live: false,
                });
                last_fb = fb;
                last_cand_idx = Some(ci);
                prev_disc_cand = Some(ci);
            }
        }

        let (target_fb, main_depth) = if disp_cnt > fb_cnt && disp_cnt > 0 {
            (disp_base, disp_depth)
        } else if fb_cnt > 0 {
            (Some(fb_base), fb_depth)
        } else {
            (None, DepthUsage::None)
        };
        let main_fb_psm = target_fb
            .and_then(|mfb| raw_calls.iter().find(|dc| dc.fb_base_bytes == mfb))
            .map_or(0u8, |dc| dc.fb_psm);

        if let Some(main_fb) = target_fb {
            // Transitive liveness propagation over compact `edges` (`<= 128` entries!).
            for _ in 0..5 {
                let mut changed = false;
                for e in &edges {
                    let consumer_live = e.consumer_fb == main_fb
                        || rtt_cands.iter().any(|c| {
                            c.live
                                && c.fb_base == e.consumer_fb
                                && psm_class_matches(c.fb_psm, e.consumer_psm)
                        });
                    if !consumer_live {
                        continue;
                    }
                    if let Some(prod) = rtt_cands.iter_mut().find(|c| {
                        c.fb_base == e.src_tbp
                            && c.valid_draws >= 1
                            && psm_class_matches(c.fb_psm, e.tex_psm)
                    }) {
                        if prod.sampled_dims.is_none() {
                            prod.sampled_dims = Some((e.w, e.h));
                        }
                        if !prod.live {
                            prod.live = true;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        // Allocate/reuse persistent GPU RTT slots for every live offscreen RTT.
        let mut rtt_map: Vec<(usize, usize, u8, u32, u32)> = Vec::with_capacity(MAX_RTT_SLOTS);
        for (index, c) in rtt_cands.iter().enumerate() {
            if !c.live {
                continue;
            }
            // Only split aliases for a new post-processing chain sourced from
            // the display. Geometry sharing its depth still needs the main Z.
            if rtt_cands[..index]
                .iter()
                .any(|prev| prev.fb_base == c.fb_base)
                && !edges.iter().any(|e| {
                    Some(e.src_tbp) == target_fb
                        && e.consumer_fb == c.fb_base
                        && psm_class_matches(c.fb_psm, e.consumer_psm)
                })
            {
                continue;
            }
            let (rw, rh) = c.sampled_dims.unwrap_or((
                c.fb_width,
                c.max_sc_y.min(c.fb_width).clamp(16, MAX_TEX_DIM),
            ));
            if let Some(r_idx) = self.acquire_rtt_slot(c.fb_base, c.fb_psm, frame_id) {
                self.ensure_rtt_slot_image(r_idx, rw, rh)?;
                rtt_map.push((c.fb_base, r_idx, c.fb_psm, rw, rh));
            }
        }

        let main_fb_bytes = ((gs.fb_width as usize) * (gs.fb_height as usize) * 4).max(0x10000);
        let find_rtt = |base: usize, format: u8| -> Option<usize> {
            rtt_map
                .iter()
                .find(|&&(b, _, psm, _, _)| b == base && psm_class_matches(psm, format))
                .map(|&(_, idx, _, _, _)| idx)
        };

        // Filter raw draw calls by compact `u32` indices (zero 160-byte DrawCallRecord copies!).
        // Coalesce MainFb-independent RTTs (car cubemap faces, road reflections) ahead of MainFb
        // so MainFb's 3D scene renders in ONE uninterrupted pass without mid-frame LOAD/STORE.
        let mut filtered_indices = std::mem::take(&mut self.filtered_indices_scratch);
        filtered_indices.clear();
        let mut draw_targets = std::mem::take(&mut self.draw_targets_scratch);
        draw_targets.clear();
        let mut depth_only_draws = 0;

        match target_fb {
            Some(main_fb) => {
                let mut rtt_dep_main = [false; MAX_RTT_SLOTS];
                let mut rtt_dep_other = [false; MAX_RTT_SLOTS];
                for e in &edges {
                    if let Some(r_idx) = find_rtt(e.consumer_fb, e.consumer_psm) {
                        if e.src_tbp == main_fb {
                            rtt_dep_main[r_idx] = true;
                        } else if let Some(s_idx) = find_rtt(e.src_tbp, e.tex_psm)
                            && s_idx != r_idx
                        {
                            rtt_dep_other[r_idx] = true;
                        }
                    }
                }
                for _ in 0..4 {
                    let mut changed = false;
                    for e in &edges {
                        if let Some(r_idx) = find_rtt(e.consumer_fb, e.consumer_psm)
                            && !rtt_dep_main[r_idx]
                            && let Some(s_idx) = find_rtt(e.src_tbp, e.tex_psm)
                            && rtt_dep_main[s_idx]
                        {
                            rtt_dep_main[r_idx] = true;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }

                for b in &mut self.leaf_buckets_scratch {
                    b.clear();
                }
                for b in &mut self.comp_buckets_scratch {
                    b.clear();
                }
                self.main_indices_scratch.clear();
                self.main_targets_scratch.clear();
                self.main_indices_scratch.reserve(raw_calls.len());
                self.main_targets_scratch.reserve(raw_calls.len());

                #[derive(Clone, Copy)]
                enum FilterDest {
                    Skip,
                    Leaf(usize),
                    Comp(usize),
                    Main(RenderTarget),
                }
                let mut prev_filt_seq = u32::MAX;
                let mut prev_filt_dest = FilterDest::Skip;

                for (raw_i, dc) in raw_calls.iter().enumerate() {
                    let dest = if dc.state_seq == prev_filt_seq && prev_filt_seq != u32::MAX {
                        prev_filt_dest
                    } else {
                        prev_filt_seq = dc.state_seq;
                        let computed = 'classify: {
                            let rt = if dc.fb_base_bytes == main_fb {
                                RenderTarget::MainFb
                            } else if let Some(r_idx) = find_rtt(dc.fb_base_bytes, dc.fb_psm) {
                                RenderTarget::Rtt(r_idx)
                            } else {
                                // A dead color target can still update the GS depth buffer
                                // consumed by later draws on the display target.
                                if dc.test_1.zte
                                    && dc.test_1.ztst != 0
                                    && !dc.zbuf_1.zmsk
                                    && main_depth.aliases(dc)
                                {
                                    break 'classify FilterDest::Main(RenderTarget::MainDepth);
                                }
                                break 'classify FilterDest::Skip;
                            };
                            if dc.textured && !dc.texture_uploaded {
                                // A downsampled PSMT8H mask can follow an intervening
                                // strip that also reads the copied Z indices.
                                if let RenderTarget::Rtt(target) = rt
                                    && dc.tex0.psm == 0x1b
                                    && dc.prim == PrimKind::Sprite
                                    && dc.tex0.tcc
                                    && dc.tex0.tfx == 1
                                    && !dc.alpha_blend
                                    && dc.fb_mask == 0
                                    && gs.presentable_clut(dc.clut_id).is_some()
                                {
                                    if let Some(source) = alpha_mask_source(&raw_calls[..raw_i], dc)
                                        && gs.presentable_clut(raw_calls[source].clut_id).is_some()
                                        && matches!(
                                            gs.presentable_tex_snapshot(
                                                raw_calls[source].tex_snap_id
                                            ),
                                            Some((_, true, _))
                                        )
                                    {
                                        break 'classify FilterDest::Main(
                                            RenderTarget::AlphaMask { target, source },
                                        );
                                    }
                                    let mut prior = &raw_calls[..raw_i];
                                    while let Some((last, rest)) = prior.split_last()
                                        && last.prim == PrimKind::TriStrip
                                        && last.textured
                                        && last.tex0.psm == 0x1b
                                        && last.tex0.tbp0_bytes == dc.tex0.tbp0_bytes
                                        && last.fb_base_bytes == main_fb
                                        && last.zbuf_1.zmsk
                                    {
                                        prior = rest;
                                    }
                                    if let Some(clear) = depth_copy_clear(
                                        prior,
                                        main_depth,
                                        main_fb,
                                        dc.tex0.tbp0_bytes,
                                    ) {
                                        break 'classify FilterDest::Main(
                                            RenderTarget::DepthMask { target, clear },
                                        );
                                    }
                                }
                                if rt == RenderTarget::MainFb
                                    && dc.tex0.psm == 0x1b
                                    && let Some(clear) =
                                        depth_alpha_lookup(dc, &raw_calls[..raw_i], main_depth)
                                    && gs.presentable_clut(dc.clut_id).is_some()
                                {
                                    break 'classify FilterDest::Main(RenderTarget::DepthAlpha(
                                        clear,
                                    ));
                                }
                                if matches!(dc.tex0.psm, 0x30 | 0x31 | 0x32 | 0x3A) {
                                    break 'classify FilterDest::Skip;
                                }
                                if rt == RenderTarget::MainFb
                                    && dc.tex0.psm == 0x1b
                                    && find_rtt(dc.tex0.tbp0_bytes, 0).is_some()
                                    && gs.presentable_clut(dc.clut_id).is_some()
                                    && green_alpha_lookup(dc, &raw_calls[..raw_i])
                                {
                                    break 'classify FilterDest::Main(rt);
                                }
                                if rt != RenderTarget::MainFb
                                    && dc.tex0.tbp0_bytes == dc.fb_base_bytes
                                {
                                    break 'classify FilterDest::Skip;
                                }
                                let is_gpu_rtt = find_rtt(dc.tex0.tbp0_bytes, dc.tex0.psm);
                                let is_alpha_trick = matches!(dc.tex0.psm, 0x1B | 0x24 | 0x2C);
                                let hits_swap_base =
                                    swap_fbs[..swap_fb_len].contains(&dc.tex0.tbp0_bytes);
                                let in_swap_span = swap_fbs[..swap_fb_len].iter().any(|&lo| {
                                    dc.tex0.tbp0_bytes >= lo
                                        && dc.tex0.tbp0_bytes < lo + main_fb_bytes
                                });
                                if (hits_swap_base
                                    && (dc.tex0.tbp0_bytes != main_fb
                                        || !psm_class_matches(main_fb_psm, dc.tex0.psm)))
                                    || (is_alpha_trick && in_swap_span)
                                    || (is_gpu_rtt.is_none()
                                        && (rtt_cands.iter().any(|c| {
                                            c.fb_base == dc.tex0.tbp0_bytes
                                                && !psm_class_matches(c.fb_psm, dc.tex0.psm)
                                        }) || (is_alpha_trick
                                            && rtt_map.iter().any(|&(b, _, _, w, h)| {
                                                let span = (w as usize) * (h as usize) * 4;
                                                dc.tex0.tbp0_bytes >= b
                                                    && dc.tex0.tbp0_bytes < b + span
                                            }))))
                                {
                                    break 'classify FilterDest::Skip;
                                }
                            }
                            match rt {
                                RenderTarget::Rtt(r_idx) if !rtt_dep_main[r_idx] => {
                                    if rtt_dep_other[r_idx] {
                                        FilterDest::Comp(r_idx)
                                    } else {
                                        FilterDest::Leaf(r_idx)
                                    }
                                }
                                _ => FilterDest::Main(rt),
                            }
                        };
                        prev_filt_dest = computed;
                        computed
                    };
                    let idx_u32 = raw_i as u32;
                    match dest {
                        FilterDest::Skip => {}
                        FilterDest::Leaf(r_idx) => self.leaf_buckets_scratch[r_idx].push(idx_u32),
                        FilterDest::Comp(r_idx) => self.comp_buckets_scratch[r_idx].push(idx_u32),
                        FilterDest::Main(rt) => {
                            self.main_indices_scratch.push(idx_u32);
                            self.main_targets_scratch.push(rt);
                            depth_only_draws += u32::from(rt == RenderTarget::MainDepth);
                        }
                    }
                }

                for (r_idx, bucket) in self.leaf_buckets_scratch.iter().enumerate() {
                    if !bucket.is_empty() {
                        draw_targets
                            .resize(draw_targets.len() + bucket.len(), RenderTarget::Rtt(r_idx));
                        filtered_indices.extend_from_slice(bucket);
                    }
                }
                for (r_idx, bucket) in self.comp_buckets_scratch.iter().enumerate() {
                    if !bucket.is_empty() {
                        draw_targets
                            .resize(draw_targets.len() + bucket.len(), RenderTarget::Rtt(r_idx));
                        filtered_indices.extend_from_slice(bucket);
                    }
                }
                filtered_indices.extend_from_slice(&self.main_indices_scratch);
                draw_targets.extend_from_slice(&self.main_targets_scratch);
            }
            None => {
                filtered_indices.extend(0..raw_calls.len() as u32);
                draw_targets.resize(raw_calls.len(), RenderTarget::MainFb);
            }
        }

        let mut call_slots = std::mem::take(&mut self.call_slot_scratch);
        call_slots.clear();
        call_slots.resize(filtered_indices.len(), TexBinding::Cache(0));
        let mut pending = std::mem::take(&mut self.pending_uploads_scratch);
        pending.clear();
        if self.frame_tex_map.len() > MAX_TEX_SLOTS {
            self.frame_tex_map.clear();
        }

        let mut staging_cursor = 0usize;
        let mut unique_tex_count = 0u32;
        let mut frame_seen_slots = [false; MAX_TEX_SLOTS];
        let mut last_tex_key: Option<(FrameTexKey, usize)> = None;
        let mut last_state_tex: Option<(u32, u16, TexBinding)> = None;

        for (i, &raw_idx) in filtered_indices.iter().enumerate() {
            let consumer = &raw_calls[raw_idx as usize];
            let (dc, remap) = if let RenderTarget::AlphaMask { source, .. } = draw_targets[i] {
                (&raw_calls[source], gs.presentable_clut(consumer.clut_id))
            } else {
                (consumer, None)
            };
            if !dc.textured
                || matches!(draw_targets[i], RenderTarget::DepthAlpha(_))
                || (draw_targets[i] == RenderTarget::MainDepth && !depth_alpha_test(dc))
            {
                continue;
            }
            if let Some((ps, psnap, pbind)) = last_state_tex
                && ps == consumer.state_seq
                && psnap == consumer.tex_snap_id
            {
                call_slots[i] = pbind;
                continue;
            }
            if remap.is_none()
                && let Some(main_fb) = target_fb
                && !dc.texture_uploaded
            {
                if dc.tex0.tbp0_bytes == main_fb && psm_class_matches(main_fb_psm, dc.tex0.psm) {
                    call_slots[i] = TexBinding::Feedback;
                    last_state_tex = Some((
                        consumer.state_seq,
                        consumer.tex_snap_id,
                        TexBinding::Feedback,
                    ));
                    continue;
                }
                if let Some(r_idx) = find_rtt(dc.tex0.tbp0_bytes, dc.tex0.psm) {
                    let b = TexBinding::Rtt(r_idx);
                    call_slots[i] = b;
                    last_state_tex = Some((consumer.state_seq, consumer.tex_snap_id, b));
                    continue;
                }
            }
            let green_target = if dc.tex0.psm == 0x1b && !dc.texture_uploaded {
                find_rtt(dc.tex0.tbp0_bytes, 0)
            } else {
                None
            };
            let binding = |slot| match green_target {
                _ if let RenderTarget::DepthMask { clear, .. } = draw_targets[i] => {
                    TexBinding::DepthIndex {
                        palette: slot,
                        clear,
                    }
                }
                Some(target) => TexBinding::GreenAlpha {
                    target,
                    palette: slot,
                },
                None => TexBinding::Cache(slot),
            };
            let tex_snap = gs.presentable_tex_snapshot(dc.tex_snap_id);
            // A CLUT-only binding must not alias a decoded VRAM snapshot.
            let palette_only =
                green_target.is_some() || matches!(draw_targets[i], RenderTarget::DepthMask { .. });
            let snap_key_hash = if let (Some(_), Some((hash, _, _))) = (remap, tex_snap) {
                hash ^ consumer.clut_hash.rotate_left(13) ^ 0x414c_5048_4100_0000
            } else if palette_only {
                dc.clut_hash ^ 0x5041_4c45_5454_4500
            } else {
                tex_snap.map_or(dc.clut_hash, |(h, _, _)| h ^ 0x9E37_79B9_7F4A_7C15)
            };
            let key: FrameTexKey = (
                dc.tex0.tbp0_bytes,
                dc.tex0.cbp_bytes,
                dc.tex0.psm,
                dc.tex0.cpsm,
                dc.tex0.csa,
                dc.tex0.cld,
                dc.tex0.tbw_px,
                dc.tex0.width,
                dc.tex0.height,
                dc.vram_gen,
                snap_key_hash,
            );
            if let Some((prev_k, prev_slot)) = last_tex_key
                && prev_k == key
            {
                let b = binding(prev_slot);
                call_slots[i] = b;
                last_state_tex = Some((consumer.state_seq, consumer.tex_snap_id, b));
                continue;
            }
            if let Some(&(slot_idx, hash)) = self.frame_tex_map.get(&key)
                && self.tex_slots[slot_idx].hash == Some(hash)
            {
                if !frame_seen_slots[slot_idx] {
                    frame_seen_slots[slot_idx] = true;
                    unique_tex_count += 1;
                    self.tex_slots[slot_idx].last_used_frame = frame_id;
                    self.stats.texture_cache_hits += 1;
                }
                last_tex_key = Some((key, slot_idx));
                let b = binding(slot_idx);
                call_slots[i] = b;
                last_state_tex = Some((consumer.state_seq, consumer.tex_snap_id, b));
                continue;
            }

            unique_tex_count += 1;
            let clut_snap = gs.presentable_clut(dc.clut_id);
            let palette = clut_snap.filter(|_| palette_only);
            let hash = if palette.is_some() || remap.is_some() {
                snap_key_hash
            } else if let Some((snap_hash, _, _)) = tex_snap {
                snap_hash
            } else {
                gs.texture_content_hash_with_clut(&dc.tex0, clut_snap)
            };
            if let Some(&slot_idx) = self.tex_hash_map.get(&hash) {
                self.tex_slots[slot_idx].last_used_frame = frame_id;
                frame_seen_slots[slot_idx] = true;
                self.stats.texture_cache_hits += 1;
                self.frame_tex_map.insert(key, (slot_idx, hash));
                last_tex_key = Some((key, slot_idx));
                call_slots[i] = binding(slot_idx);
                continue;
            }

            let (w, h) = if palette.is_some() {
                (256, 1)
            } else {
                (
                    dc.tex0.width.clamp(1, MAX_TEX_DIM),
                    dc.tex0.height.clamp(1, MAX_TEX_DIM),
                )
            };
            let Some(slot_idx) = self.acquire_lru_slot(hash, frame_id, w, h) else {
                // Exhausted this frame only. Retry on the next frame.
                call_slots[i] = TexBinding::Cache(0);
                continue;
            };

            let byte_len = (w as usize) * (h as usize) * 4;
            let aligned_cursor = (staging_cursor + 15) & !15;
            if aligned_cursor + byte_len > TEX_STAGING_BYTES {
                if let Err(e) = self.flush_uploads_now(&pending) {
                    self.filtered_indices_scratch = filtered_indices;
                    self.draw_targets_scratch = draw_targets;
                    self.call_slot_scratch = call_slots;
                    self.pending_uploads_scratch = pending;
                    return Err(e);
                }
                pending.clear();
                staging_cursor = 0;
            }
            let buf_offset = (staging_cursor + 15) & !15;
            if let Err(e) = self.ensure_slot_image(slot_idx, w, h) {
                self.filtered_indices_scratch = filtered_indices;
                self.draw_targets_scratch = draw_targets;
                self.call_slot_scratch = call_slots;
                self.pending_uploads_scratch = pending;
                return Err(e);
            }

            if let Some(table) = palette {
                // Upload the original GS bytes. Alpha is in units of 1/128.
                unsafe {
                    ptr::copy_nonoverlapping(
                        table.as_flattened().as_ptr(),
                        self.tex_staging_mapped.add(buf_offset),
                        byte_len,
                    );
                }
            } else if let Some((_, is_raw, snap_bytes)) = tex_snap
                && !snap_bytes.is_empty()
            {
                if is_raw {
                    let mut decode_buf = std::mem::take(&mut self.tex_decode_scratch);
                    // Combine the two CLUTs before decoding the source. The sprite
                    // modulates alpha by 255 in GS units of 1/128.
                    let mapped = remap.zip(clut_snap).map(|(table, src)| {
                        src.map(|rgba| table[(rgba[3] as usize * 255 / 128).min(255)])
                    });
                    gs.decode_texture_rgba_from_raw_vram(
                        &dc.tex0,
                        mapped.as_ref().or(clut_snap),
                        snap_bytes,
                        &mut decode_buf,
                    );
                    unsafe {
                        ptr::copy_nonoverlapping(
                            decode_buf.as_ptr(),
                            self.tex_staging_mapped.add(buf_offset),
                            byte_len.min(decode_buf.len()),
                        );
                    }
                    self.tex_decode_scratch = decode_buf;
                } else {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            snap_bytes.as_ptr(),
                            self.tex_staging_mapped.add(buf_offset),
                            byte_len.min(snap_bytes.len()),
                        );
                    }
                }
            } else {
                let mut decode_buf = std::mem::take(&mut self.tex_decode_scratch);
                gs.decode_texture_rgba_into_with_clut(&dc.tex0, clut_snap, &mut decode_buf);
                unsafe {
                    ptr::copy_nonoverlapping(
                        decode_buf.as_ptr(),
                        self.tex_staging_mapped.add(buf_offset),
                        byte_len.min(decode_buf.len()),
                    );
                }
                self.tex_decode_scratch = decode_buf;
            }

            pending.push(PendingTexUpload {
                slot_idx,
                buf_offset: buf_offset as u64,
                width: w,
                height: h,
            });
            staging_cursor = buf_offset + byte_len;
            frame_seen_slots[slot_idx] = true;
            self.frame_tex_map.insert(key, (slot_idx, hash));
            last_tex_key = Some((key, slot_idx));
            let b = binding(slot_idx);
            call_slots[i] = b;
            last_state_tex = Some((consumer.state_seq, consumer.tex_snap_id, b));
        }

        self.stats.frame_unique_textures = unique_tex_count;
        self.stats.frame_depth_only_draws = depth_only_draws;
        let result = self.render_draw_calls_internal(
            raw_calls,
            Some(gs),
            Some(&filtered_indices),
            Some(&draw_targets),
            Some(&call_slots),
            &pending,
            out_rgba,
            t_scene,
        );
        self.filtered_indices_scratch = filtered_indices;
        self.draw_targets_scratch = draw_targets;
        self.call_slot_scratch = call_slots;
        self.pending_uploads_scratch = pending;
        result
    }

    /// Rasterizes captured PS2 GS primitives directly on the Vulkan GPU with `D32_SFLOAT`
    /// depth testing, texture sampling (`u_tex`), and hardware alpha/additive blending.
    pub fn render_draw_calls(
        &mut self,
        draw_calls: &[DrawCallRecord],
        out_rgba: Option<&mut Vec<u8>>,
    ) -> Result<u32, String> {
        let t0 = Instant::now();
        let scale = self.upscale.internal_scale.clamp(1, 4);
        let gs_w = self.gs_width.max(1);
        let gs_h = self.gs_height.max(1);
        self.resize(gs_w.saturating_mul(scale), gs_h.saturating_mul(scale))?;
        self.begin_frame_slot()?;
        self.stats.frame_depth_only_draws = 0;
        self.render_draw_calls_internal(draw_calls, None, None, None, None, &[], out_rgba, t0)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_draw_calls_internal(
        &mut self,
        draw_calls: &[DrawCallRecord],
        gs: Option<&GsState>,
        call_indices: Option<&[u32]>,
        draw_targets: Option<&[RenderTarget]>,
        call_slots: Option<&[TexBinding]>,
        pending_uploads: &[PendingTexUpload],
        out_rgba: Option<&mut Vec<u8>>,
        t_start: Instant,
    ) -> Result<u32, String> {
        let fast_verts = gs.map_or(&[][..], GsState::presentable_fast_verts);
        let main_w = self.stats.width;
        let main_h = self.stats.height;
        let gs_w = self.gs_width.max(1);
        let gs_h = self.gs_height.max(1);
        let scale_x = (main_w as f32) / (gs_w as f32);
        let scale_y = (main_h as f32) / (gs_h as f32);

        // SAFETY: begin_frame_slot waited for this buffer's fence. Both frame
        // buffers map MAX_GPU_VERTICES coherent, aligned slots. Finish all host
        // accesses before submitting commands that read them.
        debug_assert!(!self.frames[self.frame_slot].pending);
        let mut vbuf_local = FrameVertices {
            slots: unsafe {
                std::slice::from_raw_parts_mut(self.vbuf_mapped.cast(), MAX_GPU_VERTICES)
            },
            len: 0,
        };
        let push_tri = |vb: &mut FrameVertices<'_>, a: GpuVertex, b: GpuVertex, c: GpuVertex| {
            if vb.len + 3 <= MAX_GPU_VERTICES - 3 {
                vb.push(a);
                vb.push(b);
                vb.push(c);
            }
        };

        let mut chunks = std::mem::take(&mut self.pass_chunks_scratch);
        chunks.clear();
        let mut batch_ops = std::mem::take(&mut self.batch_ops_scratch);
        batch_ops.clear();
        let mut main_fb_dirty_since_snap = false;
        // Chunk that owns the newest MainFb snapshot; later feedback draws sample from it.
        let mut last_snap_chunk: Option<usize> = None;
        type FeedbackSig = (bool, u8, u8, u8, u8, u8, [u8; 4]);
        let mut last_feedback_sig: Option<FeedbackSig> = None;
        let mut last_probe = None;

        let target_logical_dims = |rt: RenderTarget, rtt_slots: &[GpuRttSlot]| -> (u32, u32) {
            match rt {
                RenderTarget::MainFb | RenderTarget::MainDepth | RenderTarget::DepthAlpha(_) => {
                    (gs_w, gs_h)
                }
                RenderTarget::Rtt(r_idx)
                | RenderTarget::DepthMask { target: r_idx, .. }
                | RenderTarget::AlphaMask { target: r_idx, .. } => rtt_slots[r_idx]
                    .gpu
                    .as_ref()
                    .map_or((64, 64), |g| (g.width, g.height)),
            }
        };

        let to_scissor_rect =
            |s: (i32, i32, i32, i32), rt: RenderTarget, tw: u32, th: u32| -> vk::Rect2D {
                let (sx, sy, pw, ph) = if rt == RenderTarget::MainFb {
                    (scale_x, scale_y, main_w as i32, main_h as i32)
                } else {
                    (1.0, 1.0, tw as i32, th as i32)
                };
                let x0 = ((s.0 as f32 * sx).floor() as i32).clamp(0, pw);
                let y0 = ((s.1 as f32 * sy).floor() as i32).clamp(0, ph);
                let x1 = (((s.2 + 1) as f32 * sx).ceil() as i32).clamp(x0, pw);
                let y1 = (((s.3 + 1) as f32 * sy).ceil() as i32).clamp(y0, ph);
                vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    },
                }
            };

        let call_len = call_indices.map_or(draw_calls.len(), |ci| ci.len());
        let inv_total = 0.9 / (call_len.max(1) as f32);

        // O(1) state-sequence cache across consecutive triangles sharing identical GS state!
        #[derive(Clone, Copy)]
        struct FastTriState {
            state_seq: u32,
            rt: RenderTarget,
            tex: TexBinding,
            inv_w2: f32,
            inv_h2: f32,
            uv_sx: f32,
            uv_sy: f32,
            tex_mode: u8,
            z_active: bool,
            depth_only: bool,
            gouraud: bool,
            fog_enable: bool,
        }
        let mut fast_tri: Option<FastTriState> = None;

        for idx in 0..call_len {
            let raw_idx = call_indices.map_or(idx, |ci| ci[idx] as usize);
            let dc = &draw_calls[raw_idx];
            let rt = draw_targets
                .and_then(|t| t.get(idx).copied())
                .unwrap_or(RenderTarget::MainFb);
            let depth_only = rt == RenderTarget::MainDepth
                || (dc.fb_mask == u32::MAX && dc.test_1.zte && !dc.zbuf_1.zmsk);
            let depth_palette = if let RenderTarget::DepthAlpha(clear) = rt {
                gs.and_then(|g| g.presentable_clut(dc.clut_id))
                    .map(|p| (p, clear as usize))
            } else {
                None
            };
            let rt = if matches!(rt, RenderTarget::MainDepth | RenderTarget::DepthAlpha(_)) {
                RenderTarget::MainFb
            } else {
                rt
            };
            let textured =
                dc.textured && depth_palette.is_none() && (!depth_only || depth_alpha_test(dc));
            let tex_binding = if textured {
                call_slots
                    .and_then(|s| s.get(idx).copied())
                    .unwrap_or(TexBinding::Cache(0))
            } else {
                TexBinding::Cache(0)
            };

            let overlay = textured && dc.alpha_blend && dc.zbuf_1.zmsk;
            // Ultra-fast path for consecutive triangles in the same GS state batch (95%+ of draws!):
            // Skips ALL 150 lines of scissor/push_words/blend_mode/BatchOp comparison & packs 3 verts directly!
            if let Some(ft) = fast_tri
                && dc.fast_vert_len == 0
                && dc.state_seq == ft.state_seq
                && rt == ft.rt
                && tex_binding == ft.tex
                && depth_only == ft.depth_only
                && matches!(
                    dc.prim,
                    PrimKind::Triangle | PrimKind::TriStrip | PrimKind::TriFan
                )
                && tex_binding != TexBinding::Feedback
            {
                let [v0, v1, v2] = dc.vertices;
                if visible_triangle(&dc.vertices, overlay)
                    && vbuf_local.len + 3 <= MAX_GPU_VERTICES - 3
                {
                    let painter_z = 0.99 - (idx as f32) * inv_total;
                    let flat_color = if ft.gouraud { None } else { Some(v2.rgba) };
                    for v in [v0, v1, v2] {
                        let c = flat_color.unwrap_or(v.rgba);
                        let z = if ft.z_active {
                            gs_depth(v.z)
                        } else {
                            painter_z
                        };
                        let q = if v.q.is_finite() && v.q.abs() > 1e-7 {
                            v.q
                        } else {
                            1.0
                        };
                        vbuf_local.push(GpuVertex {
                            pos_ndc: [v.fx * ft.inv_w2 - 1.0, v.fy * ft.inv_h2 - 1.0, z],
                            rgba: c,
                            stq: [v.u * ft.uv_sx * q, v.v * ft.uv_sy * q, q],
                            fog_and_tex: GpuVertex::fog_and_tex(v.fog, ft.tex_mode, ft.fog_enable),
                        });
                    }
                    if let Some(cur) = chunks.last_mut()
                        && cur.op_len > 0
                        && let Some(BatchOp::Draw { vertex_count, .. }) =
                            batch_ops.get_mut(cur.op_start + cur.op_len - 1)
                    {
                        *vertex_count += 3;
                    }
                    if rt == RenderTarget::MainFb && !depth_only {
                        main_fb_dirty_since_snap = true;
                    }
                }
                continue;
            }
            fast_tri = None;

            let (tw, th) = target_logical_dims(rt, &self.rtt_slots);
            let w = tw as f32;
            let h = th as f32;

            let rgb_masked = (dc.fb_mask & 0x00FF_FFFF) == 0x00FF_FFFF;
            let alpha_masked = (dc.fb_mask & 0xFF00_0000) == 0xFF00_0000;
            // Honour TEST_1 ZTST=NEVER and flat alpha test rejection
            if dc.test_1.zte && dc.test_1.ztst == 0 {
                continue;
            }
            let alpha_test = if depth_only {
                depth_alpha_test(dc)
            } else {
                dc.test_1.ate && dc.test_1.afail == 0
            };
            if alpha_test && !dc.gouraud && !textured && dc.fast_vert_len == 0 {
                let sample_v = if dc.prim == PrimKind::Sprite {
                    dc.vertices[1]
                } else {
                    dc.vertices[2]
                };
                if !dc.test_1.passes_alpha(sample_v.rgba[3]) {
                    continue;
                }
            }

            let is_depth_clear_sprite = dc.prim == PrimKind::Sprite
                && dc.test_1.zte
                && dc.test_1.ztst == 1
                && !dc.zbuf_1.zmsk
                && !dc.test_1.ate;

            // Skip color-masked passes unless they perform a hardware Z-clear sprite
            if rgb_masked && alpha_masked && !is_depth_clear_sprite && !depth_only {
                continue;
            }

            // Determine whether a fresh MainFb -> Feedback snapshot is needed before this draw
            let probe = if overlay
                && rt == RenderTarget::MainFb
                && gs.is_some_and(|g| g.most_wanted)
                && matches!(tex_binding, TexBinding::Cache(slot) if slot != 0)
            {
                clut_alpha_probe(dc, &draw_calls[..raw_idx])
            } else {
                None
            };
            let mut need_snap = false;
            if tex_binding == TexBinding::Feedback {
                if rt == RenderTarget::MainFb {
                    let sig = (
                        dc.alpha_blend,
                        dc.alpha_1.a,
                        dc.alpha_1.b,
                        dc.alpha_1.c,
                        dc.alpha_1.d,
                        dc.alpha_1.fix,
                        dc.vertices[1].rgba,
                    );
                    if main_fb_dirty_since_snap || last_feedback_sig != Some(sig) {
                        need_snap = true;
                        main_fb_dirty_since_snap = false;
                        last_feedback_sig = Some(sig);
                    }
                } else if main_fb_dirty_since_snap || last_feedback_sig.is_some() {
                    // Self-blended tiles shared the input snapshot, but their
                    // output is the source of the following offscreen pass.
                    need_snap = true;
                    main_fb_dirty_since_snap = false;
                    last_feedback_sig = None;
                }
            } else if rt == RenderTarget::MainFb && !depth_only {
                main_fb_dirty_since_snap = true;
                last_feedback_sig = None;
                need_snap = probe.is_some() && probe != last_probe;
            }
            last_probe = probe;

            // Ensure current PassChunk targets `rt` (and breaks when a feedback snapshot is needed)
            let need_new_chunk = need_snap || chunks.last().is_none_or(|c| c.target != rt);
            if need_snap {
                last_snap_chunk = Some(chunks.len());
            }
            if need_new_chunk {
                chunks.push(PassChunk {
                    target: rt,
                    snapshot_main_fb: need_snap,
                    snap_rect: probe.map(|(_, x, y)| {
                        [
                            x as f32 / gs_w as f32,
                            y as f32 / gs_h as f32,
                            (x + 16) as f32 / gs_w as f32,
                            (y + 16) as f32 / gs_h as f32,
                        ]
                    }),
                    snap_full: false,
                    sampled_rtts: 0,
                    op_start: batch_ops.len(),
                    op_len: 0,
                });
            }
            if let TexBinding::Rtt(r_idx) | TexBinding::GreenAlpha { target: r_idx, .. } =
                tex_binding
                && let Some(cur) = chunks.last_mut()
            {
                cur.sampled_rtts |= 1u16 << r_idx;
            }

            // If this sprite writes depth unconditionally (`ZTST=ALWAYS, !ZMSK`), emit a hardware
            // `vkCmdClearAttachments(DEPTH)` so persistent offscreen RTTs & mid-frame clears reset Z!
            if is_depth_clear_sprite {
                let v0 = dc.vertices[0];
                let v1 = dc.vertices[1];
                let (sx, sy, pw, ph) = if rt == RenderTarget::MainFb {
                    (scale_x, scale_y, main_w as i32, main_h as i32)
                } else {
                    (1.0, 1.0, tw as i32, th as i32)
                };
                let lx0 = v0.fx.min(v1.fx).max(dc.scissor.0 as f32);
                let ly0 = v0.fy.min(v1.fy).max(dc.scissor.1 as f32);
                let lx1 = v0.fx.max(v1.fx).min((dc.scissor.2 + 1) as f32);
                let ly1 = v0.fy.max(v1.fy).min((dc.scissor.3 + 1) as f32);
                let x0 = ((lx0 * sx).ceil() as i32).clamp(0, pw);
                let y0 = ((ly0 * sy).ceil() as i32).clamp(0, ph);
                let x1 = ((lx1 * sx).ceil() as i32).clamp(x0, pw);
                let y1 = ((ly1 * sy).ceil() as i32).clamp(y0, ph);
                if x1 > x0 && y1 > y0 {
                    let clear_z = gs_depth(v1.z);
                    if let Some(cur) = chunks.last_mut() {
                        batch_ops.push(BatchOp::ClearDepth {
                            rect: vk::Rect2D {
                                offset: vk::Offset2D { x: x0, y: y0 },
                                extent: vk::Extent2D {
                                    width: (x1 - x0) as u32,
                                    height: (y1 - y0) as u32,
                                },
                            },
                            depth: clear_z,
                        });
                        cur.op_len += 1;
                    }
                }
                if depth_only || (rgb_masked && alpha_masked) {
                    continue;
                }
            }

            // When sampling a GPU RTT / Feedback target whose logical GS dimensions differ from
            // `dc.tex0.width × height` (e.g. 512×508 MainFb sampled as 512×512), rescale UVs
            // so texel coordinates land on exact physical pixels at ANY internal scale!
            let (uv_sx, uv_sy) = match tex_binding {
                TexBinding::Feedback | TexBinding::DepthIndex { .. } => (
                    (dc.tex0.width.max(1) as f32) / (gs_w as f32),
                    (dc.tex0.height.max(1) as f32) / (gs_h as f32),
                ),
                TexBinding::Rtt(r_idx) | TexBinding::GreenAlpha { target: r_idx, .. } => {
                    let (rw, rh) = target_logical_dims(RenderTarget::Rtt(r_idx), &self.rtt_slots);
                    (
                        (dc.tex0.width.max(1) as f32) / (rw.max(1) as f32),
                        (dc.tex0.height.max(1) as f32) / (rh.max(1) as f32),
                    )
                }
                TexBinding::Cache(_) if matches!(rt, RenderTarget::AlphaMask { .. }) => (
                    dc.tex0.width as f32 / (2 * tw) as f32,
                    dc.tex0.height as f32 / (2 * th) as f32,
                ),
                TexBinding::Cache(_) => (1.0f32, 1.0f32),
            };

            let to_gpu_vert = |v: Vertex,
                               override_rgba: Option<[u8; 4]>,
                               layer_z: f32,
                               tex_mode: u8,
                               fog_enable: bool|
             -> GpuVertex {
                let c = override_rgba.unwrap_or(v.rgba);
                let q = if v.q.is_finite() && v.q.abs() > 1e-7 {
                    v.q
                } else {
                    1.0
                };
                GpuVertex {
                    pos_ndc: [(v.fx / w) * 2.0 - 1.0, (v.fy / h) * 2.0 - 1.0, layer_z],
                    rgba: c,
                    stq: [v.u * uv_sx * q, v.v * uv_sy * q, q],
                    fog_and_tex: GpuVertex::fog_and_tex(v.fog, tex_mode, fog_enable),
                }
            };

            let batch_start = vbuf_local.len as u32;
            let painter_z = 0.99 - (idx as f32) * inv_total;
            let depth_mode = match (dc.test_1.zte, dc.test_1.ztst) {
                _ if depth_palette.is_some() => 1, // GEQUAL, read-only
                (true, 2) => usize::from(dc.zbuf_1.zmsk),
                (true, 3) => 3 + usize::from(dc.zbuf_1.zmsk),
                (true, 1) if !dc.zbuf_1.zmsk && !is_depth_clear_sprite => 5,
                _ => NO_DEPTH,
            };
            let z_active = depth_mode != NO_DEPTH;
            let map_z = |vz: u32| -> f32 { if z_active { gs_depth(vz) } else { painter_z } };
            let tex_mode = if !textured {
                0
            } else if probe.is_some() {
                2 // RGB from the cached texture, alpha from the live visibility test.
            } else {
                match (dc.tex0.tfx, dc.tex0.tcc) {
                    (0, true) => 1,
                    (0, false) => 2,
                    (1, true) => 3,
                    (1, false) => 4,
                    (2, true) => 5,
                    (_, false) => 6,
                    (_, true) => 7,
                }
            };

            let (atst_op, alpha_ref): (u32, f32) = if alpha_test {
                match dc.test_1.atst {
                    0 => (1, 0.0),
                    1 => (0, 0.0),
                    2 => (2, ((dc.test_1.aref as f32) - 0.5).max(0.0) / 128.0),
                    3 => (3, ((dc.test_1.aref as f32) + 0.5) / 128.0),
                    4 => (4, (dc.test_1.aref as f32) / 128.0),
                    5 if dc.test_1.aref > 0 => (5, ((dc.test_1.aref as f32) - 0.5) / 128.0),
                    5 => (0, 0.0),
                    6 => (6, ((dc.test_1.aref as f32) + 0.5) / 128.0),
                    7 => (7, (dc.test_1.aref as f32) / 128.0),
                    _ => (0, 0.0),
                }
            } else {
                (0, 0.0)
            };
            let wms_flag = if textured {
                (dc.clamp_1.wms & 3) as u32
            } else {
                0
            };
            let wmt_flag = if textured {
                (dc.clamp_1.wmt & 3) as u32
            } else {
                0
            };
            let fog_flag = u32::from(dc.fog_enable) << 8;
            // Fragment shader format conversions in gs_prim.frag.
            const GREEN_ALPHA: u32 = 1 << 9;
            const ADD_DST_ALPHA: u32 = 1 << 10;
            const RGB5: u32 = 1 << 11;
            const FILTER_TAPS: u32 = 1 << 12;
            let convert = match tex_binding {
                TexBinding::DepthIndex { clear, .. } => (1 << 13) | ((clear as u32) << 16),
                TexBinding::GreenAlpha { .. } => GREEN_ALPHA,
                TexBinding::Rtt(_) if matches!(dc.tex0.psm, 2 | 10) => RGB5,
                _ => 0,
            };
            let mut pc_flags = atst_op | (wms_flag << 4) | (wmt_flag << 6) | fog_flag | convert;
            let (pc_tex_w, pc_tex_h) = match tex_binding {
                TexBinding::Feedback | TexBinding::DepthIndex { .. } => (gs_w as f32, gs_h as f32),
                TexBinding::Rtt(r_idx) | TexBinding::GreenAlpha { target: r_idx, .. } => {
                    let (rw, rh) = target_logical_dims(RenderTarget::Rtt(r_idx), &self.rtt_slots);
                    (rw.max(1) as f32, rh.max(1) as f32)
                }
                TexBinding::Cache(_) => (dc.tex0.width.max(1) as f32, dc.tex0.height.max(1) as f32),
            };
            if dc.tex1.mmag_linear && convert != 0 {
                pc_flags |= FILTER_TAPS;
            }
            let mut push_words: [u32; 12] = [
                alpha_ref.to_bits(),
                pc_flags,
                pc_tex_w.to_bits(),
                pc_tex_h.to_bits(),
                (dc.clamp_1.minu as f32).to_bits(),
                (dc.clamp_1.maxu as f32).to_bits(),
                (dc.clamp_1.minv as f32).to_bits(),
                (dc.clamp_1.maxv as f32).to_bits(),
                ((dc.fog_col[0] as f32) / 255.0).to_bits(),
                ((dc.fog_col[1] as f32) / 255.0).to_bits(),
                ((dc.fog_col[2] as f32) / 255.0).to_bits(),
                0,
            ];
            let fix_alpha_val = if dc.alpha_blend && dc.alpha_1.c == 2 {
                ((dc.alpha_1.fix as f32) / 128.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let fix_alpha_bits = fix_alpha_val.to_bits();
            let blend_mode = if depth_only {
                0
            } else if rgb_masked {
                11
            } else if dc.alpha_blend {
                let a = dc.alpha_1.a;
                let b = dc.alpha_1.b;
                let c = dc.alpha_1.c;
                let d = dc.alpha_1.d;
                match (a, b, c, d) {
                    (2, 2, _, 0) | (1, 1, _, 0) => {
                        if alpha_masked {
                            1
                        } else {
                            0
                        }
                    }
                    (x, y, _, 1) if x == y => {
                        if alpha_masked {
                            continue;
                        }
                        11
                    }
                    (0, 1, 2, 1) => {
                        if alpha_masked {
                            13
                        } else {
                            12
                        }
                    }
                    (0, 2, 2, 1) => {
                        if alpha_masked {
                            15
                        } else {
                            14
                        }
                    }
                    (2, 0, 2, 1) => 16,
                    (1, 2, 2, 2) => 17,
                    (2, 1, 2, 1) => 18,
                    (1, 0, 2, 2) => {
                        if alpha_masked {
                            21
                        } else {
                            20
                        }
                    }
                    (0, 2, 1, 1) => {
                        if alpha_masked {
                            6
                        } else {
                            23
                        }
                    }
                    (0, 1, 1, 1) => 7,
                    (1, 0, 1, 0) => 8,
                    (1, 2, 0, 2) => 9,
                    (1, 2, 0, 1) if alpha_masked => {
                        push_words[1] |= ADD_DST_ALPHA;
                        22
                    }
                    (2, 1, 0, 1) => 10,
                    (2, 0, _, 1) => 5,
                    (0, 2, _, 1) => {
                        if alpha_masked {
                            19
                        } else {
                            4
                        }
                    }
                    _ if alpha_masked => 3,
                    _ => 2,
                }
            } else if alpha_masked {
                1
            } else {
                0
            };
            let pipe_idx = if let Some((_, x, y)) = probe {
                // These draws never use fog. Its four push words carry the probe instead.
                push_words[8..]
                    .copy_from_slice(&[x as f32, y as f32, scale_x, scale_y].map(f32::to_bits));
                CLUT_ALPHA_PIPELINE
            } else if depth_only {
                DEPTH_ONLY_PIPELINE + (dc.test_1.ztst - 1) as usize
            } else {
                depth_mode * BLEND_VARIANTS + blend_mode
            };

            match dc.prim {
                PrimKind::Sprite => {
                    let v0 = dc.vertices[0];
                    let v1 = dc.vertices[1];
                    let z = map_z(v1.z);
                    let color = Some(v1.rgba);
                    let (x0, u0, x1, u1) = if v0.fx <= v1.fx {
                        (v0.fx, v0.u, v1.fx, v1.u)
                    } else {
                        (v1.fx, v1.u, v0.fx, v0.u)
                    };
                    let (y0, tv0, y1, tv1) = if v0.fy <= v1.fy {
                        (v0.fy, v0.v, v1.fy, v1.v)
                    } else {
                        (v1.fy, v1.v, v0.fy, v0.v)
                    };
                    let tl = Vertex {
                        fx: x0,
                        fy: y0,
                        u: u0,
                        v: tv0,
                        q: 1.0,
                        ..v1
                    };
                    let tr = Vertex {
                        fx: x1,
                        fy: y0,
                        u: u1,
                        v: tv0,
                        q: 1.0,
                        ..v1
                    };
                    let bl = Vertex {
                        fx: x0,
                        fy: y1,
                        u: u0,
                        v: tv1,
                        q: 1.0,
                        ..v1
                    };
                    let br = Vertex {
                        fx: x1,
                        fy: y1,
                        u: u1,
                        v: tv1,
                        q: 1.0,
                        ..v1
                    };
                    let mut emit = |color, z| {
                        let g_tl = to_gpu_vert(tl, color, z, tex_mode, dc.fog_enable);
                        let g_tr = to_gpu_vert(tr, color, z, tex_mode, dc.fog_enable);
                        let g_bl = to_gpu_vert(bl, color, z, tex_mode, dc.fog_enable);
                        let g_br = to_gpu_vert(br, color, z, tex_mode, dc.fog_enable);
                        push_tri(&mut vbuf_local, g_tl, g_tr, g_br);
                        push_tri(&mut vbuf_local, g_tl, g_br, g_bl);
                    };
                    if let Some((palette, clear)) = depth_palette {
                        // The clear index covers Z > 65535. Overwrite descending
                        // runs of equal alpha using the existing read-only Z test.
                        let mut alpha = palette[clear][3];
                        emit(Some(palette[clear]), gs_depth(u32::MAX));
                        for (index, entry) in palette.iter().enumerate().rev() {
                            if entry[3] != alpha {
                                emit(Some(*entry), gs_depth((index as u32) * 256 + 255));
                                alpha = entry[3];
                            }
                        }
                    } else {
                        emit(color, z);
                    }
                }
                PrimKind::Triangle | PrimKind::TriStrip | PrimKind::TriFan => {
                    if dc.fast_vert_len >= 3 {
                        let start = dc.fast_vert_start as usize;
                        let end = (start + dc.fast_vert_len as usize).min(fast_verts.len());
                        let fvs = &fast_verts[start..end];
                        emit_fast_verts_batch(
                            &mut vbuf_local,
                            fvs,
                            dc.prim,
                            2.0 / w,
                            2.0 / h,
                            uv_sx,
                            uv_sy,
                            z_active,
                            painter_z,
                            tex_mode,
                            dc.gouraud,
                            dc.fog_enable,
                            overlay,
                        );
                    } else {
                        let [v0, v1, v2] = dc.vertices;
                        if visible_triangle(&dc.vertices, overlay) {
                            let flat_color = if dc.gouraud { None } else { Some(v2.rgba) };
                            push_tri(
                                &mut vbuf_local,
                                to_gpu_vert(v0, flat_color, map_z(v0.z), tex_mode, dc.fog_enable),
                                to_gpu_vert(v1, flat_color, map_z(v1.z), tex_mode, dc.fog_enable),
                                to_gpu_vert(v2, flat_color, map_z(v2.z), tex_mode, dc.fog_enable),
                            );
                        }
                    }
                }
                PrimKind::Line | PrimKind::LineStrip => {
                    let v0 = dc.vertices[0];
                    let v1 = dc.vertices[1];
                    let flat_color = if dc.gouraud { None } else { Some(v1.rgba) };
                    let dx = v1.fx - v0.fx;
                    let dy = v1.fy - v0.fy;
                    let len = (dx * dx + dy * dy).sqrt().max(1.0);
                    let cx = 1.0 / w;
                    let cy = 1.0 / h;
                    let nx = (-dy / len) * cx;
                    let ny = (dx / len) * cy;
                    let mut g0 = to_gpu_vert(v0, flat_color, map_z(v0.z), tex_mode, dc.fog_enable);
                    g0.pos_ndc[0] += cx;
                    g0.pos_ndc[1] += cy;
                    let mut g1 = g0;
                    let mut g2 = to_gpu_vert(v1, flat_color, map_z(v1.z), tex_mode, dc.fog_enable);
                    g2.pos_ndc[0] += cx;
                    g2.pos_ndc[1] += cy;
                    let mut g3 = g2;
                    g0.pos_ndc[0] -= nx;
                    g0.pos_ndc[1] -= ny;
                    g1.pos_ndc[0] += nx;
                    g1.pos_ndc[1] += ny;
                    g2.pos_ndc[0] -= nx;
                    g2.pos_ndc[1] -= ny;
                    g3.pos_ndc[0] += nx;
                    g3.pos_ndc[1] += ny;
                    push_tri(&mut vbuf_local, g0, g1, g3);
                    push_tri(&mut vbuf_local, g0, g3, g2);
                }
                PrimKind::Point => {
                    let v0 = dc.vertices[0];
                    let z = map_z(v0.z);
                    let px_w = 2.0 / w;
                    let px_h = 2.0 / h;
                    let tl = to_gpu_vert(v0, Some(v0.rgba), z, tex_mode, dc.fog_enable);
                    let mut tr = tl;
                    tr.pos_ndc[0] += px_w;
                    let mut bl = tl;
                    bl.pos_ndc[1] += px_h;
                    let mut br = tl;
                    br.pos_ndc[0] += px_w;
                    br.pos_ndc[1] += px_h;
                    push_tri(&mut vbuf_local, tl, tr, br);
                    push_tri(&mut vbuf_local, tl, br, bl);
                }
                _ => {}
            }
            let emitted = (vbuf_local.len as u32) - batch_start;
            if emitted > 0
                && tex_binding == TexBinding::Feedback
                && let Some(snap) = last_snap_chunk.and_then(|i| chunks.get_mut(i))
                && !snap.snap_full
            {
                match feedback_sample_bounds(
                    vbuf_local.since(batch_start as usize),
                    dc.clamp_1.wms,
                    dc.clamp_1.wmt,
                ) {
                    Some(b) => {
                        snap.snap_rect = Some(match snap.snap_rect {
                            Some(r) => [
                                r[0].min(b[0]),
                                r[1].min(b[1]),
                                r[2].max(b[2]),
                                r[3].max(b[3]),
                            ],
                            None => b,
                        });
                    }
                    None => snap.snap_full = true,
                }
            }
            if emitted > 0
                && let Some(cur) = chunks.last_mut()
            {
                let sc = to_scissor_rect(dc.scissor, rt, tw, th);
                let linear = textured
                    && dc.tex1.mmag_linear
                    && !matches!(tex_binding, TexBinding::DepthIndex { .. });
                let repeat_u = textured && dc.clamp_1.wms == 0;
                let repeat_v = textured && dc.clamp_1.wmt == 0;
                let mut sampler_idx =
                    (linear as usize) | ((repeat_u as usize) << 1) | ((repeat_v as usize) << 2);
                // Preserve the bilinear footprint of tiled screen noise.
                let tiled_overlay = linear
                    && overlay
                    && repeat_u
                    && repeat_v
                    && dc.fast_vert_len == 0
                    && dc.vertices[0].z == dc.vertices[1].z
                    && dc.vertices[1].z == dc.vertices[2].z;
                let smooth_3d = self.upscale.smooth_3d_textures
                    && self.upscale.internal_scale > 1
                    && rt == RenderTarget::MainFb
                    && !depth_only
                    && textured
                    && !linear
                    && (!dc.test_1.ate || dc.test_1.atst == 1)
                    && !dc.alpha_blend
                    && !dc.test_1.date
                    && dc.clamp_1.wms < 2
                    && dc.clamp_1.wmt < 2
                    && matches!(tex_binding, TexBinding::Cache(slot) if slot != 0)
                    && matches!(
                        dc.prim,
                        PrimKind::Triangle | PrimKind::TriStrip | PrimKind::TriFan
                    );
                if tiled_overlay || smooth_3d {
                    sampler_idx += LINEAR_MAGNIFICATION;
                }
                let merged = if cur.op_len > 0
                    && let Some(BatchOp::Draw {
                        scissor: l_sc,
                        tex: l_tex,
                        sampler_idx: l_samp,
                        pipe_idx: l_pipe,
                        fix_alpha_bits: l_fix,
                        push_words: l_push,
                        vertex_count: l_vc,
                        ..
                    }) = batch_ops.get_mut(cur.op_start + cur.op_len - 1)
                    && *l_sc == sc
                    && *l_tex == tex_binding
                    && *l_samp == sampler_idx
                    && *l_pipe == pipe_idx
                    && *l_fix == fix_alpha_bits
                    && *l_push == push_words
                {
                    *l_vc += emitted;
                    true
                } else {
                    false
                };
                if !merged {
                    batch_ops.push(BatchOp::Draw {
                        scissor: sc,
                        tex: tex_binding,
                        sampler_idx,
                        pipe_idx,
                        fix_alpha_bits,
                        push_words,
                        first_vertex: batch_start,
                        vertex_count: emitted,
                    });
                    cur.op_len += 1;
                }
                if matches!(
                    dc.prim,
                    PrimKind::Triangle | PrimKind::TriStrip | PrimKind::TriFan
                ) && tex_binding != TexBinding::Feedback
                    && !(alpha_test && !dc.gouraud && !textured)
                {
                    fast_tri = Some(FastTriState {
                        state_seq: dc.state_seq,
                        rt,
                        tex: tex_binding,
                        inv_w2: 2.0 / w,
                        inv_h2: 2.0 / h,
                        uv_sx,
                        uv_sy,
                        tex_mode,
                        z_active,
                        depth_only,
                        gouraud: dc.gouraud,
                        fog_enable: dc.fog_enable,
                    });
                }
            }
        }

        let scene_vert_count = vbuf_local.len;
        // Force final MainFb alpha = 1.0 across the full viewport after all DST_ALPHA
        // draws complete so BGRA compositors (GPUI/Wayland) and DMA-BUF exports stay opaque.
        // Skip when FSR output is active since FSR shaders always write alpha = 1.0!
        let fsr_forces_opaque = self.stats.fsr.enabled();
        if !fsr_forces_opaque && vbuf_local.len > 0 && vbuf_local.len + 3 <= MAX_GPU_VERTICES {
            let alpha_start = vbuf_local.len as u32;
            let make_v = |x: f32, y: f32| GpuVertex {
                pos_ndc: [x, y, 0.0],
                rgba: [0, 0, 0, 128],
                stq: [0.0, 0.0, 1.0],
                fog_and_tex: [255, 0, 0, 0],
            };
            vbuf_local.push(make_v(-1.0, -1.0));
            vbuf_local.push(make_v(3.0, -1.0));
            vbuf_local.push(make_v(-1.0, 3.0));
            let op = BatchOp::Draw {
                scissor: vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: main_w,
                        height: main_h,
                    },
                },
                tex: TexBinding::Cache(0),
                sampler_idx: 0,
                pipe_idx: NO_DEPTH * BLEND_VARIANTS + 11,
                fix_alpha_bits: 1.0f32.to_bits(),
                push_words: [0u32; 12],
                first_vertex: alpha_start,
                vertex_count: 3,
            };
            if let Some(last) = chunks.last_mut()
                && last.target == RenderTarget::MainFb
            {
                batch_ops.push(op);
                last.op_len += 1;
            } else {
                let op_start = batch_ops.len();
                batch_ops.push(op);
                chunks.push(PassChunk {
                    target: RenderTarget::MainFb,
                    snapshot_main_fb: false,
                    snap_rect: None,
                    snap_full: false,
                    sampled_rtts: 0,
                    op_start,
                    op_len: 1,
                });
            }
        }

        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            },
        ];

        unsafe {
            self.device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e}"))?;
            self.device
                .begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_command_buffer: {e}"))?;
        }

        // The previous frame may still execute on the queue: order all of its attachment,
        // sampling and transfer accesses before this frame touches the shared images.
        unsafe {
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
        // Record all new CPU->GPU texture uploads BEFORE entering any RenderPass!
        self.record_pending_uploads(pending_uploads);

        let mut main_fb_started = false;
        let mut rtt_layouts = [vk::ImageLayout::UNDEFINED; MAX_RTT_SLOTS];
        let mut rtt_inited = [false; MAX_RTT_SLOTS];
        for (i, slot) in self.rtt_slots.iter().enumerate() {
            if let Some(gpu) = &slot.gpu {
                rtt_layouts[i] = gpu.last_layout;
                rtt_inited[i] = gpu.initialized;
            }
        }

        // If no MainFb chunks exist (empty frame), still run one CLEAR pass on MainFb.
        if !chunks.iter().any(|c| c.target == RenderTarget::MainFb) {
            chunks.push(PassChunk {
                target: RenderTarget::MainFb,
                snapshot_main_fb: false,
                snap_rect: None,
                snap_full: false,
                sampled_rtts: 0,
                op_start: batch_ops.len(),
                op_len: 0,
            });
        }

        // The newest snapshot outlives the frame: draws in the next frame may sample it before
        // taking their own, so it stays a full copy to keep the previous contents exact.
        if let Some(last) = chunks.iter_mut().rev().find(|c| c.snapshot_main_fb) {
            last.snap_full = true;
        }
        for chunk in &chunks {
            // 1. Snapshot MainFb -> Feedback image if requested by this chunk
            let snap_copy = if !chunk.snapshot_main_fb {
                None
            } else if chunk.snap_full || !self.feedback.ready {
                Some(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: main_w,
                        height: main_h,
                    },
                })
            } else {
                chunk
                    .snap_rect
                    .map(|r| feedback_copy_rect(r, main_w, main_h, scale_x.max(scale_y)))
                    .filter(|r| r.extent.width > 0 && r.extent.height > 0)
            };
            if let Some(copy_rect) = snap_copy {
                if !main_fb_started {
                    let rp_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(self.render_pass)
                        .framebuffer(self.framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: main_w,
                                height: main_h,
                            },
                        })
                        .clear_values(&clear_values);
                    unsafe {
                        self.device.cmd_begin_render_pass(
                            self.cmd_buf,
                            &rp_begin,
                            vk::SubpassContents::INLINE,
                        );
                        self.device.cmd_end_render_pass(self.cmd_buf);
                    }
                    main_fb_started = true;
                }
                self.cmd_image_barrier(
                    self.image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
                let full_copy =
                    copy_rect.extent.width == main_w && copy_rect.extent.height == main_h;
                self.cmd_image_barrier(
                    self.feedback.image,
                    if full_copy || !self.feedback.ready {
                        vk::ImageLayout::UNDEFINED
                    } else {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::VERTEX_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                let img_copy = [vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offset: vk::Offset3D {
                        x: copy_rect.offset.x,
                        y: copy_rect.offset.y,
                        z: 0,
                    },
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offset: vk::Offset3D {
                        x: copy_rect.offset.x,
                        y: copy_rect.offset.y,
                        z: 0,
                    },
                    extent: vk::Extent3D {
                        width: copy_rect.extent.width,
                        height: copy_rect.extent.height,
                        depth: 1,
                    },
                }];
                unsafe {
                    self.device.cmd_copy_image(
                        self.cmd_buf,
                        self.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.feedback.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &img_copy,
                    );
                }
                self.cmd_image_barrier(
                    self.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                );
                self.cmd_image_barrier(
                    self.feedback.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::VERTEX_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
                self.feedback.ready = true;
            }

            // 2. Transition every offscreen RTT sampled in this chunk to SHADER_READ_ONLY_OPTIMAL
            let mut mask = chunk.sampled_rtts;
            while mask != 0 {
                let s_idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(gpu) = &self.rtt_slots[s_idx].gpu
                    && rtt_layouts[s_idx] != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                {
                    if !rtt_inited[s_idx] {
                        let rp_begin = vk::RenderPassBeginInfo::default()
                            .render_pass(self.render_pass)
                            .framebuffer(gpu.framebuffer)
                            .render_area(vk::Rect2D {
                                offset: vk::Offset2D { x: 0, y: 0 },
                                extent: vk::Extent2D {
                                    width: gpu.width,
                                    height: gpu.height,
                                },
                            })
                            .clear_values(&clear_values);
                        unsafe {
                            self.device.cmd_begin_render_pass(
                                self.cmd_buf,
                                &rp_begin,
                                vk::SubpassContents::INLINE,
                            );
                            self.device.cmd_end_render_pass(self.cmd_buf);
                        }
                        rtt_inited[s_idx] = true;
                        rtt_layouts[s_idx] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    }
                    self.cmd_image_barrier(
                        gpu.image,
                        rtt_layouts[s_idx],
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    );
                    rtt_layouts[s_idx] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
            }

            let reads_depth = matches!(chunk.target, RenderTarget::DepthMask { .. });
            if reads_depth && !main_fb_started {
                continue;
            }
            let tests = vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
            if reads_depth {
                self.cmd_image_barrier(
                    self.depth_image,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    tests,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
            }
            // 3. Prepare render target layout & select CLEAR vs LOAD render pass
            let (rp, fb, extent) = match chunk.target {
                RenderTarget::MainFb | RenderTarget::MainDepth | RenderTarget::DepthAlpha(_) => {
                    let rp = if main_fb_started {
                        self.render_pass_load
                    } else {
                        main_fb_started = true;
                        self.render_pass
                    };
                    (
                        rp,
                        self.framebuffer,
                        vk::Extent2D {
                            width: main_w,
                            height: main_h,
                        },
                    )
                }
                RenderTarget::Rtt(r_idx)
                | RenderTarget::DepthMask { target: r_idx, .. }
                | RenderTarget::AlphaMask { target: r_idx, .. } => {
                    let gpu = self.rtt_slots[r_idx].gpu.as_ref().unwrap();
                    let rp = if rtt_inited[r_idx] {
                        if rtt_layouts[r_idx] != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                            self.cmd_image_barrier(
                                gpu.image,
                                rtt_layouts[r_idx],
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                                vk::PipelineStageFlags::FRAGMENT_SHADER,
                                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                                vk::AccessFlags::SHADER_READ,
                                vk::AccessFlags::COLOR_ATTACHMENT_READ
                                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                            );
                        }
                        self.render_pass_load
                    } else {
                        rtt_inited[r_idx] = true;
                        self.render_pass
                    };
                    rtt_layouts[r_idx] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    (
                        rp,
                        gpu.framebuffer,
                        vk::Extent2D {
                            width: gpu.width,
                            height: gpu.height,
                        },
                    )
                }
            };

            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(rp)
                .framebuffer(fb)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(&clear_values);

            unsafe {
                self.device.cmd_begin_render_pass(
                    self.cmd_buf,
                    &rp_begin,
                    vk::SubpassContents::INLINE,
                );
                if chunk.op_len > 0 {
                    let [x, y] = if chunk.target == RenderTarget::MainFb {
                        self.temporal
                            .as_ref()
                            .map_or([0.0; 2], temporal::Temporal::jitter)
                    } else {
                        [0.0; 2]
                    };
                    // GS samples at integer coordinates, Vulkan at pixel centers.
                    // Bias by less than one GS subpixel to keep exact edges inside.
                    let center = 0.5 - 0.05 / 16.0;
                    let dyn_viewport = [vk::Viewport {
                        x: x + center,
                        y: y + center,
                        width: extent.width as f32,
                        height: extent.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }];
                    self.device.cmd_set_viewport(self.cmd_buf, 0, &dyn_viewport);
                    self.device
                        .cmd_bind_vertex_buffers(self.cmd_buf, 0, &[self.vbuf], &[0]);

                    let mut bound_pipe: Option<usize> = None;
                    let mut bound_ds = None;
                    let mut bound_palette = None;
                    let mut bound_scissor: Option<vk::Rect2D> = None;
                    let mut bound_push: Option<[u32; 12]> = None;
                    let mut bound_fix: Option<u32> = None;

                    for op in &batch_ops[chunk.op_start..chunk.op_start + chunk.op_len] {
                        match *op {
                            BatchOp::ClearDepth { rect, depth } => {
                                let att = [vk::ClearAttachment {
                                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                                    color_attachment: 0,
                                    clear_value: vk::ClearValue {
                                        depth_stencil: vk::ClearDepthStencilValue {
                                            depth,
                                            stencil: 0,
                                        },
                                    },
                                }];
                                let clr_rect = [vk::ClearRect {
                                    rect,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                }];
                                self.device
                                    .cmd_clear_attachments(self.cmd_buf, &att, &clr_rect);
                            }
                            BatchOp::Draw {
                                scissor,
                                tex,
                                sampler_idx,
                                pipe_idx,
                                fix_alpha_bits,
                                push_words,
                                first_vertex,
                                vertex_count,
                            } => {
                                if bound_pipe != Some(pipe_idx) {
                                    self.device.cmd_bind_pipeline(
                                        self.cmd_buf,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        self.pipelines[pipe_idx],
                                    );
                                    bound_pipe = Some(pipe_idx);
                                }
                                let visibility = pipe_idx == CLUT_ALPHA_PIPELINE;
                                let ds_key = (tex, sampler_idx, visibility);
                                if bound_ds != Some(ds_key) {
                                    let image = match tex {
                                        TexBinding::Cache(slot) => self.tex_slots[slot].image_set,
                                        TexBinding::Rtt(slot)
                                        | TexBinding::GreenAlpha { target: slot, .. } => {
                                            self.rtt_slots[slot].image_set
                                        }
                                        TexBinding::Feedback => self.feedback.image_set,
                                        TexBinding::DepthIndex { .. } => self.depth_set,
                                    };
                                    let palette = match tex {
                                        TexBinding::GreenAlpha { palette, .. }
                                        | TexBinding::DepthIndex { palette, .. } => {
                                            self.tex_slots[palette].image_set
                                        }
                                        _ if visibility => self.feedback.image_set,
                                        _ => self.tex_slots[0].image_set,
                                    };
                                    if bound_palette != Some(palette) {
                                        self.device.cmd_bind_descriptor_sets(
                                            self.cmd_buf,
                                            vk::PipelineBindPoint::GRAPHICS,
                                            self.pipeline_layout,
                                            2,
                                            &[palette],
                                            &[],
                                        );
                                        bound_palette = Some(palette);
                                    }
                                    let sets = [image, self.sampler_sets[sampler_idx]];
                                    let (first, updated_sets) = match bound_ds {
                                        Some((old_tex, _, _)) if old_tex == tex => (1, &sets[1..]),
                                        Some((_, old_sampler, _)) if old_sampler == sampler_idx => {
                                            (0, &sets[..1])
                                        }
                                        _ => (0, &sets[..]),
                                    };
                                    self.device.cmd_bind_descriptor_sets(
                                        self.cmd_buf,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        self.pipeline_layout,
                                        first,
                                        updated_sets,
                                        &[],
                                    );
                                    bound_ds = Some(ds_key);
                                }
                                if bound_scissor != Some(scissor) {
                                    self.device.cmd_set_scissor(self.cmd_buf, 0, &[scissor]);
                                    bound_scissor = Some(scissor);
                                }
                                if bound_fix != Some(fix_alpha_bits) {
                                    let f = f32::from_bits(fix_alpha_bits);
                                    self.device
                                        .cmd_set_blend_constants(self.cmd_buf, &[f, f, f, f]);
                                    bound_fix = Some(fix_alpha_bits);
                                }
                                if bound_push != Some(push_words) {
                                    let mut bytes = [0u8; 48];
                                    for (wi, &word) in push_words.iter().enumerate() {
                                        bytes[wi * 4..wi * 4 + 4]
                                            .copy_from_slice(&word.to_le_bytes());
                                    }
                                    self.device.cmd_push_constants(
                                        self.cmd_buf,
                                        self.pipeline_layout,
                                        GS_STAGES,
                                        0,
                                        &bytes,
                                    );
                                    bound_push = Some(push_words);
                                }
                                self.device.cmd_draw(
                                    self.cmd_buf,
                                    vertex_count,
                                    1,
                                    first_vertex,
                                    0,
                                );
                            }
                        }
                    }
                }
                self.device.cmd_end_render_pass(self.cmd_buf);
            }
            if reads_depth {
                self.cmd_image_barrier(
                    self.depth_image,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    tests,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                );
            }
        }

        self.pass_chunks_scratch = chunks;
        self.batch_ops_scratch = batch_ops;

        // Persist updated RTT initialization & layout states across frames
        for (i, slot) in self.rtt_slots.iter_mut().enumerate() {
            if let Some(gpu) = &mut slot.gpu {
                gpu.initialized = rtt_inited[i];
                gpu.last_layout = rtt_layouts[i];
            }
        }

        // Optional temporal FSR, spatial filter or bilinear output upscale pass
        // executed inside the exact same single `vkQueueSubmit`.
        let out_w = self.stats.output_width;
        let out_h = self.stats.output_height;
        let out_bytes = (out_w as usize) * (out_h as usize) * 4;
        let mut final_image = self.image;
        let mut final_image_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;

        if let Some(t) = self.temporal.as_mut() {
            final_image = t.record(
                self.cmd_buf,
                self.image,
                self.depth_image,
                self.upscale.fsr_sharpness,
            )?;
            final_image_layout = vk::ImageLayout::GENERAL;
        } else if let Some(fsr) = &self.fsr_targets {
            let need_spatial = out_w != main_w || out_h != main_h;
            if self.stats.fsr.enabled() {
                self.cmd_image_barrier(
                    self.image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
                let out_vp = [vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: out_w as f32,
                    height: out_h as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                let out_sc = [vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: out_w,
                        height: out_h,
                    },
                }];

                if need_spatial {
                    // Single-pass fused AMD FSR 1.0 (EASU + RCAS) straight into `fsr.out_fb`!
                    // Halves 1080p memory bandwidth on iGPUs by avoiding the intermediate 1080p pass.
                    let easu_rp = vk::RenderPassBeginInfo::default()
                        .render_pass(self.fsr_render_pass)
                        .framebuffer(fsr.out_fb)
                        .render_area(out_sc[0]);
                    let easu_vals: [f32; 8] = [
                        main_w as f32,
                        main_h as f32,
                        1.0 / (main_w as f32),
                        1.0 / (main_h as f32),
                        self.upscale.fsr_sharpness,
                        0.0,
                        1.0 / (out_w as f32),
                        1.0 / (out_h as f32),
                    ];
                    let mut easu_bytes = [0u8; 32];
                    for (wi, &f) in easu_vals.iter().enumerate() {
                        easu_bytes[wi * 4..wi * 4 + 4].copy_from_slice(&f.to_le_bytes());
                    }
                    unsafe {
                        self.device.cmd_begin_render_pass(
                            self.cmd_buf,
                            &easu_rp,
                            vk::SubpassContents::INLINE,
                        );
                        self.device.cmd_bind_pipeline(
                            self.cmd_buf,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.fsr_easu_pipeline,
                        );
                        self.device.cmd_set_viewport(self.cmd_buf, 0, &out_vp);
                        self.device.cmd_set_scissor(self.cmd_buf, 0, &out_sc);
                        self.device.cmd_bind_descriptor_sets(
                            self.cmd_buf,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.fsr_pipeline_layout,
                            0,
                            &[self.fsr_src_ds, self.sampler_sets[1]],
                            &[],
                        );
                        self.device.cmd_push_constants(
                            self.cmd_buf,
                            self.fsr_pipeline_layout,
                            vk::ShaderStageFlags::FRAGMENT,
                            0,
                            &easu_bytes,
                        );
                        self.device.cmd_draw(self.cmd_buf, 3, 1, 0, 0);
                        self.device.cmd_end_render_pass(self.cmd_buf);
                    }
                } else {
                    // 1:1 resolution with FSR enabled: standalone 5-tap RCAS sharpening pass
                    let rcas_rp = vk::RenderPassBeginInfo::default()
                        .render_pass(self.fsr_render_pass)
                        .framebuffer(fsr.out_fb)
                        .render_area(out_sc[0]);
                    let rcas_vals: [f32; 4] = [
                        1.0 / (out_w as f32),
                        1.0 / (out_h as f32),
                        self.upscale.fsr_sharpness,
                        0.0,
                    ];
                    let mut rcas_bytes = [0u8; 16];
                    for (wi, &f) in rcas_vals.iter().enumerate() {
                        rcas_bytes[wi * 4..wi * 4 + 4].copy_from_slice(&f.to_le_bytes());
                    }
                    unsafe {
                        self.device.cmd_begin_render_pass(
                            self.cmd_buf,
                            &rcas_rp,
                            vk::SubpassContents::INLINE,
                        );
                        self.device.cmd_bind_pipeline(
                            self.cmd_buf,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.fsr_rcas_pipeline,
                        );
                        self.device.cmd_set_viewport(self.cmd_buf, 0, &out_vp);
                        self.device.cmd_set_scissor(self.cmd_buf, 0, &out_sc);
                        self.device.cmd_bind_descriptor_sets(
                            self.cmd_buf,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.fsr_pipeline_layout,
                            0,
                            &[self.fsr_src_ds, self.sampler_sets[1]],
                            &[],
                        );
                        self.device.cmd_push_constants(
                            self.cmd_buf,
                            self.fsr_pipeline_layout,
                            vk::ShaderStageFlags::FRAGMENT,
                            0,
                            &rcas_bytes,
                        );
                        self.device.cmd_draw(self.cmd_buf, 3, 1, 0, 0);
                        self.device.cmd_end_render_pass(self.cmd_buf);
                    }
                }
                final_image = fsr.out_image;
                final_image_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            } else if need_spatial {
                // Hardware bilinear upscale when output resolution differs and FSR is off
                self.cmd_image_barrier(
                    self.image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
                self.cmd_image_barrier(
                    fsr.out_image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                let blit = [vk::ImageBlit {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offsets: [
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: main_w as i32,
                            y: main_h as i32,
                            z: 1,
                        },
                    ],
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offsets: [
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: out_w as i32,
                            y: out_h as i32,
                            z: 1,
                        },
                    ],
                }];
                unsafe {
                    self.device.cmd_blit_image(
                        self.cmd_buf,
                        self.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        fsr.out_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &blit,
                        vk::Filter::LINEAR,
                    );
                }
                final_image = fsr.out_image;
                final_image_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            }
        }

        if out_rgba.is_some() || self.presents_directly() {
            let (src_stage, src_access) = if final_image_layout == vk::ImageLayout::GENERAL {
                (
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                )
            } else if final_image_layout == vk::ImageLayout::TRANSFER_DST_OPTIMAL {
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                )
            } else {
                (
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
            };
            self.cmd_image_barrier(
                final_image,
                final_image_layout,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_stage,
                vk::PipelineStageFlags::TRANSFER,
                src_access,
                vk::AccessFlags::TRANSFER_READ,
            );
        }
        if out_rgba.is_some() {
            let final_copy = [vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width: out_w,
                    height: out_h,
                    depth: 1,
                },
            }];
            unsafe {
                self.device.cmd_copy_image_to_buffer(
                    self.cmd_buf,
                    final_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.readback_buffer(self.frame_slot).0,
                    &final_copy,
                );
            }
        }

        let prep_us = t_start.elapsed().as_micros() as u64;
        self.submit_commands(final_image, out_w, out_h)?;
        if let Some(out) = out_rgba {
            let copy_len = out_bytes.min(self.staging_size);
            if self.async_readback {
                // Deliver the previous frame instead: it ran while this one was prepared.
                self.frames[self.frame_slot].readback_len = Some(copy_len);
                let prev = (self.frame_slot + 1) % FRAMES_IN_FLIGHT;
                out.clear();
                if let Some(len) = self.frames[prev].readback_len.take() {
                    self.wait_frame_slot(prev)?;
                    self.copy_completed_readback(prev, out, len);
                }
            } else {
                self.wait_frame_slot(self.frame_slot)?;
                self.copy_completed_readback(self.frame_slot, out, copy_len);
            }
        }
        // Time this frame spent blocked on GPU completion (previous slot, resources, readback).
        let gpu_us = self.frame_wait_us;

        let tris = (scene_vert_count / 3) as u32;
        self.stats.frames_submitted += 1;
        self.stats.gpu_triangles_drawn += tris as u64;
        self.stats.last_prep_us = prep_us;
        self.stats.last_gpu_us = gpu_us;
        self.stats.last_submit_us = t_start.elapsed().as_micros() as u64;
        Ok(tris)
    }

    fn submit_commands(
        &mut self,
        _image: vk::Image,
        _width: u32,
        _height: u32,
    ) -> Result<(), String> {
        let cbs = [self.cmd_buf];
        let submit = vk::SubmitInfo::default().command_buffers(&cbs);
        #[cfg(target_os = "linux")]
        let frame = match &mut self.presenter {
            Some(presenter) => presenter.acquire(self.frame_slot)?,
            None => None,
        };
        #[cfg(target_os = "linux")]
        let submit = if let Some(frame) = &frame {
            frame.record_blit(self, _image, _width, _height);
            submit
                .wait_semaphores(std::slice::from_ref(&frame.acquired))
                .wait_dst_stage_mask(&[vk::PipelineStageFlags::TRANSFER])
                .signal_semaphores(std::slice::from_ref(&frame.ready))
        } else {
            submit
        };
        unsafe {
            self.device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| format!("end_command_buffer: {e}"))?;
            self.device
                .queue_submit(self.queue, &[submit], self.fence)
                .map_err(|e| format!("vkQueueSubmit: {e}"))?;
        }
        self.frames[self.frame_slot].pending = true;
        #[cfg(target_os = "linux")]
        if let (Some(frame), Some(presenter)) = (frame, &mut self.presenter) {
            presenter.present(self.queue, frame)?;
        }
        Ok(())
    }

    /// Uploads a raw RGBA8888 framebuffer directly to GPU VRAM (`VkImage`) with optional readback.
    pub fn submit_frame(
        &mut self,
        rgba_pixels: &[u8],
        readback_rgba: Option<&mut Vec<u8>>,
    ) -> Result<(), String> {
        let copy_len = rgba_pixels.len().min(self.staging_size);
        self.wait_gpu_idle()?;
        let t0 = Instant::now();

        unsafe {
            ptr::copy_nonoverlapping(rgba_pixels.as_ptr(), self.staging_mapped, copy_len);
        }

        let subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let copy_region = [vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width: self.stats.width,
                height: self.stats.height,
                depth: 1,
            },
        }];

        unsafe {
            self.device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e}"))?;
            self.device
                .begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_command_buffer: {e}"))?;

            let to_dst = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .image(self.image)
                .subresource_range(subresource_range)];
            self.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
            self.device.cmd_copy_buffer_to_image(
                self.cmd_buf,
                self.staging_buf,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy_region,
            );

            if readback_rgba.is_some() || self.presents_directly() {
                let to_src = [vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .image(self.image)
                    .subresource_range(subresource_range)];
                self.device.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_src,
                );
            }
            if readback_rgba.is_some() {
                self.device.cmd_copy_image_to_buffer(
                    self.cmd_buf,
                    self.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.staging_buf,
                    &copy_region,
                );
            }
        }
        self.submit_commands(self.image, self.stats.width, self.stats.height)?;
        self.wait_frame_slot(self.frame_slot)?;

        if let Some(out) = readback_rgba {
            self.copy_completed_readback(0, out, copy_len);
        }

        self.stats.frames_submitted += 1;
        self.stats.last_submit_us = t0.elapsed().as_micros() as u64;
        Ok(())
    }

    /// Readback buffer and mapping used by frame `slot`.
    fn readback_buffer(&self, slot: usize) -> (vk::Buffer, *mut u8) {
        if slot == 0 {
            (self.staging_buf, self.staging_mapped)
        } else {
            (self.staging2_buf, self.staging2_mapped)
        }
    }

    fn copy_completed_readback(&self, slot: usize, out: &mut Vec<u8>, len: usize) {
        debug_assert!(len <= self.staging_size);
        // The caller has waited for the transfer fence. The coherent mapping is
        // valid for the staging allocation and is not written during this copy.
        let pixels = unsafe { std::slice::from_raw_parts(self.readback_buffer(slot).1, len) };
        out.clear();
        out.extend_from_slice(pixels);
    }
}

impl Drop for VulkanGsRenderer {
    fn drop(&mut self) {
        let _init_guard = VK_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = self.device.device_wait_idle();
            drop(self.temporal.take());
            #[cfg(target_os = "linux")]
            drop(self.presenter.take());
            for f in &self.frames {
                self.device.destroy_fence(f.fence, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            for &pipe in &self.pipelines {
                self.device.destroy_pipeline(pipe, None);
            }
            self.device.destroy_pipeline(self.fsr_easu_pipeline, None);
            self.device.destroy_pipeline(self.fsr_rcas_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.fsr_pipeline_layout, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            for layout in self.desc_set_layouts {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
            if let Some(fsr) = self.fsr_targets.take() {
                self.device.destroy_framebuffer(fsr.out_fb, None);
                self.device.destroy_image_view(fsr.out_view, None);
                self.device.destroy_image(fsr.out_image, None);
                self.device.free_memory(fsr.out_mem, None);
            }
            self.device.destroy_framebuffer(self.framebuffer, None);
            self.device.destroy_render_pass(self.fsr_render_pass, None);
            self.device.destroy_render_pass(self.render_pass_load, None);
            self.device.destroy_render_pass(self.render_pass, None);
            for f in &self.frames {
                self.device.unmap_memory(f.tex_staging_mem);
                self.device.destroy_buffer(f.tex_staging_buf, None);
                self.device.free_memory(f.tex_staging_mem, None);
            }
            for &sampler in &self.tex_samplers {
                self.device.destroy_sampler(sampler, None);
            }
            for slot in &mut self.tex_slots {
                if let Some(gpu) = slot.gpu.take() {
                    self.device.destroy_image_view(gpu.view, None);
                    self.device.destroy_image(gpu.image, None);
                    self.device.free_memory(gpu.mem, None);
                }
            }
            for slot in &mut self.rtt_slots {
                if let Some(gpu) = slot.gpu.take() {
                    self.device.destroy_framebuffer(gpu.framebuffer, None);
                    self.device.destroy_image_view(gpu.depth_view, None);
                    self.device.destroy_image(gpu.depth_image, None);
                    self.device.free_memory(gpu.depth_mem, None);
                    self.device.destroy_image_view(gpu.view, None);
                    self.device.destroy_image(gpu.image, None);
                    self.device.free_memory(gpu.mem, None);
                }
            }
            self.device.destroy_image_view(self.feedback.view, None);
            self.device.destroy_image(self.feedback.image, None);
            self.device.free_memory(self.feedback.mem, None);
            for f in &self.frames {
                self.device.unmap_memory(f.vbuf_mem);
                self.device.destroy_buffer(f.vbuf, None);
                self.device.free_memory(f.vbuf_mem, None);
            }
            self.device.unmap_memory(self.staging_mem);
            self.device.destroy_buffer(self.staging_buf, None);
            self.device.free_memory(self.staging_mem, None);
            self.device.unmap_memory(self.staging2_mem);
            self.device.destroy_buffer(self.staging2_buf, None);
            self.device.free_memory(self.staging2_mem, None);
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_mem, None);
            self.device.destroy_image_view(self.image_view, None);
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.image_mem, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(unix)]
fn device_supports_dmabuf(instance: &ash::Instance, phys: vk::PhysicalDevice) -> bool {
    let Ok(exts) = (unsafe { instance.enumerate_device_extension_properties(phys) }) else {
        return false;
    };
    let mut has_ext_fd = false;
    let mut has_dma_buf = false;
    for ext in &exts {
        let raw = ext.extension_name.map(|c| c as u8);
        let Ok(name) = CStr::from_bytes_until_nul(&raw) else {
            continue;
        };
        if name == ash::khr::external_memory_fd::NAME {
            has_ext_fd = true;
        } else if name == ash::ext::external_memory_dma_buf::NAME {
            has_dma_buf = true;
        }
    }
    has_ext_fd && has_dma_buf
}

/// Normalized `[u0, v0, u1, v1]` bounds of the feedback texels a draw can sample, or `None`
/// when the whole snapshot is needed (non-positive Q or wrapping outside the image).
/// `noperspective` S, T, Q with Q > 0 keeps every S/Q inside the hull of the vertex values.
fn feedback_sample_bounds(verts: &[GpuVertex], wms: u8, wmt: u8) -> Option<[f32; 4]> {
    if wms == 3 || wmt == 3 {
        return None;
    }
    let mut b = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for v in verts {
        let q = v.stq[2];
        if !(q.is_finite() && q > 1e-7) {
            return None;
        }
        let (u, t) = (v.stq[0] / q, v.stq[1] / q);
        if !(u.is_finite() && t.is_finite()) {
            return None;
        }
        b = [b[0].min(u), b[1].min(t), b[2].max(u), b[3].max(t)];
    }
    // REPEAT samples the whole axis once coordinates leave [0, 1]; the other modes clamp.
    if wms == 0 && (b[0] < 0.0 || b[2] > 1.0) || wmt == 0 && (b[1] < 0.0 || b[3] > 1.0) {
        return None;
    }
    Some([
        b[0].clamp(0.0, 1.0),
        b[1].clamp(0.0, 1.0),
        b[2].clamp(0.0, 1.0),
        b[3].clamp(0.0, 1.0),
    ])
}

/// Physical copy rectangle for normalized feedback bounds, padded for bilinear taps.
fn feedback_copy_rect(r: [f32; 4], w: u32, h: u32, scale: f32) -> vk::Rect2D {
    let pad = scale.ceil() as i64 + 2;
    let x0 = ((r[0] * w as f32).floor() as i64 - pad).clamp(0, w as i64);
    let y0 = ((r[1] * h as f32).floor() as i64 - pad).clamp(0, h as i64);
    let x1 = ((r[2] * w as f32).ceil() as i64 + pad).clamp(x0, w as i64);
    let y1 = ((r[3] * h as f32).ceil() as i64 + pad).clamp(y0, h as i64);
    vk::Rect2D {
        offset: vk::Offset2D {
            x: x0 as i32,
            y: y0 as i32,
        },
        extent: vk::Extent2D {
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        },
    }
}

fn bind_sampled_image(device: &ash::Device, view: vk::ImageView, set: vk::DescriptorSet) {
    write_descriptor(
        device,
        set,
        vk::DescriptorType::SAMPLED_IMAGE,
        vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    );
}

fn write_descriptor(
    device: &ash::Device,
    set: vk::DescriptorSet,
    descriptor_type: vk::DescriptorType,
    info: vk::DescriptorImageInfo,
) {
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .descriptor_type(descriptor_type)
        .image_info(std::slice::from_ref(&info))];
    unsafe {
        device.update_descriptor_sets(&writes, &[]);
    }
}

fn create_device_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    export_dmabuf: bool,
) -> Result<(vk::Image, vk::DeviceMemory, u64), String> {
    let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    if export_dmabuf {
        info = info.push_next(&mut ext_img_info);
    }
    let image =
        unsafe { device.create_image(&info, None) }.map_err(|e| format!("vkCreateImage: {e}"))?;
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .ok_or_else(|| "no DEVICE_LOCAL memory type".to_string())?;
    let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut dedicated_alloc = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    if export_dmabuf {
        alloc_info = alloc_info
            .push_next(&mut export_alloc)
            .push_next(&mut dedicated_alloc);
    }
    let mem = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|e| format!("allocate image memory: {e}"))?;
    unsafe { device.bind_image_memory(image, mem, 0) }
        .map_err(|e| format!("bind_image_memory: {e}"))?;
    Ok((image, mem, req.size))
}

fn create_image_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> Result<vk::ImageView, String> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    unsafe { device.create_image_view(&info, None) }.map_err(|e| format!("vkCreateImageView: {e}"))
}

fn create_host_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size_bytes: usize,
    usage: vk::BufferUsageFlags,
    prefer_cached: bool,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8, u64), String> {
    let buf = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size_bytes as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("vkCreateBuffer: {e}"))?;
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    let mem_type = if prefer_cached {
        find_memory_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )
    } else {
        None
    }
    .or_else(|| {
        find_memory_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    })
    .ok_or_else(|| "no HOST_VISIBLE|HOST_COHERENT memory type".to_string())?;
    let mem = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        )
    }
    .map_err(|e| format!("allocate buffer memory: {e}"))?;
    unsafe { device.bind_buffer_memory(buf, mem, 0) }
        .map_err(|e| format!("bind_buffer_memory: {e}"))?;
    let mapped =
        unsafe { device.map_memory(mem, 0, size_bytes as u64, vk::MemoryMapFlags::empty()) }
            .map_err(|e| format!("vkMapMemory: {e}"))?
            .cast::<u8>();
    Ok((buf, mem, mapped, req.size))
}

fn create_shader_module(device: &ash::Device, bytes: &[u8]) -> Result<vk::ShaderModule, String> {
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe { device.create_shader_module(&info, None) }
        .map_err(|e| format!("vkCreateShaderModule: {e}"))
}

type SelectedPhysicalDevice = (vk::PhysicalDevice, String, String, u32, u64, u32);

fn select_physical_device(
    instance: &ash::Instance,
    devices: &[vk::PhysicalDevice],
    pref: &GpuPreference,
) -> Option<SelectedPhysicalDevice> {
    let mut best: Option<(i32, SelectedPhysicalDevice)> = None;
    for &phys in devices {
        let props = unsafe { instance.get_physical_device_properties(phys) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        let queues = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let Some((q_idx, _)) = queues.iter().enumerate().find(|(_, q)| {
            q.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER)
        }) else {
            continue;
        };
        let name = CStr::from_bytes_until_nul(&props.device_name.map(|c| c as u8))
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "Vulkan Device".to_string());
        let kind = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => "dGPU",
            vk::PhysicalDeviceType::INTEGRATED_GPU => "iGPU",
            vk::PhysicalDeviceType::VIRTUAL_GPU => "vGPU",
            vk::PhysicalDeviceType::CPU => "CPU",
            _ => "GPU",
        }
        .to_string();
        let vram_bytes: u64 = (0..mem_props.memory_heap_count as usize)
            .filter(|&i| {
                mem_props.memory_heaps[i]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|i| mem_props.memory_heaps[i].size)
            .sum();
        let vram_total_mib = vram_bytes / (1024 * 1024);

        let score = match pref {
            GpuPreference::Auto => match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 100,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 50,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 25,
                vk::PhysicalDeviceType::CPU => 10,
                _ => 1,
            },
            GpuPreference::Integrated => match props.device_type {
                vk::PhysicalDeviceType::INTEGRATED_GPU => 200,
                vk::PhysicalDeviceType::DISCRETE_GPU => 50,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 25,
                vk::PhysicalDeviceType::CPU => 10,
                _ => 1,
            },
            GpuPreference::Discrete => match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 200,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 50,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 25,
                vk::PhysicalDeviceType::CPU => 10,
                _ => 1,
            },
            GpuPreference::Match(needle) => {
                let n = needle.to_ascii_lowercase();
                if name.to_ascii_lowercase().contains(&n) {
                    300
                } else {
                    match props.device_type {
                        vk::PhysicalDeviceType::DISCRETE_GPU => 50,
                        vk::PhysicalDeviceType::INTEGRATED_GPU => 40,
                        _ => 10,
                    }
                }
            }
        };
        if best.as_ref().is_none_or(|b| score > b.0) {
            best = Some((
                score,
                (
                    phys,
                    name,
                    kind,
                    props.vendor_id,
                    vram_total_mib,
                    q_idx as u32,
                ),
            ));
        }
    }
    best.map(|(_, dev)| dev)
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..mem_props.memory_type_count).find(|&i| {
        (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
    })
}
