//! Native Vulkan (`ash`) Hardware GS Graphics Pipeline with compiled SPIR-V shaders,
//! native `R8G8B8A8_UNORM` or zero-swizzle `B8G8R8A8_UNORM` color targets,
//! `D32_SFLOAT` hardware Z-buffer, hardware alpha blending, GPU texture sampling
//! (`VkSampler` + `VkDescriptorSet` + FNV-1a cache), Linux DMA-BUF zero-copy export
//! (`VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`), persistently mapped
//! vertex buffers, and deterministic RAII teardown.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::CStr;
#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
use std::ptr;
use std::sync::Mutex;
use std::time::Instant;

use ash::vk;

use crate::software::{DrawCallRecord, GsState, MAX_TEX_DIM, PrimKind, Vertex};

/// Serializes one-time Vulkan instance/device/pipeline setup across threads so multi-threaded
/// callers (e.g. parallel integration tests) do not hit NVIDIA ICD pipeline-compiler deadlocks.
static VK_INIT_LOCK: Mutex<()> = Mutex::new(());

const VERT_SPV: &[u8] = include_bytes!("../shaders/gs_prim.vert.spv");
const FRAG_SPV: &[u8] = include_bytes!("../shaders/gs_prim.frag.spv");
const MAX_GPU_VERTICES: usize = 262_144;
/// Maximum simultaneous GPU texture slots (slot 0 = default/manual; slots 1..128 = LRU VRAM cache).
const MAX_TEX_SLOTS: usize = 512;
/// 8 hardware sampler combinations: `(NEAREST|LINEAR) × (CLAMP_U|REPEAT_U) × (CLAMP_V|REPEAT_V)`.
const SAMPLER_VARIANTS: usize = 8;
/// 36 hardware pipelines: `(DepthRW|DepthRO|NoDepth) × 12 PS2 GS blend/mask modes`.
const BLEND_VARIANTS: usize = 12;
const PIPELINE_VARIANTS: usize = 3 * BLEND_VARIANTS;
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
    desc_sets: [vk::DescriptorSet; SAMPLER_VARIANTS],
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

/// Interleaved GPU vertex (`40 bytes`) consumed by `gs_prim.vert.spv`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuVertex {
    pos_ndc: [f32; 3],
    color: [f32; 4],
    uv: [f32; 2],
    tex_enable: f32,
}

/// Runtime metrics from the native Vulkan (`ash`) Hardware GS renderer.
#[derive(Debug, Clone)]
pub struct VulkanRendererStats {
    pub device_name: String,
    pub width: u32,
    pub height: u32,
    pub native_bgra: bool,
    pub dmabuf_capable: bool,
    pub frames_submitted: u64,
    pub gpu_triangles_drawn: u64,
    pub texture_uploads: u64,
    pub texture_cache_hits: u64,
    pub cached_textures: u32,
    pub frame_unique_textures: u32,
    pub last_submit_us: u64,
    pub vram_bytes_allocated: u64,
}

/// Native Vulkan (`ash`) Hardware GS Renderer backed by real GPU graphics pipelines,
/// Z-buffer, hardware alpha/additive blending, 128-slot LRU multi-texture VRAM cache,
/// 8 hardware filter/wrap samplers, and optional DMA-BUF export.
pub struct VulkanGsRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,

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

    // Multi-texture LRU GPU cache (up to 128 exact-size VkImages up to 1024×1024)
    tex_slots: Vec<TexSlot>,
    tex_hash_map: HashMap<u64, usize>,
    tex_samplers: [vk::Sampler; SAMPLER_VARIANTS],
    tex_staging_buf: vk::Buffer,
    tex_staging_mem: vk::DeviceMemory,
    tex_staging_mapped: *mut u8,
    tex_decode_scratch: Vec<u8>,
    frame_tex_map: HashMap<FrameTexKey, usize>,
    call_slot_scratch: Vec<usize>,
    filtered_calls_scratch: Vec<DrawCallRecord>,
    pending_uploads_scratch: Vec<PendingTexUpload>,
    frame_counter: u64,

    // Descriptors & Graphics Pipelines
    desc_set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    pipeline_layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; PIPELINE_VARIANTS],

    // Persistently mapped Vertex & Readback/Staging buffers
    vbuf: vk::Buffer,
    vbuf_mem: vk::DeviceMemory,
    vbuf_mapped: *mut GpuVertex,

    staging_buf: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_mapped: *mut u8,
    staging_size: usize,

    pub stats: VulkanRendererStats,
}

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

        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|e| format!("vkCreateInstance: {e}"))?;
        let phys_list = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
        let (phys, device_name, queue_family_index) = select_physical_device(&instance, &phys_list)
            .ok_or_else(|| {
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
        let mut enabled_exts: Vec<*const std::ffi::c_char> = Vec::new();
        #[cfg(unix)]
        if dmabuf_capable {
            enabled_exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            enabled_exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&enabled_exts);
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
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            false,
        )?;
        let depth_view = create_image_view(
            &device,
            depth_image,
            vk::Format::D32_SFLOAT,
            vk::ImageAspectFlags::DEPTH,
        )?;

        // 2. Multi-texture LRU pool: 8 hardware samplers + 128×8 descriptor sets + 8 MiB staging ring
        let mut tex_samplers = [vk::Sampler::null(); SAMPLER_VARIANTS];
        for (idx, slot) in tex_samplers.iter_mut().enumerate() {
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
                .mag_filter(filter)
                .min_filter(filter)
                .address_mode_u(mode_u)
                .address_mode_v(mode_v)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            *slot = unsafe { device.create_sampler(&s_info, None) }
                .map_err(|e| format!("vkCreateSampler({idx}): {e}"))?;
        }
        let (tex_staging_buf, tex_staging_mem, tex_staging_mapped, tex_stg_bytes) =
            create_host_buffer(
                &device,
                &mem_props,
                TEX_STAGING_BYTES,
                vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            )?;

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let desc_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;
        let total_desc_sets = (MAX_TEX_SLOTS * SAMPLER_VARIANTS) as u32;
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: total_desc_sets,
        }];
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_desc_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;
        let layouts = [desc_set_layout];
        let alloc_layouts = vec![desc_set_layout; total_desc_sets as usize];
        let all_desc_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&alloc_layouts),
            )
        }
        .map_err(|e| format!("vkAllocateDescriptorSets: {e}"))?;

        let mut tex_slots = Vec::with_capacity(MAX_TEX_SLOTS);
        for slot_idx in 0..MAX_TEX_SLOTS {
            let base = slot_idx * SAMPLER_VARIANTS;
            let mut desc_sets = [vk::DescriptorSet::null(); SAMPLER_VARIANTS];
            desc_sets.copy_from_slice(&all_desc_sets[base..base + SAMPLER_VARIANTS]);
            tex_slots.push(TexSlot {
                hash: None,
                last_used_frame: 0,
                gpu: None,
                desc_sets,
            });
        }

        // 3. RenderPass + Framebuffer
        let attachments = [
            vk::AttachmentDescription::default()
                .format(vk_color_fmt)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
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
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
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
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(12),
            vk::VertexInputAttributeDescription::default()
                .location(2)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(28),
            vk::VertexInputAttributeDescription::default()
                .location(3)
                .binding(0)
                .format(vk::Format::R32_SFLOAT)
                .offset(36),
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
        let depth_states = [
            // 0: DepthRW (3D opaque / standard Z-buffer)
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL),
            // 1: DepthRO (3D translucent / ZMSK=1)
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(false)
                .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL),
            // 2: NoDepth (2D HUD / painter's order / ZTST=ALWAYS)
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .depth_compare_op(vk::CompareOp::ALWAYS),
        ];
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
        ];
        let color_blend_states: [vk::PipelineColorBlendStateCreateInfo<'_>; BLEND_VARIANTS] =
            std::array::from_fn(|i| {
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts[i])
            });

        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 4,
        }];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )
        }
        .map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;

        let mut pipe_infos = Vec::with_capacity(PIPELINE_VARIANTS);
        for d_state in &depth_states {
            for b_state in &color_blend_states {
                pipe_infos.push(
                    vk::GraphicsPipelineCreateInfo::default()
                        .stages(&stages)
                        .vertex_input_state(&vertex_input)
                        .input_assembly_state(&input_assembly)
                        .viewport_state(&viewport_state)
                        .rasterization_state(&rasterizer)
                        .multisample_state(&multisampling)
                        .depth_stencil_state(d_state)
                        .color_blend_state(b_state)
                        .dynamic_state(&dynamic_state)
                        .layout(pipeline_layout)
                        .render_pass(render_pass)
                        .subpass(0),
                );
            }
        }

        let created_pipes = unsafe {
            device
                .create_graphics_pipelines(vk::PipelineCache::null(), &pipe_infos, None)
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))?
        };
        let mut pipelines = [vk::Pipeline::null(); PIPELINE_VARIANTS];
        pipelines.copy_from_slice(&created_pipes);
        unsafe {
            device.destroy_shader_module(vert_mod, None);
            device.destroy_shader_module(frag_mod, None);
        }

        // 5. Persistently mapped Vertex & Readback/Staging buffers
        let (vbuf, vbuf_mem, vbuf_ptr, vbuf_alloc_bytes) = create_host_buffer(
            &device,
            &mem_props,
            vbuf_bytes,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            false,
        )?;
        let (staging_buf, staging_mem, staging_mapped, staging_alloc_bytes) = create_host_buffer(
            &device,
            &mem_props,
            frame_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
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
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("vkCreateFence: {e}"))?;

        let mut renderer = Self {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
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
            tex_slots,
            tex_hash_map: HashMap::with_capacity(MAX_TEX_SLOTS),
            tex_samplers,
            tex_staging_buf,
            tex_staging_mem,
            tex_staging_mapped,
            tex_decode_scratch: Vec::with_capacity(256 * 256 * 4),
            frame_tex_map: HashMap::with_capacity(64),
            call_slot_scratch: Vec::with_capacity(1024),
            filtered_calls_scratch: Vec::with_capacity(1024),
            pending_uploads_scratch: Vec::with_capacity(32),
            frame_counter: 0,
            desc_set_layout,
            desc_pool,
            render_pass,
            framebuffer,
            pipeline_layout,
            pipelines,
            vbuf,
            vbuf_mem,
            vbuf_mapped: vbuf_ptr.cast::<GpuVertex>(),
            staging_buf,
            staging_mem,
            staging_mapped,
            staging_size: frame_bytes,
            stats: VulkanRendererStats {
                device_name,
                width,
                height,
                native_bgra: color_format == ColorTargetFormat::Bgra8888,
                dmabuf_capable,
                frames_submitted: 0,
                gpu_triangles_drawn: 0,
                texture_uploads: 0,
                texture_cache_hits: 0,
                cached_textures: 0,
                frame_unique_textures: 0,
                last_submit_us: 0,
                vram_bytes_allocated: color_bytes
                    + depth_bytes
                    + tex_stg_bytes
                    + vbuf_alloc_bytes
                    + staging_alloc_bytes,
            },
        };

        // Initialize slot 0 to SHADER_READ_ONLY_OPTIMAL with default 4×4 white texels once.
        let white = vec![0xFFu8; 4 * 4 * 4];
        renderer.upload_texture_rgba(4, 4, &white)?;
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

    /// Ensures texture slot `slot_idx` owns a `VkImage` + `VkImageView` of exact dimensions
    /// `(width, height)` and that all 8 sampler descriptor sets point to it.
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

        // Destroy previous image if dimensions changed (caller guarantees GPU is idle).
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

        let mut img_infos = [vk::DescriptorImageInfo::default(); SAMPLER_VARIANTS];
        for (i, info) in img_infos.iter_mut().enumerate() {
            *info = vk::DescriptorImageInfo::default()
                .sampler(self.tex_samplers[i])
                .image_view(view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        }
        let writes: [vk::WriteDescriptorSet<'_>; SAMPLER_VARIANTS] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.tex_slots[slot_idx].desc_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(&img_infos[i]))
        });
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
        }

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

    /// Allocates or LRU-evicts a dynamic GPU texture slot (`1..MAX_TEX_SLOTS`) for `frame_id`.
    /// Never evicts a slot already referenced in `frame_id`; falls back to slot 0 if all
    /// 127 dynamic slots are simultaneously used in a single frame.
    fn acquire_lru_slot(&mut self, hash: u64, frame_id: u64) -> Option<usize> {
        // 1. Prefer an unused slot first
        for idx in 1..MAX_TEX_SLOTS {
            if self.tex_slots[idx].hash.is_none() {
                self.tex_slots[idx].hash = Some(hash);
                self.tex_slots[idx].last_used_frame = frame_id;
                self.tex_hash_map.insert(hash, idx);
                self.stats.cached_textures = self.tex_hash_map.len() as u32;
                return Some(idx);
            }
        }
        // 2. Evict least-recently-used slot from a prior frame
        let mut best: Option<(u64, usize)> = None;
        for (idx, slot) in self.tex_slots.iter().enumerate().skip(1) {
            let used = slot.last_used_frame;
            if used < frame_id && best.is_none_or(|(b_used, _)| used < b_used) {
                best = Some((used, idx));
            }
        }
        let (_, victim) = best?;
        if let Some(old_hash) = self.tex_slots[victim].hash.take() {
            self.tex_hash_map.remove(&old_hash);
        }
        self.frame_tex_map.retain(|_, &mut s| s != victim);
        self.tex_slots[victim].hash = Some(hash);
        self.tex_slots[victim].last_used_frame = frame_id;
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
        self.record_pending_uploads(uploads);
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
    /// staging buffer to match PS2 GS resolution switches (e.g. `320×224` -> `640×256` -> `512×512`)
    /// without rebuilding the graphics pipeline or shader modules.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        let width = width.clamp(1, 2048);
        let height = height.clamp(1, 2048);
        if width == self.stats.width && height == self.stats.height {
            return Ok(());
        }
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        let vk_color_fmt = self.color_format.vk_format();
        let frame_bytes = (width as usize) * (height as usize) * 4;
        let export_dmabuf = self.stats.dmabuf_capable;

        let (new_image, new_image_mem, new_color_bytes) = create_device_image(
            &self.device,
            &self.mem_props,
            width,
            height,
            vk_color_fmt,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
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
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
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
        let (new_staging_buf, new_staging_mem, new_staging_mapped, _new_stg_bytes) =
            create_host_buffer(
                &self.device,
                &self.mem_props,
                frame_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )?;

        unsafe {
            self.device.destroy_framebuffer(self.framebuffer, None);
            self.device.destroy_image_view(self.image_view, None);
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.image_mem, None);
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_mem, None);
            self.device.unmap_memory(self.staging_mem);
            self.device.destroy_buffer(self.staging_buf, None);
            self.device.free_memory(self.staging_mem, None);
        }

        self.image = new_image;
        self.image_mem = new_image_mem;
        self.image_view = new_image_view;
        self.color_alloc_size = new_color_bytes;
        self.depth_image = new_depth_image;
        self.depth_mem = new_depth_mem;
        self.depth_view = new_depth_view;
        self.framebuffer = new_framebuffer;
        self.staging_buf = new_staging_buf;
        self.staging_mem = new_staging_mem;
        self.staging_mapped = new_staging_mapped;
        self.staging_size = frame_bytes;
        self.stats.width = width;
        self.stats.height = height;
        Ok(())
    }

    /// Renders an entire `GsState` scene: dynamically adapts to resolution changes, filters active
    /// framebuffer target draws, resolves every textured draw call through the 128-slot LRU VRAM
    /// texture cache, batches all new texture uploads + rasterization into ONE `vkQueueSubmit`.
    pub fn render_scene(
        &mut self,
        gs: &GsState,
        out_rgba: Option<&mut Vec<u8>>,
    ) -> Result<u32, String> {
        self.resize(gs.fb_width.max(1), gs.fb_height.max(1))?;
        self.frame_counter = self.frame_counter.wrapping_add(1);
        let frame_id = self.frame_counter;

        let raw_calls = gs.presentable_draw_calls();

        // Filter to active display/frame buffer when double-buffering or offscreen RTT is active.
        // Pick whichever of `disp_base_bytes` or `fb_base_bytes` received the full frame's draws
        // (avoids picking a partially-flushed buffer across VBlank page flips).
        let disp_cnt = gs
            .disp_base_bytes
            .map(|d| raw_calls.iter().filter(|dc| dc.fb_base_bytes == d).count())
            .unwrap_or(0);
        let fb_cnt = raw_calls
            .iter()
            .filter(|dc| dc.fb_base_bytes == gs.fb_base_bytes)
            .count();
        let target_fb = if disp_cnt > fb_cnt && disp_cnt > 0 {
            gs.disp_base_bytes
        } else if fb_cnt > 0 {
            Some(gs.fb_base_bytes)
        } else {
            None
        };

        // When `skip_main_fb_sw_raster` is active, the primary swap buffers live only in the GPU
        // VkImage (never rasterized back into CPU `gs.vram`), so any post-process Sprite that
        // samples `fb`, `disp`, or a chained 32-bit bloom/blur RT populated from `fb` would
        // composite stale VRAM over the live 3D scene. `PSMZ*` depth-buffer sprites are always
        // skipped since Vulkan maintains its own hardware D32_SFLOAT depth buffer.
        let mut stale_rtt_ranges: [(usize, usize); 16] = [(usize::MAX, 0); 16];
        let mut stale_rtt_len = 0usize;
        if gs.skip_main_fb_sw_raster
            && let Some(fb) = target_fb
        {
            let main_fb_bytes = ((gs.fb_width as usize) * (gs.fb_height as usize) * 4).max(0x10000);
            stale_rtt_ranges[0] = (fb, fb.saturating_add(main_fb_bytes));
            stale_rtt_len = 1;
            if let Some(d) = gs.disp_base_bytes
                && d != fb
            {
                stale_rtt_ranges[stale_rtt_len] = (d, d.saturating_add(main_fb_bytes));
                stale_rtt_len += 1;
            }
            for _ in 0..4 {
                let before = stale_rtt_len;
                for dc in raw_calls {
                    if dc.textured
                        && dc.fb_base_bytes != fb
                        && stale_rtt_len < stale_rtt_ranges.len()
                        && stale_rtt_ranges[..stale_rtt_len]
                            .iter()
                            .any(|&(lo, hi)| dc.tex0.tbp0_bytes >= lo && dc.tex0.tbp0_bytes < hi)
                        && !stale_rtt_ranges[..stale_rtt_len]
                            .iter()
                            .any(|&(lo, _)| lo == dc.fb_base_bytes)
                    {
                        stale_rtt_ranges[stale_rtt_len] =
                            (dc.fb_base_bytes, dc.fb_base_bytes.saturating_add(0x20000));
                        stale_rtt_len += 1;
                    }
                }
                if stale_rtt_len == before {
                    break;
                }
            }
        }

        let mut filtered = std::mem::take(&mut self.filtered_calls_scratch);
        filtered.clear();
        match target_fb {
            Some(fb) => {
                filtered.extend(raw_calls.iter().copied().filter(|dc| {
                    if dc.fb_base_bytes != fb {
                        return false;
                    }
                    if dc.textured
                        && dc.prim == PrimKind::Sprite
                        && (matches!(dc.tex0.psm, 0x30 | 0x31 | 0x32 | 0x3A)
                            || stale_rtt_ranges[..stale_rtt_len].iter().any(|&(lo, hi)| {
                                dc.tex0.tbp0_bytes >= lo && dc.tex0.tbp0_bytes < hi
                            }))
                    {
                        return false;
                    }
                    true
                }));
            }
            None => {
                filtered.extend_from_slice(raw_calls);
            }
        }

        let mut call_slots = std::mem::take(&mut self.call_slot_scratch);
        call_slots.clear();
        call_slots.resize(filtered.len(), 0);
        let mut pending = std::mem::take(&mut self.pending_uploads_scratch);
        pending.clear();
        // Keep `frame_tex_map` across frames (its key includes `dc.vram_gen`), skipping
        // redundant VRAM hashing when VRAM hasn't been written since the previous frame!
        if self.frame_tex_map.len() > 1024 {
            self.frame_tex_map.clear();
        }

        let mut staging_cursor = 0usize;
        let mut unique_tex_count = 0u32;
        let mut frame_seen_slots = [false; MAX_TEX_SLOTS];

        for (i, dc) in filtered.iter().enumerate() {
            if !dc.textured {
                continue;
            }
            let tex_snap = gs.presentable_tex_snapshot(dc.tex_snap_id);
            let snap_key_hash = tex_snap.map_or(dc.clut_hash, |(h, _)| h ^ 0x9E37_79B9_7F4A_7C15);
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
            if let Some(&slot_idx) = self.frame_tex_map.get(&key) {
                if !frame_seen_slots[slot_idx] {
                    frame_seen_slots[slot_idx] = true;
                    unique_tex_count += 1;
                    self.tex_slots[slot_idx].last_used_frame = frame_id;
                    if slot_idx != 0 {
                        self.stats.texture_cache_hits += 1;
                    }
                }
                call_slots[i] = slot_idx;
                continue;
            }

            unique_tex_count += 1;
            let clut_snap = gs.presentable_clut(dc.clut_id);
            let hash = if let Some((snap_hash, _)) = tex_snap {
                snap_hash
            } else {
                gs.texture_content_hash_with_clut(&dc.tex0, clut_snap)
            };
            if let Some(&slot_idx) = self.tex_hash_map.get(&hash) {
                self.tex_slots[slot_idx].last_used_frame = frame_id;
                frame_seen_slots[slot_idx] = true;
                self.stats.texture_cache_hits += 1;
                self.frame_tex_map.insert(key, slot_idx);
                call_slots[i] = slot_idx;
                continue;
            }

            let Some(slot_idx) = self.acquire_lru_slot(hash, frame_id) else {
                // >127 unique textures in a single frame: fall back safely to slot 0
                self.frame_tex_map.insert(key, 0);
                call_slots[i] = 0;
                continue;
            };

            let w = dc.tex0.width.clamp(1, MAX_TEX_DIM);
            let h = dc.tex0.height.clamp(1, MAX_TEX_DIM);
            let byte_len = (w as usize) * (h as usize) * 4;
            let aligned_cursor = (staging_cursor + 15) & !15;
            if aligned_cursor + byte_len > TEX_STAGING_BYTES {
                // Flush pending staging batch so this texture fits cleanly at offset 0
                if let Err(e) = self.flush_uploads_now(&pending) {
                    self.filtered_calls_scratch = filtered;
                    self.call_slot_scratch = call_slots;
                    self.pending_uploads_scratch = pending;
                    return Err(e);
                }
                pending.clear();
                staging_cursor = 0;
            }
            let buf_offset = (staging_cursor + 15) & !15;
            if let Err(e) = self.ensure_slot_image(slot_idx, w, h) {
                self.filtered_calls_scratch = filtered;
                self.call_slot_scratch = call_slots;
                self.pending_uploads_scratch = pending;
                return Err(e);
            }

            if let Some((_, snap_rgba)) = tex_snap {
                // SAFETY: `buf_offset + byte_len <= TEX_STAGING_BYTES` and GPU is idle.
                unsafe {
                    ptr::copy_nonoverlapping(
                        snap_rgba.as_ptr(),
                        self.tex_staging_mapped.add(buf_offset),
                        byte_len.min(snap_rgba.len()),
                    );
                }
            } else {
                let mut decode_buf = std::mem::take(&mut self.tex_decode_scratch);
                gs.decode_texture_rgba_into_with_clut(&dc.tex0, clut_snap, &mut decode_buf);
                // SAFETY: `buf_offset + byte_len <= TEX_STAGING_BYTES` and GPU is idle.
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
            self.frame_tex_map.insert(key, slot_idx);
            call_slots[i] = slot_idx;
        }

        self.stats.frame_unique_textures = unique_tex_count;
        let result =
            self.render_draw_calls_internal(&filtered, Some(&call_slots), &pending, out_rgba);
        self.filtered_calls_scratch = filtered;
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
        self.render_draw_calls_internal(draw_calls, None, &[], out_rgba)
    }

    fn render_draw_calls_internal(
        &mut self,
        draw_calls: &[DrawCallRecord],
        call_slots: Option<&[usize]>,
        pending_uploads: &[PendingTexUpload],
        out_rgba: Option<&mut Vec<u8>>,
    ) -> Result<u32, String> {
        let t0 = Instant::now();
        let w = self.stats.width as f32;
        let h = self.stats.height as f32;

        let to_gpu_vert = |v: Vertex,
                           override_rgba: Option<[u8; 4]>,
                           layer_z: f32,
                           tex_mode: f32,
                           alpha_blend: bool,
                           fix_alpha_opt: Option<u8>|
         -> GpuVertex {
            let c = override_rgba.unwrap_or(v.rgba);
            // PS2 GS alpha range is 0x00..=0x80 (0x80 == 1.0 opaque!); ALPHA_1.C==2 uses FIX.
            // Preserve real vertex alpha even when ABE=0 so framebuffer DST_ALPHA (`Ad`) stores
            // accurate glossiness/reflection weights and circular UI stencil masks!
            let raw_a = if alpha_blend {
                fix_alpha_opt.unwrap_or(c[3])
            } else {
                c[3]
            };
            let alpha = ((raw_a as f32) / 128.0).clamp(0.0, 1.0);
            // PS2 GS MODULATE/HIGHLIGHT multiplies (Ct * Cf) >> 7, so 0x80 == 1.0 brightness.
            let rgb_div = if tex_mode >= 0.5 && !(2.5..4.5).contains(&tex_mode) {
                128.0
            } else {
                255.0
            };
            GpuVertex {
                pos_ndc: [(v.fx / w) * 2.0 - 1.0, (v.fy / h) * 2.0 - 1.0, layer_z],
                color: [
                    c[0] as f32 / rgb_div,
                    c[1] as f32 / rgb_div,
                    c[2] as f32 / rgb_div,
                    alpha,
                ],
                uv: [v.u, v.v],
                tex_enable: tex_mode,
            }
        };

        let mut vert_count = 0usize;
        let vbuf_mapped = self.vbuf_mapped;
        let push_tri = |vc: &mut usize, a: GpuVertex, b: GpuVertex, c: GpuVertex| {
            if *vc + 3 <= MAX_GPU_VERTICES - 3 {
                unsafe {
                    *vbuf_mapped.add(*vc) = a;
                    *vbuf_mapped.add(*vc + 1) = b;
                    *vbuf_mapped.add(*vc + 2) = c;
                }
                *vc += 3;
            }
        };

        struct DrawBatch {
            scissor: vk::Rect2D,
            slot_idx: usize,
            sampler_idx: usize,
            pipe_idx: usize,
            alpha_ref_bits: u32,
            first_vertex: u32,
            vertex_count: u32,
        }
        let mut batches: Vec<DrawBatch> = Vec::with_capacity(32);
        let fb_w = self.stats.width;
        let fb_h = self.stats.height;
        let to_scissor_rect = |s: (i32, i32, i32, i32)| -> vk::Rect2D {
            let x0 = s.0.clamp(0, fb_w as i32);
            let y0 = s.1.clamp(0, fb_h as i32);
            let x1 = (s.2 + 1).clamp(x0, fb_w as i32);
            let y1 = (s.3 + 1).clamp(y0, fb_h as i32);
            vk::Rect2D {
                offset: vk::Offset2D { x: x0, y: y0 },
                extent: vk::Extent2D {
                    width: (x1 - x0) as u32,
                    height: (y1 - y0) as u32,
                },
            }
        };

        let total = draw_calls.len().max(1) as f32;
        for (idx, dc) in draw_calls.iter().enumerate() {
            let rgb_masked = (dc.fb_mask & 0x00FF_FFFF) == 0x00FF_FFFF;
            let alpha_masked = (dc.fb_mask & 0xFF00_0000) == 0xFF00_0000;
            // Skip Z-only passes where all 4 RGBA channels are masked
            if rgb_masked && alpha_masked {
                continue;
            }
            // Honour TEST_1 ZTST=NEVER and flat alpha test rejection
            if dc.test_1.zte && dc.test_1.ztst == 0 {
                continue;
            }
            if dc.test_1.ate && dc.test_1.afail == 0 && !dc.gouraud && !dc.textured {
                let sample_v = if dc.prim == PrimKind::Sprite {
                    dc.vertices[1]
                } else {
                    dc.vertices[2]
                };
                if !dc.test_1.passes_alpha(sample_v.rgba[3]) {
                    continue;
                }
            }

            let batch_start = vert_count as u32;
            let painter_z = 0.99 - ((idx as f32) / total) * 0.9;
            // PS2 GS Reverse-Z (larger Z = closer) maps cleanly onto Vulkan LESS_OR_EQUAL [0..1]
            let z_active = dc.test_1.zte && dc.test_1.ztst >= 2;
            let map_z = |vz: u32| -> f32 {
                if z_active {
                    let norm = if vz <= 0x00FF_FFFF {
                        (vz as f32) / 16_777_215.0
                    } else {
                        (vz as f32) / (u32::MAX as f32)
                    };
                    (1.0 - norm).clamp(0.0001, 0.9999)
                } else {
                    painter_z
                }
            };
            let tex_mode = if !dc.textured {
                0.0
            } else {
                match (dc.tex0.tfx, dc.tex0.tcc) {
                    (0, true) => 1.0,
                    (0, false) => 2.0,
                    (1, true) => 3.0,
                    (1, false) => 4.0,
                    (_, true) => 5.0,
                    (_, false) => 6.0,
                }
            };

            // Select hardware depth + PS2 GS blend/mask pipeline variant
            let depth_mode = if !z_active {
                2 // NoDepth (2D HUD / painter's order)
            } else if dc.zbuf_1.zmsk {
                1 // DepthRO
            } else {
                0 // DepthRW
            };
            // Hardware fragment-shader alpha test (`TEST_1.ATE` with `AFAIL=KEEP`)
            let alpha_ref: f32 = if dc.test_1.ate && dc.test_1.afail == 0 {
                match dc.test_1.atst {
                    5 if dc.test_1.aref > 0 => ((dc.test_1.aref as f32) - 0.5) / 128.0, // GEQUAL
                    6 => ((dc.test_1.aref as f32) + 0.5) / 128.0,                       // GREATER
                    7 if dc.test_1.aref == 0 => 0.5 / 128.0, // NOTEQUAL 0
                    _ => -1.0,
                }
            } else {
                -1.0
            };
            let alpha_ref_bits = alpha_ref.to_bits();
            let blend_mode = if rgb_masked {
                11 // Alpha-only stencil/mask write (FBMSK = 0x00FFFFFF)
            } else if dc.alpha_blend {
                let a = dc.alpha_1.a;
                let b = dc.alpha_1.b;
                let c = dc.alpha_1.c;
                let d = dc.alpha_1.d;
                match (a, b, c, d) {
                    // (2 - 2) * C + Cs = Cs (opaque replace, e.g. NFS MW 3D world alpha=(2,2,0,0);
                    // keep unprogrammed default ALPHA_1=0 falling through to standard SrcAlpha blend)
                    (2, 2, _, 0) | (1, 1, _, 0) => {
                        if alpha_masked {
                            1
                        } else {
                            0
                        }
                    }
                    // (X - X) * C + Cd = Cd (RGB untouched; writes DST_ALPHA only if unmasked!)
                    (x, y, _, 1) if x == y => {
                        if alpha_masked {
                            continue;
                        }
                        11
                    }
                    (0, 2, 1, 1) => 6, // Cs*Ad + Cd (DstAlpha additive reflections)
                    (0, 1, 1, 1) => 7, // Cs*Ad + Cd*(1-Ad) (DstAlpha circular masks)
                    (1, 0, 1, 0) => 8, // Cs*(1-Ad) + Cd*Ad (DstAlpha inverse mix)
                    (1, 2, 0 | 2, 2) => 9, // Cd*As (multiplicative shadow/lightmap)
                    (2, 1, 0 | 2, 1) => 10, // Cd*(1-As) (inverse multiplicative shadow)
                    (2, 0, _, 1) => 5, // Cd - Cs*As (reverse subtract)
                    (0, 2, _, 1) => 4, // Cs*As + Cd (SrcAlpha additive)
                    _ if alpha_masked => 3, // Cs*As + Cd*(1-As), preserve DST_ALPHA
                    _ => 2,            // Cs*As + Cd*(1-As), write DST_ALPHA
                }
            } else if alpha_masked {
                1 // Opaque RGB-only (preserve DST_ALPHA)
            } else {
                0 // Opaque RGBA (write DST_ALPHA)
            };
            let fix_alpha_opt = if dc.alpha_blend && dc.alpha_1.c == 2 {
                Some(dc.alpha_1.fix)
            } else {
                None
            };
            let pipe_idx = depth_mode * BLEND_VARIANTS + blend_mode;

            match dc.prim {
                PrimKind::Sprite => {
                    let v0 = dc.vertices[0];
                    let v1 = dc.vertices[1];
                    let z = map_z(v1.z);
                    let color = Some(v1.rgba);
                    let tl = Vertex {
                        x: v0.x.min(v1.x),
                        y: v0.y.min(v1.y),
                        fx: v0.fx.min(v1.fx),
                        fy: v0.fy.min(v1.fy),
                        u: v0.u,
                        v: v0.v,
                        ..v1
                    };
                    let tr = Vertex {
                        x: v0.x.max(v1.x),
                        y: v0.y.min(v1.y),
                        fx: v0.fx.max(v1.fx),
                        fy: v0.fy.min(v1.fy),
                        u: v1.u,
                        v: v0.v,
                        ..v1
                    };
                    let bl = Vertex {
                        x: v0.x.min(v1.x),
                        y: v0.y.max(v1.y),
                        fx: v0.fx.min(v1.fx),
                        fy: v0.fy.max(v1.fy),
                        u: v0.u,
                        v: v1.v,
                        ..v1
                    };
                    let br = Vertex {
                        x: v0.x.max(v1.x),
                        y: v0.y.max(v1.y),
                        fx: v0.fx.max(v1.fx),
                        fy: v0.fy.max(v1.fy),
                        u: v1.u,
                        v: v1.v,
                        ..v1
                    };
                    let g_tl = to_gpu_vert(tl, color, z, tex_mode, dc.alpha_blend, fix_alpha_opt);
                    let g_tr = to_gpu_vert(tr, color, z, tex_mode, dc.alpha_blend, fix_alpha_opt);
                    let g_bl = to_gpu_vert(bl, color, z, tex_mode, dc.alpha_blend, fix_alpha_opt);
                    let g_br = to_gpu_vert(br, color, z, tex_mode, dc.alpha_blend, fix_alpha_opt);
                    push_tri(&mut vert_count, g_tl, g_tr, g_br);
                    push_tri(&mut vert_count, g_tl, g_br, g_bl);
                }
                PrimKind::Triangle | PrimKind::TriStrip | PrimKind::TriFan => {
                    // PS2 GS hardware primitive guard: cull degenerate triangles spanning beyond
                    // the GS rasterizer's 2048-pixel scissoring guard window (e.g. near-plane clip).
                    let [v0, v1, v2] = dc.vertices;
                    let span_x = v0.fx.max(v1.fx).max(v2.fx) - v0.fx.min(v1.fx).min(v2.fx);
                    let span_y = v0.fy.max(v1.fy).max(v2.fy) - v0.fy.min(v1.fy).min(v2.fy);
                    if span_x <= 2048.0 && span_y <= 2048.0 {
                        let flat_color = if dc.gouraud { None } else { Some(v2.rgba) };
                        push_tri(
                            &mut vert_count,
                            to_gpu_vert(
                                v0,
                                flat_color,
                                map_z(v0.z),
                                tex_mode,
                                dc.alpha_blend,
                                fix_alpha_opt,
                            ),
                            to_gpu_vert(
                                v1,
                                flat_color,
                                map_z(v1.z),
                                tex_mode,
                                dc.alpha_blend,
                                fix_alpha_opt,
                            ),
                            to_gpu_vert(
                                v2,
                                flat_color,
                                map_z(v2.z),
                                tex_mode,
                                dc.alpha_blend,
                                fix_alpha_opt,
                            ),
                        );
                    }
                }
                PrimKind::Line | PrimKind::LineStrip => {
                    let v0 = dc.vertices[0];
                    let v1 = dc.vertices[1];
                    let flat_color = if dc.gouraud { None } else { Some(v1.rgba) };
                    let dx = v1.fx - v0.fx;
                    let dy = v1.fy - v0.fy;
                    let len = (dx * dx + dy * dy).sqrt().max(1.0);
                    // Shift to Vulkan pixel centers (+0.5 px) and extrude ±0.5 px along normal
                    let cx = 1.0 / w;
                    let cy = 1.0 / h;
                    let nx = (-dy / len) * cx;
                    let ny = (dx / len) * cy;
                    let mut g0 = to_gpu_vert(
                        v0,
                        flat_color,
                        map_z(v0.z),
                        tex_mode,
                        dc.alpha_blend,
                        fix_alpha_opt,
                    );
                    g0.pos_ndc[0] += cx;
                    g0.pos_ndc[1] += cy;
                    let mut g1 = g0;
                    let mut g2 = to_gpu_vert(
                        v1,
                        flat_color,
                        map_z(v1.z),
                        tex_mode,
                        dc.alpha_blend,
                        fix_alpha_opt,
                    );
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
                    push_tri(&mut vert_count, g0, g1, g3);
                    push_tri(&mut vert_count, g0, g3, g2);
                }
                PrimKind::Point => {
                    let v0 = dc.vertices[0];
                    let z = map_z(v0.z);
                    let px_w = 2.0 / w;
                    let px_h = 2.0 / h;
                    let tl = to_gpu_vert(
                        v0,
                        Some(v0.rgba),
                        z,
                        tex_mode,
                        dc.alpha_blend,
                        fix_alpha_opt,
                    );
                    let mut tr = tl;
                    tr.pos_ndc[0] += px_w;
                    let mut bl = tl;
                    bl.pos_ndc[1] += px_h;
                    let mut br = tl;
                    br.pos_ndc[0] += px_w;
                    br.pos_ndc[1] += px_h;
                    push_tri(&mut vert_count, tl, tr, br);
                    push_tri(&mut vert_count, tl, br, bl);
                }
                _ => {}
            }
            let emitted = (vert_count as u32) - batch_start;
            if emitted > 0 {
                let sc = to_scissor_rect(dc.scissor);
                let slot_idx = if dc.textured {
                    call_slots.and_then(|s| s.get(idx).copied()).unwrap_or(0)
                } else {
                    0
                };
                let linear = dc.textured && dc.tex1.mmag_linear;
                let repeat_u = dc.textured && dc.clamp_1.wms == 0;
                let repeat_v = dc.textured && dc.clamp_1.wmt == 0;
                let sampler_idx =
                    (linear as usize) | ((repeat_u as usize) << 1) | ((repeat_v as usize) << 2);
                if let Some(last) = batches.last_mut()
                    && last.scissor == sc
                    && last.slot_idx == slot_idx
                    && last.sampler_idx == sampler_idx
                    && last.pipe_idx == pipe_idx
                    && last.alpha_ref_bits == alpha_ref_bits
                {
                    last.vertex_count += emitted;
                } else {
                    batches.push(DrawBatch {
                        scissor: sc,
                        slot_idx,
                        sampler_idx,
                        pipe_idx,
                        alpha_ref_bits,
                        first_vertex: batch_start,
                        vertex_count: emitted,
                    });
                }
            }
        }

        let scene_vert_count = vert_count;
        // Force final framebuffer alpha = 1.0 across the full viewport after all DST_ALPHA
        // draws complete so BGRA compositors (GPUI/Wayland) and DMA-BUF exports stay opaque.
        if vert_count > 0 && vert_count + 3 <= MAX_GPU_VERTICES {
            let alpha_start = vert_count as u32;
            let make_v = |x: f32, y: f32| GpuVertex {
                pos_ndc: [x, y, 0.0],
                color: [0.0, 0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                tex_enable: 0.0,
            };
            unsafe {
                *vbuf_mapped.add(vert_count) = make_v(-1.0, -1.0);
                *vbuf_mapped.add(vert_count + 1) = make_v(3.0, -1.0);
                *vbuf_mapped.add(vert_count + 2) = make_v(-1.0, 3.0);
            }
            vert_count += 3;
            batches.push(DrawBatch {
                scissor: vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: fb_w,
                        height: fb_h,
                    },
                },
                slot_idx: 0,
                sampler_idx: 0,
                pipe_idx: 2 * BLEND_VARIANTS + 11, // NoDepth + AlphaOnly
                alpha_ref_bits: (-1.0f32).to_bits(),
                first_vertex: alpha_start,
                vertex_count: 3,
            });
        }

        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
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
        }

        // Record all new texture uploads for this frame BEFORE entering the RenderPass!
        self.record_pending_uploads(pending_uploads);

        unsafe {
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: self.stats.width,
                        height: self.stats.height,
                    },
                })
                .clear_values(&clear_values);

            self.device
                .cmd_begin_render_pass(self.cmd_buf, &rp_begin, vk::SubpassContents::INLINE);
            if vert_count > 0 {
                let dyn_viewport = [vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: self.stats.width as f32,
                    height: self.stats.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                self.device.cmd_set_viewport(self.cmd_buf, 0, &dyn_viewport);
                self.device
                    .cmd_bind_vertex_buffers(self.cmd_buf, 0, &[self.vbuf], &[0]);

                let mut bound_pipe: Option<usize> = None;
                let mut bound_ds: Option<(usize, usize)> = None;
                let mut bound_scissor: Option<vk::Rect2D> = None;
                let mut bound_aref: Option<u32> = None;

                for batch in &batches {
                    if bound_pipe != Some(batch.pipe_idx) {
                        self.device.cmd_bind_pipeline(
                            self.cmd_buf,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.pipelines[batch.pipe_idx],
                        );
                        bound_pipe = Some(batch.pipe_idx);
                    }
                    let ds_key = (batch.slot_idx, batch.sampler_idx);
                    if bound_ds != Some(ds_key) {
                        let ds = self.tex_slots[batch.slot_idx].desc_sets[batch.sampler_idx];
                        self.device.cmd_bind_descriptor_sets(
                            self.cmd_buf,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.pipeline_layout,
                            0,
                            &[ds],
                            &[],
                        );
                        bound_ds = Some(ds_key);
                    }
                    if bound_scissor != Some(batch.scissor) {
                        self.device
                            .cmd_set_scissor(self.cmd_buf, 0, &[batch.scissor]);
                        bound_scissor = Some(batch.scissor);
                    }
                    if bound_aref != Some(batch.alpha_ref_bits) {
                        let bytes = batch.alpha_ref_bits.to_le_bytes();
                        self.device.cmd_push_constants(
                            self.cmd_buf,
                            self.pipeline_layout,
                            vk::ShaderStageFlags::FRAGMENT,
                            0,
                            &bytes,
                        );
                        bound_aref = Some(batch.alpha_ref_bits);
                    }
                    self.device.cmd_draw(
                        self.cmd_buf,
                        batch.vertex_count,
                        1,
                        batch.first_vertex,
                        0,
                    );
                }
            }
            self.device.cmd_end_render_pass(self.cmd_buf);

            if out_rgba.is_some() {
                self.device.cmd_copy_image_to_buffer(
                    self.cmd_buf,
                    self.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.staging_buf,
                    &copy_region,
                );
            }

            self.device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| format!("end_command_buffer: {e}"))?;

            let cbs = [self.cmd_buf];
            let submits = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submits, self.fence)
                .map_err(|e| format!("vkQueueSubmit: {e}"))?;
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences: {e}"))?;
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("vkResetFences: {e}"))?;
        }

        if let Some(out) = out_rgba {
            out.resize(self.staging_size, 0);
            unsafe {
                ptr::copy_nonoverlapping(self.staging_mapped, out.as_mut_ptr(), self.staging_size);
            }
        }

        let tris = (scene_vert_count / 3) as u32;
        self.stats.frames_submitted += 1;
        self.stats.gpu_triangles_drawn += tris as u64;
        self.stats.last_submit_us = t0.elapsed().as_micros() as u64;
        Ok(tris)
    }

    /// Uploads a raw RGBA8888 framebuffer directly to GPU VRAM (`VkImage`) with optional readback.
    pub fn submit_frame(
        &mut self,
        rgba_pixels: &[u8],
        readback_rgba: Option<&mut Vec<u8>>,
    ) -> Result<(), String> {
        let copy_len = rgba_pixels.len().min(self.staging_size);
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

            if readback_rgba.is_some() {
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
                self.device.cmd_copy_image_to_buffer(
                    self.cmd_buf,
                    self.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.staging_buf,
                    &copy_region,
                );
            }

            self.device
                .end_command_buffer(self.cmd_buf)
                .map_err(|e| format!("end_command_buffer: {e}"))?;

            let cbs = [self.cmd_buf];
            let submits = [vk::SubmitInfo::default().command_buffers(&cbs)];
            self.device
                .queue_submit(self.queue, &submits, self.fence)
                .map_err(|e| format!("vkQueueSubmit: {e}"))?;
            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences: {e}"))?;
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("vkResetFences: {e}"))?;
        }

        if let Some(out) = readback_rgba {
            out.resize(copy_len, 0);
            unsafe {
                ptr::copy_nonoverlapping(self.staging_mapped, out.as_mut_ptr(), copy_len);
            }
        }

        self.stats.frames_submitted += 1;
        self.stats.last_submit_us = t0.elapsed().as_micros() as u64;
        Ok(())
    }
}

impl Drop for VulkanGsRenderer {
    fn drop(&mut self) {
        let _init_guard = VK_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            for &pipe in &self.pipelines {
                self.device.destroy_pipeline(pipe, None);
            }
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.desc_set_layout, None);
            self.device.destroy_framebuffer(self.framebuffer, None);
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.unmap_memory(self.tex_staging_mem);
            self.device.destroy_buffer(self.tex_staging_buf, None);
            self.device.free_memory(self.tex_staging_mem, None);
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
            self.device.unmap_memory(self.vbuf_mem);
            self.device.destroy_buffer(self.vbuf, None);
            self.device.free_memory(self.vbuf_mem, None);
            self.device.unmap_memory(self.staging_mem);
            self.device.destroy_buffer(self.staging_buf, None);
            self.device.free_memory(self.staging_mem, None);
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

fn select_physical_device(
    instance: &ash::Instance,
    devices: &[vk::PhysicalDevice],
) -> Option<(vk::PhysicalDevice, String, u32)> {
    let mut best: Option<(i32, vk::PhysicalDevice, String, u32)> = None;
    for &phys in devices {
        let props = unsafe { instance.get_physical_device_properties(phys) };
        let queues = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let Some((q_idx, _)) = queues.iter().enumerate().find(|(_, q)| {
            q.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER)
        }) else {
            continue;
        };
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 100,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 50,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 25,
            vk::PhysicalDeviceType::CPU => 10,
            _ => 1,
        };
        let name = CStr::from_bytes_until_nul(&props.device_name.map(|c| c as u8))
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "Vulkan Device".to_string());
        if best.as_ref().is_none_or(|b| score > b.0) {
            best = Some((score, phys, name, q_idx as u32));
        }
    }
    best.map(|(_, phys, name, q)| (phys, name, q))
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
