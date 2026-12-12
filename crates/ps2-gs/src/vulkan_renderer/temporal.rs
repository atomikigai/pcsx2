//! Vulkan-only temporal upscaling. All history belongs to one renderer and
//! one pair of input/output extents. The parent waits for idle before teardown.
mod api;
use super::{
    FsrMode, VulkanGsRenderer, create_device_image, create_image_view, create_shader_module, vk,
};
use vk::{DescriptorType as Descriptor, ImageLayout as Layout, ImageUsageFlags as Usage};
const COMPUTE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const MOTION: &[u8] = include_bytes!("../../shaders/fsr_motion.comp.spv");

struct Image {
    device: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    bytes: u64,
}
impl Image {
    fn new(
        gs: &VulkanGsRenderer,
        [w, h]: [u32; 2],
        format: vk::Format,
        usage: Usage,
    ) -> Result<Self, String> {
        let (image, memory, bytes) = create_device_image(
            &gs.device,
            &gs.mem_props,
            w,
            h,
            format,
            usage | Usage::SAMPLED,
            false,
        )?;
        let mut owned = Self {
            device: gs.device.clone(),
            image,
            memory,
            view: vk::ImageView::null(),
            bytes,
        };
        owned.view = create_image_view(&gs.device, image, format, vk::ImageAspectFlags::COLOR)?;
        Ok(owned)
    }
}
impl Drop for Image {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

pub(super) struct Temporal {
    device: ash::Device,
    upscaler: api::Upscaler,
    history: Image,
    motion: Image,
    reactive: Image,
    output: Image,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    render: [u32; 2],
    phase: u32,
    phases: u32,
    previous: Option<[f32; 2]>,
}

impl Temporal {
    pub fn new(gs: &VulkanGsRenderer, render: [u32; 2], output: [u32; 2]) -> Result<Self, String> {
        if !gs.temporal_supported
            || output[0] < render[0]
            || output[1] < render[1]
            || render[0] < 64
            || render[1] < 64
        {
            return Err("unsupported Vulkan features or upscaling dimensions".into());
        }
        let format = gs.color_format.vk_format();
        let ratio = output[0] as f32 / render[0] as f32;
        let mut t = Self {
            device: gs.device.clone(),
            upscaler: api::Upscaler::new(gs, render, output)?,
            history: Image::new(gs, render, format, Usage::TRANSFER_DST)?,
            motion: Image::new(gs, render, vk::Format::R16G16_SFLOAT, Usage::STORAGE)?,
            reactive: Image::new(gs, render, vk::Format::R8_UNORM, Usage::STORAGE)?,
            output: Image::new(gs, output, format, Usage::STORAGE | Usage::TRANSFER_SRC)?,
            pool: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            set: vk::DescriptorSet::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            render,
            phase: 0,
            phases: ((8.0 * ratio * ratio) as u32).clamp(8, 128),
            previous: None,
        };
        t.prepare(gs.image_view, gs.tex_samplers[1])
            .map_err(|e| format!("motion estimation: {e}"))?;
        Ok(t)
    }
    pub fn mode(&self) -> FsrMode {
        self.upscaler.mode
    }
    pub fn bytes(&self) -> u64 {
        self.history.bytes + self.motion.bytes + self.reactive.bytes + self.output.bytes
    }

    fn prepare(&mut self, current: vk::ImageView, sampler: vk::Sampler) -> Result<(), vk::Result> {
        const TEX: Descriptor = Descriptor::COMBINED_IMAGE_SAMPLER;
        const STORE: Descriptor = Descriptor::STORAGE_IMAGE;
        let types = [TEX, TEX, STORE, STORE];
        let bindings = [0, 1, 2, 3].map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(types[i as usize])
                .descriptor_count(1)
                .stage_flags(COMPUTE)
        });
        let sizes = [TEX, STORE].map(|ty| vk::DescriptorPoolSize {
            ty,
            descriptor_count: 2,
        });
        let device = &self.device;
        // All handles start null. Drop also releases partial allocations on errors.
        unsafe {
            self.pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            self.set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layouts = [self.set_layout];
            self.set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )?[0];
            for (i, view) in [
                current,
                self.history.view,
                self.motion.view,
                self.reactive.view,
            ]
            .into_iter()
            .enumerate()
            {
                let info = [vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(view)
                    .image_layout(if i < 2 {
                        Layout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        Layout::GENERAL
                    })];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(types[i])
                    .image_info(&info);
                device.update_descriptor_sets(&[write], &[]);
            }
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(COMPUTE)
                .size(12)];
            self.layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let module = create_shader_module(device, MOTION)
                .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(COMPUTE)
                .module(module)
                .name(c"main");
            let pipeline = vk::ComputePipelineCreateInfo::default()
                .layout(self.layout)
                .stage(stage);
            let built =
                device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline], None);
            device.destroy_shader_module(module, None);
            self.pipeline = built.map_err(|(_, err)| err)?[0];
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.previous = None;
        self.phase = 0;
    }
    pub fn jitter(&self) -> [f32; 2] {
        // The SDK's Halton(2,3) projection sequence in render-pixel units.
        [2, 3].map(|base| {
            let mut i = self.phase + 1;
            let mut step = 1.;
            let mut value = -0.5;
            while i > 0 {
                step /= base as f32;
                value += (i % base) as f32 * step;
                i /= base;
            }
            value
        })
    }

    pub fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        color: vk::Image,
        depth: vk::Image,
        sharpness: f32,
    ) -> Result<vk::Image, String> {
        let jitter = self.jitter();
        let prev = self.previous.unwrap_or(jitter);
        let reset = self.previous.is_none();
        let [w, h] = self.render;
        let device = &self.device;
        let history = self.history.image;
        let motion = self.motion.image;
        let reactive = self.reactive.image;
        let output = self.output.image;
        let read = Layout::SHADER_READ_ONLY_OPTIMAL;
        let discard = Layout::UNDEFINED;
        let general = Layout::GENERAL;
        let transition = |image, old, new| {
            let aspect = if image == depth {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            };
            vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_access_mask(if old == discard {
                    vk::AccessFlags::empty()
                } else {
                    vk::AccessFlags::MEMORY_WRITE
                })
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspect)
                        .level_count(1)
                        .layer_count(1),
                )
        };
        // Frames share history and SDK scratch resources on a single graphics queue.
        // Include the previous frame's compute reads before reusing attachments.
        let barrier = |images: &[vk::ImageMemoryBarrier]| unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ)],
                &[],
                images,
            )
        };
        barrier(&[
            transition(color, Layout::COLOR_ATTACHMENT_OPTIMAL, read),
            transition(depth, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, read),
            transition(history, if reset { discard } else { read }, read),
            transition(motion, discard, general),
            transition(reactive, discard, general),
            transition(output, discard, general),
        ]);
        let mut params = [0u8; 12];
        params[..4].copy_from_slice(&(prev[0] - jitter[0]).to_ne_bytes());
        params[4..8].copy_from_slice(&(prev[1] - jitter[1]).to_ne_bytes());
        params[8..].copy_from_slice(&u32::from(reset).to_ne_bytes());
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            device.cmd_push_constants(cmd, self.layout, COMPUTE, 0, &params);
            device.cmd_dispatch(cmd, w.div_ceil(8), h.div_ceil(8), 1);
        }
        let src = Layout::TRANSFER_SRC_OPTIMAL;
        let dst = Layout::TRANSFER_DST_OPTIMAL;
        barrier(&[
            transition(motion, general, read),
            transition(reactive, general, read),
            transition(color, read, src),
            transition(history, read, dst),
        ]);
        let layer = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let copy = vk::ImageCopy::default()
            .src_subresource(layer)
            .dst_subresource(layer)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            });
        unsafe { device.cmd_copy_image(cmd, color, src, history, dst, &[copy]) };
        barrier(&[transition(color, src, read), transition(history, dst, read)]);
        self.upscaler.record(
            cmd,
            [color, depth, motion, reactive, output],
            jitter,
            sharpness,
            reset,
        )?;
        barrier(&[]);
        self.previous = Some(jitter);
        self.phase = (self.phase + 1) % self.phases;
        Ok(output)
    }
}
impl Drop for Temporal {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
