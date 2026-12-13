//! SLUS-21267 blends the previous field's 256×256 PSMCT16 reflection target
//! back into itself. Its current pixels exist only on the GPU, outside GS VRAM.
use super::{ColorTargetFormat, TEX_STAGING_BYTES, VulkanGsRenderer, vk};
use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};

const BASE: usize = 0x30_0000;
const PSM: u8 = 2;
const SIZE: u32 = 256;

impl VulkanGsRenderer {
    pub const REFLECTION_BYTES: usize = (SIZE * SIZE * 4) as usize;

    /// Called with the MTGS worker stopped. Keep a canonical RGBA copy so a
    /// CLI snapshot can also be loaded on a BGRA display, or vice versa.
    pub fn capture_reflection(&mut self) -> Result<Option<Vec<u8>>, String> {
        let Some(target) = self
            .rtt_slots
            .iter()
            .find(|s| s.fb_base_bytes == Some(BASE) && s.fb_psm == PSM)
            .and_then(|s| s.gpu.as_ref())
            .filter(|t| t.initialized && t.width == SIZE && t.height == SIZE)
        else {
            return Ok(None);
        };
        let (image, layout) = (target.image, target.last_layout);
        self.wait_gpu_idle()?;
        self.submit_transfer(|vk| vk.copy_reflection(image, layout, false))?;
        let mut pixels = self.reflection_staging().to_vec();
        self.convert_channels(&mut pixels);
        Ok(Some(pixels))
    }

    pub fn restore_reflection(&mut self, mut pixels: Vec<u8>) -> Result<(), String> {
        if pixels.len() != Self::REFLECTION_BYTES {
            return Err("Unexpected GS reflection size".into());
        }
        self.wait_gpu_idle()?;
        let i = self
            .acquire_rtt_slot(BASE, PSM, self.stats.frames_submitted)
            .ok_or("No GS reflection slot")?;
        self.ensure_rtt_slot_image(i, SIZE, SIZE)?;
        self.convert_channels(&mut pixels);
        self.reflection_staging().copy_from_slice(&pixels);
        let image = self.rtt_slots[i].gpu.as_ref().unwrap().image;
        self.submit_transfer(|vk| vk.copy_reflection(image, Layout::UNDEFINED, true))?;
        let gpu = self.rtt_slots[i].gpu.as_mut().unwrap();
        gpu.initialized = true;
        gpu.last_layout = Layout::SHADER_READ_ONLY_OPTIMAL;
        Ok(())
    }

    fn convert_channels(&self, pixels: &mut [u8]) {
        if self.color_format == ColorTargetFormat::Bgra8888 {
            for pixel in pixels.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
            }
        }
    }

    fn reflection_staging(&mut self) -> &mut [u8] {
        const { assert!(VulkanGsRenderer::REFLECTION_BYTES <= TEX_STAGING_BYTES) };
        // SAFETY: the coherent staging allocation stays mapped for the life of
        // the renderer. Both callers wait for all pending transfers first.
        unsafe { std::slice::from_raw_parts_mut(self.tex_staging_mapped, Self::REFLECTION_BYTES) }
    }

    fn copy_reflection(&self, image: vk::Image, old: Layout, upload: bool) {
        let (layout, access) = if upload {
            (Layout::TRANSFER_DST_OPTIMAL, Access::TRANSFER_WRITE)
        } else {
            (Layout::TRANSFER_SRC_OPTIMAL, Access::TRANSFER_READ)
        };
        self.cmd_image_barrier(
            image,
            old,
            layout,
            Stage::ALL_COMMANDS,
            Stage::TRANSFER,
            Access::MEMORY_WRITE,
            access,
        );
        let region = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: SIZE,
                height: SIZE,
                depth: 1,
            })];
        // SAFETY: the image has one 32-bit color plane with the checked extent,
        // and submit_transfer owns the current command buffer until its fence.
        unsafe {
            if upload {
                self.device.cmd_copy_buffer_to_image(
                    self.cmd_buf,
                    self.tex_staging_buf,
                    image,
                    layout,
                    &region,
                );
            } else {
                self.device.cmd_copy_image_to_buffer(
                    self.cmd_buf,
                    image,
                    layout,
                    self.tex_staging_buf,
                    &region,
                );
            }
        }
        self.cmd_image_barrier(
            image,
            layout,
            if upload {
                Layout::SHADER_READ_ONLY_OPTIMAL
            } else {
                old
            },
            Stage::TRANSFER,
            Stage::ALL_COMMANDS,
            access,
            Access::MEMORY_READ | Access::MEMORY_WRITE,
        );
    }
}
