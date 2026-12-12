//! Wayland presentation on the GS graphics queue. The MTGS thread is the only
//! user of the swapchain. It never maps a rendered frame into host memory.
use super::{FRAMES_IN_FLIGHT, VulkanGsRenderer};
use ash::{khr, vk};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::sync::Arc;

trait NativeWindow: HasDisplayHandle + HasWindowHandle + Send + Sync {}
impl<T: HasDisplayHandle + HasWindowHandle + Send + Sync> NativeWindow for T {}

pub struct WaylandTarget {
    window: Arc<dyn NativeWindow>,
    size: Box<dyn Fn() -> (u32, u32) + Send + Sync>,
}

impl WaylandTarget {
    pub fn new<T>(window: Arc<T>, size: fn(&T) -> (u32, u32)) -> Self
    where
        T: HasDisplayHandle + HasWindowHandle + Send + Sync + 'static,
    {
        Self {
            window: window.clone(),
            size: Box::new(move || size(&window)),
        }
    }
}

pub(super) struct Presenter {
    // Retain the native handles until after vkDestroySurfaceKHR.
    target: WaylandTarget,
    device: ash::Device,
    phys: vk::PhysicalDevice,
    surfaces: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swaps: khr::swapchain::Device,
    swap: vk::SwapchainKHR,
    extent: vk::Extent2D,
    requested: (u32, u32),
    images: Vec<vk::Image>,
    // Acquire waits are retired by slot fences. Presentation waits are
    // retired only when the same swapchain image has been reacquired.
    acquired: Vec<vk::Semaphore>,
    ready: Vec<vk::Semaphore>,
}

pub(super) struct Frame {
    pub acquired: vk::Semaphore,
    pub ready: vk::Semaphore,
    image: vk::Image,
    index: u32,
    extent: vk::Extent2D,
}

impl Presenter {
    pub fn new(
        gs: &VulkanGsRenderer,
        phys: vk::PhysicalDevice,
        family: u32,
        target: WaylandTarget,
    ) -> Result<Self, String> {
        let display = target.window.display_handle().map_err(|e| e.to_string())?;
        let window = target.window.window_handle().map_err(|e| e.to_string())?;
        let (RawDisplayHandle::Wayland(d), RawWindowHandle::Wayland(w)) =
            (display.as_raw(), window.as_raw())
        else {
            return Err("--direct requires Wayland".into());
        };
        let wayland = khr::wayland_surface::Instance::new(&gs._entry, &gs.instance);
        let info = vk::WaylandSurfaceCreateInfoKHR::default()
            .display(d.display.as_ptr().cast())
            .surface(w.surface.as_ptr().cast());
        // SAFETY: target owns both handles for the lifetime of the surface.
        let surface =
            unsafe { wayland.create_wayland_surface(&info, None) }.map_err(|e| e.to_string())?;
        let mut this = Self {
            target,
            phys,
            surface,
            device: gs.device.clone(),
            surfaces: khr::surface::Instance::new(&gs._entry, &gs.instance),
            swaps: khr::swapchain::Device::new(&gs.instance, &gs.device),
            swap: vk::SwapchainKHR::null(),
            extent: vk::Extent2D::default(),
            requested: (0, 0),
            images: Vec::new(),
            acquired: Vec::new(),
            ready: Vec::new(),
        };
        unsafe {
            if !this
                .surfaces
                .get_physical_device_surface_support(phys, family, surface)
                .map_err(|e| e.to_string())?
            {
                return Err("GS queue cannot present to this Wayland surface".into());
            }
            for _ in 0..FRAMES_IN_FLIGHT {
                this.acquired.push(
                    this.device
                        .create_semaphore(&Default::default(), None)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        let size = (this.target.size)();
        if size.0 > 0 && size.1 > 0 {
            this.recreate(size)
                .map_err(|e| format!("Wayland swapchain: {e}"))?;
        }
        Ok(this)
    }

    fn recreate(&mut self, size: (u32, u32)) -> Result<(), vk::Result> {
        unsafe {
            let caps = self
                .surfaces
                .get_physical_device_surface_capabilities(self.phys, self.surface)?;
            let formats = self
                .surfaces
                .get_physical_device_surface_formats(self.phys, self.surface)?;
            let modes = self
                .surfaces
                .get_physical_device_surface_present_modes(self.phys, self.surface)?;
            let format = formats
                .iter()
                .find(|f| {
                    f.format == vk::Format::B8G8R8A8_UNORM
                        && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
                .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
            if !caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::TRANSFER_DST)
            {
                return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
            }
            let mode = [
                vk::PresentModeKHR::MAILBOX,
                vk::PresentModeKHR::IMMEDIATE,
                vk::PresentModeKHR::FIFO,
            ]
            .into_iter()
            .find(|m| modes.contains(m))
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
            let mut count = caps.min_image_count + 1;
            if caps.max_image_count != 0 {
                count = count.min(caps.max_image_count);
            }
            let extent = if caps.current_extent.width == u32::MAX {
                vk::Extent2D {
                    width: size
                        .0
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: size
                        .1
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            } else {
                caps.current_extent
            };
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(mode)
                .clipped(true)
                .old_swapchain(self.swap);
            self.device.device_wait_idle()?;
            let swap = self.swaps.create_swapchain(&info, None)?;
            self.release_images();
            self.swap = swap;
            self.images = self.swaps.get_swapchain_images(swap)?;
            for _ in &self.images {
                self.ready
                    .push(self.device.create_semaphore(&Default::default(), None)?);
            }
            self.extent = extent;
            self.requested = size;
            eprintln!(
                "[ps2-direct] Wayland Vulkan {}x{} {mode:?}",
                extent.width, extent.height
            );
            Ok(())
        }
    }

    pub fn acquire(&mut self, slot: usize) -> Result<Option<Frame>, String> {
        let size = (self.target.size)();
        if size.0 == 0 || size.1 == 0 {
            return Ok(None);
        }
        if self.requested != size {
            self.recreate(size)
                .map_err(|e| format!("Wayland resize: {e}"))?;
        }
        let acquired = self.acquired[slot];
        // Bound back-pressure so closing a hidden window can always stop MTGS.
        match unsafe {
            self.swaps
                .acquire_next_image(self.swap, 50_000_000, acquired, vk::Fence::null())
        } {
            Ok((index, suboptimal)) => {
                if suboptimal {
                    self.requested = (0, 0);
                }
                Ok(Some(Frame {
                    acquired,
                    ready: self.ready[index as usize],
                    image: self.images[index as usize],
                    index,
                    extent: self.extent,
                }))
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.requested = (0, 0);
                Ok(None)
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Ok(None),
            Err(e) => Err(format!("vkAcquireNextImageKHR: {e}")),
        }
    }

    pub fn present(&mut self, queue: vk::Queue, frame: Frame) -> Result<(), String> {
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(&frame.ready))
            .swapchains(std::slice::from_ref(&self.swap))
            .image_indices(std::slice::from_ref(&frame.index));
        match unsafe { self.swaps.queue_present(queue, &info) } {
            Ok(false) => (),
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.requested = (0, 0),
            Err(e) => return Err(format!("vkQueuePresentKHR: {e}")),
        }
        Ok(())
    }

    fn release_images(&mut self) {
        // Called with the device idle on resize or from VulkanGsRenderer::drop.
        unsafe {
            for sem in self.ready.drain(..) {
                self.device.destroy_semaphore(sem, None);
            }
            self.swaps.destroy_swapchain(self.swap, None);
        }
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        self.release_images();
        unsafe {
            for sem in self.acquired.drain(..) {
                self.device.destroy_semaphore(sem, None);
            }
            self.surfaces.destroy_surface(self.surface, None);
        }
    }
}

impl Frame {
    pub fn record_blit(&self, gs: &VulkanGsRenderer, src: vk::Image, width: u32, height: u32) {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let (w, h) = (self.extent.width, self.extent.height);
        let (ar_w, ar_h) = gs
            .upscale
            .output_resolution
            .map(|_| (width, height))
            .unwrap_or((4, 3));
        let x = w.saturating_sub(h * ar_w / ar_h) / 2;
        let y = h.saturating_sub(w * ar_h / ar_w) / 2;
        let layer = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let offset = |x: u32, y: u32, z| vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z,
        };
        let blit = vk::ImageBlit::default()
            .src_subresource(layer)
            .dst_subresource(layer)
            .src_offsets([offset(0, 0, 0), offset(width, height, 1)])
            .dst_offsets([offset(x, y, 0), offset(w - x, h - y, 1)]);
        gs.cmd_image_barrier(
            self.image,
            Layout::UNDEFINED,
            Layout::TRANSFER_DST_OPTIMAL,
            Stage::TRANSFER,
            Stage::TRANSFER,
            Access::empty(),
            Access::TRANSFER_WRITE,
        );
        if x != 0 || y != 0 {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            unsafe {
                gs.device.cmd_clear_color_image(
                    gs.cmd_buf,
                    self.image,
                    Layout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue {
                        float32: [0., 0., 0., 1.],
                    },
                    &[range],
                );
            }
            gs.cmd_image_barrier(
                self.image,
                Layout::TRANSFER_DST_OPTIMAL,
                Layout::TRANSFER_DST_OPTIMAL,
                Stage::TRANSFER,
                Stage::TRANSFER,
                Access::TRANSFER_WRITE,
                Access::TRANSFER_WRITE,
            );
        }
        unsafe {
            gs.device.cmd_blit_image(
                gs.cmd_buf,
                src,
                Layout::TRANSFER_SRC_OPTIMAL,
                self.image,
                Layout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );
        }
        gs.cmd_image_barrier(
            self.image,
            Layout::TRANSFER_DST_OPTIMAL,
            Layout::PRESENT_SRC_KHR,
            Stage::TRANSFER,
            Stage::BOTTOM_OF_PIPE,
            Access::TRANSFER_WRITE,
            Access::empty(),
        );
    }
}
