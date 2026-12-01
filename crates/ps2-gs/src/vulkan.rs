//! Native Vulkan (`ash`) backend probe and hardware capability discovery.
//!
//! All `unsafe` FFI calls to `libvulkan` are isolated to this module with explicit
//! lifetime and teardown invariants.

#![allow(unsafe_code)]

use std::ffi::CStr;

use ash::vk;

/// Physical GPU class reported by Vulkan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VulkanDeviceKind {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other,
}

impl VulkanDeviceKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::DiscreteGpu => "Discrete GPU",
            Self::IntegratedGpu => "Integrated GPU",
            Self::VirtualGpu => "Virtual GPU",
            Self::Cpu => "Software (CPU)",
            Self::Other => "Other",
        }
    }
}

/// Summary of one Vulkan physical device available for bare-metal GS rendering.
#[derive(Debug, Clone)]
pub struct VulkanDeviceSummary {
    pub name: String,
    pub kind: VulkanDeviceKind,
    pub api_version: String,
    pub vram_mib: u64,
    pub graphics_queues: u32,
    pub compute_queues: u32,
}

/// Aggregate result of probing the host Vulkan loader and physical GPUs.
#[derive(Debug, Clone)]
pub struct VulkanBackendInfo {
    pub available: bool,
    pub loader_version: Option<String>,
    pub devices: Vec<VulkanDeviceSummary>,
    pub error: Option<String>,
}

fn format_vk_version(v: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(v),
        vk::api_version_minor(v),
        vk::api_version_patch(v)
    )
}

/// Safely probes the native Vulkan loader via `ash` without requiring a window surface.
pub fn probe_vulkan() -> VulkanBackendInfo {
    // SAFETY: `Entry::load()` dynamically opens the platform Vulkan loader (`libvulkan.so.1`)
    // and resolves global entry points. We keep `entry` alive until the temporary instance
    // is destroyed below.
    let entry = match unsafe { ash::Entry::load() } {
        Ok(entry) => entry,
        Err(err) => {
            return VulkanBackendInfo {
                available: false,
                loader_version: None,
                devices: Vec::new(),
                error: Some(format!("Vulkan loader unavailable: {err}")),
            };
        }
    };

    // SAFETY: `try_enumerate_instance_version` is a read-only global Vulkan 1.1+ query.
    let loader_version = unsafe { entry.try_enumerate_instance_version() }
        .ok()
        .flatten()
        .map(format_vk_version);

    let app_name = c"ps2-gs";
    let engine_name = c"pcsx2-rs";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .engine_name(engine_name)
        .api_version(vk::make_api_version(0, 1, 2, 0));
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

    // SAFETY: `app_info` and `create_info` borrow stack-lived CStr literals for the duration
    // of `create_instance`. The returned `instance` is explicitly destroyed before `entry` drops.
    let instance = match unsafe { entry.create_instance(&create_info, None) } {
        Ok(inst) => inst,
        Err(err) => {
            return VulkanBackendInfo {
                available: false,
                loader_version,
                devices: Vec::new(),
                error: Some(format!("vkCreateInstance failed: {err}")),
            };
        }
    };

    let mut devices = Vec::new();
    // SAFETY: `instance` is valid and alive; enumerated physical device handles are owned by it.
    if let Ok(phys_devices) = unsafe { instance.enumerate_physical_devices() } {
        for phys in phys_devices {
            // SAFETY: `phys` was returned by `enumerate_physical_devices` on this live `instance`.
            let props = unsafe { instance.get_physical_device_properties(phys) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
            let queues = unsafe { instance.get_physical_device_queue_family_properties(phys) };

            let name = CStr::from_bytes_until_nul(
                // Convert &[c_char] to &[u8] safely without relying on signedness
                &props.device_name.map(|c| c as u8),
            )
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "Unknown Vulkan Device".to_string());

            let kind = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => VulkanDeviceKind::DiscreteGpu,
                vk::PhysicalDeviceType::INTEGRATED_GPU => VulkanDeviceKind::IntegratedGpu,
                vk::PhysicalDeviceType::VIRTUAL_GPU => VulkanDeviceKind::VirtualGpu,
                vk::PhysicalDeviceType::CPU => VulkanDeviceKind::Cpu,
                _ => VulkanDeviceKind::Other,
            };

            let vram_bytes: u64 = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
                .iter()
                .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|h| h.size)
                .sum();

            let graphics_queues: u32 = queues
                .iter()
                .filter(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .map(|q| q.queue_count)
                .sum();
            let compute_queues: u32 = queues
                .iter()
                .filter(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .map(|q| q.queue_count)
                .sum();

            devices.push(VulkanDeviceSummary {
                name,
                kind,
                api_version: format_vk_version(props.api_version),
                vram_mib: vram_bytes / (1024 * 1024),
                graphics_queues,
                compute_queues,
            });
        }
    }

    // SAFETY: No child Vulkan objects were created; `instance` is destroyed once before `entry`.
    unsafe {
        instance.destroy_instance(None);
    }

    VulkanBackendInfo {
        available: !devices.is_empty(),
        loader_version,
        devices,
        error: None,
    }
}
