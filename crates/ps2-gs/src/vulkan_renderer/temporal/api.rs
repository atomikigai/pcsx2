//! Narrow C ABI for AMD's ffx_api.h, vk/ffx_api_vk.h and ffx_upscale.h.
//! Windows uses SDK 2.4. The Linux build uses the 1.1.4 backend descriptor.
use super::{FsrMode, VulkanGsRenderer, vk};
use libloading::Library;
use std::{
    ffi::{CStr, c_char, c_void},
    ptr,
};
use vk::Handle;

type Context = *mut c_void;
type Create = unsafe extern "C" fn(*mut Context, *mut Head, *const c_void) -> u32;
type Query = unsafe extern "C" fn(*mut Context, *mut Head) -> u32;
type Dispatch = unsafe extern "C" fn(*mut Context, *const Head) -> u32;
type Destroy = unsafe extern "C" fn(*mut Context, *const c_void) -> u32;

#[repr(C)]
struct Head {
    kind: u64,
    next: *mut Head,
}
impl Head {
    fn new(kind: u64) -> Self {
        Self {
            kind,
            next: ptr::null_mut(),
        }
    }
    fn then(mut self, next: &mut Head) -> Self {
        self.next = next;
        self
    }
}
#[repr(C)]
struct DeviceContext {
    device: vk::Device,
    physical: vk::PhysicalDevice,
    get_proc: vk::PFN_vkGetDeviceProcAddr,
}
#[repr(C)]
struct Versions {
    head: Head,
    effect: u64,
    device: *mut DeviceContext,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const c_char,
}
#[repr(C)]
struct Provider {
    head: Head,
    id: u64,
    name: *const c_char,
}
#[repr(C)]
struct Override {
    head: Head,
    id: u64,
}
#[cfg(windows)]
#[repr(C)]
struct ApiVersion {
    head: Head,
    version: u32,
}
#[repr(C)]
struct Backend {
    head: Head,
    device: DeviceContext,
}
#[repr(C)]
struct Upscale {
    head: Head,
    flags: u32,
    render: [u32; 2],
    output: [u32; 2],
    message: *const c_void,
}
#[repr(C)]
#[derive(Default)]
struct Resource {
    image: u64,
    desc: [u32; 8],
    state: u32,
}
impl Resource {
    fn texture(image: vk::Image, format: u32, [w, h]: [u32; 2], usage: u32) -> Self {
        // TEXTURE2D, one layer, one mip. UAVs are GENERAL, inputs COMPUTE_READ.
        Self {
            image: image.as_raw(),
            desc: [2, format, w, h, 1, 1, 0, usage],
            state: if usage == 2 { 2 } else { 4 },
        }
    }
}
#[repr(C)]
struct Frame {
    head: Head,
    cmd: vk::CommandBuffer,
    resources: [Resource; 7],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    render: [u32; 2],
    output: [u32; 2],
    sharpen: bool,
    sharpness: f32,
    delta_ms: f32,
    pre_exposure: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov: f32,
    units: f32,
    flags: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Resource>() == 48);
    assert!(size_of::<Frame>() == 432);
    assert!(size_of::<Upscale>() == 48);
};

pub(super) struct Upscaler {
    ctx: Context,
    dispatch: Dispatch,
    destroy: Destroy,
    _library: Library,
    pub mode: FsrMode,
    render: [u32; 2],
    output: [u32; 2],
    format: u32,
}

// The context moves with its Vulkan renderer. Only its owning thread calls the API.
unsafe impl Send for Upscaler {}

fn check(code: u32, op: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{op} returned {code}"))
    }
}

impl Upscaler {
    pub fn new(gs: &VulkanGsRenderer, render: [u32; 2], output: [u32; 2]) -> Result<Self, String> {
        let requested = gs.upscale.fsr;
        let path = FsrMode::runtime_path().ok_or("FidelityFX Vulkan runtime is missing")?;
        if cfg!(target_pointer_width = "32") {
            return Err("FidelityFX requires a 64-bit host".into());
        }
        // Load only the bundled library next to the executable. Function pointers
        // stay valid through destroy. All descriptor chains live until the call returns.
        let library = unsafe { Library::new(path) }.map_err(|e| e.to_string())?;
        let (create, query, dispatch, destroy) = unsafe {
            (
                *library
                    .get::<Create>(b"ffxCreateContext\0")
                    .map_err(|e| e.to_string())?,
                *library
                    .get::<Query>(b"ffxQuery\0")
                    .map_err(|e| e.to_string())?,
                *library
                    .get::<Dispatch>(b"ffxDispatch\0")
                    .map_err(|e| e.to_string())?,
                *library
                    .get::<Destroy>(b"ffxDestroyContext\0")
                    .map_err(|e| e.to_string())?,
            )
        };
        let mut device = DeviceContext {
            device: gs.device.handle(),
            physical: gs.physical,
            get_proc: gs.instance.fp_v1_0().get_device_proc_addr,
        };
        let mut ids = [0u64; 16];
        let mut names = [ptr::null(); 16];
        let mut count = ids.len() as u64;
        let mut versions = Versions {
            head: Head::new(4),
            effect: 0x10000,
            device: &mut device,
            count: &mut count,
            ids: ids.as_mut_ptr(),
            names: names.as_mut_ptr(),
        };
        check(
            unsafe { query(ptr::null_mut(), &mut versions.head) },
            "ffxQuery(versions)",
        )?;
        let providers: Vec<_> = ids
            .into_iter()
            .zip(names)
            .take(count as usize)
            .filter_map(|(id, name)| {
                if name.is_null() {
                    return None;
                }
                // AMD owns the NUL-terminated provider strings until library unload.
                let version = unsafe { CStr::from_ptr(name) }.to_str().ok()?;
                let major = version
                    .split('.')
                    .next()?
                    .trim_start_matches(|c: char| !c.is_ascii_digit());
                let mode = FsrMode::parse(major)?;
                Some((mode, id, version.to_owned()))
            })
            .collect();
        let mut backend = Backend {
            head: Head::new(if cfg!(windows) { 0x01000003 } else { 3 }),
            device,
        };
        #[cfg(windows)]
        let mut api = ApiVersion {
            head: Head::new(0x1000b),
            version: (4 << 22) | (1 << 12) | 2,
        };
        #[cfg(windows)]
        {
            backend.head.next = &mut api.head;
        }
        for mode in [requested, FsrMode::Fsr3]
            .into_iter()
            .take(if requested == FsrMode::Fsr4 { 2 } else { 1 })
        {
            for (_, id, version) in providers.iter().filter(|p| p.0 == mode) {
                let mut select = Override {
                    head: Head::new(5).then(&mut backend.head),
                    id: *id,
                };
                // Reversed Z, auto exposure and (FSR 4) perceptual input.
                let mut desc = Upscale {
                    head: Head::new(0x10000).then(&mut select.head),
                    flags: 8 | 32 | if mode == FsrMode::Fsr4 { 256 } else { 0 },
                    render,
                    output,
                    message: ptr::null(),
                };
                let mut ctx = ptr::null_mut();
                let code = unsafe { create(&mut ctx, &mut desc.head, ptr::null()) };
                if code != 0 || ctx.is_null() {
                    eprintln!("[fsr] create {version} failed ({code})");
                    continue;
                }
                let mut actual = Provider {
                    head: Head::new(6),
                    id: 0,
                    name: ptr::null(),
                };
                if unsafe { query(&mut ctx, &mut actual.head) } != 0 || actual.id != *id {
                    unsafe { destroy(&mut ctx, ptr::null()) };
                    continue;
                }
                eprintln!(
                    "[fsr] requested={} active={version} render={}x{} output={}x{}",
                    requested as u8, render[0], render[1], output[0], output[1]
                );
                let format = if gs.color_format.vk_format() == vk::Format::B8G8R8A8_UNORM {
                    14
                } else {
                    10
                };
                return Ok(Self {
                    ctx,
                    dispatch,
                    destroy,
                    _library: library,
                    mode,
                    render,
                    output,
                    format,
                });
            }
        }
        Err(format!(
            "no usable provider for {} ({providers:?})",
            requested.label()
        ))
    }

    pub fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        images: [vk::Image; 5],
        jitter: [f32; 2],
        sharpness: f32,
        reset: bool,
    ) -> Result<(), String> {
        let [color, depth, motion, reactive, output] = images;
        let render = self.render;
        let frame = Frame {
            head: Head::new(0x10001),
            cmd,
            resources: [
                Resource::texture(color, self.format, render, 0),
                Resource::texture(depth, 28, render, 4),
                Resource::texture(motion, 18, render, 0),
                Resource::default(),
                Resource::texture(reactive, 25, render, 0),
                Resource::default(),
                Resource::texture(output, self.format, self.output, 2),
            ],
            jitter,
            motion_scale: [1.0; 2],
            render,
            output: self.output,
            sharpen: sharpness > 0.0,
            sharpness,
            delta_ms: 1000.0 / 59.94,
            pre_exposure: 1.0,
            reset,
            // GS Z values have no game-independent camera metadata.
            near: 0.1,
            far: 1000.0,
            fov: std::f32::consts::FRAC_PI_3,
            units: 1.0,
            flags: if self.mode == FsrMode::Fsr4 { 2 } else { 0 },
        };
        check(
            unsafe { (self.dispatch)(&mut self.ctx, &frame.head) },
            "ffxDispatch(upscale)",
        )
    }
}
impl Drop for Upscaler {
    fn drop(&mut self) {
        unsafe { (self.destroy)(&mut self.ctx, ptr::null()) };
    }
}
