//! W^X-compliant executable code-cache allocator backed by anonymous `mmap` pages.
//!
//! All `unsafe` OS memory-mapping and function-pointer casts are strictly isolated
//! inside this module with documented safety invariants.

#![allow(unsafe_code)]

use std::ptr::{self, NonNull};

/// Signature of a JIT-compiled native basic block.
///
/// Receives a pointer to `JitRuntimeCtx` in `rdi` (System V AMD64 ABI) and returns
/// the number of guest instructions executed natively.
pub type NativeBlockFn = unsafe extern "C" fn(*mut u8) -> u32;

/// Contiguous page-aligned executable code cache with strict W^X enforcement.
///
/// On Linux, uses a dual-mapped anonymous `memfd` (one permanently `RW` view for writing
/// emitted machine code, one permanently `RX` view for execution) so block compilation incurs
/// **zero** `mprotect()` syscalls and zero kernel TLB shootdowns while preserving strict W^X.
/// Falls back to minimal per-page `mprotect()` if `memfd_create` is unavailable.
pub struct ExecCodeCache {
    rw_base: NonNull<u8>,
    rx_base: NonNull<u8>,
    dual_mapped: bool,
    capacity: usize,
    hot_limit: usize,
    cursor: usize,
    cold_cursor: usize,
    writable: bool,
}

impl ExecCodeCache {
    /// Allocates an anonymous `capacity`-byte buffer (rounded up to 4 KiB pages).
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        let cap = capacity_bytes.max(64 * 1024).div_ceil(4096) * 4096;
        Self::new_split(cap, cap)
    }

    /// Allocates a `capacity_bytes` W^X cache split into a hot region (`0..hot_bytes`) for
    /// tightly-packed basic blocks and a cold region (`hot_bytes..capacity`) for out-of-line
    /// slow-path stubs so cold fallbacks never pollute L1/L2 instruction cache.
    pub fn new_split(capacity_bytes: usize, hot_bytes: usize) -> Result<Self, String> {
        let cap = capacity_bytes.max(64 * 1024).div_ceil(4096) * 4096;
        let hot_limit = (hot_bytes.min(cap) & !4095).max(4096).min(cap);

        #[cfg(target_os = "linux")]
        if let Some((rw_base, rx_base)) = Self::try_alloc_dual_mapped(cap) {
            return Ok(Self {
                rw_base,
                rx_base,
                dual_mapped: true,
                capacity: cap,
                hot_limit,
                cursor: 0,
                cold_cursor: hot_limit,
                writable: false,
            });
        }

        // Fallback: single anonymous mapping with per-page W^X transitions.
        // SAFETY: `mmap` with `MAP_PRIVATE | MAP_ANONYMOUS` and `fd = -1` allocates fresh
        // zeroed RW memory owned exclusively by this `ExecCodeCache`. Returned `MAP_FAILED`
        // is checked immediately before wrapping in `NonNull`.
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                cap,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return Err("mmap failed for JIT executable code cache".to_string());
        }
        let base = NonNull::new(ptr.cast::<u8>()).expect("checked non-null");

        Ok(Self {
            rw_base: base,
            rx_base: base,
            dual_mapped: false,
            capacity: cap,
            hot_limit,
            cursor: 0,
            cold_cursor: hot_limit,
            writable: true,
        })
    }

    #[cfg(target_os = "linux")]
    fn try_alloc_dual_mapped(cap: usize) -> Option<(NonNull<u8>, NonNull<u8>)> {
        // SAFETY: Creates an anonymous in-memory file descriptor via `memfd_create`,
        // sizes it to `cap`, maps it twice (`RW` and `RX`) with `MAP_SHARED`, and closes the fd
        // (Linux keeps the backing shmem pages alive until both mappings are `munmap`ped).
        unsafe {
            let fd = libc::syscall(
                libc::SYS_memfd_create,
                c"ps2-jit-cache".as_ptr(),
                libc::MFD_CLOEXEC,
            ) as libc::c_int;
            if fd < 0 {
                return None;
            }
            if libc::ftruncate(fd, cap as libc::off_t) != 0 {
                libc::close(fd);
                return None;
            }
            let rw = libc::mmap(
                ptr::null_mut(),
                cap,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if rw == libc::MAP_FAILED || rw.is_null() {
                libc::close(fd);
                return None;
            }
            let rx = libc::mmap(
                ptr::null_mut(),
                cap,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            if rx == libc::MAP_FAILED || rx.is_null() {
                libc::munmap(rw, cap);
                return None;
            }
            Some((
                NonNull::new(rw.cast::<u8>())?,
                NonNull::new(rx.cast::<u8>())?,
            ))
        }
    }

    #[inline]
    pub const fn used_bytes(&self) -> usize {
        self.cursor
    }

    /// Returns the 16-byte-aligned offset where the next `write_block` will be placed.
    #[inline]
    pub const fn next_aligned_offset(&self) -> usize {
        (self.cursor + 15) & !15
    }

    #[inline]
    pub const fn next_aligned_cold_offset(&self) -> usize {
        (self.cold_cursor + 15) & !15
    }

    #[inline]
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub const fn hot_capacity_bytes(&self) -> usize {
        self.hot_limit
    }

    /// Returns the raw RX execution pointer for a compiled block at `offset`.
    #[inline]
    pub fn exec_addr(&self, offset: usize) -> usize {
        debug_assert!(offset < self.capacity);
        (self.rx_base.as_ptr() as usize).wrapping_add(offset)
    }

    /// Patches a 4-byte PC-relative `rel32` displacement at `rel32_offset` in the hot region
    /// to jump directly to `target_offset` (dual-mapped W^X safe with zero `mprotect` syscalls).
    #[inline]
    pub fn patch_rel32(&mut self, rel32_offset: usize, target_offset: usize) {
        debug_assert!(rel32_offset + 4 <= self.hot_limit && target_offset < self.capacity);
        let rel = ((target_offset as isize) - ((rel32_offset + 4) as isize)) as i32;
        if !self.dual_mapped {
            self.ensure_writable();
        }
        // SAFETY: `rel32_offset + 4 <= self.hot_limit <= self.capacity` and `rw_base` is writable.
        unsafe {
            ptr::copy_nonoverlapping(
                rel.to_le_bytes().as_ptr(),
                self.rw_base.as_ptr().add(rel32_offset),
                4,
            );
        }
    }

    /// Resets the bump cursors (call only when no compiled blocks are executing).
    pub fn reset(&mut self) {
        if !self.dual_mapped {
            self.ensure_writable();
        }
        self.cursor = 0;
        self.cold_cursor = self.hot_limit;
    }

    fn ensure_writable(&mut self) {
        if !self.dual_mapped && !self.writable {
            // SAFETY: `self.rw_base` points to `self.capacity` page-aligned bytes owned by `self`.
            let rc = unsafe {
                libc::mprotect(
                    self.rw_base.as_ptr().cast(),
                    self.capacity,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            };
            assert_eq!(rc, 0, "mprotect(PROT_READ|PROT_WRITE) failed");
            self.writable = true;
        }
    }

    fn ensure_executable(&mut self) {
        if !self.dual_mapped && self.writable {
            // SAFETY: `self.rx_base` points to `self.capacity` page-aligned bytes owned by `self`.
            // Enforces W^X by dropping write permission before enabling execution.
            let rc = unsafe {
                libc::mprotect(
                    self.rx_base.as_ptr().cast(),
                    self.capacity,
                    libc::PROT_READ | libc::PROT_EXEC,
                )
            };
            assert_eq!(rc, 0, "mprotect(PROT_READ|PROT_EXEC) failed");
            self.writable = false;
        }
    }

    /// Appends emitted hot machine code at a 16-byte-aligned offset (strictly W^X).
    pub fn write_block(&mut self, code: &[u8]) -> Option<usize> {
        let aligned = (self.cursor + 15) & !15;
        let end = aligned.checked_add(code.len())?;
        if end > self.hot_limit {
            return None;
        }
        if self.dual_mapped {
            // SAFETY: `aligned + code.len() <= self.hot_limit <= self.capacity`, `rw_base` is
            // permanently RW and shares physical pages with `rx_base`.
            unsafe {
                ptr::copy_nonoverlapping(
                    code.as_ptr(),
                    self.rw_base.as_ptr().add(aligned),
                    code.len(),
                );
            }
            self.cursor = end;
            return Some(aligned);
        }

        self.ensure_writable();
        // SAFETY: `aligned + code.len() <= self.hot_limit <= self.capacity`.
        unsafe {
            ptr::copy_nonoverlapping(
                code.as_ptr(),
                self.rw_base.as_ptr().add(aligned),
                code.len(),
            );
        }
        self.cursor = end;
        self.ensure_executable();
        Some(aligned)
    }

    /// Appends out-of-line cold slow-path stubs into the upper cold region (`hot_limit..capacity`).
    pub fn write_cold_block(&mut self, code: &[u8]) -> Option<usize> {
        if code.is_empty() {
            return Some(self.next_aligned_cold_offset());
        }
        let aligned = (self.cold_cursor + 15) & !15;
        let end = aligned.checked_add(code.len())?;
        if end > self.capacity {
            return None;
        }
        if self.dual_mapped {
            // SAFETY: `aligned + code.len() <= self.capacity`.
            unsafe {
                ptr::copy_nonoverlapping(
                    code.as_ptr(),
                    self.rw_base.as_ptr().add(aligned),
                    code.len(),
                );
            }
            self.cold_cursor = end;
            return Some(aligned);
        }

        self.ensure_writable();
        // SAFETY: `aligned + code.len() <= self.capacity`.
        unsafe {
            ptr::copy_nonoverlapping(
                code.as_ptr(),
                self.rw_base.as_ptr().add(aligned),
                code.len(),
            );
        }
        self.cold_cursor = end;
        self.ensure_executable();
        Some(aligned)
    }

    /// Invokes a previously written native block at `offset` with runtime context `ctx`.
    ///
    /// # Safety
    /// `offset` must be an entry offset returned by `write_block` for the current cache
    /// epoch, and `ctx` must point to a valid `JitRuntimeCtx` matching the emitted ABI.
    #[inline]
    pub unsafe fn call_block(&mut self, offset: usize, ctx: *mut u8) -> u32 {
        debug_assert!(offset < self.cursor);
        if !self.dual_mapped {
            self.ensure_executable();
        }
        // SAFETY: `offset < self.cursor <= self.capacity` and `rx_base` is `PROT_READ | PROT_EXEC`.
        // The emitted function conforms to System V AMD64 `extern "C" fn(*mut u8) -> u32`.
        unsafe {
            let entry_ptr = self.rx_base.as_ptr().add(offset);
            let func: NativeBlockFn = std::mem::transmute(entry_ptr);
            func(ctx)
        }
    }

    /// Registers an emitted JIT block in Linux `/tmp/perf-<pid>.map` when `PS2_JIT_PERF_MAP=1`
    /// is set so `cortana perf` / `perf` symbolize JIT frames with exact guest PCs.
    #[inline]
    pub fn register_perf_symbol(&self, offset: usize, len: usize, label: &str) {
        if len == 0 {
            return;
        }
        use std::io::Write;
        use std::sync::{Mutex, OnceLock};

        static PERF_MAP: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> =
            OnceLock::new();
        let file = PERF_MAP.get_or_init(|| {
            let enabled = std::env::var("PS2_JIT_PERF_MAP")
                .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            if !enabled {
                return None;
            }
            let path = format!("/tmp/perf-{}.map", std::process::id());
            let f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()?;
            Some(Mutex::new(std::io::BufWriter::with_capacity(16 * 1024, f)))
        });
        if let Some(lock) = file
            && let Ok(mut w) = lock.lock()
        {
            let addr = self.rx_base.as_ptr() as usize + offset;
            let _ = writeln!(w, "{addr:x} {len:x} {label}");
            let _ = w.flush();
        }
    }
}

impl Drop for ExecCodeCache {
    fn drop(&mut self) {
        // SAFETY: mappings were allocated by `mmap` with length `self.capacity` and are
        // unmapped exactly once here.
        unsafe {
            let _ = libc::munmap(self.rw_base.as_ptr().cast(), self.capacity);
            if self.dual_mapped {
                let _ = libc::munmap(self.rx_base.as_ptr().cast(), self.capacity);
            }
        }
    }
}
