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
    cursor: usize,
    writable: bool,
}

impl ExecCodeCache {
    /// Allocates an anonymous `capacity`-byte buffer (rounded up to 4 KiB pages).
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        let cap = capacity_bytes.max(64 * 1024).div_ceil(4096) * 4096;

        #[cfg(target_os = "linux")]
        if let Some((rw_base, rx_base)) = Self::try_alloc_dual_mapped(cap) {
            return Ok(Self {
                rw_base,
                rx_base,
                dual_mapped: true,
                capacity: cap,
                cursor: 0,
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
            cursor: 0,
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
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    /// Returns the raw RX execution pointer for a compiled block at `offset`.
    #[inline]
    pub fn exec_addr(&self, offset: usize) -> usize {
        debug_assert!(offset < self.capacity);
        (self.rx_base.as_ptr() as usize).wrapping_add(offset)
    }

    /// Resets the bump cursor (call only when no compiled blocks are executing).
    pub fn reset(&mut self) {
        if !self.dual_mapped {
            self.ensure_writable();
        }
        self.cursor = 0;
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

    /// Appends emitted machine code at a 16-byte-aligned offset (strictly W^X).
    pub fn write_block(&mut self, code: &[u8]) -> Option<usize> {
        let aligned = (self.cursor + 15) & !15;
        let end = aligned.checked_add(code.len())?;
        if end > self.capacity {
            return None;
        }
        if self.dual_mapped {
            // SAFETY: `aligned + code.len() <= self.capacity`, `rw_base` is permanently RW and
            // shares physical pages with `rx_base` (x86_64 has coherent I-cache across aliases).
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
        // SAFETY: `aligned + code.len() <= self.capacity`, memory is writable, and
        // `code` does not overlap our private `mmap` allocation.
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), self.rw_base.as_ptr().add(aligned), code.len());
        }
        self.cursor = end;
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
