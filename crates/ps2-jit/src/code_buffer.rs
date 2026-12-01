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

/// Contiguous page-aligned executable code cache with W^X transitions (`RW` ↔ `RX`).
pub struct ExecCodeCache {
    base: NonNull<u8>,
    capacity: usize,
    cursor: usize,
    writable: bool,
}

impl ExecCodeCache {
    /// Allocates an anonymous `capacity`-byte buffer (rounded up to 4 KiB pages).
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        let cap = capacity_bytes.max(64 * 1024).div_ceil(4096) * 4096;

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

        Ok(Self {
            base: NonNull::new(ptr.cast::<u8>()).expect("checked non-null"),
            capacity: cap,
            cursor: 0,
            writable: true,
        })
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

    /// Resets the bump cursor (call only when no compiled blocks are executing).
    pub fn reset(&mut self) {
        self.ensure_writable();
        self.cursor = 0;
    }

    fn ensure_writable(&mut self) {
        if !self.writable {
            // SAFETY: `self.base` points to `self.capacity` page-aligned bytes owned by `self`.
            let rc = unsafe {
                libc::mprotect(
                    self.base.as_ptr().cast(),
                    self.capacity,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            };
            assert_eq!(rc, 0, "mprotect(PROT_READ|PROT_WRITE) failed");
            self.writable = true;
        }
    }

    fn ensure_executable(&mut self) {
        if self.writable {
            // SAFETY: `self.base` points to `self.capacity` page-aligned bytes owned by `self`.
            // Enforces W^X by dropping write permission before enabling execution.
            let rc = unsafe {
                libc::mprotect(
                    self.base.as_ptr().cast(),
                    self.capacity,
                    libc::PROT_READ | libc::PROT_EXEC,
                )
            };
            assert_eq!(rc, 0, "mprotect(PROT_READ|PROT_EXEC) failed");
            self.writable = false;
        }
    }

    /// Appends emitted machine code at a 16-byte-aligned offset and switches to `RX`.
    pub fn write_block(&mut self, code: &[u8]) -> Option<usize> {
        let aligned = (self.cursor + 15) & !15;
        let end = aligned.checked_add(code.len())?;
        if end > self.capacity {
            return None;
        }
        self.ensure_writable();

        // SAFETY: `aligned + code.len() <= self.capacity`, memory is writable, and
        // `code` does not overlap our private `mmap` allocation.
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), self.base.as_ptr().add(aligned), code.len());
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
        self.ensure_executable();
        // SAFETY: `offset < self.cursor <= self.capacity` and region is `PROT_READ | PROT_EXEC`.
        // The emitted function conforms to System V AMD64 `extern "C" fn(*mut u8) -> u32`.
        unsafe {
            let entry_ptr = self.base.as_ptr().add(offset);
            let func: NativeBlockFn = std::mem::transmute(entry_ptr);
            func(ctx)
        }
    }
}

impl Drop for ExecCodeCache {
    fn drop(&mut self) {
        // SAFETY: `self.base` was allocated by `mmap` with length `self.capacity` and is
        // unmapped exactly once here.
        unsafe {
            let _ = libc::munmap(self.base.as_ptr().cast(), self.capacity);
        }
    }
}
