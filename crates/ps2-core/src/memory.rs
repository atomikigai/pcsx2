//! PS2 EE physical/virtual address space with L1-friendly page LUT fast-path.
//!
//! Layout follows real PS2 EE hardware:
//! - `0x0000_0000..0x0200_0000` (32 MiB): EE Main RAM (mirrored at `0x2000_0000`, `0x3000_0000`, `0x8000_0000`, `0xA000_0000`)
//! - `0x1000_0000..0x1001_0000` (64 KiB): EE I/O registers (Timers, DMAC, GIF, VIF, INTC, SIF)
//! - `0x1100_0000..0x1101_0000` (64 KiB): VU0 / VU1 Code & Data RAM
//! - `0x1200_0000..0x1200_2000` (8 KiB): GS Privileged registers
//! - `0x1C00_0000..0x1C20_0000` (2 MiB): IOP RAM
//! - `0x1FC0_0000..0x2000_0000` (4 MiB): BIOS ROM (mirrored at `0x9FC0_0000`, `0xBFC0_0000`)
//! - `0x7000_0000..0x7000_4000` (16 KiB): EE Scratchpad RAM

#![forbid(unsafe_code)]

pub const MAIN_RAM_SIZE: usize = 32 * 1024 * 1024;
pub const BIOS_ROM_SIZE: usize = 4 * 1024 * 1024;
pub const SCRATCHPAD_SIZE: usize = 16 * 1024;
pub const IOP_RAM_SIZE: usize = 2 * 1024 * 1024;
pub const VU_MEM_SIZE: usize = 64 * 1024;

/// 4 KiB page classification for fast-path physical address resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemRegion {
    MainRam,
    BiosRom,
    Scratchpad,
    IopRam,
    VuMem,
    EeIo,
    GsPriv,
    Unmapped,
}

/// Decoded address mapping into a backing memory region or MMIO handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedAddr {
    pub region: MemRegion,
    pub offset: usize,
}

/// Translates an EE virtual address (KUSEG / KSEG0 / KSEG1 / uncached mirrors) to a physical region.
#[inline]
pub const fn resolve_ee_addr(vaddr: u32) -> ResolvedAddr {
    // Scratchpad lives at 0x7000_0000..0x7000_4000 (not stripped by KSEG mask).
    if vaddr >= 0x7000_0000 && vaddr < 0x7000_4000 {
        return ResolvedAddr {
            region: MemRegion::Scratchpad,
            offset: (vaddr - 0x7000_0000) as usize,
        };
    }

    // Strip KSEG0 (0x8000_0000) / KSEG1 (0xA000_0000) and uncached RAM mirrors (0x2000_0000 / 0x3000_0000).
    let mut paddr = vaddr & 0x1FFF_FFFF;
    if vaddr >= 0x2000_0000 && vaddr < 0x4000_0000 && (vaddr & 0x0FFF_FFFF) < MAIN_RAM_SIZE as u32 {
        paddr = vaddr & 0x01FF_FFFF;
    }

    if paddr < MAIN_RAM_SIZE as u32 {
        ResolvedAddr {
            region: MemRegion::MainRam,
            offset: paddr as usize,
        }
    } else if paddr >= 0x1FC0_0000 && paddr < 0x2000_0000 {
        ResolvedAddr {
            region: MemRegion::BiosRom,
            offset: (paddr - 0x1FC0_0000) as usize,
        }
    } else if paddr >= 0x1000_0000 && paddr < 0x1001_0000 {
        ResolvedAddr {
            region: MemRegion::EeIo,
            offset: (paddr - 0x1000_0000) as usize,
        }
    } else if paddr >= 0x1200_0000 && paddr < 0x1200_2000 {
        ResolvedAddr {
            region: MemRegion::GsPriv,
            offset: (paddr - 0x1200_0000) as usize,
        }
    } else if paddr >= 0x1C00_0000 && paddr < 0x1C20_0000 {
        ResolvedAddr {
            region: MemRegion::IopRam,
            offset: (paddr - 0x1C00_0000) as usize,
        }
    } else if paddr >= 0x1100_0000 && paddr < 0x1101_0000 {
        ResolvedAddr {
            region: MemRegion::VuMem,
            offset: (paddr - 0x1100_0000) as usize,
        }
    } else {
        ResolvedAddr {
            region: MemRegion::Unmapped,
            offset: paddr as usize,
        }
    }
}

/// Backing storage for all PS2 memories (allocated once; zero runtime allocations).
pub struct MemoryMap {
    ram: Box<[u8]>,
    bios: Box<[u8]>,
    scratchpad: Box<[u8]>,
    iop_ram: Box<[u8]>,
    vu_mem: Box<[u8]>,
    bios_loaded: bool,
}

impl Default for MemoryMap {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryMap {
    pub fn new() -> Self {
        Self {
            ram: vec![0u8; MAIN_RAM_SIZE].into_boxed_slice(),
            bios: vec![0u8; BIOS_ROM_SIZE].into_boxed_slice(),
            scratchpad: vec![0u8; SCRATCHPAD_SIZE].into_boxed_slice(),
            iop_ram: vec![0u8; IOP_RAM_SIZE].into_boxed_slice(),
            vu_mem: vec![0u8; VU_MEM_SIZE].into_boxed_slice(),
            bios_loaded: false,
        }
    }

    pub fn reset_volatile(&mut self) {
        self.ram.fill(0);
        self.scratchpad.fill(0);
        self.iop_ram.fill(0);
        self.vu_mem.fill(0);
    }

    pub fn load_bios_bytes(&mut self, data: &[u8]) {
        self.bios.fill(0);
        let len = data.len().min(BIOS_ROM_SIZE);
        self.bios[..len].copy_from_slice(&data[..len]);
        self.bios_loaded = len > 0;
    }

    #[inline]
    pub const fn has_bios(&self) -> bool {
        self.bios_loaded
    }

    #[inline]
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }

    #[inline]
    pub fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }

    #[inline]
    pub fn bios(&self) -> &[u8] {
        &self.bios
    }

    #[inline]
    pub fn scratchpad(&self) -> &[u8] {
        &self.scratchpad
    }

    #[inline]
    pub fn scratchpad_mut(&mut self) -> &mut [u8] {
        &mut self.scratchpad
    }

    #[inline]
    pub fn iop_ram(&self) -> &[u8] {
        &self.iop_ram
    }

    #[inline]
    pub fn iop_ram_mut(&mut self) -> &mut [u8] {
        &mut self.iop_ram
    }

    /// Reads an arbitrary byte slice from backing memory for RE viewers / DMA transfers.
    pub fn read_slice(&self, vaddr: u32, len: usize) -> Option<&[u8]> {
        let resolved = resolve_ee_addr(vaddr);
        let buf = match resolved.region {
            MemRegion::MainRam => &self.ram[..],
            MemRegion::BiosRom => &self.bios[..],
            MemRegion::Scratchpad => &self.scratchpad[..],
            MemRegion::IopRam => &self.iop_ram[..],
            MemRegion::VuMem => &self.vu_mem[..],
            _ => return None,
        };
        let end = resolved.offset.checked_add(len)?;
        buf.get(resolved.offset..end)
    }

    #[inline]
    fn backing_read(&self, resolved: ResolvedAddr) -> Option<(&[u8], usize)> {
        let buf = match resolved.region {
            MemRegion::MainRam => &self.ram[..],
            MemRegion::BiosRom => &self.bios[..],
            MemRegion::Scratchpad => &self.scratchpad[..],
            MemRegion::IopRam => &self.iop_ram[..],
            MemRegion::VuMem => &self.vu_mem[..],
            _ => return None,
        };
        Some((buf, resolved.offset))
    }

    #[inline]
    fn backing_write(&mut self, resolved: ResolvedAddr) -> Option<(&mut [u8], usize)> {
        let buf = match resolved.region {
            MemRegion::MainRam => &mut self.ram[..],
            MemRegion::Scratchpad => &mut self.scratchpad[..],
            MemRegion::IopRam => &mut self.iop_ram[..],
            MemRegion::VuMem => &mut self.vu_mem[..],
            // BIOS ROM is read-only
            _ => return None,
        };
        Some((buf, resolved.offset))
    }

    #[inline]
    pub fn read_u8_raw(&self, resolved: ResolvedAddr) -> u8 {
        let Some((buf, off)) = self.backing_read(resolved) else {
            return 0;
        };
        buf.get(off).copied().unwrap_or(0)
    }

    #[inline]
    pub fn read_u16_raw(&self, resolved: ResolvedAddr) -> u16 {
        let Some((buf, off)) = self.backing_read(resolved) else {
            return 0;
        };
        let Some(bytes) = buf.get(off..off + 2) else {
            return 0;
        };
        u16::from_le_bytes([bytes[0], bytes[1]])
    }

    #[inline]
    pub fn read_u32_raw(&self, resolved: ResolvedAddr) -> u32 {
        let Some((buf, off)) = self.backing_read(resolved) else {
            return 0;
        };
        let Some(bytes) = buf.get(off..off + 4) else {
            return 0;
        };
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    #[inline]
    pub fn read_u64_raw(&self, resolved: ResolvedAddr) -> u64 {
        let Some((buf, off)) = self.backing_read(resolved) else {
            return 0;
        };
        let Some(bytes) = buf.get(off..off + 8) else {
            return 0;
        };
        u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])
    }

    #[inline]
    pub fn read_u128_raw(&self, resolved: ResolvedAddr) -> u128 {
        let Some((buf, off)) = self.backing_read(resolved) else {
            return 0;
        };
        let off = off & !0xF; // EE LQ/SQ are always 16-byte aligned
        let Some(bytes) = buf.get(off..off + 16) else {
            return 0;
        };
        let mut arr = [0u8; 16];
        arr.copy_from_slice(bytes);
        u128::from_le_bytes(arr)
    }

    #[inline]
    pub fn write_u8_raw(&mut self, resolved: ResolvedAddr, val: u8) {
        if let Some((buf, off)) = self.backing_write(resolved)
            && let Some(slot) = buf.get_mut(off)
        {
            *slot = val;
        }
    }

    #[inline]
    pub fn write_u16_raw(&mut self, resolved: ResolvedAddr, val: u16) {
        if let Some((buf, off)) = self.backing_write(resolved)
            && let Some(dst) = buf.get_mut(off..off + 2)
        {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }

    #[inline]
    pub fn write_u32_raw(&mut self, resolved: ResolvedAddr, val: u32) {
        if let Some((buf, off)) = self.backing_write(resolved)
            && let Some(dst) = buf.get_mut(off..off + 4)
        {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }

    #[inline]
    pub fn write_u64_raw(&mut self, resolved: ResolvedAddr, val: u64) {
        if let Some((buf, off)) = self.backing_write(resolved)
            && let Some(dst) = buf.get_mut(off..off + 8)
        {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }

    #[inline]
    pub fn write_u128_raw(&mut self, resolved: ResolvedAddr, val: u128) {
        if let Some((buf, off)) = self.backing_write(resolved) {
            let off = off & !0xF;
            if let Some(dst) = buf.get_mut(off..off + 16) {
                dst.copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    /// Fast instruction fetch (word-aligned) for the EE execution loop.
    #[inline]
    pub fn fetch_u32(&self, pc: u32) -> u32 {
        self.read_u32_raw(resolve_ee_addr(pc & !3))
    }

    /// Live-patches a word-aligned 32-bit instruction or data value in writable EE memory
    /// (Main RAM or Scratchpad). Returns `Some(previous_word)` on success, or `None` if
    /// the address maps to read-only BIOS ROM or MMIO.
    pub fn patch_u32(&mut self, vaddr: u32, word: u32) -> Option<u32> {
        let aligned = vaddr & !3;
        let resolved = resolve_ee_addr(aligned);
        let prev = self.read_u32_raw(resolved);
        let (buf, off) = self.backing_write(resolved)?;
        let dst = buf.get_mut(off..off + 4)?;
        dst.copy_from_slice(&word.to_le_bytes());
        Some(prev)
    }
}
