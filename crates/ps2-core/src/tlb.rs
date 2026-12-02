//! 48-entry Emotion Engine R5900 Joint TLB with variable page sizes (4 KiB..16 MiB),
//! Scratchpad mapping (`EntryLo0.S`), and COP0 `TLBWI`/`TLBWR`/`TLBR`/`TLBP` support.

#![forbid(unsafe_code)]

/// Number of hardware TLB entries in the PS2 Emotion Engine R5900.
pub const TLB_ENTRY_COUNT: usize = 48;

/// Result of translating an EE virtual address through the Joint TLB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlbLookup {
    /// Physical address mapped cleanly (or Scratchpad `0x7000_0000 + offset`).
    Hit(u32),
    /// No matching entry found (triggers TLB Refill exception).
    Miss,
    /// Matching entry found, but `V == 0` (triggers TLB Invalid exception).
    Invalid,
    /// Write to matching valid entry with `D == 0` (triggers TLB Modified exception).
    Modified,
}

/// Single R5900 Joint TLB entry (maps an even/odd pair of virtual pages).
#[derive(Debug, Clone, Copy, Default)]
pub struct TlbEntry {
    pub page_mask: u32,
    pub entry_hi: u32,
    pub entry_lo0: u32,
    pub entry_lo1: u32,
    pub valid_slot: bool,
}

impl TlbEntry {
    #[inline]
    pub const fn asid(&self) -> u8 {
        (self.entry_hi & 0xFF) as u8
    }

    #[inline]
    pub const fn global(&self) -> bool {
        (self.entry_lo0 & 1) != 0 && (self.entry_lo1 & 1) != 0
    }

    #[inline]
    pub const fn scratchpad(&self) -> bool {
        (self.entry_lo0 & 0x8000_0000) != 0
    }

    #[inline]
    pub const fn vpn2(&self) -> u32 {
        self.entry_hi & !0x1FFF
    }

    /// Size of one page (even or odd half) in bytes.
    #[inline]
    pub const fn page_size_bytes(&self) -> u32 {
        let mask = (self.page_mask & 0x01FF_E000) | 0x1FFF;
        (mask + 1) >> 1
    }

    #[inline]
    pub fn matches(&self, vaddr: u32, asid: u8) -> bool {
        if !self.valid_slot {
            return false;
        }
        let compare_mask = !((self.page_mask & 0x01FF_E000) | 0x1FFF);
        if (vaddr & compare_mask) != (self.entry_hi & compare_mask) {
            return false;
        }
        self.global() || self.asid() == asid
    }

    /// Translates `vaddr` assuming `self.matches(vaddr, asid)` is true.
    #[inline]
    pub fn translate_matched(&self, vaddr: u32, is_write: bool) -> TlbLookup {
        if self.scratchpad() {
            return TlbLookup::Hit(0x7000_0000 | (vaddr & 0x3FFF));
        }

        let page_size = self.page_size_bytes();
        let odd = (vaddr & page_size) != 0;
        let lo = if odd { self.entry_lo1 } else { self.entry_lo0 };

        let v_bit = (lo & (1 << 1)) != 0;
        if !v_bit {
            return TlbLookup::Invalid;
        }
        let d_bit = (lo & (1 << 2)) != 0;
        if is_write && !d_bit {
            return TlbLookup::Modified;
        }

        let offset_mask = page_size - 1;
        let pfn = ((lo >> 6) & 0x000F_FFFF) << 12;
        let paddr = (pfn & !offset_mask) | (vaddr & offset_mask);
        TlbLookup::Hit(paddr)
    }
}

/// Complete 48-entry R5900 Joint TLB with fast-path bypass when unpopulated.
#[derive(Debug, Clone)]
pub struct Tlb {
    entries: [TlbEntry; TLB_ENTRY_COUNT],
    active_count: u8,
    identity_main_ram: bool,
    /// 4-entry MRU index cache avoiding 48-entry scans for hot Scratchpad/MMIO/Uncached pages.
    mru: [u8; 4],
    pub lookups: u64,
    pub hits: u64,
    pub misses: u64,
}

impl Default for Tlb {
    fn default() -> Self {
        Self::new()
    }
}

impl Tlb {
    pub fn new() -> Self {
        Self {
            entries: [TlbEntry::default(); TLB_ENTRY_COUNT],
            active_count: 0,
            identity_main_ram: true,
            mru: [0, 1, 2, 3],
            lookups: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn reset(&mut self) {
        self.entries = [TlbEntry::default(); TLB_ENTRY_COUNT];
        self.active_count = 0;
        self.identity_main_ram = true;
        self.mru = [0, 1, 2, 3];
        self.lookups = 0;
        self.hits = 0;
        self.misses = 0;
    }

    #[inline]
    pub const fn active_count(&self) -> u8 {
        self.active_count
    }

    /// Returns `true` when every active TLB mapping overlapping `0x0000_0000..0x0200_0000`
    /// is valid, writable (`D=1`), non-scratchpad, and identity-mapped (`pa == va`),
    /// allowing the Native x86_64 JIT to use zero-overhead direct fastmem on 32 MiB EE RAM.
    #[inline]
    pub const fn is_identity_main_ram(&self) -> bool {
        self.identity_main_ram
    }

    fn recompute_identity_main_ram(&mut self) {
        const RAM_END: u32 = 32 * 1024 * 1024;
        const SPR_BASE: u32 = 0x7000_0000;
        const SPR_END: u32 = 0x7000_4000;
        for e in &self.entries {
            if !e.valid_slot {
                continue;
            }
            let ps = e.page_size_bytes();
            let span = ps.saturating_mul(2);
            let vpn_base = e.entry_hi & !span.saturating_sub(1);
            let vpn_end = vpn_base.saturating_add(span);
            // Check KUSEG Main RAM (0x00..0x02), Uncached RAM mirrors (0x20..0x22, 0x30..0x32),
            // and Scratchpad (0x7000_0000..0x7000_4000).
            let overlaps_ram_or_mirror = vpn_base < RAM_END
                || (vpn_base < 0x2000_0000 + RAM_END && vpn_end > 0x2000_0000)
                || (vpn_base < 0x3000_0000 + RAM_END && vpn_end > 0x3000_0000);
            let overlaps_spr = vpn_base < SPR_END && vpn_end > SPR_BASE;
            if !overlaps_ram_or_mirror && !overlaps_spr {
                continue;
            }
            if overlaps_spr {
                if !e.scratchpad() || vpn_base != SPR_BASE || ps != 0x4000 {
                    self.identity_main_ram = false;
                    return;
                }
                continue;
            }
            if e.scratchpad() {
                self.identity_main_ram = false;
                return;
            }
            let off_mask = ps.saturating_sub(1);
            for (va, lo) in [
                (vpn_base, e.entry_lo0),
                (vpn_base.wrapping_add(ps), e.entry_lo1),
            ] {
                let in_ram = va < RAM_END
                    || (0x2000_0000..0x2000_0000 + RAM_END).contains(&va)
                    || (0x3000_0000..0x3000_0000 + RAM_END).contains(&va);
                if in_ram {
                    let v = (lo & 2) != 0;
                    let d = (lo & 4) != 0;
                    let pfn = ((lo >> 6) & 0x000F_FFFF) << 12;
                    let pa = pfn & !off_mask;
                    let expected_pa = va & (RAM_END - 1);
                    if !v || !d || pa != expected_pa {
                        self.identity_main_ram = false;
                        return;
                    }
                }
            }
        }
        self.identity_main_ram = true;
    }

    #[inline]
    pub fn entries(&self) -> &[TlbEntry; TLB_ENTRY_COUNT] {
        &self.entries
    }

    pub fn restore_entries(&mut self, entries: [TlbEntry; TLB_ENTRY_COUNT]) {
        self.entries = entries;
        self.active_count = self.entries.iter().filter(|e| e.valid_slot).count() as u8;
        self.recompute_identity_main_ram();
    }

    /// Writes a TLB entry at `index % 48` (`TLBWI` / `TLBWR`).
    pub fn write_entry(
        &mut self,
        index: usize,
        page_mask: u32,
        entry_hi: u32,
        entry_lo0: u32,
        entry_lo1: u32,
    ) {
        let slot = index % TLB_ENTRY_COUNT;
        let was_valid = self.entries[slot].valid_slot;
        let global = (entry_lo0 & 1) != 0 && (entry_lo1 & 1) != 0;
        let g_bit = u32::from(global);

        self.entries[slot] = TlbEntry {
            page_mask: page_mask & 0x01FF_E000,
            entry_hi: entry_hi & 0xFFFF_E0FF,
            entry_lo0: (entry_lo0 & 0xBFFF_FFFF) | g_bit,
            entry_lo1: (entry_lo1 & 0x3FFF_FFFF) | g_bit,
            valid_slot: true,
        };
        if !was_valid {
            self.active_count = self.active_count.saturating_add(1);
        }
        self.recompute_identity_main_ram();
    }

    /// Reads a TLB entry (`TLBR`).
    pub fn read_entry(&self, index: usize) -> TlbEntry {
        self.entries[index % TLB_ENTRY_COUNT]
    }

    /// Probes for a matching TLB entry (`TLBP`), returning its index or `0x8000_0000` on miss.
    pub fn probe(&self, entry_hi: u32) -> u32 {
        let asid = (entry_hi & 0xFF) as u8;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.matches(entry_hi, asid) {
                return idx as u32;
            }
        }
        0x8000_0000
    }

    /// Translates `vaddr` if it falls in a TLB-mapped segment and TLB entries are active.
    /// Returns `None` if direct-mapped (KSEG0/KSEG1 or unpopulated bare-ELF fast-path).
    #[inline]
    pub fn try_translate(&mut self, vaddr: u32, asid: u8, is_write: bool) -> Option<TlbLookup> {
        // KSEG0 (0x8000_0000..0x9FFF_FFFF) and KSEG1 (0xA000_0000..0xBFFF_FFFF) bypass TLB.
        if (0x8000_0000..0xC000_0000).contains(&vaddr) {
            return None;
        }
        if self.active_count == 0 {
            return None;
        }

        self.lookups += 1;
        // Fast path: check 4 most-recently-used TLB slots (Scratchpad, Uncached RAM, MMIO)
        for pos in 0..4 {
            let idx = self.mru[pos] as usize;
            let entry = &self.entries[idx];
            if entry.matches(vaddr, asid) {
                let res = entry.translate_matched(vaddr, is_write);
                if pos > 0 {
                    self.mru.copy_within(0..pos, 1);
                    self.mru[0] = idx as u8;
                }
                if matches!(res, TlbLookup::Hit(_)) {
                    self.hits += 1;
                } else {
                    self.misses += 1;
                }
                return Some(res);
            }
        }
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.matches(vaddr, asid) {
                let res = entry.translate_matched(vaddr, is_write);
                self.mru.copy_within(0..3, 1);
                self.mru[0] = idx as u8;
                if matches!(res, TlbLookup::Hit(_)) {
                    self.hits += 1;
                } else {
                    self.misses += 1;
                }
                return Some(res);
            }
        }

        // For KUSEG addresses below 32 MiB / scratchpad when only selective virtual pages
        // (e.g. > 0x0200_0000) are mapped in bare-ELF mode, keep direct identity fallback
        // while raising real TLB Miss on unmapped virtual windows (>= 0x4000_0000 outside SPR).
        self.misses += 1;
        if vaddr >= 0x4000_0000 && !(0x7000_0000..0x7000_4000).contains(&vaddr) {
            Some(TlbLookup::Miss)
        } else {
            None
        }
    }
}
