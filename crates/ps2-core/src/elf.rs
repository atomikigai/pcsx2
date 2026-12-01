//! Zero-copy PS2 ELF32 (MIPS Little-Endian) loader with section and symbol extraction.

#![forbid(unsafe_code)]

use crate::error::{CoreError, CoreResult};
use crate::memory::{MAIN_RAM_SIZE, MemoryMap};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFDATA2LSB: u8 = 1;
const EM_MIPS: u16 = 8;
const PT_LOAD: u32 = 1;
const SHT_SYMTAB: u32 = 2;

/// Parsed ELF program segment (`PT_LOAD`).
#[derive(Debug, Clone)]
pub struct ElfSegment {
    pub vaddr: u32,
    pub paddr: u32,
    pub file_offset: usize,
    pub file_size: usize,
    pub mem_size: usize,
    pub flags: u32,
}

/// Parsed ELF section header summary for reverse engineering.
#[derive(Debug, Clone)]
pub struct ElfSection {
    pub name: String,
    pub sh_type: u32,
    pub flags: u32,
    pub addr: u32,
    pub offset: usize,
    pub size: usize,
}

/// Extracted ELF symbol (`.symtab` entry).
#[derive(Debug, Clone)]
pub struct ElfSymbol {
    pub name: String,
    pub addr: u32,
    pub size: u32,
    pub is_function: bool,
}

/// Parsed PS2 ELF32 binary metadata.
#[derive(Debug, Clone)]
pub struct ElfImage {
    pub entry_point: u32,
    pub segments: Vec<ElfSegment>,
    pub sections: Vec<ElfSection>,
    pub symbols: Vec<ElfSymbol>,
    pub raw_len: usize,
}

#[inline]
fn u16_le(data: &[u8], off: usize) -> CoreResult<u16> {
    let slice = data
        .get(off..off + 2)
        .ok_or(CoreError::InvalidElf("unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn u32_le(data: &[u8], off: usize) -> CoreResult<u32> {
    let slice = data
        .get(off..off + 4)
        .ok_or(CoreError::InvalidElf("unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_cstr(table: &[u8], offset: usize) -> String {
    let Some(tail) = table.get(offset..) else {
        return String::new();
    };
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    String::from_utf8_lossy(&tail[..end]).into_owned()
}

impl ElfImage {
    /// Parses a PS2 ELF32 binary from bytes.
    pub fn parse(data: &[u8]) -> CoreResult<Self> {
        if data.len() < 52 {
            return Err(CoreError::InvalidElf("file smaller than ELF32 header"));
        }
        if data[0..4] != ELF_MAGIC {
            return Err(CoreError::InvalidElf("bad ELF magic"));
        }
        if data[4] != ELFCLASS32 || data[5] != ELFDATA2LSB {
            return Err(CoreError::UnsupportedElf(
                "expected 32-bit little-endian ELF (PS2 EE)",
            ));
        }
        let machine = u16_le(data, 18)?;
        if machine != EM_MIPS {
            return Err(CoreError::UnsupportedElf(
                "expected EM_MIPS (8) machine architecture",
            ));
        }

        let entry_point = u32_le(data, 24)?;
        let phoff = u32_le(data, 28)? as usize;
        let shoff = u32_le(data, 32)? as usize;
        let phentsize = u16_le(data, 42)? as usize;
        let phnum = u16_le(data, 44)? as usize;
        let shentsize = u16_le(data, 46)? as usize;
        let shnum = u16_le(data, 48)? as usize;
        let shstrndx = u16_le(data, 50)? as usize;

        // Parse program headers
        let mut segments = Vec::with_capacity(phnum);
        if phoff > 0 && phentsize >= 32 {
            for i in 0..phnum {
                let base = phoff + i * phentsize;
                if base + 32 > data.len() {
                    break;
                }
                let p_type = u32_le(data, base)?;
                if p_type != PT_LOAD {
                    continue;
                }
                segments.push(ElfSegment {
                    file_offset: u32_le(data, base + 4)? as usize,
                    vaddr: u32_le(data, base + 8)?,
                    paddr: u32_le(data, base + 12)?,
                    file_size: u32_le(data, base + 16)? as usize,
                    mem_size: u32_le(data, base + 20)? as usize,
                    flags: u32_le(data, base + 24)?,
                });
            }
        }

        // Parse section headers & locate shstrtab
        let shstrtab = if shoff > 0 && shentsize >= 40 && shstrndx < shnum {
            let base = shoff + shstrndx * shentsize;
            if base + 40 <= data.len() {
                let off = u32_le(data, base + 16)? as usize;
                let size = u32_le(data, base + 20)? as usize;
                data.get(off..off.saturating_add(size)).unwrap_or(&[])
            } else {
                &[]
            }
        } else {
            &[]
        };

        let mut sections = Vec::with_capacity(shnum);
        let mut symtab_info = None;
        if shoff > 0 && shentsize >= 40 {
            for i in 0..shnum {
                let base = shoff + i * shentsize;
                if base + 40 > data.len() {
                    break;
                }
                let name_off = u32_le(data, base)? as usize;
                let sh_type = u32_le(data, base + 4)?;
                let flags = u32_le(data, base + 8)?;
                let addr = u32_le(data, base + 12)?;
                let offset = u32_le(data, base + 16)? as usize;
                let size = u32_le(data, base + 20)? as usize;
                let link = u32_le(data, base + 24)? as usize;
                let entsize = u32_le(data, base + 36)? as usize;

                if sh_type == SHT_SYMTAB && entsize >= 16 {
                    symtab_info = Some((offset, size, link, entsize));
                }

                sections.push(ElfSection {
                    name: read_cstr(shstrtab, name_off),
                    sh_type,
                    flags,
                    addr,
                    offset,
                    size,
                });
            }
        }

        // Parse `.symtab` symbols if present
        let mut symbols = Vec::new();
        if let Some((sym_off, sym_size, str_idx, entsize)) = symtab_info
            && let Some(str_sec) = sections.get(str_idx)
        {
            let strtab = data
                .get(str_sec.offset..str_sec.offset.saturating_add(str_sec.size))
                .unwrap_or(&[]);
            let count = sym_size / entsize;
            for i in 0..count {
                let base = sym_off + i * entsize;
                if base + 16 > data.len() {
                    break;
                }
                let st_name = u32_le(data, base)? as usize;
                let st_value = u32_le(data, base + 4)?;
                let st_size = u32_le(data, base + 8)?;
                let st_info = data[base + 12];
                let st_type = st_info & 0xF;
                let name = read_cstr(strtab, st_name);
                if !name.is_empty() && st_value != 0 {
                    symbols.push(ElfSymbol {
                        name,
                        addr: st_value,
                        size: st_size,
                        is_function: st_type == 2, // STT_FUNC
                    });
                }
            }
        }

        Ok(Self {
            entry_point,
            segments,
            sections,
            symbols,
            raw_len: data.len(),
        })
    }

    /// Loads all `PT_LOAD` segments from `data` into EE Main RAM.
    pub fn load_into_ram(&self, data: &[u8], mem: &mut MemoryMap) -> CoreResult<()> {
        let ram = mem.ram_mut();
        for seg in &self.segments {
            let paddr = (seg.vaddr & 0x01FF_FFFF) as usize;
            let mem_end = paddr
                .checked_add(seg.mem_size)
                .ok_or(CoreError::SegmentOutOfBounds {
                    addr: seg.vaddr,
                    size: seg.mem_size as u32,
                })?;
            if mem_end > MAIN_RAM_SIZE {
                return Err(CoreError::SegmentOutOfBounds {
                    addr: seg.vaddr,
                    size: seg.mem_size as u32,
                });
            }
            // Zero BSS / segment memory first
            ram[paddr..mem_end].fill(0);
            let copy_len = seg.file_size.min(seg.mem_size);
            if copy_len > 0 {
                let file_end = seg
                    .file_offset
                    .checked_add(copy_len)
                    .ok_or(CoreError::InvalidElf("segment file offset overflow"))?;
                let src = data
                    .get(seg.file_offset..file_end)
                    .ok_or(CoreError::InvalidElf("segment truncated in ELF file"))?;
                ram[paddr..paddr + copy_len].copy_from_slice(src);
            }
        }
        Ok(())
    }
}
