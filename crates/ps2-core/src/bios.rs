//! PS2 BIOS ROM loader and `ROMDIR` / `ROMVER` parser for firmware reverse engineering.

#![forbid(unsafe_code)]

use crate::error::{CoreError, CoreResult};

/// Single module entry inside the PS2 BIOS `ROMDIR` table.
#[derive(Debug, Clone)]
pub struct RomDirEntry {
    pub name: String,
    pub offset: u32,
    pub size: u32,
    pub ext_info_size: u16,
}

/// Parsed metadata from a PS2 BIOS ROM (`rom0` image).
#[derive(Debug, Clone)]
pub struct BiosInfo {
    pub romver: Option<String>,
    pub region: String,
    pub version_str: String,
    pub build_date: String,
    pub romdir_offset: usize,
    pub modules: Vec<RomDirEntry>,
    pub total_size: usize,
}

impl BiosInfo {
    /// Parses a PS2 BIOS image by locating the embedded `RESET\0\0\0\0\0` ROMDIR table.
    pub fn parse(data: &[u8]) -> CoreResult<Self> {
        if data.len() < 64 * 1024 {
            return Err(CoreError::InvalidBios(
                "BIOS image is too small (expected at least 64 KiB)",
            ));
        }

        // Locate `RESET` + `ROMDIR` entry header (16-byte aligned in real PS2 BIOS ROMs).
        let romdir_offset = find_romdir_offset(data)
            .ok_or(CoreError::InvalidBios("could not locate ROMDIR table"))?;

        let mut modules = Vec::new();
        let mut cur_entry_off = romdir_offset;
        let mut file_cursor = 0u32;

        while cur_entry_off + 16 <= data.len() {
            let entry = &data[cur_entry_off..cur_entry_off + 16];
            if entry[0] == 0 {
                break;
            }
            let name_end = entry[..10].iter().position(|&b| b == 0).unwrap_or(10);
            let name = String::from_utf8_lossy(&entry[..name_end]).into_owned();
            let ext_info_size = u16::from_le_bytes([entry[10], entry[11]]);
            let size = u32::from_le_bytes([entry[12], entry[13], entry[14], entry[15]]);

            modules.push(RomDirEntry {
                name,
                offset: file_cursor,
                size,
                ext_info_size,
            });

            // Files inside rom0 are aligned up to 16-byte boundaries.
            let aligned = (size.saturating_add(15)) & !15;
            file_cursor = file_cursor.saturating_add(aligned);
            cur_entry_off += 16;

            if modules.len() >= 512 {
                break;
            }
        }

        let romver = modules
            .iter()
            .find(|m| m.name == "ROMVER")
            .and_then(|m| {
                let start = m.offset as usize;
                let end = start.saturating_add(m.size as usize).min(data.len());
                data.get(start..end)
            })
            .map(|bytes| {
                String::from_utf8_lossy(bytes)
                    .trim_end_matches(['\0', '\n', '\r'])
                    .to_string()
            });

        let (version_str, region, build_date) = parse_romver(romver.as_deref());

        Ok(Self {
            romver,
            region,
            version_str,
            build_date,
            romdir_offset,
            modules,
            total_size: data.len(),
        })
    }
}

fn find_romdir_offset(data: &[u8]) -> Option<usize> {
    let needle = b"RESET\0\0\0\0\0";
    let limit = data.len().saturating_sub(32);
    let mut off = 0usize;
    while off <= limit {
        if &data[off..off + 10] == needle && &data[off + 16..off + 22] == b"ROMDIR" {
            return Some(off);
        }
        off += 16;
    }
    None
}

fn parse_romver(raw: Option<&str>) -> (String, String, String) {
    let Some(s) = raw else {
        return ("Unknown".into(), "Unknown".into(), "Unknown".into());
    };
    if s.len() < 14 {
        return (s.to_string(), "Unknown".into(), "Unknown".into());
    }
    let ver = format!("{}.{}", &s[0..2], &s[2..4]);
    let region = match s.as_bytes()[4] {
        b'J' => "Japan (NTSC-J)",
        b'A' => "USA (NTSC-U)",
        b'E' => "Europe (PAL)",
        b'H' => "Asia",
        b'C' => "China",
        _ => "Other",
    }
    .to_string();
    let date = format!("{}-{}-{}", &s[6..10], &s[10..12], &s[12..14]);
    (ver, region, date)
}
