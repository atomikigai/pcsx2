//! PlayStation 2 CDVD / ISO9660 disc reader: parses Primary Volume Descriptor,
//! navigates directories, decodes `SYSTEM.CNF`, and extracts `BOOT2` PS2 ELF images.

#![forbid(unsafe_code)]

use crate::error::{CoreError, CoreResult};

const SECTOR_ISO: usize = 2048;
const SECTOR_RAW: usize = 2352;
const RAW_DATA_OFFSET: usize = 24;

/// Parsed `SYSTEM.CNF` boot configuration from a PS2 disc.
#[derive(Debug, Clone)]
pub struct SystemCnf {
    pub boot2_path: String,
    pub version: String,
    pub vmode: String,
}

/// Single file entry discovered inside an ISO9660 directory.
#[derive(Debug, Clone)]
pub struct IsoEntry {
    pub name: String,
    pub lba: u32,
    pub size: u32,
    pub is_dir: bool,
}

/// Parsed PS2 ISO9660 disc image summary.
#[derive(Debug, Clone)]
pub struct Iso9660Disc {
    pub volume_id: String,
    pub sector_size: usize,
    pub root_entries: Vec<IsoEntry>,
    pub system_cnf: Option<SystemCnf>,
}

impl Iso9660Disc {
    /// Parses a PS2 ISO9660 image (`2048`-byte `.iso` or `2352`-byte `.bin`) from bytes.
    pub fn parse(data: &[u8]) -> CoreResult<Self> {
        let sector_size = detect_sector_size(data)?;
        let pvd = read_sector(data, sector_size, 16).ok_or(CoreError::InvalidElf(
            "ISO9660 truncated before PVD sector 16",
        ))?;

        if pvd[0] != 1 || &pvd[1..6] != b"CD001" {
            return Err(CoreError::InvalidElf(
                "missing ISO9660 Primary Volume Descriptor (CD001)",
            ));
        }

        let volume_id = String::from_utf8_lossy(&pvd[40..72]).trim().to_string();

        // Root directory record lives at offset 156 inside PVD
        let root_lba = u32::from_le_bytes([pvd[156 + 2], pvd[156 + 3], pvd[156 + 4], pvd[156 + 5]]);
        let root_size =
            u32::from_le_bytes([pvd[156 + 10], pvd[156 + 11], pvd[156 + 12], pvd[156 + 13]]);
        let root_entries = read_directory(data, sector_size, root_lba, root_size);

        let system_cnf = root_entries
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case("SYSTEM.CNF"))
            .and_then(|e| extract_extent(data, sector_size, e.lba, e.size))
            .and_then(|bytes| parse_system_cnf(&String::from_utf8_lossy(&bytes)));

        Ok(Self {
            volume_id,
            sector_size,
            root_entries,
            system_cnf,
        })
    }

    /// Locates and extracts the `BOOT2` PS2 ELF executable named in `SYSTEM.CNF`.
    pub fn extract_boot_elf(&self, data: &[u8]) -> CoreResult<(String, Vec<u8>)> {
        let cnf = self
            .system_cnf
            .as_ref()
            .ok_or(CoreError::InvalidElf("ISO9660 image has no SYSTEM.CNF"))?;

        let clean = cnf
            .boot2_path
            .trim()
            .trim_start_matches("cdrom0:")
            .trim_start_matches('\\')
            .trim_start_matches('/');
        let file_name = clean.split(';').next().unwrap_or(clean);

        let entry = self
            .root_entries
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case(file_name))
            .ok_or(CoreError::InvalidElf(
                "BOOT2 ELF referenced by SYSTEM.CNF not found in root directory",
            ))?;

        let bytes = extract_extent(data, self.sector_size, entry.lba, entry.size)
            .ok_or(CoreError::InvalidElf("BOOT2 ELF extent truncated in ISO"))?;
        Ok((entry.name.clone(), bytes))
    }
}

fn detect_sector_size(data: &[u8]) -> CoreResult<usize> {
    if let Some(sec) = read_sector(data, SECTOR_ISO, 16)
        && sec[0] == 1
        && &sec[1..6] == b"CD001"
    {
        return Ok(SECTOR_ISO);
    }
    if let Some(sec) = read_sector(data, SECTOR_RAW, 16)
        && sec[0] == 1
        && &sec[1..6] == b"CD001"
    {
        return Ok(SECTOR_RAW);
    }
    Err(CoreError::InvalidElf(
        "not a valid ISO9660 (2048/2352) PS2 disc image",
    ))
}

fn read_sector(data: &[u8], sector_size: usize, lba: u32) -> Option<&[u8]> {
    let base = (lba as usize).checked_mul(sector_size)?;
    let start = if sector_size == SECTOR_RAW {
        base + RAW_DATA_OFFSET
    } else {
        base
    };
    data.get(start..start + SECTOR_ISO)
}

fn extract_extent(data: &[u8], sector_size: usize, lba: u32, size: u32) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(size as usize);
    let sectors = (size as usize).div_ceil(SECTOR_ISO);
    for i in 0..sectors {
        let sec = read_sector(data, sector_size, lba + i as u32)?;
        let take = (size as usize).saturating_sub(out.len()).min(SECTOR_ISO);
        out.extend_from_slice(&sec[..take]);
    }
    Some(out)
}

fn read_directory(data: &[u8], sector_size: usize, lba: u32, size: u32) -> Vec<IsoEntry> {
    let Some(dir_bytes) = extract_extent(data, sector_size, lba, size) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    let mut pos = 0usize;

    while pos < dir_bytes.len() {
        let rec_len = dir_bytes[pos] as usize;
        if rec_len == 0 {
            // Advance to next 2048-byte sector boundary
            pos = (pos + SECTOR_ISO) & !(SECTOR_ISO - 1);
            continue;
        }
        if pos + rec_len > dir_bytes.len() || rec_len < 34 {
            break;
        }
        let rec = &dir_bytes[pos..pos + rec_len];
        let entry_lba = u32::from_le_bytes([rec[2], rec[3], rec[4], rec[5]]);
        let entry_size = u32::from_le_bytes([rec[10], rec[11], rec[12], rec[13]]);
        let flags = rec[25];
        let name_len = rec[32] as usize;
        if 33 + name_len <= rec.len() && name_len > 0 {
            let raw_name = &rec[33..33 + name_len];
            // Skip `.` (0x00) and `..` (0x01)
            if raw_name != [0] && raw_name != [1] {
                let s = String::from_utf8_lossy(raw_name);
                let name = s.split(';').next().unwrap_or(&s).to_string();
                entries.push(IsoEntry {
                    name,
                    lba: entry_lba,
                    size: entry_size,
                    is_dir: (flags & 2) != 0,
                });
            }
        }
        pos += rec_len;
    }
    entries
}

fn parse_system_cnf(text: &str) -> Option<SystemCnf> {
    let mut boot2 = None;
    let mut version = String::from("1.00");
    let mut vmode = String::from("NTSC");

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("BOOT2") {
                boot2 = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("VER") {
                version = val.to_string();
            } else if key.eq_ignore_ascii_case("VMODE") {
                vmode = val.to_string();
            }
        }
    }
    Some(SystemCnf {
        boot2_path: boot2?,
        version,
        vmode,
    })
}

/// Synthesizes a valid PS2 ISO9660 image containing `SYSTEM.CNF` and `BOOT.ELF`
/// for self-contained end-to-end disc-boot verification.
pub fn build_synthetic_ps2_iso(volume_id: &str, elf_bytes: &[u8]) -> Vec<u8> {
    let cnf = b"BOOT2 = cdrom0:\\SLUS_999.99;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
    let elf_sectors = elf_bytes.len().div_ceil(SECTOR_ISO).max(1);
    let total_sectors = 20 + elf_sectors;
    let mut iso = vec![0u8; total_sectors * SECTOR_ISO];

    // Sector 16: Primary Volume Descriptor
    let pvd = &mut iso[16 * SECTOR_ISO..17 * SECTOR_ISO];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    let vid = volume_id.as_bytes();
    let vlen = vid.len().min(32);
    pvd[40..40 + vlen].copy_from_slice(&vid[..vlen]);
    pvd[40 + vlen..72].fill(b' ');
    // Root dir record at PVD[156]: LBA=18, Size=2048
    pvd[156] = 34;
    pvd[156 + 2..156 + 6].copy_from_slice(&18u32.to_le_bytes());
    pvd[156 + 10..156 + 14].copy_from_slice(&(SECTOR_ISO as u32).to_le_bytes());
    pvd[156 + 25] = 2; // directory
    pvd[156 + 32] = 1;

    // Sector 17: Volume Descriptor Set Terminator
    let term = &mut iso[17 * SECTOR_ISO..18 * SECTOR_ISO];
    term[0] = 255;
    term[1..6].copy_from_slice(b"CD001");
    term[6] = 1;

    // Sector 18: Root directory entries (`SYSTEM.CNF;1` @ LBA 19, `SLUS_999.99;1` @ LBA 20)
    let dir = &mut iso[18 * SECTOR_ISO..19 * SECTOR_ISO];
    let pos0 = write_dir_record(dir, 0, b"SYSTEM.CNF;1", 19, cnf.len() as u32);
    write_dir_record(dir, pos0, b"SLUS_999.99;1", 20, elf_bytes.len() as u32);

    // Sector 19: SYSTEM.CNF
    iso[19 * SECTOR_ISO..19 * SECTOR_ISO + cnf.len()].copy_from_slice(cnf);

    // Sector 20+: BOOT2 ELF
    iso[20 * SECTOR_ISO..20 * SECTOR_ISO + elf_bytes.len()].copy_from_slice(elf_bytes);

    iso
}

fn write_dir_record(dir: &mut [u8], pos: usize, name: &[u8], lba: u32, size: u32) -> usize {
    let mut rec_len = 33 + name.len();
    if !rec_len.is_multiple_of(2) {
        rec_len += 1;
    }
    dir[pos] = rec_len as u8;
    dir[pos + 2..pos + 6].copy_from_slice(&lba.to_le_bytes());
    dir[pos + 10..pos + 14].copy_from_slice(&size.to_le_bytes());
    dir[pos + 32] = name.len() as u8;
    dir[pos + 33..pos + 33 + name.len()].copy_from_slice(name);
    pos + rec_len
}
