//! PlayStation 2 CDVD hardware controller (IOP `0x1F40_2000..0x1F40_201F`),
//! Real-Time Clock (RTC), MechaCon NVRAM/Config S-commands, N-command disc sector DMA,
//! and ISO9660 disc image parser (`SYSTEM.CNF` → `BOOT2` ELF).

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use crate::error::{CoreError, CoreResult};

const SECTOR_ISO: usize = 2048;
const SECTOR_RAW: usize = 2352;
const RAW_DATA_OFFSET: usize = 24;

#[derive(Debug, Clone)]
enum DiscBacking {
    Empty,
    Memory(Arc<Vec<u8>>),
    File { file: Arc<File>, len: u64 },
}

impl DiscBacking {
    fn read_sector(&self, sector_size: usize, lba: u32, out: &mut [u8; SECTOR_ISO]) -> bool {
        let Some(base) = (lba as u64).checked_mul(sector_size as u64) else {
            return false;
        };
        let start = if sector_size == SECTOR_RAW {
            base.saturating_add(RAW_DATA_OFFSET as u64)
        } else {
            base
        };
        match self {
            Self::Empty => false,
            Self::Memory(data) => {
                let start = start as usize;
                if let Some(slice) = data.get(start..start + SECTOR_ISO) {
                    out.copy_from_slice(slice);
                    true
                } else {
                    false
                }
            }
            Self::File { file, len } => {
                if start.saturating_add(SECTOR_ISO as u64) > *len {
                    return false;
                }
                read_exact_at(file, out, start).is_ok()
            }
        }
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short disc read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

/// PS2 CDVD disc type reported by register `0x1F40_200F`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CdvdDiscType {
    NoDisc = 0x00,
    Ps2Cd = 0x12,
    Ps2Dvd = 0x14,
}

/// PlayStation 2 Real-Time Clock (BCD-encoded, queried by `OSDSYS` via S-command `0x08`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ps2Rtc {
    pub second: u8,
    pub minute: u8,
    pub hour: u8,
    pub day: u8,
    pub month: u8,
    /// Years since 2000 (`0..=99`).
    pub year: u8,
}

impl Default for Ps2Rtc {
    fn default() -> Self {
        Self {
            second: 0,
            minute: 0,
            hour: 12,
            day: 1,
            month: 1,
            year: 26, // 2026
        }
    }
}

impl Ps2Rtc {
    #[inline]
    const fn to_bcd(v: u8) -> u8 {
        ((v / 10) << 4) | (v % 10)
    }

    #[inline]
    const fn from_bcd(b: u8) -> u8 {
        ((b >> 4) & 0xF) * 10 + (b & 0xF)
    }

    /// Encodes the PS2 `ReadClock` (`S-cmd 0x08`) 8-byte response.
    pub const fn to_scmd_bytes(&self) -> [u8; 8] {
        [
            0x00, // status = OK
            Self::to_bcd(self.second),
            Self::to_bcd(self.minute),
            Self::to_bcd(self.hour),
            0x00, // padding byte
            Self::to_bcd(self.day),
            Self::to_bcd(self.month),
            Self::to_bcd(self.year),
        ]
    }

    /// Decodes the PS2 `WriteClock` (`S-cmd 0x09`) 7-byte BCD payload.
    pub fn from_scmd_params(&mut self, params: &[u8]) {
        if params.len() >= 7 {
            self.second = Self::from_bcd(params[0]).min(59);
            self.minute = Self::from_bcd(params[1]).min(59);
            self.hour = Self::from_bcd(params[2]).min(23);
            self.day = Self::from_bcd(params[4]).clamp(1, 31);
            self.month = Self::from_bcd(params[5]).clamp(1, 12);
            self.year = Self::from_bcd(params[6]).min(99);
        }
    }
}

/// PlayStation 2 CDVD hardware controller mapped on the IOP bus at `0x1F40_2000..=0x1F40_201F`.
///
/// Implements MechaCon S-commands (`ReadClock` RTC, `ReadNvm`/`WriteNvm`, `Open/Read/Write/CloseConfig`,
/// `GetMechaConVersion`), N-commands (`ReadCD`/`ReadDVD`/`Seek`/`Standby`/`Pause`), and sector
/// buffering for IOP DMA channel 3 (`CDVD`).
#[derive(Debug, Clone)]
pub struct CdvdController {
    pub n_cmd: u8,
    pub n_params: VecDeque<u8>,
    pub s_cmd: u8,
    pub s_params: VecDeque<u8>,
    pub s_result: VecDeque<u8>,

    pub error: u8,
    pub intr_stat: u8,
    pub status: u8,
    pub sticky_status: u8,
    pub disc_type: CdvdDiscType,

    pub rtc: Ps2Rtc,
    pub nvram: [u8; 1024],
    pub nvram_dirty: bool,
    config_rw: u8,
    config_offset: u8,
    config_num_blocks: u8,
    config_block_idx: u8,
    config_open: bool,

    disc_backing: DiscBacking,
    disc_sector_size: usize,
    pub current_lba: u32,
    pub read_buffer: VecDeque<u8>,

    pub irq_pending: bool,
    pub key: [u8; 16],
    pub key_xor: u8,
    pub disc_serial: String,
    pub n_commands_exec: u64,
    pub s_commands_exec: u64,
    pub sectors_read: u64,
    pub last_s_cmds: Vec<u8>,
    pub last_n_cmds: Vec<u8>,
}

impl Default for CdvdController {
    fn default() -> Self {
        Self::new()
    }
}

impl CdvdController {
    pub fn new() -> Self {
        let mut ctrl = Self {
            n_cmd: 0,
            n_params: VecDeque::with_capacity(16),
            s_cmd: 0,
            s_params: VecDeque::with_capacity(16),
            s_result: VecDeque::with_capacity(32),
            error: 0,
            intr_stat: 0,
            status: 0x02, // Pause / Ready
            sticky_status: 0x02,
            disc_type: CdvdDiscType::NoDisc,
            rtc: Ps2Rtc::default(),
            nvram: [0u8; 1024],
            nvram_dirty: false,
            config_rw: 0,
            config_offset: 0,
            config_num_blocks: 0,
            config_block_idx: 0,
            config_open: false,
            disc_backing: DiscBacking::Empty,
            disc_sector_size: SECTOR_ISO,
            current_lba: 0,
            read_buffer: VecDeque::new(),
            irq_pending: false,
            key: [0u8; 16],
            key_xor: 0,
            disc_serial: String::new(),
            n_commands_exec: 0,
            s_commands_exec: 0,
            sectors_read: 0,
            last_s_cmds: Vec::new(),
            last_n_cmds: Vec::new(),
        };
        ctrl.init_default_nvram();
        ctrl
    }

    fn init_default_nvram(&mut self) {
        self.nvram.fill(0);
        // Standard initialized PS2 NVRAM config1 block 1 (0x310..0x320): English, 4:3, valid checksum
        // Matches initialized retail PS2 NVM so OSDSYS boots cleanly into 3D intro -> 7 orbs + Main Menu.
        const DEFAULT_OSD_CONFIG1_B1: [u8; 16] = [
            0x30, 0x21, 0x00, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x41,
        ];
        self.nvram[0x310..0x320].copy_from_slice(&DEFAULT_OSD_CONFIG1_B1);
        // Also populate config0 (0x280..0x2C0) initialized marker for Slim v2.00+ OSDSYS
        self.nvram[0x290..0x2A0].copy_from_slice(&DEFAULT_OSD_CONFIG1_B1);
        self.nvram_dirty = false;
    }

    /// Loads a 1024-byte PS2 MechaCon NVRAM (`.nvm`) image from disk.
    pub fn load_nvram_file(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let bytes =
            std::fs::read(path.as_ref()).map_err(|e| format!("failed to read NVRAM: {e}"))?;
        if bytes.len() != self.nvram.len() {
            return Err(format!(
                "invalid PS2 NVRAM size: {} bytes (expected {})",
                bytes.len(),
                self.nvram.len()
            ));
        }
        self.nvram.copy_from_slice(&bytes);
        self.nvram_dirty = false;
        Ok(())
    }

    /// Writes the 1024-byte PS2 MechaCon NVRAM (`.nvm`) image atomically to disk.
    pub fn save_nvram_file(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("failed to create NVRAM dir: {e}"))?;
        }
        let tmp = path.with_extension("nvm.tmp");
        std::fs::write(&tmp, self.nvram)
            .and_then(|()| std::fs::rename(&tmp, path))
            .map_err(|e| format!("failed to write NVRAM: {e}"))?;
        self.nvram_dirty = false;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.n_cmd = 0;
        self.n_params.clear();
        self.s_cmd = 0;
        self.s_params.clear();
        self.s_result.clear();
        self.error = 0;
        self.intr_stat = 0;
        self.status = 0x02;
        self.sticky_status = 0x02;
        self.current_lba = 0;
        self.read_buffer.clear();
        self.irq_pending = false;
        self.config_rw = 0;
        self.config_offset = 0;
        self.config_num_blocks = 0;
        self.config_block_idx = 0;
        self.config_open = false;
        self.last_s_cmds.clear();
        self.last_n_cmds.clear();
    }

    /// Mounts a raw ISO9660 disc image from memory for IOP CDVD N-command sector reads (`ReadCD`/`ReadDVD`).
    pub fn mount_disc_bytes(&mut self, data: Vec<u8>, sector_size: usize) {
        self.disc_sector_size = if sector_size == SECTOR_RAW {
            SECTOR_RAW
        } else {
            SECTOR_ISO
        };
        self.disc_type = if data.len() > 700 * 1024 * 1024 {
            CdvdDiscType::Ps2Dvd
        } else {
            CdvdDiscType::Ps2Cd
        };
        self.disc_backing = DiscBacking::Memory(Arc::new(data));
        self.status = 0x02; // Ready/Pause
        self.sticky_status = 0x02;
    }

    /// Mounts an ISO9660 disc image directly from a streaming `File` (zero full-disc RAM copy).
    pub fn mount_disc_file(
        &mut self,
        path: impl AsRef<Path>,
        sector_size: usize,
    ) -> CoreResult<u64> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        self.disc_sector_size = if sector_size == SECTOR_RAW {
            SECTOR_RAW
        } else {
            SECTOR_ISO
        };
        self.disc_type = if len > 700 * 1024 * 1024 {
            CdvdDiscType::Ps2Dvd
        } else {
            CdvdDiscType::Ps2Cd
        };
        self.disc_backing = DiscBacking::File {
            file: Arc::new(file),
            len,
        };
        self.status = 0x02; // Ready/Pause
        self.sticky_status = 0x02;
        Ok(len)
    }

    /// Reads one 2048-byte user data sector from the mounted disc image (streaming or memory).
    pub fn read_mounted_sector(&self, lba: u32, out: &mut [u8; SECTOR_ISO]) -> bool {
        self.disc_backing
            .read_sector(self.disc_sector_size, lba, out)
    }

    /// Pops one 32-bit little-endian word from the CDVD sector read buffer (used by IOP DMA ch3).
    pub fn pop_dma_word(&mut self) -> Option<u32> {
        if self.read_buffer.len() < 4 {
            return None;
        }
        let b0 = self.read_buffer.pop_front()?;
        let b1 = self.read_buffer.pop_front()?;
        let b2 = self.read_buffer.pop_front()?;
        let b3 = self.read_buffer.pop_front()?;
        Some(u32::from_le_bytes([b0, b1, b2, b3]))
    }

    /// Reads an 8-bit CDVD register at offset `0x00..=0x3F` (base `0x1F40_2000`).
    pub fn read8(&mut self, offset: u32) -> u8 {
        match offset & 0x3F {
            0x04 => self.n_cmd,
            // N_READY: bit 6 = Ready (0x40), bit 7 = Busy (0 when ready)
            0x05 => 0x40,
            0x06 => self.error,
            0x08 => self.intr_stat,
            0x0A => self.status,
            0x0B => {
                let s = self.sticky_status;
                self.sticky_status = self.status;
                s
            }
            0x0F => self.disc_type as u8,
            0x16 => self.s_cmd,
            // S_STATUS: bit 6 (0x40) = result FIFO empty
            0x17 => {
                if self.s_result.is_empty() {
                    0x40
                } else {
                    0x00
                }
            }
            0x18 => self.s_result.pop_front().unwrap_or(0),
            0x20..=0x24 => self.key[(offset & 0x3F) as usize - 0x20],
            0x28..=0x2C => self.key[(offset & 0x3F) as usize - 0x28 + 5],
            0x30..=0x34 => self.key[(offset & 0x3F) as usize - 0x30 + 10],
            0x38 => self.key[15],
            0x39 => self.key_xor,
            _ => 0,
        }
    }

    /// Writes an 8-bit CDVD register at offset `0x00..=0x3F` (base `0x1F40_2000`).
    /// Returns `true` if a CDVD interrupt (IOP INTC bit 2) should be raised.
    pub fn write8(&mut self, offset: u32, val: u8) -> bool {
        match offset & 0x3F {
            0x04 => {
                self.n_cmd = val;
                self.execute_n_cmd(val)
            }
            0x05 => {
                if self.n_params.len() < 16 {
                    self.n_params.push_back(val);
                }
                false
            }
            0x07 => {
                // BREAK / Abort current N-command
                self.status = 0x02;
                self.n_params.clear();
                false
            }
            0x08 => {
                // Write-1-to-clear interrupt status bits
                self.intr_stat &= !val;
                if self.intr_stat == 0 {
                    self.irq_pending = false;
                }
                false
            }
            0x16 => {
                self.s_cmd = val;
                self.execute_s_cmd(val);
                false
            }
            0x17 => {
                if self.s_params.len() < 16 {
                    self.s_params.push_back(val);
                }
                false
            }
            _ => false,
        }
    }

    fn execute_n_cmd(&mut self, cmd: u8) -> bool {
        self.n_commands_exec += 1;
        if self.last_n_cmds.len() < 64 {
            self.last_n_cmds.push(cmd);
        }
        self.error = 0;
        let params: Vec<u8> = self.n_params.drain(..).collect();

        match cmd {
            0x02..=0x04 => {
                // Standby / Stop / Pause
                self.status = 0x02;
                self.sticky_status = 0x02;
                self.intr_stat |= 0x02; // CommandComplete
                self.irq_pending = true;
                true
            }
            0x05 => {
                // Seek: 4-byte LE LBA
                if params.len() >= 4 {
                    self.current_lba =
                        u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                }
                self.status = 0x02;
                self.sticky_status = 0x02;
                self.intr_stat |= 0x02;
                self.irq_pending = true;
                true
            }
            0x06 | 0x08 => {
                // ReadCD (0x06, 2048 B/sector) / ReadDVD (0x08, 2064 B/sector raw DVD layout)
                let lba = if params.len() >= 4 {
                    u32::from_le_bytes([params[0], params[1], params[2], params[3]])
                } else {
                    self.current_lba
                };
                let count = if params.len() >= 8 {
                    u32::from_le_bytes([params[4], params[5], params[6], params[7]]).clamp(1, 2048)
                } else {
                    1
                };
                let is_dvd = cmd == 0x08;
                self.read_buffer.clear();
                let mut sec_buf = [0u8; SECTOR_ISO];
                for i in 0..count {
                    let cur = lba.wrapping_add(i);
                    let ok =
                        self.disc_backing
                            .read_sector(self.disc_sector_size, cur, &mut sec_buf);
                    if !ok {
                        sec_buf.fill(0);
                    }
                    if is_dvd {
                        // Raw 2064-byte PS2 DVD sector: 12-byte header + 2048-byte user data + 4-byte EDC
                        let lsn = cur.wrapping_add(0x30000);
                        let hdr: [u8; 12] = [
                            0x20,
                            ((lsn >> 16) & 0xFF) as u8,
                            ((lsn >> 8) & 0xFF) as u8,
                            (lsn & 0xFF) as u8,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ];
                        self.read_buffer.extend(hdr);
                        self.read_buffer.extend(sec_buf);
                        self.read_buffer.extend([0u8; 4]);
                    } else {
                        self.read_buffer.extend(sec_buf);
                    }
                    self.sectors_read += 1;
                }
                self.current_lba = lba.wrapping_add(count);
                self.status = 0x02;
                self.sticky_status = 0x06; // Read completed
                self.intr_stat |= 0x03; // DataReady (0x01) | CommandComplete (0x02)
                self.irq_pending = true;
                true
            }
            0x09 => {
                // CdGetToc: 2064-byte single-layer PS2 DVD TOC
                self.read_buffer.clear();
                let mut toc = [0u8; 2064];
                toc[0] = 0x04;
                toc[1] = 0x02;
                toc[2] = 0xF2;
                toc[4] = 0x86;
                toc[5] = 0x72;
                toc[16] = 0x00;
                toc[17] = 0x03; // Start sector 0x030000
                toc[20] = 0x00;
                toc[21] = 0x26; // End sector ~2.2M (4.7 GB single-layer DVD)
                self.read_buffer.extend(toc);
                self.status = 0x02;
                self.sticky_status = 0x02;
                self.intr_stat |= 0x03;
                self.irq_pending = true;
                true
            }
            0x0C => {
                // CdReadKey: compute PS2 disc serial key for arg2
                let arg2 = if params.len() >= 7 {
                    u32::from_le_bytes([params[3], params[4], params[5], params[6]])
                } else {
                    0
                };
                self.compute_disc_key(arg2);
                self.key_xor = 0;
                self.status = 0x02;
                self.sticky_status = 0x02;
                self.intr_stat |= 0x02;
                self.irq_pending = true;
                true
            }
            _ => {
                self.intr_stat |= 0x02;
                self.irq_pending = true;
                true
            }
        }
    }

    fn compute_disc_key(&mut self, arg2: u32) {
        self.key.fill(0);
        let serial = self.disc_serial.as_bytes();
        let (letters, numbers) = if serial.len() >= 10 {
            let l = (serial[3] as u32 & 0x7F)
                | ((serial[2] as u32 & 0x7F) << 7)
                | ((serial[1] as u32 & 0x7F) << 14)
                | ((serial[0] as u32 & 0x7F) << 21);
            let num_str: String = serial[4..]
                .iter()
                .filter(|b| b.is_ascii_digit())
                .map(|&b| b as char)
                .collect();
            let n = num_str.parse::<u32>().unwrap_or(0);
            (l, n)
        } else {
            (0, 0)
        };
        let key_0_3 = ((numbers & 0x1FC00) >> 10) | ((0x01FF_FFFF & letters) << 7);
        let key_4 = (((numbers & 0x0001F) << 3) | ((0x0E00_0000 & letters) >> 25)) as u8;
        let key_14 = (((numbers & 0x003E0) >> 2) | 0x04) as u8;
        self.key[0..4].copy_from_slice(&key_0_3.to_le_bytes());
        self.key[4] = key_4;
        if arg2 == 75 {
            self.key[14] = key_14;
            self.key[15] = 0x05;
        }
    }

    fn config_nvram_base(&self) -> Option<usize> {
        let idx = self.config_block_idx as usize;
        match self.config_offset {
            0 if idx < 4 => Some(0x280 + idx * 16),
            1 if idx < 2 => Some(0x300 + idx * 16),
            2 if idx < 7 => Some(0x200 + idx * 16),
            _ => None,
        }
    }

    fn execute_s_cmd(&mut self, cmd: u8) {
        self.s_commands_exec += 1;
        if self.last_s_cmds.len() < 64 {
            self.last_s_cmds.push(cmd);
        }
        self.s_result.clear();
        let params: Vec<u8> = self.s_params.drain(..).collect();

        match cmd {
            // CdReadSubQ (0:11)
            0x02 => self.s_result.extend([0u8; 11]),
            // MechaCon subcommands
            0x03 => {
                let sub = params.first().copied().unwrap_or(0);
                match sub {
                    // GetMechaConVersion (1:4): v6.02 (PS2 Slim SCPH-70004 compatible)
                    0x00 => self.s_result.extend([0x03, 0x06, 0x02, 0x00]),
                    // TrayCheck (1:2)
                    0x30 => self.s_result.extend([self.status, 0x00]),
                    // WriteConsoleID (9:1)
                    0x44 => self.s_result.push_back(0x00),
                    // ReadConsoleID (1:9)
                    0x45 => self
                        .s_result
                        .extend([0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]),
                    // ReadTemp (1:3)
                    0xEF => self.s_result.extend([0x00, 0x0F, 0x05]),
                    // ReadRenewalDate (1:6)
                    0xFD => self.s_result.extend([0x00, 0x04, 0x12, 0x10, 0x01, 0x30]),
                    _ => self.s_result.push_back(0x00),
                }
            }
            // CdTrayReqState (0:1) / CdTrayCtrl (1:1)
            0x05 | 0x06 => {
                self.sticky_status = 0;
                self.s_result.push_back(0x00);
            }
            // ReadClock (RTC, 0:8)
            0x08 => self.s_result.extend(self.rtc.to_scmd_bytes()),
            // WriteClock (RTC, 7:1)
            0x09 => {
                self.rtc.from_scmd_params(&params);
                self.s_result.push_back(0x00);
            }
            // sceCdReadNVM (2:3) — 2-byte BE word address → [0x00, hi, lo] (byte-swapped LE word)
            0x0A => {
                let word_addr = if params.len() >= 2 {
                    u16::from_be_bytes([params[0], params[1]]) as usize
                } else {
                    0
                };
                if word_addr < 512 {
                    let off = word_addr * 2;
                    self.s_result
                        .extend([0x00, self.nvram[off + 1], self.nvram[off]]);
                } else {
                    self.s_result.push_back(0xFF);
                }
            }
            // sceCdWriteNVM (4:1)
            0x0B => {
                let word_addr = if params.len() >= 4 {
                    u16::from_be_bytes([params[0], params[1]]) as usize
                } else {
                    512
                };
                if word_addr < 512 {
                    let off = word_addr * 2;
                    self.nvram[off] = params[3];
                    self.nvram[off + 1] = params[2];
                    self.nvram_dirty = true;
                    self.s_result.push_back(0x00);
                } else {
                    self.s_result.push_back(0xFF);
                }
            }
            // sceCdReadILinkId (0:9)
            0x12 => self
                .s_result
                .extend([0x00, 0x00, 0xAC, 0xFF, 0xFF, 0xFF, 0xFF, 0xB9, 0x86]),
            // sceCdWriteILinkId / CdCtrlAudioDigitalOut / AutoAdjustCtrl
            0x13 | 0x14 | 0x16 => self.s_result.push_back(0x00),
            // sceCdForbidDVDP (0:1)
            0x15 => self.s_result.push_back(0x05),
            // CdReadModelNumber (1:9)
            0x17 => {
                let off = params.first().copied().unwrap_or(0);
                let model = b"SCPH-70004\0\0\0\0\0\0";
                let start = if off == 8 { 8 } else { 0 };
                self.s_result.push_back(0x00);
                self.s_result.extend(&model[start..start + 8]);
            }
            // CdWriteModelNumber (9:1)
            0x18 => self.s_result.push_back(0x00),
            // sceCdBootCertify (4:1) -> 1 = OK
            0x1A => self.s_result.push_back(0x01),
            // sceCdCancelPOffRdy / sceCdBlueLEDCtl
            0x1B | 0x1C => self.s_result.push_back(0x00),
            // sceRemote2Read (0:5)
            0x1E => self.s_result.extend([0x00, 0x14, 0x00, 0x00, 0x00]),
            // sceRemote2_6 (0:3)
            0x20 => self.s_result.extend([0x00, 0x01, 0x00]),
            // sceCdReadWakeUpTime (0:10)
            0x22 => self.s_result.extend([0u8; 10]),
            // sceCdRCBypassCtrl / sceCdNoticeGameStart / sceCdSetMediumRemoval
            0x24 | 0x29 | 0x31 => self.s_result.push_back(0x00),
            // sceCdGetMediumRemoval (0:2)
            0x32 => self.s_result.extend([0x00, 0x00]),
            // __sceCdReadRegionParams (0:15)
            0x36 => {
                self.s_result.extend([
                    0x00, 0x08, 0x00, b'E', b'E', b'e', b'n', b'g', b'C', b'E', 0x00, 0x00, 0x00,
                    0x00, 0x00,
                ]);
            }
            // sceCdReadMAC (0:9)
            0x37 => self
                .s_result
                .extend([0x00, 0x00, 0x04, 0x1F, 0x12, 0x34, 0x56, 0x00, 0x00]),
            // sceCdWriteMAC / WriteRegionParams
            0x38 | 0x3E => self.s_result.push_back(0x00),
            // CdOpenConfig (3:1)
            0x40 => {
                self.config_rw = params.first().copied().unwrap_or(0);
                self.config_offset = params.get(1).copied().unwrap_or(0);
                self.config_num_blocks = params.get(2).copied().unwrap_or(0);
                self.config_block_idx = 0;
                self.config_open = true;
                self.s_result.push_back(0x00);
            }
            // CdReadConfig (0:16)
            0x41 => {
                let mut block = [0u8; 16];
                if self.config_rw != 0 {
                    block[0] = 0x80;
                } else if self.config_block_idx < self.config_num_blocks {
                    if let Some(base) = self.config_nvram_base() {
                        block.copy_from_slice(&self.nvram[base..base + 16]);
                    }
                    self.config_block_idx = self.config_block_idx.saturating_add(1);
                }
                self.s_result.extend(block);
            }
            // CdWriteConfig (16:1)
            0x42 => {
                if self.config_rw == 1 && self.config_block_idx < self.config_num_blocks {
                    if let Some(base) = self.config_nvram_base() {
                        for (i, &b) in params.iter().take(16).enumerate() {
                            self.nvram[base + i] = b;
                        }
                        self.nvram_dirty = true;
                    }
                    self.config_block_idx = self.config_block_idx.saturating_add(1);
                }
                self.s_result.push_back(0x00);
            }
            // CdCloseConfig (0:1)
            0x43 => {
                self.config_rw = 0;
                self.config_offset = 0;
                self.config_num_blocks = 0;
                self.config_block_idx = 0;
                self.config_open = false;
                self.s_result.push_back(0x00);
            }
            // secrman mechacon auth 0x80..0x85
            0x80..=0x83 => self.s_result.push_back(0x00),
            0x84 => self.s_result.extend([
                0x00, 0x21, 0xDC, 0x31, 0x96, 0xCE, 0x72, 0xE0, 0xC8, 0x69, 0xDA, 0x34, 0x9B,
            ]),
            0x85 => self.s_result.extend([0u8; 13]),
            _ => self.s_result.push_back(0x00),
        }
    }
}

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
        let sector_size = detect_sector_size_with(|ss, lba, out| {
            if let Some(sec) = read_sector(data, ss, lba) {
                out.copy_from_slice(sec);
                true
            } else {
                false
            }
        })?;
        Self::parse_with(sector_size, |ss, lba, out| {
            if let Some(sec) = read_sector(data, ss, lba) {
                out.copy_from_slice(sec);
                true
            } else {
                false
            }
        })
    }

    /// Parses a PS2 ISO9660 image directly from disk without loading the entire multi-GB disc into RAM.
    pub fn parse_file(path: impl AsRef<Path>) -> CoreResult<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let backing = DiscBacking::File {
            file: Arc::new(file),
            len,
        };
        let sector_size =
            detect_sector_size_with(|ss, lba, out| backing.read_sector(ss, lba, out))?;
        Self::parse_with(sector_size, |ss, lba, out| {
            backing.read_sector(ss, lba, out)
        })
    }

    fn parse_with<F>(sector_size: usize, mut read_sec: F) -> CoreResult<Self>
    where
        F: FnMut(usize, u32, &mut [u8; SECTOR_ISO]) -> bool,
    {
        let mut pvd = [0u8; SECTOR_ISO];
        if !read_sec(sector_size, 16, &mut pvd) {
            return Err(CoreError::InvalidElf(
                "ISO9660 truncated before PVD sector 16",
            ));
        }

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
        let root_entries = read_directory_with(&mut read_sec, sector_size, root_lba, root_size);

        let system_cnf = root_entries
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case("SYSTEM.CNF"))
            .and_then(|e| extract_extent_with(&mut read_sec, sector_size, e.lba, e.size))
            .and_then(|bytes| parse_system_cnf(&String::from_utf8_lossy(&bytes)));

        Ok(Self {
            volume_id,
            sector_size,
            root_entries,
            system_cnf,
        })
    }

    /// Locates and extracts the `BOOT2` PS2 ELF executable named in `SYSTEM.CNF` from an in-memory ISO.
    pub fn extract_boot_elf(&self, data: &[u8]) -> CoreResult<(String, Vec<u8>)> {
        self.extract_boot_elf_with(|ss, lba, out| {
            if let Some(sec) = read_sector(data, ss, lba) {
                out.copy_from_slice(sec);
                true
            } else {
                false
            }
        })
    }

    /// Locates and extracts the `BOOT2` PS2 ELF executable directly from a streaming ISO file on disk.
    pub fn extract_boot_elf_file(&self, path: impl AsRef<Path>) -> CoreResult<(String, Vec<u8>)> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let backing = DiscBacking::File {
            file: Arc::new(file),
            len,
        };
        self.extract_boot_elf_with(|ss, lba, out| backing.read_sector(ss, lba, out))
    }

    pub(crate) fn extract_boot_elf_with<F>(&self, mut read_sec: F) -> CoreResult<(String, Vec<u8>)>
    where
        F: FnMut(usize, u32, &mut [u8; SECTOR_ISO]) -> bool,
    {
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
        let no_ver = clean.split(';').next().unwrap_or(clean);
        let parts: Vec<&str> = no_ver
            .split(['\\', '/'])
            .filter(|p| !p.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(CoreError::InvalidElf("empty BOOT2 path in SYSTEM.CNF"));
        }

        let mut cur_entries = self.root_entries.clone();
        for dir_name in &parts[..parts.len() - 1] {
            let dir = cur_entries
                .iter()
                .find(|e| e.is_dir && e.name.eq_ignore_ascii_case(dir_name))
                .ok_or(CoreError::InvalidElf(
                    "BOOT2 subdirectory referenced by SYSTEM.CNF not found",
                ))?;
            cur_entries = read_directory_with(&mut read_sec, self.sector_size, dir.lba, dir.size);
        }

        let file_name = parts[parts.len() - 1];
        let entry = cur_entries
            .iter()
            .find(|e| !e.is_dir && e.name.eq_ignore_ascii_case(file_name))
            .ok_or(CoreError::InvalidElf(
                "BOOT2 ELF referenced by SYSTEM.CNF not found in ISO directory",
            ))?;

        let bytes = extract_extent_with(&mut read_sec, self.sector_size, entry.lba, entry.size)
            .ok_or(CoreError::InvalidElf("BOOT2 ELF extent truncated in ISO"))?;
        Ok((entry.name.clone(), bytes))
    }
}

fn detect_sector_size_with<F>(mut read_sec: F) -> CoreResult<usize>
where
    F: FnMut(usize, u32, &mut [u8; SECTOR_ISO]) -> bool,
{
    let mut sec = [0u8; SECTOR_ISO];
    if read_sec(SECTOR_ISO, 16, &mut sec) && sec[0] == 1 && &sec[1..6] == b"CD001" {
        return Ok(SECTOR_ISO);
    }
    if read_sec(SECTOR_RAW, 16, &mut sec) && sec[0] == 1 && &sec[1..6] == b"CD001" {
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

fn extract_extent_with<F>(
    read_sec: &mut F,
    sector_size: usize,
    lba: u32,
    size: u32,
) -> Option<Vec<u8>>
where
    F: FnMut(usize, u32, &mut [u8; SECTOR_ISO]) -> bool,
{
    let mut out = Vec::with_capacity(size as usize);
    let mut sec = [0u8; SECTOR_ISO];
    let sectors = (size as usize).div_ceil(SECTOR_ISO);
    for i in 0..sectors {
        if !read_sec(sector_size, lba + i as u32, &mut sec) {
            return None;
        }
        let take = (size as usize).saturating_sub(out.len()).min(SECTOR_ISO);
        out.extend_from_slice(&sec[..take]);
    }
    Some(out)
}

fn read_directory_with<F>(
    read_sec: &mut F,
    sector_size: usize,
    lba: u32,
    size: u32,
) -> Vec<IsoEntry>
where
    F: FnMut(usize, u32, &mut [u8; SECTOR_ISO]) -> bool,
{
    let Some(dir_bytes) = extract_extent_with(read_sec, sector_size, lba, size) else {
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
