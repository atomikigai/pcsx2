//! PlayStation 2 SIO2 Serial I/O controller: DualShock 2 SPI gamepad protocol
//! (`0x42` Read Data, `0x43` Config, `0x44` Analog, `0x45` Query Model) and
//! 8 MiB PS2 Memory Card NAND protocol (`0x11` Probe, `0x21` Erase, `0x22` Write,
//! `0x23` Read, `0x26` Get Specs, `0x27`/`0x28` Terminator, `0x42`/`0x43` Data+XOR,
//! `0x81` Commit, `0x82` Erase Execute) with `.ps2` persistence.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::path::Path;

pub const MEMCARD_PAGE_DATA_SIZE: usize = 512;
pub const MEMCARD_PAGE_ECC_SIZE: usize = 16;
pub const MEMCARD_PAGE_RAW_SIZE: usize = MEMCARD_PAGE_DATA_SIZE + MEMCARD_PAGE_ECC_SIZE;
pub const MEMCARD_PAGES_PER_BLOCK: usize = 16;
pub const MEMCARD_TOTAL_PAGES: usize = 16_384;
/// 8 MiB user-data capacity (`16384 * 512`).
pub const MEMCARD_SIZE: usize = MEMCARD_TOTAL_PAGES * MEMCARD_PAGE_DATA_SIZE;
/// Standard raw `.ps2` image size including 16-byte ECC per page (`16384 * 528 = 8,650,752`).
pub const MEMCARD_RAW_SIZE: usize = MEMCARD_TOTAL_PAGES * MEMCARD_PAGE_RAW_SIZE;

#[inline]
fn xor_checksum(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |acc, &b| acc ^ b)
}

/// DualShock 2 digital button bit indices (active-low in hardware: 0 = pressed, 1 = released).
pub mod button {
    pub const SELECT: u16 = 1 << 0;
    pub const L3: u16 = 1 << 1;
    pub const R3: u16 = 1 << 2;
    pub const START: u16 = 1 << 3;
    pub const UP: u16 = 1 << 4;
    pub const RIGHT: u16 = 1 << 5;
    pub const DOWN: u16 = 1 << 6;
    pub const LEFT: u16 = 1 << 7;
    pub const L2: u16 = 1 << 8;
    pub const R2: u16 = 1 << 9;
    pub const L1: u16 = 1 << 10;
    pub const R1: u16 = 1 << 11;
    pub const TRIANGLE: u16 = 1 << 12;
    pub const CIRCLE: u16 = 1 << 13;
    pub const CROSS: u16 = 1 << 14;
    pub const SQUARE: u16 = 1 << 15;
}

/// Live state of one connected DualShock 2 controller.
#[derive(Debug, Clone)]
pub struct DualShock2 {
    /// Active-low 16-bit button state (`0xFFFF` = nothing pressed).
    pub buttons: u16,
    pub rx: u8,
    pub ry: u8,
    pub lx: u8,
    pub ly: u8,
    pub analog_mode: bool,
    pub pressure_mode: bool,
    pub config_mode: bool,
    pub vibration_map: [u8; 6],
    pub small_motor: u8,
    pub large_motor: u8,
    pub poll_count: u64,
}

impl Default for DualShock2 {
    fn default() -> Self {
        Self::new()
    }
}

impl DualShock2 {
    pub fn new() -> Self {
        Self {
            buttons: 0xFFFF,
            rx: 0x80,
            ry: 0x80,
            lx: 0x80,
            ly: 0x80,
            analog_mode: true,
            pressure_mode: false,
            config_mode: false,
            vibration_map: [0xFF; 6],
            small_motor: 0,
            large_motor: 0,
            poll_count: 0,
        }
    }

    pub fn set_button(&mut self, mask: u16, pressed: bool) {
        if pressed {
            self.buttons &= !mask;
        } else {
            self.buttons |= mask;
        }
    }

    /// Processes a single DualShock 2 SPI command packet and returns its reply bytes.
    pub fn process_packet(&mut self, cmd: &[u8]) -> Vec<u8> {
        self.process_packet_sized(cmd, cmd.len())
    }

    /// Processes a DualShock 2 SPI command packet when the SIO2 descriptor requests `out_len` reply bytes.
    pub fn process_packet_sized(&mut self, cmd: &[u8], out_len: usize) -> Vec<u8> {
        let len = out_len.max(cmd.len()).max(5);
        let mut out = vec![0x00u8; len];
        if cmd.len() < 2 || cmd[0] != 0x01 {
            out.fill(0xFF);
            return out;
        }
        let op = cmd[1];
        let mode_id = if self.config_mode {
            0xF3
        } else if self.analog_mode && self.pressure_mode {
            0x79
        } else if self.analog_mode {
            0x73
        } else {
            0x41
        };

        out[0] = 0xFF;
        out[1] = mode_id;
        out[2] = 0x5A;

        match op {
            0x40 => {
                // Set Vref Param (DualShock 2 pressure calibration)
                if len >= 9 {
                    out[3..9].copy_from_slice(&[0x00, 0x00, 0x02, 0x00, 0x00, 0x5A]);
                }
            }
            0x41 => {
                // Query Button Mask: a real DualShock 2 in analog mode reports all 18 buttons
                // (0x0003_FFFF) BEFORE the host calls 0x4F (`scePadEnterPressMode`).
                if len >= 9 {
                    if self.analog_mode {
                        out[3..9].copy_from_slice(&[0xFF, 0xFF, 0x03, 0x00, 0x00, 0x5A]);
                    } else {
                        out[3..9].copy_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x5A]);
                    }
                }
            }
            0x42 => {
                // Read Data (live digital buttons + 4 analog axes + 12 pressure bytes in 0x79 mode)
                self.poll_count += 1;
                if cmd.len() >= 5 {
                    self.small_motor = cmd[3];
                    self.large_motor = cmd[4];
                }
                let btn = self.buttons.to_le_bytes();
                if len >= 5 {
                    out[3] = btn[0];
                    out[4] = btn[1];
                }
                if self.analog_mode && len >= 9 {
                    out[5] = self.rx;
                    out[6] = self.ry;
                    out[7] = self.lx;
                    out[8] = self.ly;
                }
                if self.analog_mode && self.pressure_mode && len >= 21 {
                    // Pressure byte order: Right, Left, Up, Down, Triangle, Circle, Cross, Square, L1, R1, L2, R2
                    const PRESSURE_MASKS: [u16; 12] = [
                        button::RIGHT,
                        button::LEFT,
                        button::UP,
                        button::DOWN,
                        button::TRIANGLE,
                        button::CIRCLE,
                        button::CROSS,
                        button::SQUARE,
                        button::L1,
                        button::R1,
                        button::L2,
                        button::R2,
                    ];
                    for (i, &mask) in PRESSURE_MASKS.iter().enumerate() {
                        out[9 + i] = if (self.buttons & mask) == 0 {
                            0xFF
                        } else {
                            0x00
                        };
                    }
                }
            }
            0x43 => {
                // Enter / Exit Config Mode (also returns current buttons when exiting)
                let was_config = self.config_mode;
                if cmd.len() >= 4 {
                    self.config_mode = cmd[3] != 0;
                }
                if !was_config && len >= 5 {
                    let btn = self.buttons.to_le_bytes();
                    out[3] = btn[0];
                    out[4] = btn[1];
                    if self.analog_mode && len >= 9 {
                        out[5] = self.rx;
                        out[6] = self.ry;
                        out[7] = self.lx;
                        out[8] = self.ly;
                    }
                }
            }
            0x44 => {
                // Switch Digital / Analog Mode
                if cmd.len() >= 4 {
                    self.analog_mode = cmd[3] != 0;
                    if !self.analog_mode {
                        self.pressure_mode = false;
                    }
                }
            }
            0x45 => {
                // Query Model & Mode: DualShock 2 (0x03)
                if len >= 9 {
                    out[3..9].copy_from_slice(&[
                        0x03, // DualShock 2
                        0x02,
                        u8::from(self.analog_mode),
                        0x02,
                        0x01,
                        0x00,
                    ]);
                }
            }
            0x46 => {
                // Query Act (vibration motor descriptors 0 & 1)
                if len >= 9 {
                    let idx = cmd.get(3).copied().unwrap_or(0);
                    if idx == 0 {
                        out[3..9].copy_from_slice(&[0x00, 0x00, 0x01, 0x02, 0x00, 0x0A]);
                    } else {
                        out[3..9].copy_from_slice(&[0x00, 0x00, 0x01, 0x01, 0x01, 0x14]);
                    }
                }
            }
            0x47 => {
                // Query Comb
                if len >= 9 {
                    out[3..9].copy_from_slice(&[0x00, 0x00, 0x02, 0x00, 0x01, 0x00]);
                }
            }
            0x4C => {
                // Query Mode (0 -> Digital 0x04, 1 -> Analog 0x07)
                if len >= 9 {
                    let idx = cmd.get(3).copied().unwrap_or(0);
                    let m = if idx == 0 { 0x04 } else { 0x07 };
                    out[3..9].copy_from_slice(&[0x00, 0x00, 0x00, m, 0x00, 0x00]);
                }
            }
            0x4D => {
                // Set Vibration Map (returns previous mapping)
                if len >= 9 {
                    out[3..9].copy_from_slice(&self.vibration_map);
                    if cmd.len() >= 9 {
                        self.vibration_map.copy_from_slice(&cmd[3..9]);
                    }
                }
            }
            0x4F => {
                // Enable DualShock 2 18-byte pressure-sensitive mode (0x79)
                if cmd.len() >= 6 {
                    self.pressure_mode = (cmd[3] | cmd[4] | (cmd[5] & 0x03)) != 0;
                    if self.pressure_mode {
                        self.analog_mode = true;
                    }
                }
                if len >= 9 {
                    out[3..9].copy_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x5A]);
                }
            }
            _ => {}
        }
        out
    }
}

/// Active PS2 Memory Card NAND transfer mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McTransferMode {
    #[default]
    Idle,
    Read,
    Write,
    Erase,
}

/// 8 MiB PS2 Memory Card (512B data + 16B ECC/spare per page, 16 pages/block,
/// 16,384 pages = 8,650,752 raw bytes). Allocated on demand when accessed.
#[derive(Debug, Clone)]
pub struct MemoryCard {
    pub inserted: bool,
    pub reads: u64,
    pub writes: u64,
    pub erases: u64,
    pub dirty: bool,
    pub terminator: u8,
    pub flag: u8,
    pub active_page: u32,
    pub transfer_offset: usize,
    pub mode: McTransferMode,
    data: Option<Box<[u8]>>,
}

impl Default for MemoryCard {
    fn default() -> Self {
        Self {
            inserted: true,
            reads: 0,
            writes: 0,
            erases: 0,
            dirty: false,
            terminator: 0x55,
            flag: 0x08, // Card inserted / not-yet-probed flag (cleared on 0x11)
            active_page: 0,
            transfer_offset: 0,
            mode: McTransferMode::Idle,
            data: None,
        }
    }
}

impl MemoryCard {
    pub fn ensure_storage(&mut self) -> &mut [u8] {
        self.data
            .get_or_insert_with(|| vec![0xFFu8; MEMCARD_RAW_SIZE].into_boxed_slice())
    }

    pub fn raw_bytes(&self) -> Option<&[u8]> {
        self.data.as_deref()
    }

    /// Loads either a raw 8,650,752-byte `.ps2` image (528 B/page with ECC) or
    /// an 8 MiB data-only image (512 B/page, padding 16-byte ECC with `0xFF`).
    pub fn load_from_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() == MEMCARD_RAW_SIZE {
            self.data = Some(bytes.to_vec().into_boxed_slice());
        } else if bytes.len() == MEMCARD_SIZE {
            let mut raw = vec![0xFFu8; MEMCARD_RAW_SIZE];
            for page in 0..MEMCARD_TOTAL_PAGES {
                let src = page * MEMCARD_PAGE_DATA_SIZE;
                let dst = page * MEMCARD_PAGE_RAW_SIZE;
                raw[dst..dst + MEMCARD_PAGE_DATA_SIZE]
                    .copy_from_slice(&bytes[src..src + MEMCARD_PAGE_DATA_SIZE]);
            }
            self.data = Some(raw.into_boxed_slice());
        } else {
            return Err(format!(
                "invalid PS2 Memory Card image size: {} bytes (expected {} raw or {} data)",
                bytes.len(),
                MEMCARD_RAW_SIZE,
                MEMCARD_SIZE
            ));
        }
        self.inserted = true;
        self.dirty = false;
        self.flag = 0x08;
        self.mode = McTransferMode::Idle;
        self.active_page = 0;
        self.transfer_offset = 0;
        Ok(())
    }

    pub fn load_from_file(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let bytes =
            std::fs::read(path.as_ref()).map_err(|e| format!("failed to read memory card: {e}"))?;
        self.load_from_bytes(&bytes)
    }

    pub fn save_to_file(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let raw = self.ensure_storage();
        std::fs::write(path.as_ref(), raw)
            .map_err(|e| format!("failed to write memory card: {e}"))?;
        self.dirty = false;
        Ok(())
    }

    /// Reads the 512-byte user data slice of a page (returns 0xFF-filled slice if unallocated).
    pub fn read_page_data(&self, page: u32) -> [u8; MEMCARD_PAGE_DATA_SIZE] {
        let mut out = [0xFFu8; MEMCARD_PAGE_DATA_SIZE];
        let p = page as usize;
        if p < MEMCARD_TOTAL_PAGES
            && let Some(raw) = self.data.as_deref()
        {
            let base = p * MEMCARD_PAGE_RAW_SIZE;
            out.copy_from_slice(&raw[base..base + MEMCARD_PAGE_DATA_SIZE]);
        }
        out
    }

    /// Processes a PS2 Memory Card SIO2 packet (`cmd[0] == 0x81`), matching
    /// real PS2 hardware / MCMAN framing (0x00 lead bytes, MagicGate `0xF0`/`0xF3`/`0xF7`
    /// handshake, and exact `0x2B` + terminator offsets).
    pub fn process_packet(&mut self, cmd: &[u8]) -> Vec<u8> {
        self.process_packet_sized(cmd, cmd.len())
    }

    /// Processes a PS2 Memory Card SIO2 packet when the SIO2 descriptor requests `out_len` reply bytes.
    pub fn process_packet_sized(&mut self, cmd: &[u8], out_len: usize) -> Vec<u8> {
        let len = out_len.max(cmd.len()).max(4);
        if cmd.len() < 2 || cmd[0] != 0x81 || !self.inserted {
            return vec![0xFFu8; len];
        }
        let op = cmd[1];
        let term = self.terminator;
        // Present PS2 Memory Card responds with 0x00 lead bytes on SIO2 (not 0xFF).
        let mut out = vec![0x00u8; len];

        let put_2b_term = |buf: &mut [u8], frame_len: usize, t: u8| {
            let n = frame_len.min(buf.len());
            if n >= 2 {
                buf[n - 2] = 0x2B;
                buf[n - 1] = t;
            }
        };

        match op {
            0x11 | 0x12 => {
                // Probe / UnknownWriteDeleteEnd -> The2bTerminator(4)
                self.flag &= !0x08;
                put_2b_term(&mut out, 4, term);
            }
            0x21..=0x23 => {
                // 0x21 = SetEraseSector, 0x22 = SetWriteSector, 0x23 = SetReadSector
                // Payload: [0x81, op, addr0, addr1, addr2, addr3, xor, 0x00, 0x00]
                let mut ok = true;
                if cmd.len() >= 7 {
                    let page = u32::from_le_bytes([cmd[2], cmd[3], cmd[4], cmd[5]]);
                    let expected_xor = xor_checksum(&cmd[2..6]);
                    if cmd[6] != expected_xor || (page as usize) >= MEMCARD_TOTAL_PAGES {
                        ok = false;
                    } else {
                        self.active_page = page;
                        self.transfer_offset = 0;
                        self.mode = match op {
                            0x21 => McTransferMode::Erase,
                            0x22 => McTransferMode::Write,
                            _ => McTransferMode::Read,
                        };
                    }
                }
                put_2b_term(&mut out, 9, if ok { term } else { 0x66 });
            }
            0x26 => {
                // Get Specs: 512 bytes/page, 16 pages/block, 16384 total pages (8 MiB)
                // Reply (13 bytes): [00, 00, 2B, ps_lo, ps_hi, ppb_lo, ppb_hi, tp0..tp3, xor, term]
                let specs: [u8; 8] = [
                    (MEMCARD_PAGE_DATA_SIZE & 0xFF) as u8,
                    ((MEMCARD_PAGE_DATA_SIZE >> 8) & 0xFF) as u8,
                    (MEMCARD_PAGES_PER_BLOCK & 0xFF) as u8,
                    ((MEMCARD_PAGES_PER_BLOCK >> 8) & 0xFF) as u8,
                    (MEMCARD_TOTAL_PAGES & 0xFF) as u8,
                    ((MEMCARD_TOTAL_PAGES >> 8) & 0xFF) as u8,
                    ((MEMCARD_TOTAL_PAGES >> 16) & 0xFF) as u8,
                    ((MEMCARD_TOTAL_PAGES >> 24) & 0xFF) as u8,
                ];
                let chk = xor_checksum(&specs);
                if len >= 13 {
                    out[2] = 0x2B;
                    out[3..11].copy_from_slice(&specs);
                    out[11] = chk;
                    out[12] = term;
                } else {
                    put_2b_term(&mut out, len, term);
                }
            }
            0x27 => {
                // Set Terminator: [00, 00, 00, 2B, new_term]
                if cmd.len() >= 3 {
                    self.terminator = cmd[2];
                }
                put_2b_term(&mut out, 5, self.terminator);
            }
            0x28 => {
                // Get Terminator: [00, 00, 2B, term, term]
                if len >= 5 {
                    out[2] = 0x2B;
                    out[3] = self.terminator;
                    out[4] = self.terminator;
                } else {
                    put_2b_term(&mut out, len, self.terminator);
                }
            }
            0x42 => {
                // Write Data chunk: [0x81, 0x42, size, data[0..size], (opt xor/pad)...]
                // Reply: [00, 00, 00, 2B, 00 * size, xor(data), term]
                let n = cmd.get(2).copied().unwrap_or(0) as usize;
                let page = self.active_page as usize;
                let off = self.transfer_offset;
                if n > 0
                    && cmd.len() >= 3 + n
                    && page < MEMCARD_TOTAL_PAGES
                    && off + n <= MEMCARD_PAGE_RAW_SIZE
                    && len >= 6 + n
                {
                    let payload = &cmd[3..3 + n];
                    let chk = xor_checksum(payload);
                    let base = page * MEMCARD_PAGE_RAW_SIZE + off;
                    let storage = self.ensure_storage();
                    storage[base..base + n].copy_from_slice(payload);
                    self.transfer_offset += n;
                    self.writes += 1;
                    self.dirty = true;
                    self.flag &= !0x08;
                    out[3] = 0x2B;
                    out[4 + n] = chk;
                    out[5 + n] = term;
                } else {
                    put_2b_term(&mut out, len, 0x66);
                }
            }
            0x43 => {
                // Read Data chunk: [0x81, 0x43, size, 0x00..., 0x00(xor), 0x00(term)]
                // Reply: [00, 00, 00, 2B, data[0..size], xor, term]
                let n = cmd.get(2).copied().unwrap_or(0) as usize;
                let page = self.active_page as usize;
                let off = self.transfer_offset;
                if n > 0
                    && page < MEMCARD_TOTAL_PAGES
                    && off + n <= MEMCARD_PAGE_RAW_SIZE
                    && len >= 6 + n
                {
                    let base = page * MEMCARD_PAGE_RAW_SIZE + off;
                    let storage = self.ensure_storage();
                    let slice = &storage[base..base + n];
                    out[3] = 0x2B;
                    out[4..4 + n].copy_from_slice(slice);
                    out[4 + n] = xor_checksum(slice);
                    out[5 + n] = term;
                    self.transfer_offset += n;
                    self.reads += 1;
                } else {
                    put_2b_term(&mut out, len, 0x66);
                }
            }
            0x81 => {
                // ReadWriteEnd -> The2bTerminator(4)
                self.mode = McTransferMode::Idle;
                self.transfer_offset = 0;
                put_2b_term(&mut out, 4, term);
            }
            0x82 => {
                // EraseBlock Execute (16 pages starting at block-aligned active_page)
                let mut ok = false;
                let block_page = (self.active_page as usize) & !(MEMCARD_PAGES_PER_BLOCK - 1);
                if block_page + MEMCARD_PAGES_PER_BLOCK <= MEMCARD_TOTAL_PAGES {
                    let start = block_page * MEMCARD_PAGE_RAW_SIZE;
                    let end = start + MEMCARD_PAGES_PER_BLOCK * MEMCARD_PAGE_RAW_SIZE;
                    let storage = self.ensure_storage();
                    storage[start..end].fill(0xFF);
                    self.erases += 1;
                    self.dirty = true;
                    self.flag &= !0x08;
                    ok = true;
                }
                self.mode = McTransferMode::Idle;
                put_2b_term(&mut out, 4, if ok { term } else { 0x66 });
            }
            0xBF | 0xF7 => {
                // UnknownBoot (0xBF) / AuthF7 (0xF7) -> The2bTerminator(5)
                put_2b_term(&mut out, 5, term);
            }
            0xF0 => {
                // MagicGate AuthXor handshake (required by PS2 MCMAN before card detection)
                let mode = cmd.get(2).copied().unwrap_or(0);
                match mode {
                    0x01 | 0x02 | 0x04 | 0x0F | 0x11 | 0x13 => {
                        // Long + XOR (14 bytes): [00, 00, 00, 2B, 00*8, xor(8 bytes), term]
                        let data_end = (3 + 8).min(cmd.len());
                        let chk = if cmd.len() > 3 {
                            xor_checksum(&cmd[3..data_end])
                        } else {
                            0
                        };
                        if len >= 14 {
                            out[3] = 0x2B;
                            out[12] = chk;
                            out[13] = term;
                        } else {
                            put_2b_term(&mut out, len, term);
                        }
                    }
                    0x06 | 0x07 | 0x0B => {
                        // Long + No XOR -> The2bTerminator(14)
                        put_2b_term(&mut out, 14, term);
                    }
                    _ => {
                        // Short + No XOR (0x00, 0x03, 0x05, 0x08..0x0A, 0x0C..0x0E, 0x10, 0x12, 0x14)
                        put_2b_term(&mut out, 5, term);
                    }
                }
            }
            0xF3 => {
                // AuthF3: resets terminator to READY (0x55) -> The2bTerminator(5)
                self.terminator = 0x55;
                put_2b_term(&mut out, 5, self.terminator);
            }
            _ => {
                put_2b_term(&mut out, len.min(5), term);
            }
        }

        out
    }
}

/// PS2 SIO2 controller mapped at IOP `0x1F80_8200..0x1F80_8284`.
#[derive(Debug, Clone)]
pub struct Sio2 {
    pub pad0: DualShock2,
    /// Port 2 stays disconnected unless a second controller is requested.
    pub pad1: Option<DualShock2>,
    pub memcard0: MemoryCard,
    pub send3: [u32; 16],
    pub send1: [u32; 4],
    pub send2: [u32; 4],
    pub ctrl: u32,
    pub recv1: u32,
    pub recv2: u32,
    pub recv3: u32,
    pub istat: u32,
    fifo_in: Vec<u8>,
    fifo_out: VecDeque<u8>,
    pub dma_block_size: usize,
    irq_pending: bool,
    pub packets_processed: u64,
}

impl Default for Sio2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sio2 {
    pub fn new() -> Self {
        Self {
            pad0: DualShock2::new(),
            pad1: None,
            memcard0: MemoryCard::default(),
            send3: [0; 16],
            send1: [0; 4],
            send2: [0; 4],
            ctrl: 0,
            recv1: 0x0001_D100, // Disconnected default until valid port ACK
            recv2: 0x0000_000F,
            recv3: 0,
            istat: 0,
            fifo_in: Vec::with_capacity(256),
            fifo_out: VecDeque::with_capacity(256),
            dma_block_size: 0,
            irq_pending: false,
            packets_processed: 0,
        }
    }

    #[inline]
    pub fn has_output(&self) -> bool {
        !self.fifo_out.is_empty()
    }

    pub fn take_irq_pending(&mut self) -> bool {
        std::mem::take(&mut self.irq_pending)
    }

    pub fn fifo_in_slice(&self) -> &[u8] {
        &self.fifo_in
    }

    pub fn fifo_out_vec(&self) -> Vec<u8> {
        self.fifo_out.iter().copied().collect()
    }

    pub fn restore_fifos(&mut self, fifo_in: Vec<u8>, fifo_out: Vec<u8>, irq_pending: bool) {
        self.fifo_in = fifo_in;
        self.fifo_out = fifo_out.into_iter().collect();
        self.irq_pending = irq_pending;
    }

    pub fn reset(&mut self) {
        self.send3 = [0; 16];
        self.send1 = [0; 4];
        self.send2 = [0; 4];
        self.ctrl = 0;
        self.recv1 = 0x0001_D100;
        self.recv2 = 0x0000_000F;
        self.recv3 = 0;
        self.istat = 0;
        self.fifo_in.clear();
        self.fifo_out.clear();
        self.dma_block_size = 0;
        self.irq_pending = false;
    }

    pub fn read32(&mut self, offset: u32) -> u32 {
        match offset {
            0x00..=0x3F => self.send3[((offset >> 2) & 15) as usize],
            0x40..=0x5F => {
                let idx = ((offset - 0x40) >> 3) as usize;
                if (offset & 4) == 0 {
                    self.send1[idx & 3]
                } else {
                    self.send2[idx & 3]
                }
            }
            0x64 => self.fifo_out.pop_front().unwrap_or(0xFF) as u32,
            0x68 => self.ctrl,
            0x6C => self.recv1,
            0x70 => self.recv2,
            0x74 => self.recv3,
            0x80 => self.istat,
            _ => 0,
        }
    }

    pub fn read8(&mut self, offset: u32) -> u8 {
        if offset == 0x64 {
            self.fifo_out.pop_front().unwrap_or(0xFF)
        } else {
            (self.read32(offset & !3) >> ((offset & 3) * 8)) as u8
        }
    }

    pub fn write8(&mut self, offset: u32, val: u8) {
        if offset == 0x60 {
            self.fifo_in.push(val);
        }
    }

    pub fn write32(&mut self, offset: u32, val: u32) {
        match offset {
            0x00..=0x3F => {
                let idx = ((offset >> 2) & 15) as usize;
                self.send3[idx] = val;
                if idx == 0 {
                    self.fifo_in.clear();
                    self.dma_block_size = 0;
                }
            }
            0x40..=0x5F => {
                let idx = ((offset - 0x40) >> 3) as usize;
                if (offset & 4) == 0 {
                    self.send1[idx & 3] = val;
                } else {
                    self.send2[idx & 3] = val;
                }
            }
            0x60 => self.fifo_in.push(val as u8),
            0x68 => {
                self.ctrl = val;
                if (val & 0x01) != 0 {
                    self.execute_transfer();
                } else if (val & 0x0C) == 0x0C {
                    // Pure FIFO reset (without START_TRANSFER bit 0)
                    self.fifo_in.clear();
                    self.fifo_out.clear();
                    self.dma_block_size = 0;
                }
            }
            0x80 => self.istat &= !val,
            _ => {}
        }
    }

    pub fn execute_transfer(&mut self) {
        self.fifo_out.clear();
        let mut cursor = 0usize;
        let mut acked = false;
        let mut pad_ports = 0u32;
        let blk = self.dma_block_size;

        for &desc in &self.send3 {
            if desc == 0 {
                break;
            }
            // Bit 0 selects physical port (0 = Slot 1, 1 = Slot 2).
            // Bit 1 selects the SEND1/SEND2 timing register pair (2..3 for Memory Cards).
            let port = desc & 0x1;
            let in_len = ((desc >> 8) & 0x3FF) as usize;
            let out_len = (((desc >> 18) & 0x3FF) as usize).max(in_len);
            if in_len == 0 || cursor >= self.fifo_in.len() {
                break;
            }
            let end = (cursor + in_len).min(self.fifo_in.len());
            let pkt = &self.fifo_in[cursor..end];
            cursor = if blk > 0 { cursor + blk } else { end };

            let mut reply = if pkt.first() == Some(&0x01) {
                let pad = if port == 0 {
                    Some(&mut self.pad0)
                } else {
                    self.pad1.as_mut()
                };
                if let Some(pad) = pad {
                    acked = true;
                    pad_ports |= 1 << port;
                    pad.process_packet_sized(pkt, out_len)
                } else {
                    vec![0xFF; out_len]
                }
            } else if port == 0 && pkt.first() == Some(&0x81) && self.memcard0.inserted {
                acked = true;
                if let Some(&mc_op) = pkt.get(1) {
                    self.recv3 = match mc_op {
                        0x26 => 0x83,
                        0x27 | 0x28 => 0x8B,
                        0x21..=0x23 | 0x81 => 0x8C,
                        _ => self.recv3,
                    };
                }
                self.memcard0.process_packet_sized(pkt, out_len)
            } else {
                vec![0xFFu8; out_len]
            };
            reply.resize(out_len, 0x00);

            for b in reply {
                self.fifo_out.push_back(b);
            }
            if blk > 0 {
                let rem = self.fifo_out.len() % blk;
                if rem > 0 {
                    for _ in 0..(blk - rem) {
                        self.fifo_out.push_back(0x00);
                    }
                }
            }
            self.packets_processed += 1;
        }

        self.fifo_in.clear();
        self.dma_block_size = 0;
        // PADMAN can poll both controllers in the same DMA transaction.
        self.recv1 = if pad_ports == 0b11 {
            0x0000_1200
        } else if acked {
            0x0000_1100
        } else {
            0x0001_D100
        };
        self.ctrl &= !0x01;
        self.istat |= 1;
        self.irq_pending = true;
    }
}
