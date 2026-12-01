//! PlayStation 2 SIO2 Serial I/O controller: DualShock 2 SPI gamepad protocol
//! (`0x42` Read Data, `0x43` Config, `0x44` Analog, `0x45` Query Model) and
//! 8 MiB Memory Card backing store.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

pub const MEMCARD_SIZE: usize = 8 * 1024 * 1024;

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
    pub config_mode: bool,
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
            config_mode: false,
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
        let len = cmd.len().max(5);
        let mut out = vec![0xFFu8; len];
        if cmd.len() < 2 || cmd[0] != 0x01 {
            return out;
        }
        let op = cmd[1];
        let mode_id = if self.config_mode {
            0xF3
        } else if self.analog_mode {
            0x73
        } else {
            0x41
        };

        out[0] = 0xFF;
        out[1] = mode_id;
        out[2] = 0x5A;

        match op {
            0x42 => {
                // Read Data (live digital buttons + 4 analog axes + vibration motor writes)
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
            }
            0x43 => {
                // Enter / Exit Config Mode
                if cmd.len() >= 4 {
                    self.config_mode = cmd[3] != 0;
                }
                if len >= 5 {
                    let btn = self.buttons.to_le_bytes();
                    out[3] = btn[0];
                    out[4] = btn[1];
                }
            }
            0x44 => {
                // Switch Digital / Analog Mode
                if cmd.len() >= 4 {
                    self.analog_mode = cmd[3] != 0;
                }
            }
            0x45 => {
                // Query Model & Mode: DualShock 2 (0x03)
                if len >= 9 {
                    out[3] = 0x03; // DualShock 2
                    out[4] = 0x02;
                    out[5] = u8::from(self.analog_mode);
                    out[6] = 0x02;
                    out[7] = 0x01;
                    out[8] = 0x00;
                }
            }
            _ => {}
        }
        out
    }
}

/// 8 MiB PS2 Memory Card backing image (allocated on demand when accessed).
#[derive(Debug, Clone)]
pub struct MemoryCard {
    pub inserted: bool,
    pub reads: u64,
    pub writes: u64,
    data: Option<Box<[u8]>>,
}

impl Default for MemoryCard {
    fn default() -> Self {
        Self {
            inserted: true,
            reads: 0,
            writes: 0,
            data: None,
        }
    }
}

impl MemoryCard {
    pub fn ensure_storage(&mut self) -> &mut [u8] {
        self.data
            .get_or_insert_with(|| vec![0xFFu8; MEMCARD_SIZE].into_boxed_slice())
    }
}

/// PS2 SIO2 controller mapped at IOP `0x1F80_8200..0x1F80_8284`.
#[derive(Debug, Clone)]
pub struct Sio2 {
    pub pad0: DualShock2,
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
            packets_processed: 0,
        }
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
            0x00..=0x3F => self.send3[((offset >> 2) & 15) as usize] = val,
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
                if (val & 0x0C) != 0 {
                    // Reset FIFOs
                    self.fifo_in.clear();
                    self.fifo_out.clear();
                }
                if (val & 0x01) != 0 {
                    self.execute_transfer();
                }
            }
            0x80 => self.istat &= !val,
            _ => {}
        }
    }

    fn execute_transfer(&mut self) {
        self.fifo_out.clear();
        let mut cursor = 0usize;
        let mut acked = false;

        for &desc in &self.send3 {
            if desc == 0 {
                break;
            }
            let port = desc & 0x3;
            let len = ((desc >> 8) & 0x1FF) as usize;
            if len == 0 || cursor >= self.fifo_in.len() {
                break;
            }
            let end = (cursor + len).min(self.fifo_in.len());
            let pkt = &self.fifo_in[cursor..end];
            cursor = end;

            let reply = if port == 0 && pkt.first() == Some(&0x01) {
                acked = true;
                self.pad0.process_packet(pkt)
            } else if port == 0 && pkt.first() == Some(&0x81) && self.memcard0.inserted {
                // Memory Card probe ACK (`0x81`)
                acked = true;
                self.memcard0.reads += 1;
                let mut r = vec![0xFFu8; len];
                if len >= 4 {
                    r[1] = 0x5A;
                    r[2] = 0x5D;
                    r[3] = 0x00;
                }
                r
            } else {
                vec![0xFFu8; len]
            };

            for b in reply {
                self.fifo_out.push_back(b);
            }
            self.packets_processed += 1;
        }

        self.fifo_in.clear();
        self.recv1 = if acked { 0x0000_1100 } else { 0x0001_D100 };
        self.ctrl &= !0x01;
        self.istat |= 1;
    }
}
