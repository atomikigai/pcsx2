//! PlayStation 2 VIF0 / VIF1 (VPU Interface) packet parser and unpacker.
//!
//! Decodes 32-bit `VIFcode` streams from EE DMAC channels (`VIF0`/`VIF1`), uploads
//! microcode (`MPG`), unpacks geometry/matrices (`UNPACK`) into VU Data RAM, forwards
//! `DIRECT` GIF Path 2 packets, and launches VU microprograms (`MSCAL`/`MSCNT`).

#![forbid(unsafe_code)]

use ps2_gs::GsState;

use crate::vu::VuUnit;

#[derive(Debug, Clone, Copy)]
enum VifTransfer {
    Idle,
    Mpg {
        dest_byte: usize,
        words_remaining: usize,
    },
    Direct {
        qwords_remaining: usize,
        word_acc: [u32; 4],
        word_idx: usize,
    },
    Unpack {
        dest_qword: u16,
        format: u8,
        qwords_remaining: usize,
        word_acc: [u32; 4],
        word_idx: usize,
        words_per_vec: usize,
    },
}

/// VIF0 or VIF1 streaming command processor.
#[derive(Debug, Clone)]
pub struct VifUnit {
    pub stat: u32,
    pub mark: u32,
    pub cycle: u32,
    pub mode: u32,
    pub base: u16,
    pub offset: u16,
    pub itop: u16,
    pub top: u16,
    pub packets_processed: u64,
    pub mscal_launches: u64,
    pub unpack_qwords: u64,
    transfer: VifTransfer,
}

impl Default for VifUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl VifUnit {
    pub fn new() -> Self {
        Self {
            stat: 0,
            mark: 0,
            cycle: 0x0101,
            mode: 0,
            base: 0,
            offset: 0,
            itop: 0,
            top: 0,
            packets_processed: 0,
            mscal_launches: 0,
            unpack_qwords: 0,
            transfer: VifTransfer::Idle,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Feeds one 128-bit qword (4 × 32-bit VIF words) from EE DMAC into the VIF unit.
    pub fn push_qword(&mut self, qw: u128, vu: &mut VuUnit, mut gs: Option<&mut GsState>) {
        let bytes = qw.to_le_bytes();
        for chunk in bytes.as_chunks::<4>().0 {
            let word = u32::from_le_bytes(*chunk);
            self.push_word(word, vu, gs.as_deref_mut());
        }
    }

    /// Feeds one 32-bit word into the VIF command/data state machine.
    pub fn push_word(&mut self, word: u32, vu: &mut VuUnit, gs: Option<&mut GsState>) {
        match &mut self.transfer {
            VifTransfer::Idle => self.decode_vifcode(word, vu, gs),
            VifTransfer::Mpg {
                dest_byte,
                words_remaining,
            } => {
                let code = vu.code_mem_mut();
                let mask = code.len() - 1;
                let off = *dest_byte & mask;
                if off + 4 <= code.len() {
                    code[off..off + 4].copy_from_slice(&word.to_le_bytes());
                }
                *dest_byte = dest_byte.wrapping_add(4);
                *words_remaining = words_remaining.saturating_sub(1);
                if *words_remaining == 0 {
                    self.transfer = VifTransfer::Idle;
                }
            }
            VifTransfer::Direct {
                qwords_remaining,
                word_acc,
                word_idx,
            } => {
                word_acc[*word_idx] = word;
                *word_idx += 1;
                if *word_idx == 4 {
                    let qw = (word_acc[0] as u128)
                        | ((word_acc[1] as u128) << 32)
                        | ((word_acc[2] as u128) << 64)
                        | ((word_acc[3] as u128) << 96);
                    if let Some(gs) = gs {
                        gs.push_gif_qword(qw);
                    }
                    *word_idx = 0;
                    *qwords_remaining = qwords_remaining.saturating_sub(1);
                    if *qwords_remaining == 0 {
                        self.transfer = VifTransfer::Idle;
                    }
                }
            }
            VifTransfer::Unpack {
                dest_qword,
                format,
                qwords_remaining,
                word_acc,
                word_idx,
                words_per_vec,
            } => {
                word_acc[*word_idx] = word;
                *word_idx += 1;
                if *word_idx >= *words_per_vec {
                    let qw = match *format {
                        // S-32: replicate 1 word across all 4 lanes
                        0x0 => {
                            let w = word_acc[0] as u128;
                            w | (w << 32) | (w << 64) | (w << 96)
                        }
                        // V2-32
                        0x4 => (word_acc[0] as u128) | ((word_acc[1] as u128) << 32),
                        // V3-32
                        0x8 => {
                            (word_acc[0] as u128)
                                | ((word_acc[1] as u128) << 32)
                                | ((word_acc[2] as u128) << 64)
                        }
                        // V4-32 (standard 128-bit matrix/vertex/GIFtag unpack)
                        0xC => {
                            (word_acc[0] as u128)
                                | ((word_acc[1] as u128) << 32)
                                | ((word_acc[2] as u128) << 64)
                                | ((word_acc[3] as u128) << 96)
                        }
                        // V4-16 (two 32-bit words -> four 32-bit sign/zero extended lanes)
                        0xD => {
                            let x = (word_acc[0] & 0xFFFF) as u128;
                            let y = ((word_acc[0] >> 16) & 0xFFFF) as u128;
                            let z = (word_acc[1] & 0xFFFF) as u128;
                            let w = ((word_acc[1] >> 16) & 0xFFFF) as u128;
                            x | (y << 32) | (z << 64) | (w << 96)
                        }
                        // V4-8 (one 32-bit word -> four 32-bit lanes)
                        0xE => {
                            let x = (word_acc[0] & 0xFF) as u128;
                            let y = ((word_acc[0] >> 8) & 0xFF) as u128;
                            let z = ((word_acc[0] >> 16) & 0xFF) as u128;
                            let w = ((word_acc[0] >> 24) & 0xFF) as u128;
                            x | (y << 32) | (z << 64) | (w << 96)
                        }
                        _ => {
                            (word_acc[0] as u128)
                                | ((word_acc[1] as u128) << 32)
                                | ((word_acc[2] as u128) << 64)
                                | ((word_acc[3] as u128) << 96)
                        }
                    };
                    vu.write_data_qword(*dest_qword, qw);
                    *dest_qword = dest_qword.wrapping_add(1);
                    self.unpack_qwords += 1;
                    *word_idx = 0;
                    *qwords_remaining = qwords_remaining.saturating_sub(1);
                    if *qwords_remaining == 0 {
                        self.transfer = VifTransfer::Idle;
                    }
                }
            }
        }
    }

    fn decode_vifcode(&mut self, word: u32, vu: &mut VuUnit, gs: Option<&mut GsState>) {
        let cmd = ((word >> 24) & 0x7F) as u8;
        let num = ((word >> 16) & 0xFF) as usize;
        let imm = (word & 0xFFFF) as u16;
        self.packets_processed += 1;

        match cmd {
            0x00 => {} // NOP
            0x01 => self.cycle = imm as u32,
            0x02 => self.offset = imm & 0x3FF,
            0x03 => self.base = imm & 0x3FF,
            0x04 => self.itop = imm & 0x3FF,
            0x05 => self.mode = (imm & 3) as u32,
            0x07 => self.mark = imm as u32,
            0x10 | 0x11 | 0x13 => {} // FLUSHE / FLUSH / FLUSHA
            0x14 | 0x15 => {
                // MSCAL / MSCALF: execute VU microprogram at `imm` (8-byte VLIW index)
                self.mscal_launches += 1;
                vu.run_microprogram(imm, gs, 4096);
            }
            0x17 => {
                // MSCNT: continue VU microprogram from current PC
                self.mscal_launches += 1;
                let pc = vu.pc;
                vu.run_microprogram(pc, gs, 4096);
            }
            0x4A => {
                // MPG: upload `num` 64-bit VLIW instructions (0 = 256) to VU code memory at `imm * 8`
                let insns = if num == 0 { 256 } else { num };
                self.transfer = VifTransfer::Mpg {
                    dest_byte: (imm as usize) * 8,
                    words_remaining: insns * 2,
                };
            }
            0x50 | 0x51 => {
                // DIRECT / DIRECTHL: forward `imm` qwords (0 = 65536) directly to GIF Path 2
                let qwc = if imm == 0 { 65536 } else { imm as usize };
                self.transfer = VifTransfer::Direct {
                    qwords_remaining: qwc,
                    word_acc: [0; 4],
                    word_idx: 0,
                };
            }
            0x60..=0x7F => {
                // UNPACK: vn/vl in low 4 bits (`cmd & 0xF`), `num` vectors (0 = 256), `imm & 0x3FF` dest qword
                let format = cmd & 0xF;
                let count = if num == 0 { 256 } else { num };
                let flg = (imm & 0x8000) != 0;
                let addr = (imm & 0x3FF).wrapping_add(if flg { self.top } else { 0 });
                let words_per_vec = match format {
                    0x0 | 0xE => 1,
                    0x4 | 0xD => 2,
                    0x8 => 3,
                    _ => 4,
                };
                self.transfer = VifTransfer::Unpack {
                    dest_qword: addr,
                    format,
                    qwords_remaining: count,
                    word_acc: [0; 4],
                    word_idx: 0,
                    words_per_vec,
                };
            }
            _ => {}
        }
    }
}
