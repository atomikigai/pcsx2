//! A save between DMA tags can split a VIF command. In particular BASE,
//! TOPS and the row mask must survive the next MSCAL after a cold load.

use super::{VifTransfer, VifUnit, unpack_vector_bytes};
use crate::error::{CoreError, CoreResult};
use crate::savestate::{Reader, Writer};

impl VifUnit {
    pub(crate) fn write_snapshot(&self, w: &mut Writer) {
        w.u32(self.stat);
        w.u32(self.fbrst);
        w.u32(self.err);
        w.u32(self.mark);
        w.u32(self.last_code);
        w.u32(self.cycle);
        w.u32(self.mode);
        w.u32(self.mask);
        w.u16(self.base);
        w.u16(self.offset);
        w.u16(self.itop);
        w.u16(self.top);
        w.u16(self.tops);
        w.bool(self.path3_masked);
        w.bool(self.path3_unmask_event);
        w.bool(self.irq_pending);
        w.bool(self.pending_irq_on_idle);
        w.u64(self.packets_processed);
        w.u64(self.mscal_launches);
        w.u64(self.unpack_qwords);
        w.u64(self.mskpath3_mask_count);
        w.u64(self.mskpath3_unmask_count);
        w.u64(self.flusha_count);
        for &word in self.row.iter().chain(&self.col) {
            w.u32(word);
        }
        match self.transfer {
            VifTransfer::Idle => w.u8(0),
            VifTransfer::StMask => w.u8(1),
            VifTransfer::StRow { idx } => {
                w.u8(2);
                w.u8(idx as u8);
            }
            VifTransfer::StCol { idx } => {
                w.u8(3);
                w.u8(idx as u8);
            }
            VifTransfer::Mpg {
                dest_byte,
                words_remaining,
            } => {
                w.u8(4);
                w.u32(dest_byte as u32);
                w.u32(words_remaining as u32);
            }
            VifTransfer::Direct {
                qwords_remaining,
                word_acc,
                word_idx,
            } => {
                w.u8(5);
                w.u32(qwords_remaining as u32);
                w.u8(word_idx as u8);
                for word in word_acc {
                    w.u32(word);
                }
            }
            VifTransfer::Unpack {
                dest_qword,
                format,
                usn,
                masked,
                qwords_remaining,
                cycle_written,
                byte_acc,
                byte_len,
                ..
            } => {
                w.u8(6);
                w.u16(dest_qword);
                w.u8(format);
                w.bool(usn);
                w.bool(masked);
                w.u32(qwords_remaining as u32);
                w.u16(cycle_written);
                w.u8(byte_len as u8);
                for byte in byte_acc {
                    w.u8(byte);
                }
            }
            VifTransfer::ShadowSkip { words_remaining } => {
                w.u8(7);
                w.u32(words_remaining as u32);
            }
        }
    }

    pub(crate) fn read_snapshot(&mut self, r: &mut Reader<'_>) -> CoreResult<()> {
        self.stat = r.u32()?;
        self.fbrst = r.u32()?;
        self.err = r.u32()?;
        self.mark = r.u32()?;
        self.last_code = r.u32()?;
        self.cycle = r.u32()?;
        self.mode = r.u32()?;
        self.mask = r.u32()?;
        self.base = r.u16()?;
        self.offset = r.u16()?;
        self.itop = r.u16()?;
        self.top = r.u16()?;
        self.tops = r.u16()?;
        self.path3_masked = r.bool()?;
        self.path3_unmask_event = r.bool()?;
        self.irq_pending = r.bool()?;
        self.pending_irq_on_idle = r.bool()?;
        self.packets_processed = r.u64()?;
        self.mscal_launches = r.u64()?;
        self.unpack_qwords = r.u64()?;
        self.mskpath3_mask_count = r.u64()?;
        self.mskpath3_unmask_count = r.u64()?;
        self.flusha_count = r.u64()?;
        for word in self.row.iter_mut().chain(&mut self.col) {
            *word = r.u32()?;
        }
        let index = |r: &mut Reader<'_>, limit: usize| {
            let i = r.u8()? as usize;
            if i >= limit {
                return Err(CoreError::InvalidSaveState("invalid VIF transfer offset"));
            }
            Ok(i)
        };
        let count = |r: &mut Reader<'_>, limit: usize| {
            let n = r.u32()? as usize;
            if !(1..=limit).contains(&n) {
                return Err(CoreError::InvalidSaveState("invalid VIF transfer size"));
            }
            Ok(n)
        };
        self.transfer = match r.u8()? {
            0 => VifTransfer::Idle,
            1 => VifTransfer::StMask,
            2 => VifTransfer::StRow { idx: index(r, 4)? },
            3 => VifTransfer::StCol { idx: index(r, 4)? },
            4 => VifTransfer::Mpg {
                dest_byte: r.u32()? as usize,
                words_remaining: count(r, 512)?,
            },
            5 => VifTransfer::Direct {
                qwords_remaining: count(r, 65536)?,
                word_idx: index(r, 4)?,
                word_acc: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
            },
            6 => {
                let dest_qword = r.u16()?;
                let format = index(r, 16)? as u8;
                let bytes_per_vec = unpack_vector_bytes(format);
                let usn = r.bool()?;
                let masked = r.bool()?;
                let qwords_remaining = count(r, 256)?;
                let cycle_written = r.u16()?;
                let byte_len = index(r, bytes_per_vec)?;
                let mut byte_acc = [0; 16];
                for byte in &mut byte_acc {
                    *byte = r.u8()?;
                }
                VifTransfer::Unpack {
                    dest_qword,
                    format,
                    usn,
                    masked,
                    qwords_remaining,
                    cycle_written,
                    byte_acc,
                    byte_len,
                    bytes_per_vec,
                }
            }
            7 => VifTransfer::ShadowSkip {
                words_remaining: count(r, 1024)?,
            },
            _ => return Err(CoreError::InvalidSaveState("invalid VIF command")),
        };
        Ok(())
    }
}
