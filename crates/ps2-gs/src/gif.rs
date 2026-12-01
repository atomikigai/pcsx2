//! PS2 GIF (Graphics Interface) tag decoder supporting PACKED, REGLIST, and IMAGE modes.

#![forbid(unsafe_code)]

/// GIF transfer data format (`GIFtag.FLG`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GifFormat {
    /// 128-bit packed register data per descriptor (supports `A+D` = 0xE).
    Packed = 0,
    /// Two 64-bit register writes packed into each 128-bit qword.
    RegList = 1,
    /// Raw 128-bit image pixel payloads written directly to `HWREG`.
    Image = 2,
    /// Reserved (behaves like IMAGE on PS2 hardware).
    Disable = 3,
}

/// Decoded 128-bit PS2 `GIFtag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GifTag {
    /// Number of data loops to process (`bits 0..15`).
    pub nloop: u16,
    /// End of packet flag (`bit 15`).
    pub eop: bool,
    /// Emit `PRIM` register write before data if true (`bit 46`).
    pub pre: bool,
    /// 11-bit primitive field (`bits 47..58`).
    pub prim: u16,
    /// Transfer mode (`bits 58..60`).
    pub format: GifFormat,
    /// Number of register descriptors (`bits 60..64`, 0 encodes 16).
    pub nreg: u8,
    /// Raw 64-bit register descriptor list (`bits 64..128`, 4 bits each).
    pub regs: u64,
}

impl GifTag {
    /// Decodes a 128-bit little-endian GIFtag qword.
    #[inline]
    pub const fn decode(qword: u128) -> Self {
        let lo = qword as u64;
        let hi = (qword >> 64) as u64;

        let nloop = (lo & 0x7FFF) as u16;
        let eop = ((lo >> 15) & 1) != 0;
        let pre = ((lo >> 46) & 1) != 0;
        let prim = ((lo >> 47) & 0x7FF) as u16;
        let format = match (lo >> 58) & 0x3 {
            0 => GifFormat::Packed,
            1 => GifFormat::RegList,
            2 => GifFormat::Image,
            _ => GifFormat::Disable,
        };
        let raw_nreg = ((lo >> 60) & 0xF) as u8;
        let nreg = if raw_nreg == 0 { 16 } else { raw_nreg };

        Self {
            nloop,
            eop,
            pre,
            prim,
            format,
            nreg,
            regs: hi,
        }
    }

    /// Encodes a `GifTag` back into a 128-bit little-endian qword.
    #[inline]
    pub const fn encode(self) -> u128 {
        let raw_nreg = if self.nreg >= 16 { 0 } else { self.nreg } as u64;
        let lo = (self.nloop as u64 & 0x7FFF)
            | ((self.eop as u64) << 15)
            | ((self.pre as u64) << 46)
            | ((self.prim as u64 & 0x7FF) << 47)
            | ((self.format as u64 & 0x3) << 58)
            | (raw_nreg << 60);
        (lo as u128) | ((self.regs as u128) << 64)
    }

    /// Returns the 4-bit register descriptor at `index` (`0..nreg`).
    #[inline]
    pub const fn reg_at(&self, index: u8) -> u8 {
        ((self.regs >> ((index as u32) * 4)) & 0xF) as u8
    }
}
