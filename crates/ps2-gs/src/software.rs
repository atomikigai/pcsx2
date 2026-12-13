//! Software Graphics Synthesizer (GS) implementation with 4 MiB VRAM, GIF
//! command stream processor, flat/Gouraud rasterizer, scanout, and RE draw-call capture.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::gif::{GifFormat, GifTag};
use crate::swizzle::{
    Psmct16Row, Psmct32Row, Psmt4Row, Psmt8Row, addr_clut16_csm1, addr_clut32_csm1,
    addr_psmct16_blk, addr_psmct16s_blk, addr_psmct32_blk, addr_psmt4_blk, addr_psmt8_blk,
};

#[derive(Default)]
struct GsFxHasher(u64);

impl Hasher for GsFxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type GsFxMap<K, V> = HashMap<K, V, BuildHasherDefault<GsFxHasher>>;

/// PS2 GS VRAM size: 4 MiB.
pub const GS_VRAM_SIZE: usize = 4 * 1024 * 1024;

const TEX_BLOCK_SIZE: usize = 256;
const TEX_BITMAP_WORDS: usize = GS_VRAM_SIZE / (TEX_BLOCK_SIZE * 64);
type TexBlockBitmap = [u64; TEX_BITMAP_WORDS];

/// Maximum draw calls retained per frame for live RE inspection and Vulkan GPU batching.
pub const MAX_CAPTURED_DRAW_CALLS: usize = 131_072;

/// Deduplication key for mid-frame VRAM texture snapshots before `TRXDIR` overwrites.
type TexSnapKey = (usize, u8, u8, u32, u32, u32, u64, u64);

/// Contiguous draw calls sharing one texture descriptor for VRAM snapshots.
#[derive(Clone, Copy)]
struct LiveTexRun {
    key: TexSnapKey,
    first_dc: u32,
    last_dc: u32,
}

/// Keep the VRAM bounds contiguous so a transfer can skip disjoint runs
/// without pulling their texture descriptors into cache.
#[derive(Default)]
struct LiveTexRuns {
    ranges: Vec<(u32, u32)>,
    runs: Vec<LiveTexRun>,
}

impl LiveTexRuns {
    fn clear(&mut self) {
        self.ranges.clear();
        self.runs.clear();
    }

    fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    fn push(&mut self, start: usize, end: usize, run: LiveTexRun) {
        self.ranges.push((start as u32, end as u32));
        self.runs.push(run);
    }

    fn remove_overlapping(
        &mut self,
        cursor: &mut usize,
        start: usize,
        end: usize,
    ) -> Option<LiveTexRun> {
        let found = self.ranges[*cursor..]
            .iter()
            .position(|&(lo, hi)| hi > start as u32 && lo < end as u32)?;
        *cursor += found;
        self.ranges.swap_remove(*cursor);
        Some(self.runs.swap_remove(*cursor))
    }
}

/// Maximum texture dimension supported by PS2 GS (`1024×1024` texels).
pub const MAX_TEX_DIM: u32 = 1024;

/// GS internal register addresses (used by `A+D` and `REGLIST` GIF transfers).
pub mod reg {
    pub const PRIM: u8 = 0x00;
    pub const RGBAQ: u8 = 0x01;
    pub const ST: u8 = 0x02;
    pub const UV: u8 = 0x03;
    pub const XYZF2: u8 = 0x04;
    pub const XYZ2: u8 = 0x05;
    pub const TEX0_1: u8 = 0x06;
    pub const TEX0_2: u8 = 0x07;
    pub const CLAMP_1: u8 = 0x08;
    pub const CLAMP_2: u8 = 0x09;
    pub const FOG: u8 = 0x0A;
    pub const XYZF3: u8 = 0x0C;
    pub const XYZ3: u8 = 0x0D;
    pub const TEX1_1: u8 = 0x14;
    pub const TEX1_2: u8 = 0x15;
    pub const XYOFFSET_1: u8 = 0x18;
    pub const XYOFFSET_2: u8 = 0x19;
    pub const PRMODECONT: u8 = 0x1A;
    pub const PRMODE: u8 = 0x1B;
    pub const TEXA: u8 = 0x3B;
    pub const FOGCOL: u8 = 0x3D;
    pub const SCISSOR_1: u8 = 0x40;
    pub const SCISSOR_2: u8 = 0x41;
    pub const ALPHA_1: u8 = 0x42;
    pub const ALPHA_2: u8 = 0x43;
    pub const TEST_1: u8 = 0x47;
    pub const TEST_2: u8 = 0x48;
    pub const FRAME_1: u8 = 0x4C;
    pub const FRAME_2: u8 = 0x4D;
    pub const ZBUF_1: u8 = 0x4E;
    pub const ZBUF_2: u8 = 0x4F;
    pub const BITBLTBUF: u8 = 0x50;
    pub const TRXPOS: u8 = 0x51;
    pub const TRXREG: u8 = 0x52;
    pub const TRXDIR: u8 = 0x53;
    pub const HWREG: u8 = 0x54;
    pub const SIGNAL: u8 = 0x60;
    pub const FINISH: u8 = 0x61;
    pub const LABEL: u8 = 0x62;
    pub const NOP: u8 = 0x0F;
}

/// GS primitive types (`PRIM.PRIM`, 3 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimKind {
    Point = 0,
    Line = 1,
    LineStrip = 2,
    Triangle = 3,
    TriStrip = 4,
    TriFan = 5,
    Sprite = 6,
    Reserved = 7,
}

impl PrimKind {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x7 {
            0 => Self::Point,
            1 => Self::Line,
            2 => Self::LineStrip,
            3 => Self::Triangle,
            4 => Self::TriStrip,
            5 => Self::TriFan,
            6 => Self::Sprite,
            _ => Self::Reserved,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Point => "POINT",
            Self::Line => "LINE",
            Self::LineStrip => "LINE_STRIP",
            Self::Triangle => "TRIANGLE",
            Self::TriStrip => "TRI_STRIP",
            Self::TriFan => "TRI_FAN",
            Self::Sprite => "SPRITE",
            Self::Reserved => "RESERVED",
        }
    }
}

/// Decoded GS `TEX0_1`/`TEX0_2` texture descriptor (supports `PSMCT32`, `PSMCT16`, `PSMT8`, `PSMT4`, `PSMT8H/4HL/4HH` + CSM1 CLUT).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tex0State {
    pub tbp0_bytes: usize,
    pub tbw_px: u32,
    pub psm: u8,
    pub width: u32,
    pub height: u32,
    pub tcc: bool,
    pub tfx: u8,
    pub cbp_bytes: usize,
    pub cpsm: u8,
    pub csm: bool,
    pub csa: u8,
    pub cld: u8,
}

impl Tex0State {
    pub fn decode(val: u64) -> Self {
        let tbp0 = (val & 0x3FFF) as usize;
        let tbw = ((val >> 14) & 0x3F) as u32;
        let psm = ((val >> 20) & 0x3F) as u8;
        let tw = (((val >> 26) & 0xF) as u32).min(10);
        let th = (((val >> 30) & 0xF) as u32).min(10);
        let tcc = ((val >> 34) & 1) != 0;
        let tfx = ((val >> 35) & 3) as u8;
        let cbp = ((val >> 37) & 0x3FFF) as usize;
        let cpsm = ((val >> 51) & 0xF) as u8;
        let csm = ((val >> 55) & 1) != 0;
        let csa = ((val >> 56) & 0x1F) as u8;
        let cld = ((val >> 61) & 0x7) as u8;
        Self {
            tbp0_bytes: (tbp0 * 64 * 4).min(GS_VRAM_SIZE.saturating_sub(4)),
            tbw_px: (tbw.max(1) * 64).min(1024),
            psm,
            width: 1u32 << tw,
            height: 1u32 << th,
            tcc,
            tfx,
            cbp_bytes: (cbp * 64 * 4).min(GS_VRAM_SIZE.saturating_sub(4)),
            cpsm,
            csm,
            csa,
            cld,
        }
    }
}

/// Decoded GS `ALPHA_1` blending equation `(A - B) * C / 128 + D`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Alpha1State {
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub d: u8,
    pub fix: u8,
}

impl Alpha1State {
    pub fn decode(val: u64) -> Self {
        Self {
            a: (val & 3) as u8,
            b: ((val >> 2) & 3) as u8,
            c: ((val >> 4) & 3) as u8,
            d: ((val >> 6) & 3) as u8,
            fix: ((val >> 32) & 0xFF) as u8,
        }
    }

    /// Evaluates the exact PS2 GS alpha blending equation `((A - B) * C) / 128 + D`.
    #[inline]
    pub fn blend(self, src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
        let factor = match self.c {
            0 => src[3] as i32,
            1 => dst[3] as i32,
            _ => self.fix as i32,
        };
        let mut out = [0u8; 4];
        for i in 0..3 {
            let cs = src[i] as i32;
            let cd = dst[i] as i32;
            let a = match self.a {
                0 => cs,
                1 => cd,
                _ => 0,
            };
            let b = match self.b {
                0 => cs,
                1 => cd,
                _ => 0,
            };
            let d = match self.d {
                0 => cs,
                1 => cd,
                _ => 0,
            };
            out[i] = ((((a - b) * factor) >> 7) + d).clamp(0, 255) as u8;
        }
        out[3] = src[3];
        out
    }
}

/// Decoded GS `TEX1_1` texture filtering/LOD register (`0x14`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tex1State {
    /// Magnification filter (`false` = NEAREST, `true` = LINEAR/Bilinear).
    pub mmag_linear: bool,
    /// Minification filter mode (bits 6..=8: `0`=NEAREST, `1`=LINEAR, etc.).
    pub mmin: u8,
}

impl Tex1State {
    #[inline]
    pub const fn decode(val: u64) -> Self {
        Self {
            mmag_linear: ((val >> 5) & 1) != 0,
            mmin: ((val >> 6) & 0x7) as u8,
        }
    }
}

/// Decoded GS `CLAMP_1` texture address wrap/clamp register (`0x08`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Clamp1State {
    /// Horizontal wrap mode: `0=REPEAT, 1=CLAMP, 2=REGION_CLAMP, 3=REGION_REPEAT`.
    pub wms: u8,
    /// Vertical wrap mode: `0=REPEAT, 1=CLAMP, 2=REGION_CLAMP, 3=REGION_REPEAT`.
    pub wmt: u8,
    pub minu: u32,
    pub maxu: u32,
    pub minv: u32,
    pub maxv: u32,
}

impl Clamp1State {
    #[inline]
    pub const fn decode(val: u64) -> Self {
        Self {
            wms: (val & 0x3) as u8,
            wmt: ((val >> 2) & 0x3) as u8,
            minu: ((val >> 4) & 0x3FF) as u32,
            maxu: ((val >> 14) & 0x3FF) as u32,
            minv: ((val >> 24) & 0x3FF) as u32,
            maxv: ((val >> 34) & 0x3FF) as u32,
        }
    }

    #[inline]
    pub fn wrap_u(self, coord: i32, width: u32) -> u32 {
        Self::wrap_axis(coord, width, self.wms, self.minu, self.maxu)
    }

    #[inline]
    pub fn wrap_v(self, coord: i32, height: u32) -> u32 {
        Self::wrap_axis(coord, height, self.wmt, self.minv, self.maxv)
    }

    #[inline(always)]
    fn wrap_axis(coord: i32, size: u32, mode: u8, min_c: u32, max_c: u32) -> u32 {
        let s = size.max(1);
        match mode {
            0 => {
                // REPEAT: PS2 GS texture dimensions are always powers of two -> O(1) bitmask!
                if s.is_power_of_two() {
                    (coord as u32) & (s - 1)
                } else {
                    coord.rem_euclid(s as i32) as u32
                }
            }
            1 => coord.clamp(0, s as i32 - 1) as u32, // CLAMP
            2 => {
                // REGION_CLAMP (safely bounded to texture dimension)
                let hi = (max_c as i32).min(s as i32 - 1);
                let lo = (min_c as i32).min(hi);
                coord.clamp(lo, hi) as u32
            }
            _ => {
                // REGION_REPEAT: (coord & min_c) | max_c
                let v = ((coord as u32) & min_c) | max_c;
                if s.is_power_of_two() {
                    v & (s - 1)
                } else {
                    v % s
                }
            }
        }
    }
}

/// Decoded GS `TEST_1` pixel test register (`0x47`: alpha test + depth test).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Test1State {
    /// Alpha Test Enable (bit 0).
    pub ate: bool,
    /// Alpha Test Method (bits 1..=3): 0=NEVER, 1=ALWAYS, 2=LESS, 3=LEQUAL,
    /// 4=EQUAL, 5=GEQUAL, 6=GREATER, 7=NOTEQUAL.
    pub atst: u8,
    /// Alpha Reference value (bits 4..=11).
    pub aref: u8,
    /// Alpha Fail processing method (bits 12..=13): 0=KEEP, 1=FB_ONLY, 2=ZB_ONLY, 3=RGB_ONLY.
    pub afail: u8,
    /// Destination Alpha Test Enable (bit 14).
    pub date: bool,
    /// Destination Alpha Mode (bit 15).
    pub datm: bool,
    /// Depth Test Enable (bit 16).
    pub zte: bool,
    /// Depth Test Method (bits 17..=18): 0=NEVER, 1=ALWAYS, 2=GEQUAL, 3=GREATER.
    pub ztst: u8,
}

impl Test1State {
    #[inline]
    pub const fn encode(self) -> u64 {
        (self.ate as u64)
            | ((self.atst as u64 & 0x7) << 1)
            | ((self.aref as u64) << 4)
            | ((self.afail as u64 & 0x3) << 12)
            | ((self.date as u64) << 14)
            | ((self.datm as u64) << 15)
            | ((self.zte as u64) << 16)
            | ((self.ztst as u64 & 0x3) << 17)
    }

    #[inline]
    pub const fn decode(val: u64) -> Self {
        Self {
            ate: (val & 1) != 0,
            atst: ((val >> 1) & 0x7) as u8,
            aref: ((val >> 4) & 0xFF) as u8,
            afail: ((val >> 12) & 0x3) as u8,
            date: ((val >> 14) & 1) != 0,
            datm: ((val >> 15) & 1) != 0,
            zte: ((val >> 16) & 1) != 0,
            ztst: ((val >> 17) & 0x3) as u8,
        }
    }

    #[inline]
    pub const fn passes_alpha(self, alpha: u8) -> bool {
        if !self.ate {
            return true;
        }
        match self.atst {
            0 => false,              // NEVER
            1 => true,               // ALWAYS
            2 => alpha < self.aref,  // LESS
            3 => alpha <= self.aref, // LEQUAL
            4 => alpha == self.aref, // EQUAL
            5 => alpha >= self.aref, // GEQUAL
            6 => alpha > self.aref,  // GREATER
            _ => alpha != self.aref, // NOTEQUAL
        }
    }

    /// PS2 GS uses Reverse-Z: larger Z values are closer to the camera.
    #[inline]
    pub const fn passes_depth(self, src_z: u32, dst_z: u32) -> bool {
        if !self.zte {
            return true;
        }
        match self.ztst {
            0 => false,          // NEVER
            1 => true,           // ALWAYS
            2 => src_z >= dst_z, // GEQUAL
            _ => src_z > dst_z,  // GREATER
        }
    }
}

/// Decoded GS `ZBUF_1` depth buffer configuration (`0x4E`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZBuf1State {
    /// Base pointer in VRAM bytes (`zbp * 2048 * 4`).
    pub zbp_bytes: usize,
    /// Pixel storage format (`0=PSMZ32, 1=PSMZ24, 2=PSMZ16, 10=PSMZ16S`).
    pub psm: u8,
    /// Depth write mask (`true` = disable Z writes).
    pub zmsk: bool,
}

impl ZBuf1State {
    #[inline]
    pub const fn encode(self) -> u64 {
        let zbp = ((self.zbp_bytes / (2048 * 4)) as u64) & 0x1FF;
        zbp | (((self.psm & 0xF) as u64) << 24) | ((self.zmsk as u64) << 32)
    }

    #[inline]
    pub fn decode(val: u64) -> Self {
        let zbp = (val & 0x1FF) as usize;
        Self {
            zbp_bytes: (zbp * 2048 * 4).min(GS_VRAM_SIZE.saturating_sub(4)),
            psm: ((val >> 24) & 0xF) as u8,
            zmsk: ((val >> 32) & 1) != 0,
        }
    }
}

/// A GS vertex in integer screen coordinates plus 1/16th-pixel subpixel floats (after subtracting `XYOFFSET`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex {
    pub x: i32,
    pub y: i32,
    pub fx: f32,
    pub fy: f32,
    pub z: u32,
    pub rgba: [u8; 4],
    pub u: f32,
    pub v: f32,
    /// Homogeneous `Q` (`1/w`) for PS2 perspective-correct STQ interpolation (`1.0` in UV mode).
    pub q: f32,
    /// Per-vertex 8-bit fog coefficient (`255` = no fog, `0` = full `FOGCOL`).
    pub fog: u8,
}

impl Default for Vertex {
    #[inline]
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            fx: 0.0,
            fy: 0.0,
            z: 0,
            rgba: [0, 0, 0, 0],
            u: 0.0,
            v: 0.0,
            q: 1.0,
            fog: 0xFF,
        }
    }
}

/// Compact 32-byte hardware vertex for batched 3D GPU draw calls (`2` vertices per 64B cache line).
/// Stores perspective-weighted `(s, t, q)` directly so Core 0 avoids `1/q` divisions and Core 1
/// avoids `u*q` multiplications.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FastVert {
    pub fx: f32,
    pub fy: f32,
    pub z: u32,
    pub rgba: [u8; 4],
    pub s: f32,
    pub t: f32,
    pub q: f32,
    pub fog: u8,
    pub kick: u8,
    pub _pad: [u8; 2],
}

/// Captured GS draw call for reverse-engineering, frame debugging, and Vulkan GPU rendering.
#[derive(Debug, Clone, Copy)]
pub struct DrawCallRecord {
    pub index: u64,
    pub prim: PrimKind,
    pub gouraud: bool,
    pub textured: bool,
    pub alpha_blend: bool,
    pub fog_enable: bool,
    pub fog_col: [u8; 3],
    pub tex0: Tex0State,
    pub tex1: Tex1State,
    pub clamp_1: Clamp1State,
    pub alpha_1: Alpha1State,
    pub test_1: Test1State,
    pub zbuf_1: ZBuf1State,
    pub scissor: (i32, i32, i32, i32),
    pub fb_base_bytes: usize,
    pub fb_width: u32,
    pub fb_psm: u8,
    pub fb_mask: u32,
    pub tex_a: (u8, u8),
    pub tex_a_aem: bool,
    pub vram_gen: u64,
    /// A host upload replaced a render target before this texture was sampled.
    pub texture_uploaded: bool,
    /// Per-frame CLUT cache snapshot index (`u16::MAX` if no CLUT cache was loaded).
    pub clut_id: u16,
    /// Content hash of the active CLUT cache snapshot (`0` if `clut_id == u16::MAX`).
    pub clut_hash: u64,
    /// Per-frame decoded texture snapshot index when VRAM at `tex0.tbp0_bytes` was
    /// overwritten later in the same frame (`u16::MAX` = read live VRAM at present).
    pub tex_snap_id: u16,
    /// Monotonic GS state sequence stamped when captured (identical across consecutive draws
    /// sharing the exact same GS register state, enabling O(1) Vulkan batch state caching).
    pub state_seq: u32,
    pub vertex_count: u8,
    pub vertices: [Vertex; 3],
    pub pixels_written: u32,
    /// When `fast_vert_len > 0`, this single record represents a contiguous batched primitive
    /// stream in `GsState::presentable_fast_verts()[fast_vert_start..fast_vert_start + fast_vert_len]`.
    pub fast_vert_start: u32,
    pub fast_vert_len: u32,
}

/// GS privileged registers mapped at EE `0x1200_0000..0x1200_2000`.
#[derive(Debug, Clone, Default)]
pub struct GsPrivilegedRegs {
    pub pmode: u64,
    pub smode2: u64,
    pub dispfb1: u64,
    pub display1: u64,
    pub dispfb2: u64,
    pub display2: u64,
    pub extbuf: u64,
    pub extdata: u64,
    pub extwrite: u64,
    pub bgcolor: u64,
    pub csr: u64,
    pub imr: u64,
    pub busdir: u64,
    pub siglblid: u64,
}

/// Runtime GS telemetry counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct GsStats {
    pub gif_tags_processed: u64,
    pub qwords_received: u64,
    pub draw_calls: u64,
    pub pixels_rasterized: u64,
    pub vram_uploads: u64,
    pub frames_presented: u64,
}

/// Internal GIF streaming state machine.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GifStreamState {
    active_tag: Option<GifTag>,
    loops_remaining: u16,
    reg_index: u8,
}

#[inline(always)]
const fn tag_has_ad(tag: GifTag) -> bool {
    // Borrow-free SWAR test: bit 0 of nibble k in `z` is 1 iff nibble k of `tag.regs` == 0xE.
    let d = tag.regs ^ 0xEEEE_EEEE_EEEE_EEEE;
    let nz = (d | (d >> 1)) & 0x5555_5555_5555_5555;
    let nz = (nz | (nz >> 2)) & 0x1111_1111_1111_1111;
    let z = (!nz) & 0x1111_1111_1111_1111;
    let shift = (tag.nreg as u32) * 4;
    let mask = if shift >= 64 {
        u64::MAX
    } else {
        (1u64 << shift) - 1
    };
    (z & mask) != 0
}

/// GS Drawing Context 2 registers (selected when `PRIM.CTXT == 1`).
#[derive(Debug, Clone, Copy)]
struct GsContext2 {
    tex0: Tex0State,
    tex1: Tex1State,
    clamp: Clamp1State,
    alpha: Alpha1State,
    test: Test1State,
    zbuf: ZBuf1State,
    xy_offset: (i32, i32),
    scissor: (i32, i32, i32, i32),
    fb_base_bytes: usize,
    fb_width: u32,
    fb_psm: u8,
    fb_mask: u32,
}

impl Default for GsContext2 {
    fn default() -> Self {
        Self {
            tex0: Tex0State::default(),
            tex1: Tex1State::default(),
            clamp: Clamp1State::default(),
            alpha: Alpha1State::default(),
            test: Test1State::default(),
            zbuf: ZBuf1State::default(),
            xy_offset: (0, 0),
            scissor: (0, 0, 639, 511),
            fb_base_bytes: 0,
            fb_width: 640,
            fb_psm: 0,
            fb_mask: 0,
        }
    }
}

/// Deinterlacing strategy applied to GS interlaced output on progressive host monitors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeinterlaceMode {
    /// Automatically cancels the `+8` subpixel odd-field jitter in `SMODE2.INT=1, FFMD=1`
    /// (480i/576i FRAME mode) for zero vertical bounce.
    #[default]
    Auto,
    /// Raw unmodified PS2 `XYOFFSET` coordinates (useful to inspect native field jitter).
    Off,
    /// Applies subpixel bob deinterlacing for all interlaced modes (`INT=1`), including FIELD.
    Bob,
}

impl DeinterlaceMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::Bob => "Bob",
        }
    }
}

/// Software GS engine with 4 MiB linear VRAM and live draw-call inspector.
pub struct GsState {
    vram: Box<[u8]>,
    pub priv_regs: GsPrivilegedRegs,
    pub stats: GsStats,
    /// Last `SetGsCrt` video mode argument (`0x02` = NTSC, `0x03` = PAL, `0x50` = DTV480p).
    pub crt_mode: u8,
    /// Active host deinterlacing strategy for progressive displays.
    pub deinterlace_mode: DeinterlaceMode,
    /// Verified Most Wanted executable, derived from the mounted disc, never from snapshots.
    pub most_wanted: bool,
    pub(crate) restore_fields: u8,

    // Framebuffer geometry
    pub fb_base_bytes: usize,
    pub disp_base_bytes: Option<usize>,
    seen_disp_fbs: [Option<usize>; 2],
    /// When `true` (Vulkan hardware rasterizer active), skips CPU software pixel rasterization
    /// on primary display swap buffers while still rasterizing offscreen render-to-texture passes.
    pub skip_main_fb_sw_raster: bool,
    pub fb_width: u32,
    pub fb_height: u32,
    pub fb_psm: u8,
    pub fb_mask: u32,

    // Primitive & vertex state
    pub prim_raw: u16,
    pub prmode_raw: u16,
    pub prmodecont: bool,
    pub current_rgba: [u8; 4],
    pub current_uv: (f32, f32),
    pub current_st: (f32, f32),
    pub current_uv_px: (f32, f32),
    pub current_q: f32,
    pub tex0_1: Tex0State,
    pub tex1_1: Tex1State,
    pub clamp_1: Clamp1State,
    pub alpha_1: Alpha1State,
    pub test_1: Test1State,
    pub zbuf_1: ZBuf1State,
    pub xy_offset: (i32, i32),
    pub scissor: (i32, i32, i32, i32), // (x0, y0, x1, y1) inclusive
    pub fog_col: [u8; 3],
    pub current_fog: u8,
    pub tex_a: (u8, u8),
    pub tex_a_aem: bool,
    clut_cache: [[u8; 4]; 256],
    clut_loaded: bool,
    clut_cbp0: usize,
    clut_cbp1: usize,
    last_clut_sig: (usize, u8, u8, bool, u64),
    clut_snapshots: Vec<[[u8; 4]; 256]>,
    last_completed_cluts: Vec<[[u8; 4]; 256]>,
    current_clut_id: Option<(u16, u64)>,
    clut_dirty: bool,
    /// One bit per 256-byte VRAM block read by a live (unsnapshotted) textured draw in the active frame.
    tex_read_blocks: TexBlockBitmap,
    /// One bit per 256-byte VRAM block still unsnapshotted in `last_completed_frame` (until presented).
    last_tex_read_blocks: TexBlockBitmap,
    /// Mid-frame decoded RGBA texture snapshots saved right before `TRXDIR` overwrites VRAM.
    /// Mid-frame texture snapshots (`(content_hash, is_raw_vram, bytes)`) preserving textures
    /// before VRAM is overwritten later in the same frame. Storing raw swizzled VRAM bytes moves
    /// 100% of CPU RGBA decoding off Core 0 onto Core 1 (and skips decoding completely on GPU hit!).
    tex_snapshots: Vec<(u64, bool, Vec<u8>)>,
    last_completed_tex_snaps: Vec<(u64, bool, Vec<u8>)>,
    tex_snap_pool: Vec<Vec<u8>>,
    tex_snap_index: GsFxMap<TexSnapKey, u16>,
    last_tex_snap_index: GsFxMap<TexSnapKey, u16>,
    tex_snap_hash_index: GsFxMap<u64, u16>,
    last_tex_snap_hash_index: GsFxMap<u64, u16>,
    live_tex_runs: LiveTexRuns,
    last_live_tex_runs: LiveTexRuns,
    /// 2-way set-associative cache of 64-bit texture content hashes currently resident in Vulkan
    /// GPU VRAM (16,384 slots -> <0.2% collision rate at 2048 GPU textures).
    known_gpu_tex_hashes: Box<[[u64; 2]; 8192]>,
    /// Distinct framebuffer base addresses rendered to during the active frame (RTTs + main FBs),
    /// allowing `snapshot_overwritten_textures` to skip CPU decoding of live GPU RTTs.
    frame_written_fbs: [usize; 16],
    frame_written_fb_len: usize,
    last_written_fb: usize,
    /// Full-stride host uploads at GS framebuffer bases (8 KiB pages).
    /// Keep the pitch and PSM until a draw writes to that target again.
    uploaded_pages: [(u16, u8); GS_VRAM_SIZE / 8192],
    ctx2: GsContext2,
    zbuf_shadow: Vec<u32>,

    vertex_queue: [Vertex; 3],
    vertex_len: usize,

    // Host-to-local & Local-to-local transfer state (BITBLTBUF / TRXPOS / TRXREG / TRXDIR)
    src_base_bytes: usize,
    src_stride_px: u32,
    src_psm: u8,
    trx_src_x: u32,
    trx_src_y: u32,
    dst_base_bytes: usize,
    dst_stride_px: u32,
    dst_psm: u8,
    trx_dst_x: u32,
    trx_dst_y: u32,
    trx_w: u32,
    trx_h: u32,
    trx_cur_x: u32,
    trx_cur_y: u32,
    trx_active: bool,
    trx_rgb24_buf: [u8; 3],
    trx_rgb24_len: u8,

    gif_state: GifStreamState,
    draw_calls: Vec<DrawCallRecord>,
    last_completed_frame: Vec<DrawCallRecord>,
    fast_verts: Vec<FastVert>,
    last_completed_fast_verts: Vec<FastVert>,
    vram_gen: u64,
    /// Per-4 KiB VRAM page dirty generation (1024 × 4 KiB = 4 MiB) so MTGS shadow handoff
    /// copies only pages modified since the previous frame (~100 KiB instead of 4 MiB).
    vram_dirty_gen: Box<[u64; 1024]>,
    state_seq: u32,
    pub frame_capture_gen: u64,
    pub frame_fb_blits: u32,
    pub last_frame_fb_blits: u32,
    pub prof_enabled: bool,
    pub prof_tex_snap_ns: u64,
    pub prof_tex_snaps: u64,
    mtgs: Option<Box<dyn crate::mtgs::GsCommandSink>>,
}

impl Default for GsState {
    fn default() -> Self {
        Self::new()
    }
}

impl GsState {
    /// Most Wanted uses both display buffers as feedback. A hardware PS2S
    /// snapshot contains VRAM but neither resident render target. Let the
    /// live renderer repopulate the pair before presenting the first field.
    pub fn prepare_live_restore(&mut self) -> bool {
        if self.most_wanted {
            // Draws captured before a load or device switch can refer to
            // hash-only snapshots that lived on the previous Vulkan device.
            self.clear_frame_capture();
        }
        self.restore_fields = if self.most_wanted { 2 } else { 0 };
        self.restore_fields != 0
    }

    /// Creates a fresh GS instance with zeroed 4 MiB VRAM and a 320×224 default display.
    pub fn new() -> Self {
        Self {
            vram: vec![0u8; GS_VRAM_SIZE].into_boxed_slice(),
            priv_regs: GsPrivilegedRegs::default(),
            stats: GsStats::default(),
            crt_mode: 0,
            deinterlace_mode: DeinterlaceMode::Auto,
            most_wanted: false,
            restore_fields: 0,
            fb_base_bytes: 0,
            disp_base_bytes: None,
            seen_disp_fbs: [None, None],
            skip_main_fb_sw_raster: false,
            fb_width: 320,
            fb_height: 224,
            fb_psm: 0,
            fb_mask: 0,
            prim_raw: 0,
            prmode_raw: 0,
            prmodecont: true,
            current_rgba: [0xFF, 0xFF, 0xFF, 0x80],
            current_uv: (0.0, 0.0),
            current_st: (0.0, 0.0),
            current_uv_px: (0.0, 0.0),
            current_q: 1.0,
            tex0_1: Tex0State::default(),
            tex1_1: Tex1State::default(),
            clamp_1: Clamp1State::default(),
            alpha_1: Alpha1State::default(),
            test_1: Test1State::default(),
            zbuf_1: ZBuf1State::default(),
            xy_offset: (0, 0),
            scissor: (0, 0, 319, 223),
            fog_col: [0, 0, 0],
            current_fog: 0xFF,
            tex_a: (0x00, 0x80),
            tex_a_aem: false,
            clut_cache: [[0, 0, 0, 0x80]; 256],
            clut_loaded: false,
            clut_cbp0: usize::MAX,
            clut_cbp1: usize::MAX,
            last_clut_sig: (usize::MAX, 0, 0, false, u64::MAX),
            clut_snapshots: Vec::new(),
            last_completed_cluts: Vec::new(),
            current_clut_id: None,
            clut_dirty: false,
            tex_read_blocks: [0; TEX_BITMAP_WORDS],
            last_tex_read_blocks: [0; TEX_BITMAP_WORDS],
            tex_snapshots: Vec::new(),
            last_completed_tex_snaps: Vec::new(),
            tex_snap_pool: Vec::new(),
            tex_snap_index: GsFxMap::default(),
            last_tex_snap_index: GsFxMap::default(),
            tex_snap_hash_index: GsFxMap::default(),
            last_tex_snap_hash_index: GsFxMap::default(),
            live_tex_runs: LiveTexRuns::default(),
            last_live_tex_runs: LiveTexRuns::default(),
            known_gpu_tex_hashes: vec![[0u64; 2]; 8192]
                .into_boxed_slice()
                .try_into()
                .expect("known_gpu_tex_hashes exact size"),
            frame_written_fbs: [usize::MAX; 16],
            frame_written_fb_len: 0,
            last_written_fb: usize::MAX,
            uploaded_pages: [(0, 0); GS_VRAM_SIZE / 8192],
            ctx2: GsContext2::default(),
            zbuf_shadow: Vec::new(),
            vertex_queue: [Vertex::default(); 3],
            vertex_len: 0,
            src_base_bytes: 0,
            src_stride_px: 320,
            src_psm: 0,
            trx_src_x: 0,
            trx_src_y: 0,
            dst_base_bytes: 0,
            dst_stride_px: 320,
            dst_psm: 0,
            trx_dst_x: 0,
            trx_dst_y: 0,
            trx_w: 0,
            trx_h: 0,
            trx_cur_x: 0,
            trx_cur_y: 0,
            trx_active: false,
            trx_rgb24_buf: [0; 3],
            trx_rgb24_len: 0,
            gif_state: GifStreamState::default(),
            draw_calls: Vec::with_capacity(4096),
            last_completed_frame: Vec::new(),
            fast_verts: Vec::with_capacity(4096),
            last_completed_fast_verts: Vec::new(),
            vram_gen: 0,
            vram_dirty_gen: vec![0u64; 1024]
                .into_boxed_slice()
                .try_into()
                .expect("vram_dirty_gen exact size"),
            state_seq: 1,
            frame_capture_gen: 0,
            frame_fb_blits: 0,
            last_frame_fb_blits: 0,
            prof_enabled: false,
            prof_tex_snap_ns: 0,
            prof_tex_snaps: 0,
            mtgs: None,
        }
    }

    /// Creates a lightweight zero-VRAM shadow `GsState` mirroring `self`'s privileged
    /// registers and GIF stream state (for chaining `EE → MTVU → MTGS`).
    pub fn new_shadow_from(&self) -> Self {
        self.build_mtgs_placeholder(None)
    }

    /// Attaches a `GsCommandSink` to an already-constructed shadow `GsState`.
    pub fn set_sink(&mut self, sink: Box<dyn crate::mtgs::GsCommandSink>) {
        self.mtgs = Some(sink);
    }

    /// Replaces `self` with a lightweight EE-side shadow `GsState` backed by `sink`
    /// and returns the authoritative `GsState` (with its 4 MiB VRAM, zero clone).
    pub fn attach_sink(
        &mut self,
        sink: Box<dyn crate::mtgs::GsCommandSink>,
    ) -> Result<Box<GsState>, String> {
        if self.mtgs.is_some() {
            return Err("GS command sink already attached".to_string());
        }
        let placeholder = self.build_mtgs_placeholder(Some(sink));
        Ok(Box::new(std::mem::replace(self, placeholder)))
    }

    /// Detaches and returns the active `GsCommandSink` so the caller can shut it down
    /// and restore the authoritative `GsState` back into `self`.
    pub fn detach_sink(&mut self) -> Result<Box<dyn crate::mtgs::GsCommandSink>, String> {
        self.mtgs
            .take()
            .ok_or_else(|| "GS command sink is not attached".to_string())
    }

    #[inline]
    pub fn is_mtvu_active(&self) -> bool {
        self.mtgs.as_deref().is_some_and(|m| m.is_mtvu())
    }

    #[inline]
    pub fn mtvu_push_vif1_slice(&mut self, bytes: &[u8]) {
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.push_vif1_slice(bytes);
        }
    }

    #[inline]
    pub fn mtvu_push_vif1_word(&mut self, word: u32) {
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.push_vif1_word(word);
        }
    }

    #[inline]
    pub fn mtvu_push_vif1_write32(&mut self, offset: usize, val: u32) {
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.push_vif1_write32(offset, val);
        }
    }

    /// Scans Path 2 (`VIF1 DIRECT`) GIF qwords on EE solely to mirror `SIGNAL`/`FINISH`/`LABEL`
    /// without re-queuing them into the command sink (they travel inside the VIF1 stream).
    pub fn shadow_scan_direct_gif(&mut self, bytes: &[u8]) {
        let mut off = 0usize;
        let len = bytes.len() & !15;
        while off < len {
            let (consumed, _) = self.shadow_scan_gif_slice_is_eop(&bytes[off..len]);
            if consumed == 0 {
                break;
            }
            off += (consumed as usize) * 16;
        }
    }

    fn build_mtgs_placeholder(&self, sink: Option<Box<dyn crate::mtgs::GsCommandSink>>) -> Self {
        Self {
            vram: Vec::new().into_boxed_slice(),
            priv_regs: self.priv_regs.clone(),
            stats: self.stats,
            crt_mode: self.crt_mode,
            deinterlace_mode: self.deinterlace_mode,
            most_wanted: self.most_wanted,
            restore_fields: self.restore_fields,
            fb_base_bytes: self.fb_base_bytes,
            disp_base_bytes: self.disp_base_bytes,
            seen_disp_fbs: self.seen_disp_fbs,
            skip_main_fb_sw_raster: self.skip_main_fb_sw_raster,
            fb_width: self.fb_width,
            fb_height: self.fb_height,
            fb_psm: self.fb_psm,
            fb_mask: self.fb_mask,
            prim_raw: self.prim_raw,
            prmode_raw: self.prmode_raw,
            prmodecont: self.prmodecont,
            current_rgba: self.current_rgba,
            current_uv: self.current_uv,
            current_st: self.current_st,
            current_uv_px: self.current_uv_px,
            current_q: self.current_q,
            tex0_1: self.tex0_1,
            tex1_1: self.tex1_1,
            clamp_1: self.clamp_1,
            alpha_1: self.alpha_1,
            test_1: self.test_1,
            zbuf_1: self.zbuf_1,
            xy_offset: self.xy_offset,
            scissor: self.scissor,
            fog_col: self.fog_col,
            current_fog: self.current_fog,
            tex_a: self.tex_a,
            tex_a_aem: self.tex_a_aem,
            clut_cache: [[0; 4]; 256],
            clut_loaded: false,
            clut_cbp0: 0,
            clut_cbp1: 0,
            last_clut_sig: (0, 0, 0, false, 0),
            clut_snapshots: Vec::new(),
            last_completed_cluts: Vec::new(),
            current_clut_id: None,
            clut_dirty: false,
            tex_read_blocks: [0u64; 256],
            last_tex_read_blocks: [0u64; 256],
            tex_snapshots: Vec::new(),
            last_completed_tex_snaps: Vec::new(),
            tex_snap_pool: Vec::new(),
            tex_snap_index: GsFxMap::default(),
            last_tex_snap_index: GsFxMap::default(),
            tex_snap_hash_index: GsFxMap::default(),
            last_tex_snap_hash_index: GsFxMap::default(),
            live_tex_runs: LiveTexRuns::default(),
            last_live_tex_runs: LiveTexRuns::default(),
            known_gpu_tex_hashes: vec![[0u64; 2]; 8192]
                .into_boxed_slice()
                .try_into()
                .expect("known_gpu_tex_hashes exact size"),
            frame_written_fbs: [usize::MAX; 16],
            frame_written_fb_len: 0,
            last_written_fb: usize::MAX,
            uploaded_pages: [(0, 0); GS_VRAM_SIZE / 8192],
            ctx2: self.ctx2,
            zbuf_shadow: Vec::new(),
            vertex_queue: [Vertex::default(); 3],
            vertex_len: 0,
            src_base_bytes: 0,
            src_stride_px: 320,
            src_psm: 0,
            trx_src_x: 0,
            trx_src_y: 0,
            dst_base_bytes: 0,
            dst_stride_px: 320,
            dst_psm: 0,
            trx_dst_x: 0,
            trx_dst_y: 0,
            trx_w: 0,
            trx_h: 0,
            trx_cur_x: 0,
            trx_cur_y: 0,
            trx_active: false,
            trx_rgb24_buf: [0; 3],
            trx_rgb24_len: 0,
            gif_state: self.gif_state,
            draw_calls: Vec::new(),
            last_completed_frame: Vec::new(),
            fast_verts: Vec::new(),
            last_completed_fast_verts: Vec::new(),
            vram_gen: self.vram_gen,
            vram_dirty_gen: vec![0u64; 1024]
                .into_boxed_slice()
                .try_into()
                .expect("vram_dirty_gen exact size"),
            state_seq: self.state_seq,
            frame_capture_gen: self.frame_capture_gen,
            frame_fb_blits: 0,
            last_frame_fb_blits: 0,
            prof_enabled: self.prof_enabled,
            prof_tex_snap_ns: self.prof_tex_snap_ns,
            prof_tex_snaps: self.prof_tex_snaps,
            mtgs: sink,
        }
    }

    /// Moves this authoritative `GsState` and `vk` onto a dedicated `ps2-mtgs-vk` thread
    /// and replaces `self` with a lightweight O(1)-GIFtag shadow producer.
    pub fn attach_mtgs(
        &mut self,
        vk: crate::vulkan_renderer::VulkanGsRenderer,
    ) -> Result<(), String> {
        if self.mtgs.is_some() {
            return Err("MTGS worker already attached".to_string());
        }
        let placeholder = self.build_mtgs_placeholder(None);
        let worker_gs = Box::new(std::mem::replace(self, placeholder));
        match crate::mtgs::MtgsProducer::spawn(worker_gs, vk) {
            Ok(producer) => {
                self.mtgs = Some(Box::new(producer));
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// Flushes and shuts down the MTGS worker thread, restoring the authoritative `GsState`
    /// back into `self` and returning `(VulkanGsRenderer, remaining_completed_frames)`.
    pub fn detach_mtgs(
        &mut self,
    ) -> Result<
        (
            crate::vulkan_renderer::VulkanGsRenderer,
            Vec<crate::mtgs::MtgsFrameDone>,
        ),
        String,
    > {
        let sink = self
            .mtgs
            .take()
            .ok_or_else(|| "MTGS worker is not attached".to_string())?;
        let producer = sink
            .into_any()
            .downcast::<crate::mtgs::MtgsProducer>()
            .map_err(|_| "attached sink is not a standalone MtgsProducer".to_string())?;
        let (worker_gs, vk, remaining) = producer.shutdown()?;
        *self = *worker_gs;
        Ok((vk, remaining))
    }

    #[inline]
    pub fn mtgs_request_next_vblank_readback(&mut self) {
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.request_next_vblank_readback();
        }
    }

    pub fn mtgs_pump_completions(
        &mut self,
        out: &mut Vec<crate::mtgs::MtgsFrameDone>,
    ) -> Result<(), String> {
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.pump_completions()?;
            m.drain_completed(out);
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn take_gif_stream_state(&mut self) -> GifStreamState {
        std::mem::take(&mut self.gif_state)
    }

    #[inline]
    pub(crate) fn restore_gif_stream_state(&mut self, state: GifStreamState) {
        self.gif_state = state;
    }

    #[inline]
    fn shadow_apply_ad_qword(&mut self, chunk: &[u8; 16]) {
        let addr = chunk[8];
        if (reg::SIGNAL..=reg::LABEL).contains(&addr) {
            let value = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            match addr {
                reg::SIGNAL => {
                    let id = value as u32;
                    let mask = (value >> 32) as u32;
                    let cur = self.priv_regs.siglblid as u32;
                    let next = (cur & !mask) | (id & mask);
                    self.priv_regs.siglblid =
                        (self.priv_regs.siglblid & 0xFFFF_FFFF_0000_0000) | (next as u64);
                    self.priv_regs.csr |= 1 << 0;
                }
                reg::FINISH => {
                    self.priv_regs.csr |= 1 << 1;
                }
                reg::LABEL => {
                    let id = value as u32;
                    let mask = (value >> 32) as u32;
                    let cur = (self.priv_regs.siglblid >> 32) as u32;
                    let next = (cur & !mask) | (id & mask);
                    self.priv_regs.siglblid =
                        (self.priv_regs.siglblid & 0xFFFF_FFFF) | ((next as u64) << 32);
                }
                _ => {}
            }
        }
    }

    /// Ultra-lightweight O(1)-per-GIFtag EE shadow scanner for MTGS mode.
    fn shadow_scan_gif_slice_is_eop(&mut self, bytes: &[u8]) -> (u32, bool) {
        let chunks = bytes.as_chunks::<16>().0;
        let total = chunks.len();
        let mut idx = 0usize;
        while idx < total {
            if let Some(tag) = self.gif_state.active_tag {
                match tag.format {
                    GifFormat::Image | GifFormat::Disable => {
                        let rem = self.gif_state.loops_remaining as usize;
                        let take = rem.min(total - idx);
                        idx += take;
                        self.gif_state.loops_remaining -= take as u16;
                        if self.gif_state.loops_remaining == 0 {
                            self.gif_state.active_tag = None;
                            if tag.eop {
                                return (idx as u32, true);
                            }
                        }
                    }
                    GifFormat::RegList => {
                        let nreg = (tag.nreg as usize).max(1);
                        let rem_regs = (self.gif_state.loops_remaining as usize) * nreg
                            - (self.gif_state.reg_index as usize);
                        let rem_qw = rem_regs.div_ceil(2);
                        let take = rem_qw.min(total - idx);
                        idx += take;
                        if take == rem_qw {
                            self.gif_state.active_tag = None;
                            self.gif_state.loops_remaining = 0;
                            self.gif_state.reg_index = 0;
                            if tag.eop {
                                return (idx as u32, true);
                            }
                        } else {
                            let adv = (self.gif_state.reg_index as usize) + take * 2;
                            self.gif_state.loops_remaining -= (adv / nreg) as u16;
                            self.gif_state.reg_index = (adv % nreg) as u8;
                        }
                    }
                    GifFormat::Packed => {
                        let nreg = (tag.nreg as usize).max(1);
                        if !tag_has_ad(tag) {
                            let rem_qw = (self.gif_state.loops_remaining as usize) * nreg
                                - (self.gif_state.reg_index as usize);
                            let take = rem_qw.min(total - idx);
                            idx += take;
                            if take == rem_qw {
                                self.gif_state.active_tag = None;
                                self.gif_state.loops_remaining = 0;
                                self.gif_state.reg_index = 0;
                                if tag.eop {
                                    return (idx as u32, true);
                                }
                            } else {
                                let adv = (self.gif_state.reg_index as usize) + take;
                                self.gif_state.loops_remaining -= (adv / nreg) as u16;
                                self.gif_state.reg_index = (adv % nreg) as u8;
                            }
                        } else if nreg == 1 {
                            let take = (self.gif_state.loops_remaining as usize).min(total - idx);
                            for c in &chunks[idx..idx + take] {
                                self.shadow_apply_ad_qword(c);
                            }
                            idx += take;
                            self.gif_state.loops_remaining -= take as u16;
                            if self.gif_state.loops_remaining == 0 {
                                self.gif_state.active_tag = None;
                                if tag.eop {
                                    return (idx as u32, true);
                                }
                            }
                        } else {
                            let desc = tag.reg_at(self.gif_state.reg_index);
                            if desc == 0xE {
                                self.shadow_apply_ad_qword(&chunks[idx]);
                            }
                            idx += 1;
                            self.gif_state.reg_index += 1;
                            if self.gif_state.reg_index >= tag.nreg {
                                self.gif_state.reg_index = 0;
                                self.gif_state.loops_remaining -= 1;
                                if self.gif_state.loops_remaining == 0 {
                                    self.gif_state.active_tag = None;
                                    if tag.eop {
                                        return (idx as u32, true);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                let tag = GifTag::decode(u128::from_le_bytes(chunks[idx]));
                idx += 1;
                if tag.nloop == 0 {
                    if tag.eop {
                        return (idx as u32, true);
                    }
                } else {
                    self.gif_state = GifStreamState {
                        active_tag: Some(tag),
                        loops_remaining: tag.nloop,
                        reg_index: 0,
                    };
                }
            }
        }
        (idx as u32, false)
    }

    /// Streams one VU1 Path 1 (`XGKICK`) GIF packet (`tag_raw` + `s1` + optional wrap `s2`).
    #[inline]
    pub fn push_gif_path1_packet(&mut self, tag_raw: u128, tag: GifTag, s1: &[u8], s2: &[u8]) {
        if self.mtgs.is_some() {
            if tag.format == GifFormat::Packed && tag_has_ad(tag) {
                let nreg = (tag.nreg as usize).max(1);
                if nreg == 1 {
                    for c in s1.as_chunks::<16>().0 {
                        self.shadow_apply_ad_qword(c);
                    }
                    for c in s2.as_chunks::<16>().0 {
                        self.shadow_apply_ad_qword(c);
                    }
                } else {
                    let mut ri = 0u8;
                    for c in s1.as_chunks::<16>().0.iter().chain(s2.as_chunks::<16>().0) {
                        if tag.reg_at(ri) == 0xE {
                            self.shadow_apply_ad_qword(c);
                        }
                        ri += 1;
                        if ri >= tag.nreg {
                            ri = 0;
                        }
                    }
                }
            }
            if let Some(m) = self.mtgs.as_deref_mut() {
                m.push_path1_packet(tag_raw, s1, s2);
            }
            return;
        }
        self.push_gif_tag(tag);
        if !s1.is_empty() {
            self.push_gif_qwords_slice(s1);
        }
        if !s2.is_empty() {
            self.push_gif_qwords_slice(s2);
        }
    }

    /// Resets VRAM, registers, stats, and captured draw calls.
    pub fn reset(&mut self) {
        self.restore_fields = 0;
        self.vram.fill(0);
        self.priv_regs = GsPrivilegedRegs::default();
        self.stats = GsStats::default();
        self.crt_mode = 0;
        self.fb_base_bytes = 0;
        self.disp_base_bytes = None;
        self.seen_disp_fbs = [None, None];
        self.fb_width = 320;
        self.fb_height = 224;
        self.fb_psm = 0;
        self.fb_mask = 0;
        self.prim_raw = 0;
        self.prmode_raw = 0;
        self.prmodecont = true;
        self.current_rgba = [0xFF, 0xFF, 0xFF, 0x80];
        self.current_uv = (0.0, 0.0);
        self.current_st = (0.0, 0.0);
        self.current_uv_px = (0.0, 0.0);
        self.current_q = 1.0;
        self.src_psm = 0;
        self.dst_psm = 0;
        self.tex0_1 = Tex0State::default();
        self.tex1_1 = Tex1State::default();
        self.clamp_1 = Clamp1State::default();
        self.alpha_1 = Alpha1State::default();
        self.test_1 = Test1State::default();
        self.zbuf_1 = ZBuf1State::default();
        self.xy_offset = (0, 0);
        self.scissor = (0, 0, 319, 223);
        self.fog_col = [0, 0, 0];
        self.current_fog = 0xFF;
        self.tex_a = (0x00, 0x80);
        self.tex_a_aem = false;
        self.clut_cache = [[0, 0, 0, 0x80]; 256];
        self.clut_loaded = false;
        self.clut_cbp0 = usize::MAX;
        self.clut_cbp1 = usize::MAX;
        self.last_clut_sig = (usize::MAX, 0, 0, false, u64::MAX);
        self.clut_snapshots.clear();
        self.last_completed_cluts.clear();
        self.current_clut_id = None;
        self.clut_dirty = false;
        self.tex_read_blocks.fill(0);
        self.last_tex_read_blocks.fill(0);
        self.tex_snapshots.clear();
        self.last_completed_tex_snaps.clear();
        self.tex_snap_pool.clear();
        self.tex_snap_index.clear();
        self.last_tex_snap_index.clear();
        self.tex_snap_hash_index.clear();
        self.last_tex_snap_hash_index.clear();
        self.live_tex_runs.clear();
        self.last_live_tex_runs.clear();
        self.known_gpu_tex_hashes.fill([0u64; 2]);
        self.frame_written_fbs = [usize::MAX; 16];
        self.uploaded_pages.fill((0, 0));
        self.frame_written_fb_len = 0;
        self.last_written_fb = usize::MAX;
        self.ctx2 = GsContext2::default();
        self.zbuf_shadow.clear();
        self.vertex_len = 0;
        self.trx_active = false;
        self.trx_rgb24_len = 0;
        self.gif_state = GifStreamState::default();
        self.draw_calls.clear();
        self.last_completed_frame.clear();
        self.fast_verts.clear();
        self.last_completed_fast_verts.clear();
        self.vram_gen = 0;
        self.vram_dirty_gen.fill(0);
        self.state_seq = 1;
        self.frame_capture_gen = 0;
        self.frame_fb_blits = 0;
        self.last_frame_fb_blits = 0;
    }

    /// Direct read-only access to the 4 MiB GS VRAM for memory viewers and dumps.
    #[inline]
    pub fn vram(&self) -> &[u8] {
        &self.vram
    }

    /// Direct mutable access to the 4 MiB GS VRAM for texture/CLUT setup and tooling.
    #[inline]
    pub fn vram_mut(&mut self) -> &mut [u8] {
        self.vram_gen = self.vram_gen.wrapping_add(1);
        &mut self.vram
    }

    /// Context-2 `XYOFFSET_2` register in 12.4 fixed-point subpixels.
    #[inline]
    pub const fn xy_offset_2(&self) -> (i32, i32) {
        self.ctx2.xy_offset
    }

    /// Returns `true` when `CSR.FIELD` (bit 13) indicates the odd interlaced field.
    #[inline]
    pub const fn field_odd(&self) -> bool {
        ((self.priv_regs.csr >> 13) & 1) != 0
    }

    /// Detects a human-readable PS2 video mode string from `SMODE2`, `DISPLAY1/2`, and `SetGsCrt`.
    pub fn video_mode_label(&self) -> &'static str {
        let interlaced = (self.priv_regs.smode2 & 1) != 0;
        let ffmd = ((self.priv_regs.smode2 >> 1) & 1) != 0;
        let disp = if self.priv_regs.display2 != 0 {
            self.priv_regs.display2
        } else {
            self.priv_regs.display1
        };
        let raw_dh = if disp != 0 {
            (((disp >> 44) & 0x7FF) as u32) + 1
        } else {
            self.fb_height
        };
        let is_pal = self.crt_mode == 0x03
            || raw_dh >= 500
            || self.fb_height == 256
            || self.fb_height == 512;
        if interlaced {
            match (is_pal, ffmd) {
                (true, true) => "576i FRAME",
                (true, false) => "576i FIELD",
                (false, true) => "480i FRAME",
                (false, false) => "480i FIELD",
            }
        } else if self.crt_mode == 0x50 || raw_dh >= 400 || self.fb_height >= 400 {
            "480p"
        } else if is_pal {
            "288p"
        } else {
            "240p"
        }
    }

    /// Decodes a swizzled GS VRAM texture described by `tex0` into linear RGBA8888 (`width * height * 4`).
    pub fn decode_texture_rgba(&self, tex0: &Tex0State) -> Vec<u8> {
        let mut out = Vec::new();
        self.decode_texture_rgba_into(tex0, &mut out);
        out
    }

    /// Decodes a swizzled GS VRAM texture described by `tex0` into `out` (`width * height * 4`,
    /// up to `1024×1024`), reusing `out`'s allocation and pre-decoding the CLUT palette once.
    pub fn decode_texture_rgba_into(&self, tex0: &Tex0State, out: &mut Vec<u8>) {
        self.decode_texture_rgba_into_with_clut(tex0, None, out);
    }

    /// Like `decode_texture_rgba_into`, but uses an explicit per-draw CLUT cache snapshot
    /// when provided so deferred GPU replay matches the exact CLUT active at draw time.
    pub fn decode_texture_rgba_into_with_clut(
        &self,
        tex0: &Tex0State,
        clut_snapshot: Option<&[[u8; 4]; 256]>,
        out: &mut Vec<u8>,
    ) {
        self.decode_texture_rgba_from_slice(
            &self.vram,
            tex0.tbp0_bytes >> 8,
            tex0,
            clut_snapshot,
            out,
        );
    }

    /// Decodes a texture from a raw swizzled VRAM snapshot slice rooted at `tex0.tbp0_bytes`
    /// (`tbp = 0`), offloading RGBA swizzle decoding from Core 0 to the Core 1 MTGS worker!
    pub fn decode_texture_rgba_from_raw_vram(
        &self,
        tex0: &Tex0State,
        clut_snapshot: Option<&[[u8; 4]; 256]>,
        raw_vram: &[u8],
        out: &mut Vec<u8>,
    ) {
        self.decode_texture_rgba_from_slice(raw_vram, 0, tex0, clut_snapshot, out);
    }

    fn decode_texture_rgba_from_slice(
        &self,
        vram: &[u8],
        tbp: usize,
        tex0: &Tex0State,
        clut_snapshot: Option<&[[u8; 4]; 256]>,
        out: &mut Vec<u8>,
    ) {
        let w = tex0.width.clamp(1, MAX_TEX_DIM) as usize;
        let h = tex0.height.clamp(1, MAX_TEX_DIM) as usize;
        let total = w * h * 4;
        out.resize(total, 0xFF);

        let tbw = (tex0.tbw_px >> 6).max(1) as usize;

        let norm_alpha = |a: u8| -> u8 { ((a as u16) << 1).min(255) as u8 };

        // Pre-decode paletted CLUT once per texture so multi-texture frames decode each
        // texture with its own VRAM/cached CLUT (and avoid per-texel CLUT swizzle lookups).
        if matches!(tex0.psm, 0x13 | 0x14 | 0x1B | 0x24 | 0x2C) {
            let is_i4 = matches!(tex0.psm, 0x14 | 0x24 | 0x2C);
            let mut palette = [[0u8; 4]; 256];
            let entries = if is_i4 { 16 } else { 256 };
            let csa_off = ((tex0.csa as usize) & 0xF) * 16;
            let cached_pal = clut_snapshot.or(if tex0.cld == 0 && self.clut_loaded {
                Some(&self.clut_cache)
            } else {
                None
            });
            for (i, slot) in palette.iter_mut().take(entries).enumerate() {
                let mut rgba = if let Some(pal) = cached_pal {
                    let c_idx = if is_i4 { (csa_off + i) & 255 } else { i };
                    pal[c_idx]
                } else {
                    self.decode_clut_vram_entry(tex0, i, is_i4)
                };
                rgba[3] = norm_alpha(rgba[3]);
                *slot = rgba;
            }
            match tex0.psm {
                0x13 => {
                    for y in 0..h {
                        let row_dst = y * w * 4;
                        let row = Psmt8Row::new(tbp, tbw, y);
                        let col_row = row.col_row();
                        let dst_row = &mut out[row_dst..row_dst + w * 4];
                        let mut x = 0usize;
                        while x + 16 <= w {
                            let base = row.block_base(x);
                            let blk: &[u8; 256] = vram[base..base + 256]
                                .try_into()
                                .expect("256-byte VRAM block");
                            let d: &mut [u8; 64] = (&mut dst_row[x * 4..(x + 16) * 4])
                                .try_into()
                                .expect("64-byte RGBA row block");
                            crate::asm_kernels::decode_psmt8_block(d, blk, y, col_row, &palette);
                            x += 16;
                        }
                        while x < w {
                            let idx = vram[row.offset(x)] as usize;
                            dst_row[x * 4..x * 4 + 4].copy_from_slice(&palette[idx]);
                            x += 1;
                        }
                    }
                }
                0x14 => {
                    for y in 0..h {
                        let row_dst = y * w * 4;
                        let row = Psmt4Row::new(tbp, tbw, y);
                        let col_row = row.col_row();
                        let dst_row = &mut out[row_dst..row_dst + w * 4];
                        let mut x = 0usize;
                        while x + 32 <= w {
                            let base = row.block_base(x);
                            let blk: &[u8; 256] = vram[base..base + 256]
                                .try_into()
                                .expect("256-byte VRAM block");
                            let d: &mut [u8; 128] = (&mut dst_row[x * 4..(x + 32) * 4])
                                .try_into()
                                .expect("128-byte RGBA row block");
                            crate::asm_kernels::decode_psmt4_block(d, blk, y, col_row, &palette);
                            x += 32;
                        }
                        while x < w {
                            let (off, hi) = row.offset(x);
                            let byte = vram[off];
                            let idx = (if hi { byte >> 4 } else { byte & 0x0F }) as usize;
                            dst_row[x * 4..x * 4 + 4].copy_from_slice(&palette[idx]);
                            x += 1;
                        }
                    }
                }
                0x1B => {
                    for y in 0..h {
                        let row_dst = y * w * 4;
                        let row = Psmct32Row::new(tbp, tbw, y);
                        let col_row = row.col_row();
                        let dst_row = &mut out[row_dst..row_dst + w * 4];
                        let mut x = 0usize;
                        while x + 8 <= w {
                            let base = row.block_base(x);
                            let blk = &vram[base..base + 256];
                            let d = &mut dst_row[x * 4..(x + 8) * 4];
                            for i in 0..8 {
                                let idx = blk[((col_row[i] as usize) << 2) + 3] as usize;
                                d[i * 4..i * 4 + 4].copy_from_slice(&palette[idx]);
                            }
                            x += 8;
                        }
                        while x < w {
                            let idx = vram[row.offset(x) + 3] as usize;
                            dst_row[x * 4..x * 4 + 4].copy_from_slice(&palette[idx]);
                            x += 1;
                        }
                    }
                }
                0x24 => {
                    for y in 0..h {
                        let row_dst = y * w * 4;
                        let row = Psmct32Row::new(tbp, tbw, y);
                        let dst_row = &mut out[row_dst..row_dst + w * 4];
                        for x in 0..w {
                            let idx = (vram[row.offset(x) + 3] & 0x0F) as usize;
                            dst_row[x * 4..x * 4 + 4].copy_from_slice(&palette[idx]);
                        }
                    }
                }
                _ => {
                    for y in 0..h {
                        let row_dst = y * w * 4;
                        let row = Psmct32Row::new(tbp, tbw, y);
                        let dst_row = &mut out[row_dst..row_dst + w * 4];
                        for x in 0..w {
                            let idx = (vram[row.offset(x) + 3] >> 4) as usize;
                            dst_row[x * 4..x * 4 + 4].copy_from_slice(&palette[idx]);
                        }
                    }
                }
            }
            return;
        }

        match tex0.psm {
            0x00 => {
                for y in 0..h {
                    let row_dst = y * w * 4;
                    let row = Psmct32Row::new(tbp, tbw, y);
                    let col_row = row.col_row();
                    let dst_row = &mut out[row_dst..row_dst + w * 4];
                    let mut x = 0usize;
                    while x + 8 <= w {
                        let base = row.block_base(x);
                        let blk = &vram[base..base + 256];
                        let d = &mut dst_row[x * 4..(x + 8) * 4];
                        for i in 0..8 {
                            let off = (col_row[i] as usize) << 2;
                            d[i * 4] = blk[off];
                            d[i * 4 + 1] = blk[off + 1];
                            d[i * 4 + 2] = blk[off + 2];
                            d[i * 4 + 3] = norm_alpha(blk[off + 3]);
                        }
                        x += 8;
                    }
                    while x < w {
                        let off = row.offset(x);
                        let dst = x * 4;
                        dst_row[dst] = vram[off];
                        dst_row[dst + 1] = vram[off + 1];
                        dst_row[dst + 2] = vram[off + 2];
                        dst_row[dst + 3] = norm_alpha(vram[off + 3]);
                        x += 1;
                    }
                }
            }
            0x01 => {
                let ta0 = norm_alpha(self.tex_a.0);
                let aem = self.tex_a_aem;
                for y in 0..h {
                    let row_dst = y * w * 4;
                    let row = Psmct32Row::new(tbp, tbw, y);
                    let dst_row = &mut out[row_dst..row_dst + w * 4];
                    for x in 0..w {
                        let off = row.offset(x);
                        let r = vram[off];
                        let g = vram[off + 1];
                        let b = vram[off + 2];
                        let dst = x * 4;
                        dst_row[dst] = r;
                        dst_row[dst + 1] = g;
                        dst_row[dst + 2] = b;
                        dst_row[dst + 3] = if !aem || (r | g | b) != 0 { ta0 } else { 0 };
                    }
                }
            }
            0x02 | 0x0A => {
                let is_16s = tex0.psm == 0x0A;
                let ta0 = norm_alpha(self.tex_a.0);
                let ta1 = norm_alpha(self.tex_a.1);
                let aem = self.tex_a_aem;
                let decode = |p: u16| {
                    let alpha = if p & 0x8000 != 0 {
                        ta1
                    } else if !aem || p & 0x7FFF != 0 {
                        ta0
                    } else {
                        0
                    };
                    [
                        ((p & 0x1F) as u8) << 3,
                        (((p >> 5) & 0x1F) as u8) << 3,
                        (((p >> 10) & 0x1F) as u8) << 3,
                        alpha,
                    ]
                };
                for y in 0..h {
                    let row_dst = y * w * 4;
                    let row = Psmct16Row::new(tbp, tbw, y, is_16s);
                    let dst_row = &mut out[row_dst..row_dst + w * 4];
                    let columns = row.col_row();
                    let mut x = 0;
                    while x + 16 <= w {
                        let base = row.block_base(x);
                        let block = vram[base..base + 256].as_chunks::<2>().0;
                        for (dst, &column) in dst_row[x * 4..(x + 16) * 4]
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(columns)
                        {
                            *dst = decode(u16::from_le_bytes(block[column as usize]));
                        }
                        x += 16;
                    }
                    while x < w {
                        let off = row.offset(x);
                        let pixel = u16::from_le_bytes([vram[off], vram[off + 1]]);
                        dst_row[x * 4..x * 4 + 4].copy_from_slice(&decode(pixel));
                        x += 1;
                    }
                }
            }
            _ => {
                for y in 0..h {
                    let row_dst = y * w * 4;
                    for x in 0..w {
                        let dst = row_dst + x * 4;
                        let mut rgba = self.read_texel_at(tex0, x, y);
                        rgba[3] = norm_alpha(rgba[3]);
                        out[dst..dst + 4].copy_from_slice(&rgba);
                    }
                }
            }
        }
    }

    /// Computes a fast 64-bit FNV-1a content hash for GPU texture-cache invalidation.
    pub fn texture_content_hash(&self, tex0: &Tex0State) -> u64 {
        self.texture_content_hash_with_clut(tex0, None)
    }

    /// Like `texture_content_hash`, hashing an explicit per-draw CLUT snapshot when present.
    /// Intentionally excludes volatile VRAM addresses (`tbp0_bytes`, `cbp_bytes`, `cld`) so
    /// dynamic GS texture-cache slot rotations with identical texels+palette hit GPU VRAM!
    pub fn texture_content_hash_with_clut(
        &self,
        tex0: &Tex0State,
        clut_snapshot: Option<&[[u8; 4]; 256]>,
    ) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        let tex_a_bits = if matches!(tex0.psm, 0x01 | 0x02 | 0x0A) {
            (self.tex_a.0 as u64) | ((self.tex_a.1 as u64) << 8) | (u64::from(self.tex_a_aem) << 16)
        } else {
            0
        };
        mix(
            &mut h,
            (tex0.psm as u64)
                | ((tex0.tbw_px as u64) << 8)
                | ((tex0.width as u64) << 24)
                | ((tex0.height as u64) << 40)
                | (tex_a_bits << 48),
        );

        let w = tex0.width.clamp(1, MAX_TEX_DIM) as usize;
        let h_px = tex0.height.clamp(1, MAX_TEX_DIM) as usize;
        let stride_w = tex0.tbw_px.max(w as u32) as usize;
        let tex_span = match tex0.psm {
            0x02 | 0x0A => stride_w * h_px * 2,
            0x13 => stride_w * h_px,
            0x14 => (stride_w / 2).max(1) * h_px,
            _ => stride_w * h_px * 4,
        };

        let start = tex0.tbp0_bytes.min(self.vram.len());
        let end = (start + tex_span).min(self.vram.len());
        let slice = &self.vram[start..end];
        let chunks = slice.as_chunks::<8>().0;
        // 4-lane unrolled multiplicative hash sampling up to 512 8-byte words across the full
        // texture height (breaks serial FNV-1a mul dependency chain -> ~15x faster hashing!).
        const MUL: u64 = 0x517c_c1b7_2722_0a95;
        let step = (chunks.len() / 512).max(1);
        let mut h0 = h;
        let mut h1 = h ^ 0x9e37_79b9_7f4a_7c15;
        let mut h2 = h ^ 0xbf58_476d_1ce4_e5b9;
        let mut h3 = h ^ 0x94d0_49bb_1331_11eb;
        let mut i = 0usize;
        let step4 = step * 4;
        while i + step * 3 < chunks.len() {
            h0 = (h0 ^ u64::from_le_bytes(chunks[i])).wrapping_mul(MUL);
            h1 = (h1 ^ u64::from_le_bytes(chunks[i + step])).wrapping_mul(MUL);
            h2 = (h2 ^ u64::from_le_bytes(chunks[i + step * 2])).wrapping_mul(MUL);
            h3 = (h3 ^ u64::from_le_bytes(chunks[i + step * 3])).wrapping_mul(MUL);
            i += step4;
        }
        while i < chunks.len() {
            h0 = (h0 ^ u64::from_le_bytes(chunks[i])).wrapping_mul(MUL);
            i += step;
        }
        if let Some(last) = chunks.last() {
            h3 = (h3 ^ u64::from_le_bytes(*last)).wrapping_mul(MUL);
        }
        h = (h0 ^ h1.rotate_left(17) ^ h2.rotate_left(33) ^ h3.rotate_left(49)).wrapping_mul(MUL);
        if matches!(tex0.psm, 0x13 | 0x14 | 0x1B | 0x24 | 0x2C) {
            let is_i4 = matches!(tex0.psm, 0x14 | 0x24 | 0x2C);
            let cached_pal = clut_snapshot.or(if tex0.cld == 0 && self.clut_loaded {
                Some(&self.clut_cache)
            } else {
                None
            });
            if let Some(pal) = cached_pal {
                let csa_off = ((tex0.csa as usize) & 0xF) * 16;
                let count = if is_i4 { 16 } else { 256 };
                for i in 0..count {
                    let idx = if is_i4 { (csa_off + i) & 255 } else { i };
                    mix(&mut h, u32::from_le_bytes(pal[idx]) as u64);
                }
            } else {
                mix(&mut h, (tex0.cpsm as u64) | ((tex0.csa as u64) << 8));
                let clut_len = if is_i4 { 256 } else { 1024 };
                let c_start = tex0.cbp_bytes.min(self.vram.len());
                let c_end = (c_start + clut_len).min(self.vram.len());
                for chunk in self.vram[c_start..c_end].as_chunks::<8>().0 {
                    mix(&mut h, u64::from_le_bytes(*chunk));
                }
            }
        }
        h
    }

    /// Draw calls captured during the current frame (or the just-completed VBlank frame
    /// immediately after `begin_vblank()`).
    #[inline]
    pub fn captured_draw_calls(&self) -> &[DrawCallRecord] {
        if !self.draw_calls.is_empty() {
            &self.draw_calls
        } else {
            &self.last_completed_frame
        }
    }

    /// Returns the most complete draw-call list ready for Vulkan presentation:
    /// prefers the last VBlank-completed frame for double-buffered BIOS/game scenes
    /// (avoiding mid-frame tearing), falling back to the active `draw_calls` for
    /// single-frame ELF scenes or direct GIF tests.
    #[inline]
    pub fn presentable_draw_calls(&self) -> &[DrawCallRecord] {
        if !self.last_completed_frame.is_empty() && self.disp_base_bytes.is_some() {
            &self.last_completed_frame
        } else if !self.draw_calls.is_empty() {
            &self.draw_calls
        } else {
            &self.last_completed_frame
        }
    }

    /// Contiguous compact vertex buffer matching [`Self::presentable_draw_calls`].
    #[inline]
    pub fn presentable_fast_verts(&self) -> &[FastVert] {
        if !self.last_completed_frame.is_empty() && self.disp_base_bytes.is_some() {
            &self.last_completed_fast_verts
        } else if !self.draw_calls.is_empty() {
            &self.fast_verts
        } else {
            &self.last_completed_fast_verts
        }
    }

    /// Number of direct Host->VRAM framebuffer BITBLTs in the presentable frame.
    #[inline]
    pub fn presentable_fb_blits(&self) -> u32 {
        if !self.last_completed_frame.is_empty() && self.disp_base_bytes.is_some() {
            self.last_frame_fb_blits
        } else {
            self.frame_fb_blits
        }
    }

    /// Returns the per-draw CLUT snapshot for `clut_id` matching `presentable_draw_calls()`.
    #[inline]
    pub fn presentable_clut(&self, clut_id: u16) -> Option<&[[u8; 4]; 256]> {
        if clut_id == u16::MAX {
            return None;
        }
        let pool = if !self.last_completed_frame.is_empty() && self.disp_base_bytes.is_some() {
            &self.last_completed_cluts
        } else if !self.draw_calls.is_empty() {
            &self.clut_snapshots
        } else {
            &self.last_completed_cluts
        };
        pool.get(clut_id as usize)
    }

    /// Returns the mid-frame texture snapshot `(content_hash, is_raw_vram, bytes)` if `tex_snap_id`
    /// was preserved before VRAM was overwritten later in the same frame.
    #[inline]
    pub fn presentable_tex_snapshot(&self, tex_snap_id: u16) -> Option<(u64, bool, &[u8])> {
        if tex_snap_id == u16::MAX {
            return None;
        }
        let pool = if !self.last_completed_frame.is_empty() && self.disp_base_bytes.is_some() {
            &self.last_completed_tex_snaps
        } else if !self.draw_calls.is_empty() {
            &self.tex_snapshots
        } else {
            &self.last_completed_tex_snaps
        };
        pool.get(tex_snap_id as usize)
            .map(|(h, is_raw, buf)| (*h, *is_raw, buf.as_slice()))
    }

    /// Signals an HBlank scanline boundary (sets `CSR.HSINT`, bit 2).
    pub fn begin_hblank(&mut self) {
        self.priv_regs.csr |= 1 << 2; // HSINT
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.push_hblank();
        }
    }

    /// Signals a VBlank frame boundary (sets `CSR.VSINT`, increments frame counter,
    /// and double-buffers captured draw calls cleanly into `last_completed_frame`).
    pub fn begin_vblank(&mut self) {
        self.priv_regs.csr |= 1 << 3; // VSINT
        self.priv_regs.csr ^= 1 << 13; // FIELD toggle
        self.stats.frames_presented += 1;
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.push_vblank();
            return;
        }
        if !self.draw_calls.is_empty() {
            self.frame_capture_gen = self.frame_capture_gen.wrapping_add(1);
            std::mem::swap(&mut self.last_completed_frame, &mut self.draw_calls);
            self.draw_calls.clear();
            std::mem::swap(&mut self.last_completed_fast_verts, &mut self.fast_verts);
            self.fast_verts.clear();
            std::mem::swap(&mut self.last_completed_cluts, &mut self.clut_snapshots);
            self.clut_snapshots.clear();
            self.current_clut_id = None;
            self.clut_dirty = self.clut_loaded;
            std::mem::swap(&mut self.last_completed_tex_snaps, &mut self.tex_snapshots);
            for (_, _, mut buf) in self.tex_snapshots.drain(..) {
                buf.clear();
                if self.tex_snap_pool.len() < 128 && buf.capacity() <= 65_536 {
                    self.tex_snap_pool.push(buf);
                }
            }
            std::mem::swap(&mut self.tex_snap_index, &mut self.last_tex_snap_index);
            self.tex_snap_index.clear();
            std::mem::swap(
                &mut self.tex_snap_hash_index,
                &mut self.last_tex_snap_hash_index,
            );
            self.tex_snap_hash_index.clear();
            std::mem::swap(&mut self.live_tex_runs, &mut self.last_live_tex_runs);
            self.live_tex_runs.clear();
            self.last_tex_read_blocks = self.tex_read_blocks;
            self.tex_read_blocks.fill(0);
            self.last_frame_fb_blits = self.frame_fb_blits;
            self.frame_fb_blits = 0;
            self.frame_written_fb_len = 0;
            self.last_written_fb = usize::MAX;
        }
    }

    /// Registers a texture content hash known to be resident in the GPU texture cache so
    /// mid-frame VRAM overwrites skip redundant CPU RGBA decoding.
    #[inline]
    pub fn register_gpu_tex_hash(&mut self, hash: u64) {
        if hash != 0 {
            let slot = ((hash ^ (hash >> 16) ^ (hash >> 32)) as usize) & 8191;
            let bucket = &mut self.known_gpu_tex_hashes[slot];
            if bucket[0] == hash || bucket[1] == hash {
                return;
            }
            if bucket[0] == 0 {
                bucket[0] = hash;
            } else {
                bucket[1] = bucket[0];
                bucket[0] = hash;
            }
        }
    }

    /// Clears the known GPU texture hash hint table (call after GPU cache eviction/reset).
    #[inline]
    pub fn clear_gpu_tex_hashes(&mut self) {
        self.known_gpu_tex_hashes.fill([0u64; 2]);
    }

    #[inline]
    fn is_gpu_tex_hash_resident(&self, hash: u64) -> bool {
        if hash == 0 {
            return false;
        }
        let slot = ((hash ^ (hash >> 16) ^ (hash >> 32)) as usize) & 8191;
        let bucket = self.known_gpu_tex_hashes[slot];
        bucket[0] == hash || bucket[1] == hash
    }

    #[inline]
    fn texture_uploaded(&self, tex: &Tex0State) -> bool {
        tex.tbp0_bytes.is_multiple_of(8192)
            && tex.tbw_px != 0
            && self.uploaded_pages.get(tex.tbp0_bytes / 8192) == Some(&(tex.tbw_px as u16, tex.psm))
    }

    #[inline]
    fn record_framebuffer_write(&mut self, base: usize, mask: u32) {
        if mask == u32::MAX || self.last_written_fb == base {
            return;
        }
        self.last_written_fb = base;
        if let Some(upload) = self.uploaded_pages.get_mut(base / 8192) {
            *upload = (0, 0);
        }
        if self.frame_written_fb_len < self.frame_written_fbs.len()
            && !self.frame_written_fbs[..self.frame_written_fb_len].contains(&base)
        {
            self.frame_written_fbs[self.frame_written_fb_len] = base;
            self.frame_written_fb_len += 1;
        }
    }

    #[inline]
    fn is_known_gpu_rtt_tex(&self, dc: &DrawCallRecord) -> bool {
        let tbp0_bytes = dc.tex0.tbp0_bytes;
        let psm = dc.tex0.psm;
        if dc.texture_uploaded {
            return false;
        }
        if !self.skip_main_fb_sw_raster || !matches!(psm, 0x00 | 0x01 | 0x02 | 0x0A) {
            return false;
        }
        self.seen_disp_fbs[0] == Some(tbp0_bytes)
            || self.seen_disp_fbs[1] == Some(tbp0_bytes)
            || self.frame_written_fbs[..self.frame_written_fb_len].contains(&tbp0_bytes)
    }

    /// Monotonic counter incremented on every VBlank that captured at least one new draw call.
    #[inline]
    pub const fn frame_capture_gen(&self) -> u64 {
        self.frame_capture_gen
    }

    /// Hands off the latest VBlank-completed frame into a recycled shadow `GsState` for
    /// 2-core Multi-Threaded GS (MTGS) Vulkan rendering.
    ///
    /// Returns `false` if no new frame has been drawn since `dst`'s last capture (e.g. duplicate
    /// VBlanks on 25/30 FPS titles), performing zero copies.
    pub fn take_completed_frame_into(&mut self, dst: &mut GsState) -> bool {
        if self.frame_capture_gen == dst.frame_capture_gen && !dst.last_completed_frame.is_empty() {
            return false;
        }
        if !self.last_completed_frame.is_empty() {
            std::mem::swap(
                &mut self.last_completed_frame,
                &mut dst.last_completed_frame,
            );
            std::mem::swap(
                &mut self.last_completed_fast_verts,
                &mut dst.last_completed_fast_verts,
            );
            std::mem::swap(
                &mut self.last_completed_cluts,
                &mut dst.last_completed_cluts,
            );
            std::mem::swap(
                &mut self.last_completed_tex_snaps,
                &mut dst.last_completed_tex_snaps,
            );
            self.last_completed_frame.clear();
            self.last_completed_fast_verts.clear();
            self.last_completed_cluts.clear();
            for (_, _, mut buf) in self.last_completed_tex_snaps.drain(..) {
                buf.clear();
                if self.tex_snap_pool.len() < 128 && buf.capacity() <= 65_536 {
                    self.tex_snap_pool.push(buf);
                }
            }
        } else if !self.draw_calls.is_empty() {
            dst.last_completed_frame.clear();
            dst.last_completed_frame.extend_from_slice(&self.draw_calls);
            dst.last_completed_fast_verts.clear();
            dst.last_completed_fast_verts
                .extend_from_slice(&self.fast_verts);
            dst.last_completed_cluts.clear();
            dst.last_completed_cluts
                .extend_from_slice(&self.clut_snapshots);
            dst.last_completed_tex_snaps.clear();
            for (h, raw, b) in &self.tex_snapshots {
                dst.last_completed_tex_snaps.push((*h, *raw, b.clone()));
            }
        } else {
            return false;
        }
        if dst.vram_gen == 0 {
            dst.vram.copy_from_slice(&self.vram);
            dst.vram_gen = self.vram_gen.max(1);
        } else if dst.vram_gen != self.vram_gen {
            let prev = dst.vram_gen;
            let mut page = 0usize;
            while page < 1024 {
                if self.vram_dirty_gen[page] > prev {
                    let start = page;
                    page += 1;
                    while page < 1024 && self.vram_dirty_gen[page] > prev {
                        page += 1;
                    }
                    let off0 = start << 12;
                    let off1 = page << 12;
                    dst.vram[off0..off1].copy_from_slice(&self.vram[off0..off1]);
                } else {
                    page += 1;
                }
            }
            dst.vram_gen = self.vram_gen;
        }
        dst.draw_calls.clear();
        dst.fast_verts.clear();
        dst.most_wanted = self.most_wanted;
        dst.fb_width = self.fb_width;
        dst.fb_height = self.fb_height;
        dst.fb_base_bytes = self.fb_base_bytes;
        dst.disp_base_bytes = self.disp_base_bytes;
        dst.seen_disp_fbs = self.seen_disp_fbs;
        dst.tex_a = self.tex_a;
        dst.tex_a_aem = self.tex_a_aem;
        dst.clut_cache = self.clut_cache;
        dst.clut_loaded = self.clut_loaded;
        dst.last_frame_fb_blits = self.last_frame_fb_blits;
        dst.frame_capture_gen = self.frame_capture_gen;
        self.mark_frame_presented();
        true
    }

    /// Marks `last_completed_frame` as already consumed by the GPU presenter, releasing its
    /// pending VRAM overwrite protection so subsequent frames incur zero snapshot checks on it.
    pub fn mark_frame_presented(&mut self) {
        self.last_tex_read_blocks.fill(0);
        self.last_live_tex_runs.clear();
        self.last_tex_snap_index.clear();
        self.last_tex_snap_hash_index.clear();
    }

    /// Clears captured draw calls for a new frame while preserving cumulative stats.
    pub fn clear_frame_capture(&mut self) {
        self.draw_calls.clear();
        self.last_completed_frame.clear();
        self.fast_verts.clear();
        self.last_completed_fast_verts.clear();
        self.clut_snapshots.clear();
        self.last_completed_cluts.clear();
        self.current_clut_id = None;
        self.clut_dirty = self.clut_loaded;
        self.tex_snapshots.clear();
        self.last_completed_tex_snaps.clear();
        self.tex_snap_pool.clear();
        self.tex_snap_index.clear();
        self.last_tex_snap_index.clear();
        self.tex_snap_hash_index.clear();
        self.last_tex_snap_hash_index.clear();
        self.live_tex_runs.clear();
        self.last_live_tex_runs.clear();
        self.known_gpu_tex_hashes.fill([0u64; 2]);
        self.frame_written_fb_len = 0;
        self.last_written_fb = usize::MAX;
        self.tex_read_blocks.fill(0);
        self.last_tex_read_blocks.fill(0);
        self.frame_fb_blits = 0;
        self.last_frame_fb_blits = 0;
    }

    /// Reads a 64-bit privileged GS register (`offset` relative to `0x1200_0000`).
    pub fn read_priv(&self, offset: u32) -> u64 {
        match offset {
            0x0000 => self.priv_regs.pmode,
            0x0020 => self.priv_regs.smode2,
            0x0070 => self.priv_regs.dispfb1,
            0x0080 => self.priv_regs.display1,
            0x0090 => self.priv_regs.dispfb2,
            0x00A0 => self.priv_regs.display2,
            0x00B0 => self.priv_regs.extbuf,
            0x00C0 => self.priv_regs.extdata,
            0x00D0 => self.priv_regs.extwrite,
            0x00E0 => self.priv_regs.bgcolor,
            0x1000 => self.priv_regs.csr | 0x551B_4000, // ID=0x55 | REV=0x1B | FIFO=empty
            0x1010 => self.priv_regs.imr,
            0x1040 => self.priv_regs.busdir,
            0x1080 => self.priv_regs.siglblid,
            _ => 0,
        }
    }

    fn update_display_height(&mut self) {
        let disp = if self.priv_regs.display2 != 0 {
            self.priv_regs.display2
        } else {
            self.priv_regs.display1
        };
        if disp == 0 {
            return;
        }
        let mut dh = (((disp >> 44) & 0x7FF) as u32) + 1;
        // Interlaced FRAME mode (SMODE2.INT=1, SMODE2.FFMD=1, bits 0..1 == 3) reads consecutive lines
        // from half-height field buffers (e.g. 640x256 PAL / 640x224 NTSC), while FIELD mode (FFMD=0)
        // interleaves even/odd lines from a full-height buffer (e.g. 512x512 PAL / 640x448 NTSC).
        if (self.priv_regs.smode2 & 0x3) == 0x3 && dh >= 400 {
            dh /= 2;
        }
        if (64..=1080).contains(&dh) {
            self.fb_height = dh.min(640);
        }
    }

    /// Returns the effective primitive attribute bits (bits 3..10 from `PRIM` or `PRMODE`).
    #[inline]
    fn active_prim_attrs(&self) -> u16 {
        if self.prmodecont {
            self.prim_raw
        } else {
            (self.prim_raw & 0x7) | (self.prmode_raw & !0x7)
        }
    }

    /// Writes a 64-bit privileged GS register (`offset` relative to `0x1200_0000`).
    pub fn write_priv(&mut self, offset: u32, value: u64) {
        match offset {
            0x0000 => self.priv_regs.pmode = value,
            0x0020 => {
                self.priv_regs.smode2 = value;
                self.update_display_height();
            }
            0x0070 => {
                self.priv_regs.dispfb1 = value;
                let fbp = (value & 0x1FF) as usize;
                let fbw = ((value >> 9) & 0x3F) as u32;
                let base = (fbp * 2048 * 4).min(GS_VRAM_SIZE.saturating_sub(4));
                self.disp_base_bytes = Some(base);
                self.record_disp_fb(base);
                if fbw > 0 {
                    self.fb_width = (fbw * 64).clamp(64, 1024);
                }
            }
            0x0080 => {
                self.priv_regs.display1 = value;
                self.update_display_height();
            }
            0x0090 => {
                self.priv_regs.dispfb2 = value;
                let fbp = (value & 0x1FF) as usize;
                let fbw = ((value >> 9) & 0x3F) as u32;
                let base = (fbp * 2048 * 4).min(GS_VRAM_SIZE.saturating_sub(4));
                self.disp_base_bytes = Some(base);
                self.record_disp_fb(base);
                if fbw > 0 {
                    self.fb_width = (fbw * 64).clamp(64, 1024);
                }
            }
            0x00A0 => {
                self.priv_regs.display2 = value;
                self.update_display_height();
            }
            0x00B0 => self.priv_regs.extbuf = value,
            0x00C0 => self.priv_regs.extdata = value,
            0x00D0 => self.priv_regs.extwrite = value,
            0x00E0 => self.priv_regs.bgcolor = value,
            0x1000 => {
                // Writing 1 to bits 0..4 clears status interrupt flags; bit 9 resets GS.
                if (value & (1 << 9)) != 0 {
                    self.priv_regs.csr = 0;
                    self.gif_state = GifStreamState::default();
                    self.vertex_len = 0;
                } else {
                    self.priv_regs.csr &= !(value & 0x1F);
                }
            }
            0x1010 => self.priv_regs.imr = value,
            0x1040 => self.priv_regs.busdir = value,
            0x1080 => self.priv_regs.siglblid = value,
            _ => {}
        }
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.push_write_priv(offset, value);
        }
    }

    /// Feeds a contiguous slice of 16-byte GIF qwords (Path 3 DMA burst), stopping at EOP.
    /// Accelerates `GifFormat::Image` texture/CLUT uploads with row-hoisted swizzled bulk writes.
    /// Returns `(qwords_consumed, hit_eop)`.
    pub fn push_gif_qwords_slice_is_eop(&mut self, bytes: &[u8]) -> (u32, bool) {
        if self.mtgs.is_some() {
            let (consumed, hit_eop) = self.shadow_scan_gif_slice_is_eop(bytes);
            if consumed > 0
                && let Some(m) = self.mtgs.as_deref_mut()
            {
                m.push_gif_slice(&bytes[..(consumed as usize) * 16]);
            }
            return (consumed, hit_eop);
        }
        let chunks = bytes.as_chunks::<16>().0;
        let total = chunks.len();
        let mut idx = 0usize;
        while idx < total {
            if let Some(tag) = self.gif_state.active_tag {
                match tag.format {
                    GifFormat::Image | GifFormat::Disable => {
                        let rem_loops = self.gif_state.loops_remaining as usize;
                        let take = rem_loops.min(total - idx);
                        if take > 0 {
                            self.stats.qwords_received += take as u64;
                            if self.trx_active {
                                self.write_hwreg_bulk_bytes(&bytes[idx * 16..(idx + take) * 16]);
                            }
                            idx += take;
                            self.gif_state.loops_remaining -= take as u16;
                            if self.gif_state.loops_remaining == 0 {
                                self.gif_state.active_tag = None;
                                if tag.eop {
                                    return (idx as u32, true);
                                }
                            }
                            continue;
                        }
                    }
                    GifFormat::Packed if self.gif_state.reg_index == 0 => {
                        let nreg = tag.nreg as usize;
                        let rem_loops = self.gif_state.loops_remaining as usize;
                        let avail_loops = (total - idx) / nreg.max(1);
                        let loops = rem_loops.min(avail_loops);
                        if loops > 0 {
                            if nreg == 3
                                && tag.reg_at(0) == 0x2
                                && tag.reg_at(1) == 0x1
                                && matches!(tag.reg_at(2), 0x4 | 0x5)
                            {
                                // Fully-hoisted batch 3D vertex path: ST + RGBAQ + XYZF2/XYZ2.
                                // Hoists all GS register lookups, CLUT snapshot, and LiveTexRun
                                // updates ONCE per GIFtag instead of per-vertex/per-triangle!
                                let is_xyzf = tag.reg_at(2) == 0x4;
                                self.stats.qwords_received += (loops * 3) as u64;
                                let kind = PrimKind::from_bits(self.prim_raw as u8);
                                let attrs = self.active_prim_attrs();
                                let use_uv = ((attrs >> 8) & 1) != 0;
                                if self.skip_main_fb_sw_raster
                                    && !use_uv
                                    && matches!(
                                        kind,
                                        PrimKind::TriStrip | PrimKind::Triangle | PrimKind::TriFan
                                    )
                                {
                                    let xy_off = self.active_xy_offset();
                                    let ofy = match self.deinterlace_mode {
                                        DeinterlaceMode::Auto => {
                                            if (self.priv_regs.smode2 & 0x3) == 0x3
                                                && (xy_off.1 & 0xF) == 8
                                            {
                                                xy_off.1 - 8
                                            } else {
                                                xy_off.1
                                            }
                                        }
                                        DeinterlaceMode::Off => xy_off.1,
                                        DeinterlaceMode::Bob => {
                                            if (self.priv_regs.smode2 & 1) != 0 {
                                                if (xy_off.1 & 0xF) == 8 {
                                                    xy_off.1 - 8
                                                } else if self.field_odd() {
                                                    xy_off.1 + 8
                                                } else {
                                                    xy_off.1
                                                }
                                            } else {
                                                xy_off.1
                                            }
                                        }
                                    };
                                    let gouraud = ((attrs >> 3) & 1) != 0;
                                    let textured = ((attrs >> 4) & 1) != 0;
                                    let fog_enable = ((attrs >> 5) & 1) != 0;
                                    let alpha_blend = ((attrs >> 6) & 1) != 0;
                                    let (fb_base_bytes, fb_width, fb_mask) = self.active_fb();
                                    let fb_psm = self.active_fb_psm();
                                    let tex0 = self.active_tex0();
                                    let (clut_id, clut_hash) = if textured
                                        && matches!(tex0.psm, 0x13 | 0x14 | 0x1B | 0x24 | 0x2C)
                                    {
                                        self.snapshot_active_clut()
                                    } else {
                                        (u16::MAX, 0)
                                    };
                                    let texture_uploaded = textured && self.texture_uploaded(&tex0);
                                    self.record_framebuffer_write(fb_base_bytes, fb_mask);
                                    let mut tmpl = DrawCallRecord {
                                        index: 0,
                                        prim: kind,
                                        gouraud,
                                        textured,
                                        alpha_blend,
                                        fog_enable,
                                        fog_col: self.fog_col,
                                        tex0,
                                        tex1: self.active_tex1(),
                                        clamp_1: self.active_clamp(),
                                        alpha_1: self.active_alpha(),
                                        test_1: self.active_test(),
                                        zbuf_1: self.active_zbuf(),
                                        scissor: self.active_scissor(),
                                        fb_base_bytes,
                                        fb_width,
                                        fb_psm,
                                        fb_mask,
                                        tex_a: self.tex_a,
                                        tex_a_aem: self.tex_a_aem,
                                        vram_gen: self.vram_gen,
                                        texture_uploaded,
                                        clut_id,
                                        clut_hash,
                                        tex_snap_id: u16::MAX,
                                        state_seq: self.state_seq,
                                        vertex_count: 3,
                                        vertices: [Vertex::default(); 3],
                                        pixels_written: 0,
                                        fast_vert_start: 0,
                                        fast_vert_len: 0,
                                    };
                                    let first_dc_before = self.draw_calls.len();
                                    let fv_start = self.fast_verts.len();
                                    let seed_len = self.vertex_len.min(2);
                                    self.fast_verts.reserve(seed_len + loops);
                                    for i in 0..seed_len {
                                        let v = self.vertex_queue[i];
                                        self.fast_verts.push(FastVert {
                                            fx: v.fx,
                                            fy: v.fy,
                                            z: v.z,
                                            rgba: v.rgba,
                                            s: v.u * v.q,
                                            t: v.v * v.q,
                                            q: v.q,
                                            fog: v.fog,
                                            kick: 0,
                                            _pad: [0; 2],
                                        });
                                    }
                                    let vertices = chunks[idx..idx + loops * 3].as_chunks::<3>().0;
                                    idx += loops * 3;
                                    let offset = (xy_off.0, ofy);
                                    let kicked_tris = if is_xyzf {
                                        crate::packed_vertex::append::<true>(
                                            &mut self.fast_verts,
                                            vertices,
                                            offset,
                                            self.current_fog,
                                        )
                                    } else {
                                        crate::packed_vertex::append::<false>(
                                            &mut self.fast_verts,
                                            vertices,
                                            offset,
                                            self.current_fog,
                                        )
                                    };
                                    let last =
                                        *self.fast_verts.last().expect("nonempty vertex batch");

                                    let fv_len = self.fast_verts.len() - fv_start;
                                    let fv_to_vert = |fv: FastVert| -> Vertex {
                                        let qv = if fv.q != 0.0 && fv.q.is_finite() {
                                            fv.q
                                        } else {
                                            1.0
                                        };
                                        let inv_q = 1.0 / qv;
                                        Vertex {
                                            x: fv.fx as i32,
                                            y: fv.fy as i32,
                                            fx: fv.fx,
                                            fy: fv.fy,
                                            z: fv.z,
                                            rgba: fv.rgba,
                                            u: fv.s * inv_q,
                                            v: fv.t * inv_q,
                                            q: qv,
                                            fog: fv.fog,
                                        }
                                    };
                                    match kind {
                                        PrimKind::TriStrip => {
                                            if fv_len >= 2 {
                                                self.vertex_queue[0] = fv_to_vert(
                                                    self.fast_verts[fv_start + fv_len - 2],
                                                );
                                                self.vertex_queue[1] = fv_to_vert(
                                                    self.fast_verts[fv_start + fv_len - 1],
                                                );
                                                self.vertex_len = 2;
                                            } else if fv_len == 1 {
                                                self.vertex_queue[0] =
                                                    fv_to_vert(self.fast_verts[fv_start]);
                                                self.vertex_len = 1;
                                            }
                                        }
                                        PrimKind::TriFan => {
                                            if fv_len >= 2 {
                                                self.vertex_queue[0] =
                                                    fv_to_vert(self.fast_verts[fv_start]);
                                                self.vertex_queue[1] = fv_to_vert(
                                                    self.fast_verts[fv_start + fv_len - 1],
                                                );
                                                self.vertex_len = 2;
                                            } else if fv_len == 1 {
                                                self.vertex_queue[0] =
                                                    fv_to_vert(self.fast_verts[fv_start]);
                                                self.vertex_len = 1;
                                            }
                                        }
                                        PrimKind::Triangle => {
                                            let rem = fv_len % 3;
                                            for r in 0..rem {
                                                self.vertex_queue[r] = fv_to_vert(
                                                    self.fast_verts[fv_start + fv_len - rem + r],
                                                );
                                            }
                                            self.vertex_len = rem;
                                        }
                                        _ => unreachable!(),
                                    }
                                    let qv = if last.q != 0.0 && last.q.is_finite() {
                                        last.q
                                    } else {
                                        1.0
                                    };
                                    self.current_st = (last.s, last.t);
                                    self.current_q = last.q;
                                    self.current_uv = (last.s / qv, last.t / qv);
                                    self.current_rgba = last.rgba;
                                    self.current_fog = last.fog;
                                    if fv_len >= 3
                                        && self.draw_calls.len() < MAX_CAPTURED_DRAW_CALLS
                                    {
                                        let tri_est = match kind {
                                            PrimKind::Triangle => (fv_len / 3) as u64,
                                            _ => kicked_tris.min((fv_len - 2) as u64),
                                        };
                                        self.stats.draw_calls += tri_est.max(1);
                                        tmpl.index = self.stats.draw_calls;
                                        tmpl.fast_vert_start = fv_start as u32;
                                        tmpl.fast_vert_len = fv_len as u32;
                                        self.draw_calls.push(tmpl);
                                    } else {
                                        self.fast_verts.truncate(fv_start);
                                    }
                                    let added_end = self.draw_calls.len();
                                    if added_end > first_dc_before
                                        && textured
                                        && !matches!(tex0.psm, 0x30 | 0x31 | 0x32 | 0x3A)
                                    {
                                        self.record_live_texture(
                                            tex0,
                                            clut_hash,
                                            first_dc_before as u32,
                                            (added_end - 1) as u32,
                                        );
                                    }
                                } else {
                                    for _ in 0..loops {
                                        let q_st = u128::from_le_bytes(chunks[idx]);
                                        let q_col = u128::from_le_bytes(chunks[idx + 1]);
                                        let q_xyz = u128::from_le_bytes(chunks[idx + 2]);
                                        idx += 3;
                                        let s = f32::from_bits(q_st as u32);
                                        let t = f32::from_bits((q_st >> 32) as u32);
                                        let q = f32::from_bits((q_st >> 64) as u32);
                                        self.current_q = q;
                                        self.current_st = (s, t);
                                        if q != 0.0 && q.is_finite() {
                                            self.current_uv = (s / q, t / q);
                                        } else {
                                            self.current_uv = (s, t);
                                        }
                                        let clo = q_col as u64;
                                        let chi = (q_col >> 64) as u64;
                                        self.current_rgba = [
                                            (clo & 0xFF) as u8,
                                            ((clo >> 32) & 0xFF) as u8,
                                            (chi & 0xFF) as u8,
                                            ((chi >> 32) & 0xFF) as u8,
                                        ];
                                        let xlo = q_xyz as u64;
                                        let xhi = (q_xyz >> 64) as u64;
                                        let x = (xlo & 0xFFFF) as i32;
                                        let y = ((xlo >> 32) & 0xFFFF) as i32;
                                        let z = if is_xyzf {
                                            self.current_fog = ((xhi >> 36) & 0xFF) as u8;
                                            ((xhi >> 4) & 0x00FF_FFFF) as u32
                                        } else {
                                            (xhi & 0xFFFF_FFFF) as u32
                                        };
                                        let kick = ((xhi >> 47) & 1) == 0;
                                        self.push_vertex(x, y, z, kick);
                                    }
                                }
                                self.gif_state.loops_remaining -= loops as u16;
                                if self.gif_state.loops_remaining == 0 {
                                    self.gif_state.active_tag = None;
                                    if tag.eop {
                                        return (idx as u32, true);
                                    }
                                }
                                continue;
                            } else if nreg == 1 && tag.reg_at(0) == 0xE {
                                // Fast batch A+D register write path
                                self.stats.qwords_received += loops as u64;
                                for _ in 0..loops {
                                    let qw = u128::from_le_bytes(chunks[idx]);
                                    idx += 1;
                                    let addr = ((qw >> 64) & 0xFF) as u8;
                                    self.write_internal_reg(addr, qw as u64);
                                }
                                self.gif_state.loops_remaining -= loops as u16;
                                if self.gif_state.loops_remaining == 0 {
                                    self.gif_state.active_tag = None;
                                    if tag.eop {
                                        return (idx as u32, true);
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    _ => {}
                }
            }
            let qw = u128::from_le_bytes(chunks[idx]);
            idx += 1;
            if self.push_gif_qword_is_eop(qw) {
                return (idx as u32, true);
            }
        }
        (idx as u32, false)
    }

    /// Feeds all 16-byte GIF qwords in `bytes` (Path 2 VIF `DIRECT` / bulk transfer).
    pub fn push_gif_qwords_slice(&mut self, bytes: &[u8]) {
        let mut off = 0usize;
        let len = bytes.len() & !15;
        while off < len {
            let (consumed, _) = self.push_gif_qwords_slice_is_eop(&bytes[off..len]);
            if consumed == 0 {
                break;
            }
            off += (consumed as usize) * 16;
        }
    }

    /// Runs a complete Path 1 kick with its own GIF packet decoder.
    pub fn with_gif_path1(&mut self, transfer: impl FnOnce(&mut Self)) {
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.push_path1_begin();
        }
        let interrupted_stream = std::mem::take(&mut self.gif_state);
        transfer(self);
        // A kick can reach the end of its transfer limit with an incomplete tag.
        // Resume the interrupted stream with its original decoder state.
        self.gif_state = interrupted_stream;
        if let Some(m) = self.mtgs.as_deref_mut() {
            m.push_path1_end();
        }
    }

    /// Feeds a 128-bit qword into the GIF stream (Path 3 DMA or FIFO).
    pub fn push_gif_qword(&mut self, qword: u128) {
        let _ = self.push_gif_qword_is_eop(qword);
    }

    /// Begins a transfer from an already decoded tag at a GIF packet boundary.
    #[inline]
    pub fn push_gif_tag(&mut self, tag: GifTag) -> bool {
        debug_assert!(self.gif_state.active_tag.is_none());
        self.stats.qwords_received += 1;
        self.stats.gif_tags_processed += 1;
        if tag.pre {
            self.write_internal_reg(reg::PRIM, tag.prim as u64);
        }
        if tag.nloop == 0 {
            return tag.eop;
        }
        self.gif_state = GifStreamState {
            active_tag: Some(tag),
            loops_remaining: tag.nloop,
            reg_index: 0,
        };
        false
    }

    /// Feeds a 128-bit qword into the GIF stream and returns `true` when this qword
    /// completes a GIF packet whose `GIFtag.EOP` bit is set (used by Path 3 arbitration).
    pub fn push_gif_qword_is_eop(&mut self, qword: u128) -> bool {
        if self.mtgs.is_some() {
            let bytes = qword.to_le_bytes();
            return self.push_gif_qwords_slice_is_eop(&bytes).1;
        }
        let Some(tag) = self.gif_state.active_tag else {
            return self.push_gif_tag(GifTag::decode(qword));
        };
        self.stats.qwords_received += 1;

        match tag.format {
            GifFormat::Packed => {
                let desc = tag.reg_at(self.gif_state.reg_index);
                self.handle_packed_qword(desc, qword);
                self.gif_state.reg_index += 1;
                if self.gif_state.reg_index >= tag.nreg {
                    self.gif_state.reg_index = 0;
                    self.gif_state.loops_remaining =
                        self.gif_state.loops_remaining.saturating_sub(1);
                    if self.gif_state.loops_remaining == 0 {
                        self.gif_state.active_tag = None;
                        return tag.eop;
                    }
                }
            }
            GifFormat::RegList => {
                let halves = [qword as u64, (qword >> 64) as u64];
                for half in halves {
                    if self.gif_state.loops_remaining == 0 {
                        break;
                    }
                    let desc = tag.reg_at(self.gif_state.reg_index);
                    self.write_internal_reg(desc, half);
                    self.gif_state.reg_index += 1;
                    if self.gif_state.reg_index >= tag.nreg {
                        self.gif_state.reg_index = 0;
                        self.gif_state.loops_remaining =
                            self.gif_state.loops_remaining.saturating_sub(1);
                    }
                }
                if self.gif_state.loops_remaining == 0 {
                    self.gif_state.active_tag = None;
                    return tag.eop;
                }
            }
            GifFormat::Image | GifFormat::Disable => {
                self.write_hwreg_u64(qword as u64);
                self.write_hwreg_u64((qword >> 64) as u64);
                self.gif_state.loops_remaining = self.gif_state.loops_remaining.saturating_sub(1);
                if self.gif_state.loops_remaining == 0 {
                    self.gif_state.active_tag = None;
                    return tag.eop;
                }
            }
        }
        false
    }

    fn handle_packed_qword(&mut self, desc: u8, qword: u128) {
        let lo = qword as u64;
        let hi = (qword >> 64) as u64;
        match desc {
            0x0 => self.write_internal_reg(reg::PRIM, lo & 0x7FF),
            0x1 => {
                // Packed RGBAQ: R(0..8), G(32..40), B(64..72), A(96..104)
                let r = (lo & 0xFF) as u8;
                let g = ((lo >> 32) & 0xFF) as u8;
                let b = (hi & 0xFF) as u8;
                let a = ((hi >> 32) & 0xFF) as u8;
                self.current_rgba = [r, g, b, a];
            }
            0x2 => {
                // Packed STQ: S(lo[0..32]), T(lo[32..64]), Q(hi[0..32])
                let s = f32::from_bits(lo as u32);
                let t = f32::from_bits((lo >> 32) as u32);
                let q = f32::from_bits(hi as u32);
                self.current_q = q;
                self.current_st = (s, t);
                if q != 0.0 && q.is_finite() {
                    self.current_uv = (s / q, t / q);
                } else {
                    self.current_uv = (s, t);
                }
            }
            0x3 => {
                // Packed UV: U(lo[0..14]), V(lo[32..46]) in 10.4 fixed-point texels
                let u_px = ((lo & 0x3FFF) as f32) / 16.0;
                let v_px = (((lo >> 32) & 0x3FFF) as f32) / 16.0;
                self.current_uv_px = (u_px, v_px);
                let tex0 = self.active_tex0();
                let tw = tex0.width.max(1) as f32;
                let th = tex0.height.max(1) as f32;
                self.current_uv = (u_px / tw, v_px / th);
            }
            0x4 => {
                // Packed XYZF2: X(lo[0..16]), Y(lo[32..48]), Z(hi[4..28]), F(hi[36..44]), ADC(hi[47])
                let x = (lo & 0xFFFF) as i32;
                let y = ((lo >> 32) & 0xFFFF) as i32;
                let z = ((hi >> 4) & 0x00FF_FFFF) as u32;
                self.current_fog = ((hi >> 36) & 0xFF) as u8;
                let disable_kick = ((hi >> 47) & 1) != 0;
                self.push_vertex(x, y, z, !disable_kick);
            }
            0x5 => {
                // Packed XYZ2: X(lo[0..16]), Y(lo[32..48]), Z(hi[0..32]), ADC(hi[47])
                let x = (lo & 0xFFFF) as i32;
                let y = ((lo >> 32) & 0xFFFF) as i32;
                let z = (hi & 0xFFFF_FFFF) as u32;
                let disable_kick = ((hi >> 47) & 1) != 0;
                self.push_vertex(x, y, z, !disable_kick);
            }
            0xE => {
                // A+D: address in hi[0..8], data in lo
                let addr = (hi & 0xFF) as u8;
                self.write_internal_reg(addr, lo);
            }
            0xF => {} // NOP
            _ => self.write_internal_reg(desc, lo),
        }
    }

    /// Writes a 64-bit GS internal register directly.
    pub fn write_internal_reg(&mut self, addr: u8, value: u64) {
        match addr {
            reg::PRIM => {
                self.prim_raw = (value & 0x7FF) as u16;
                self.vertex_len = 0;
            }
            reg::RGBAQ => {
                self.current_rgba = [
                    (value & 0xFF) as u8,
                    ((value >> 8) & 0xFF) as u8,
                    ((value >> 16) & 0xFF) as u8,
                    ((value >> 24) & 0xFF) as u8,
                ];
                let q = f32::from_bits((value >> 32) as u32);
                self.current_q = if q != 0.0 && q.is_finite() { q } else { 1.0 };
            }
            reg::ST => {
                // PS2 GS latches raw (S, T) independently from Q (which may arrive later in RGBAQ!)
                let s = f32::from_bits(value as u32);
                let t = f32::from_bits((value >> 32) as u32);
                self.current_st = (s, t);
                let q = self.current_q;
                if q != 0.0 && q.is_finite() {
                    self.current_uv = (s / q, t / q);
                } else {
                    self.current_uv = (s, t);
                }
            }
            reg::UV => {
                let u_px = ((value & 0x3FFF) as f32) / 16.0;
                let v_px = (((value >> 16) & 0x3FFF) as f32) / 16.0;
                self.current_uv_px = (u_px, v_px);
                let tex0 = self.active_tex0();
                let tw = tex0.width.max(1) as f32;
                let th = tex0.height.max(1) as f32;
                self.current_uv = (u_px / tw, v_px / th);
            }
            reg::TEX0_1 => {
                self.tex0_1 = Tex0State::decode(value);
                self.maybe_load_clut(self.tex0_1);
            }
            reg::TEX0_2 => {
                self.ctx2.tex0 = Tex0State::decode(value);
                self.maybe_load_clut(self.ctx2.tex0);
            }
            reg::TEX1_1 => {
                self.tex1_1 = Tex1State::decode(value);
            }
            reg::TEX1_2 => {
                self.ctx2.tex1 = Tex1State::decode(value);
            }
            reg::CLAMP_1 => {
                self.clamp_1 = Clamp1State::decode(value);
            }
            reg::CLAMP_2 => {
                self.ctx2.clamp = Clamp1State::decode(value);
            }
            reg::FOG => {
                self.current_fog = ((value >> 56) & 0xFF) as u8;
            }
            reg::TEXA => {
                self.tex_a = ((value & 0xFF) as u8, ((value >> 32) & 0xFF) as u8);
                self.tex_a_aem = ((value >> 15) & 1) != 0;
            }
            reg::FOGCOL => {
                self.fog_col = [
                    (value & 0xFF) as u8,
                    ((value >> 8) & 0xFF) as u8,
                    ((value >> 16) & 0xFF) as u8,
                ];
            }
            reg::ALPHA_1 => {
                self.alpha_1 = Alpha1State::decode(value);
            }
            reg::ALPHA_2 => {
                self.ctx2.alpha = Alpha1State::decode(value);
            }
            reg::TEST_1 => {
                self.test_1 = Test1State::decode(value);
            }
            reg::TEST_2 => {
                self.ctx2.test = Test1State::decode(value);
            }
            reg::ZBUF_1 => {
                self.zbuf_1 = ZBuf1State::decode(value);
            }
            reg::ZBUF_2 => {
                self.ctx2.zbuf = ZBuf1State::decode(value);
            }
            reg::XYZF2 => {
                let x = (value & 0xFFFF) as i32;
                let y = ((value >> 16) & 0xFFFF) as i32;
                let z = ((value >> 32) & 0x00FF_FFFF) as u32;
                self.current_fog = ((value >> 56) & 0xFF) as u8;
                self.push_vertex(x, y, z, true);
            }
            reg::XYZ2 => {
                let x = (value & 0xFFFF) as i32;
                let y = ((value >> 16) & 0xFFFF) as i32;
                let z = (value >> 32) as u32;
                self.push_vertex(x, y, z, true);
            }
            reg::XYZF3 => {
                let x = (value & 0xFFFF) as i32;
                let y = ((value >> 16) & 0xFFFF) as i32;
                let z = ((value >> 32) & 0x00FF_FFFF) as u32;
                self.current_fog = ((value >> 56) & 0xFF) as u8;
                self.push_vertex(x, y, z, false);
            }
            reg::XYZ3 => {
                let x = (value & 0xFFFF) as i32;
                let y = ((value >> 16) & 0xFFFF) as i32;
                let z = (value >> 32) as u32;
                self.push_vertex(x, y, z, false);
            }
            reg::XYOFFSET_1 => {
                let ofx = (value & 0xFFFF) as i32;
                let ofy = ((value >> 32) & 0xFFFF) as i32;
                self.xy_offset = (ofx, ofy);
            }
            reg::XYOFFSET_2 => {
                let ofx = (value & 0xFFFF) as i32;
                let ofy = ((value >> 32) & 0xFFFF) as i32;
                self.ctx2.xy_offset = (ofx, ofy);
            }
            reg::PRMODECONT => {
                self.prmodecont = (value & 1) != 0;
            }
            reg::PRMODE => {
                self.prmode_raw = (value & 0x7FF) as u16;
            }
            reg::SCISSOR_1 => {
                let x0 = (value & 0x7FF) as i32;
                let x1 = ((value >> 16) & 0x7FF) as i32;
                let y0 = ((value >> 32) & 0x7FF) as i32;
                let y1 = ((value >> 48) & 0x7FF) as i32;
                self.scissor = (x0, y0, x1, y1);
                if self.priv_regs.display1 == 0
                    && self.priv_regs.display2 == 0
                    && y0 == 0
                    && (223..=639).contains(&y1)
                {
                    self.fb_height = (y1 + 1) as u32;
                }
            }
            reg::SCISSOR_2 => {
                let x0 = (value & 0x7FF) as i32;
                let x1 = ((value >> 16) & 0x7FF) as i32;
                let y0 = ((value >> 32) & 0x7FF) as i32;
                let y1 = ((value >> 48) & 0x7FF) as i32;
                self.ctx2.scissor = (x0, y0, x1, y1);
            }
            reg::FRAME_1 => {
                let fbp = (value & 0x1FF) as usize;
                let fbw = ((value >> 16) & 0x3F) as u32;
                self.fb_psm = ((value >> 24) & 0x3F) as u8;
                self.fb_mask = (value >> 32) as u32;
                self.fb_base_bytes = (fbp * 2048 * 4).min(GS_VRAM_SIZE.saturating_sub(4));
                if fbw > 0 {
                    self.fb_width = (fbw * 64).clamp(64, 1024);
                }
            }
            reg::FRAME_2 => {
                let fbp = (value & 0x1FF) as usize;
                let fbw = ((value >> 16) & 0x3F) as u32;
                self.ctx2.fb_psm = ((value >> 24) & 0x3F) as u8;
                self.ctx2.fb_mask = (value >> 32) as u32;
                self.ctx2.fb_base_bytes = (fbp * 2048 * 4).min(GS_VRAM_SIZE.saturating_sub(4));
                if fbw > 0 {
                    self.ctx2.fb_width = (fbw * 64).clamp(64, 1024);
                }
            }
            reg::BITBLTBUF => {
                let sbp = (value & 0x3FFF) as usize;
                let sbw = ((value >> 16) & 0x3F) as u32;
                self.src_psm = ((value >> 24) & 0x3F) as u8;
                let dbp = ((value >> 32) & 0x3FFF) as usize;
                let dbw = ((value >> 48) & 0x3F) as u32;
                self.dst_psm = ((value >> 56) & 0x3F) as u8;
                self.src_base_bytes = (sbp * 64 * 4).min(GS_VRAM_SIZE.saturating_sub(4));
                self.src_stride_px = (sbw.max(1) * 64).clamp(64, 1024);
                self.dst_base_bytes = (dbp * 64 * 4).min(GS_VRAM_SIZE.saturating_sub(4));
                self.dst_stride_px = (dbw.max(1) * 64).clamp(64, 1024);
            }
            reg::TRXPOS => {
                self.trx_src_x = (value & 0x7FF) as u32;
                self.trx_src_y = ((value >> 16) & 0x7FF) as u32;
                self.trx_dst_x = ((value >> 32) & 0x7FF) as u32;
                self.trx_dst_y = ((value >> 48) & 0x7FF) as u32;
            }
            reg::TRXREG => {
                self.trx_w = (value & 0xFFF) as u32;
                self.trx_h = ((value >> 32) & 0xFFF) as u32;
            }
            reg::TRXDIR => {
                let xdir = value & 0x3;
                self.trx_cur_x = 0;
                self.trx_cur_y = 0;
                self.trx_rgb24_len = 0;
                if xdir == 2 && self.trx_w > 0 && self.trx_h > 0 {
                    self.snapshot_overwritten_textures();
                    self.exec_local_to_local_blit();
                    self.vram_gen = self.vram_gen.wrapping_add(1);
                    self.mark_trx_vram_dirty();
                    if self.dst_base_bytes == self.fb_base_bytes
                        || self.disp_base_bytes == Some(self.dst_base_bytes)
                    {
                        self.frame_fb_blits = self.frame_fb_blits.saturating_add(1);
                    }
                    self.trx_active = false;
                } else {
                    self.trx_active = xdir == 0 && self.trx_w > 0 && self.trx_h > 0;
                    if self.trx_active {
                        self.snapshot_overwritten_textures();
                        // Movies can be split into several transfers. Only the first
                        // strip starts at the origin. Palette writes and unrelated
                        // transfers must not be mistaken for a new color surface.
                        if self.dst_base_bytes.is_multiple_of(8192)
                            && self.trx_dst_x == 0
                            && self.trx_dst_y == 0
                            && self.trx_w == self.dst_stride_px
                            && matches!(self.dst_psm, 0x00 | 0x01 | 0x02 | 0x0a)
                        {
                            self.uploaded_pages[self.dst_base_bytes / 8192] =
                                (self.dst_stride_px as u16, self.dst_psm);
                            if self.last_written_fb == self.dst_base_bytes {
                                self.last_written_fb = usize::MAX;
                            }
                        }
                        self.vram_gen = self.vram_gen.wrapping_add(1);
                        self.mark_trx_vram_dirty();
                        if self.dst_base_bytes == self.fb_base_bytes
                            || self.disp_base_bytes == Some(self.dst_base_bytes)
                        {
                            self.frame_fb_blits = self.frame_fb_blits.saturating_add(1);
                        }
                    }
                }
            }
            reg::HWREG => self.write_hwreg_u64(value),
            reg::FINISH => {
                self.priv_regs.csr |= 1 << 1; // FINISH event
            }
            reg::LABEL => {
                let id = value as u32;
                let mask = (value >> 32) as u32;
                let cur = (self.priv_regs.siglblid >> 32) as u32;
                let next = (cur & !mask) | (id & mask);
                self.priv_regs.siglblid =
                    (self.priv_regs.siglblid & 0xFFFF_FFFF) | ((next as u64) << 32);
            }
            _ => {}
        }
        if !matches!(
            addr,
            reg::RGBAQ
                | reg::ST
                | reg::UV
                | reg::XYZF2
                | reg::XYZ2
                | reg::XYZF3
                | reg::XYZ3
                | reg::FOG
                | reg::HWREG
                | reg::NOP
                | reg::FINISH
                | reg::LABEL
        ) {
            self.state_seq = self.state_seq.wrapping_add(1);
        }
    }

    #[inline]
    fn mark_trx_vram_dirty(&mut self) {
        let dst_h = (self.trx_dst_y + self.trx_h).max(1) as usize;
        let dst_stride = self.dst_stride_px.max(self.trx_dst_x + self.trx_w).max(64) as usize;
        let dst_span = match self.dst_psm {
            0x02 | 0x0A => dst_stride * dst_h * 2,
            0x13 => dst_stride * dst_h,
            0x14 => (dst_stride / 2).max(1) * dst_h,
            _ => dst_stride * dst_h * 4,
        }
        .max(256);
        let dst_start = self.dst_base_bytes.min(GS_VRAM_SIZE - 1);
        let dst_end = (dst_start + dst_span).min(GS_VRAM_SIZE);
        let first = dst_start >> 12;
        let last = ((dst_end - 1) >> 12).min(1023);
        let g = self.vram_gen;
        for page in first..=last {
            self.vram_dirty_gen[page] = g;
        }
    }

    #[inline]
    /// Upper bound on the swizzled bytes read by the decoder, relative to the texture base.
    fn tex_vram_raw_snap_len(tex0: &Tex0State) -> usize {
        let w = tex0.width.clamp(1, MAX_TEX_DIM) as usize;
        let h = tex0.height.clamp(1, MAX_TEX_DIM) as usize;
        let tbw = (tex0.tbw_px >> 6).max(1) as usize;
        let (page_width, page_height) = match tex0.psm {
            0x02 | 0x0A => (64, 64),
            0x13 => (128, 64),
            0x14 => (128, 128),
            _ => (64, 32),
        };
        let stride = (tbw * 64).div_ceil(page_width);
        let x = (w - 1) % page_width;
        let y = (h - 1) % page_height;
        let last_page = ((h - 1) / page_height) * stride + (w - 1) / page_width;
        // Bound the last page by the largest block touched. PSMCT16S permutes
        // rows within a page, so keep its full last page.
        let last_page_bytes = match tex0.psm {
            0x0A => 8192,
            0x02 => Psmct16Row::new(0, tbw, y, false).block_base(x) + 256,
            0x13 => Psmt8Row::new(0, tbw, y).block_base(x) + 256,
            0x14 => Psmt4Row::new(0, tbw, y).block_base(x) + 256,
            _ => Psmct32Row::new(0, tbw, y).block_base(x) + 256,
        };
        last_page * 8192 + last_page_bytes
    }

    fn tex_vram_range(tex0: &Tex0State) -> (usize, usize) {
        let w = tex0.width.clamp(1, MAX_TEX_DIM) as usize;
        let h = tex0.height.clamp(1, MAX_TEX_DIM) as usize;
        let stride_w = tex0.tbw_px.max(w as u32) as usize;
        let span = match tex0.psm {
            0x02 | 0x0A => stride_w * h * 2,
            0x13 => stride_w * h,
            0x14 => (stride_w / 2).max(1) * h,
            _ => stride_w * h * 4,
        }
        .max(256);
        let start = tex0.tbp0_bytes.min(GS_VRAM_SIZE - 1);
        let end = (start + span).min(GS_VRAM_SIZE);
        (start, end)
    }

    #[inline]
    fn record_live_texture(
        &mut self,
        tex0: Tex0State,
        clut_hash: u64,
        first_dc: u32,
        last_dc: u32,
    ) {
        let key = (
            tex0.tbp0_bytes,
            tex0.psm,
            tex0.csa,
            tex0.tbw_px,
            tex0.width,
            tex0.height,
            clut_hash,
            self.vram_gen,
        );
        if let Some(last) = self.live_tex_runs.runs.last_mut()
            && last.last_dc + 1 == first_dc
            && last.key == key
        {
            last.last_dc = last_dc;
            return;
        }
        let (start, end) = Self::tex_vram_range(&tex0);
        self.mark_tex_blocks(start, end);
        self.live_tex_runs.push(
            start,
            end,
            LiveTexRun {
                key,
                first_dc,
                last_dc,
            },
        );
    }

    /// Track texture and transfer base addresses at their 256-byte alignment.
    #[inline]
    fn tex_block_words(start: usize, end: usize) -> (usize, usize, u64, u64) {
        let first = start / TEX_BLOCK_SIZE;
        let last = (end - 1) / TEX_BLOCK_SIZE;
        (
            first >> 6,
            last >> 6,
            u64::MAX << (first & 63),
            u64::MAX >> (63 - (last & 63)),
        )
    }

    #[inline]
    fn mark_tex_blocks(&mut self, start: usize, end: usize) {
        if end <= start {
            return;
        }
        let (first, last, low, high) = Self::tex_block_words(start, end);
        if first == last {
            self.tex_read_blocks[first] |= low & high;
        } else {
            self.tex_read_blocks[first] |= low;
            self.tex_read_blocks[first + 1..last].fill(u64::MAX);
            self.tex_read_blocks[last] |= high;
        }
    }

    #[inline]
    fn has_tex_blocks_in(bitmap: &TexBlockBitmap, start: usize, end: usize) -> bool {
        if end <= start {
            return false;
        }
        let (first, last, low, high) = Self::tex_block_words(start, end);
        if first == last {
            bitmap[first] & low & high != 0
        } else {
            bitmap[first] & low != 0
                || bitmap[last] & high != 0
                || bitmap[first + 1..last].iter().any(|&word| word != 0)
        }
    }

    #[inline]
    fn clear_tex_blocks(bitmap: &mut TexBlockBitmap, start: usize, end: usize) {
        let start = start.next_multiple_of(TEX_BLOCK_SIZE);
        let end = end / TEX_BLOCK_SIZE * TEX_BLOCK_SIZE;
        if end <= start {
            return;
        }
        let (first, last, low, high) = Self::tex_block_words(start, end);
        if first == last {
            bitmap[first] &= !(low & high);
        } else {
            bitmap[first] &= !low;
            bitmap[first + 1..last].fill(0);
            bitmap[last] &= !high;
        }
    }

    /// Before a mid-frame `TRXDIR` transfer overwrites GS VRAM, snapshots any earlier
    /// textured draw calls in the active frame (and any unpresented `last_completed_frame`)
    /// whose texture data overlaps the destination.
    fn snapshot_overwritten_textures(&mut self) {
        let dst_h = (self.trx_dst_y + self.trx_h).max(1) as usize;
        let dst_stride = self.dst_stride_px.max(self.trx_dst_x + self.trx_w).max(64) as usize;
        let dst_span = match self.dst_psm {
            0x02 | 0x0A => dst_stride * dst_h * 2,
            0x13 => dst_stride * dst_h,
            0x14 => (dst_stride / 2).max(1) * dst_h,
            _ => dst_stride * dst_h * 4,
        }
        .max(256);
        let dst_start = self.dst_base_bytes.min(GS_VRAM_SIZE - 1);
        let dst_end = (dst_start + dst_span).min(GS_VRAM_SIZE);
        let hit_cur = !self.live_tex_runs.is_empty()
            && Self::has_tex_blocks_in(&self.tex_read_blocks, dst_start, dst_end);
        let hit_last = !self.last_live_tex_runs.is_empty()
            && Self::has_tex_blocks_in(&self.last_tex_read_blocks, dst_start, dst_end);
        if !hit_cur && !hit_last {
            return;
        }
        let t0 = self.prof_enabled.then(std::time::Instant::now);

        if hit_cur {
            let mut run_idx = 0usize;
            while let Some(run) =
                self.live_tex_runs
                    .remove_overlapping(&mut run_idx, dst_start, dst_end)
            {
                let first_dc = run.first_dc as usize;
                let last_dc = run.last_dc as usize;
                let dc = self.draw_calls[first_dc];
                if self.is_known_gpu_rtt_tex(&dc) {
                    continue;
                }
                let snap_id = if let Some(&existing) = self.tex_snap_index.get(&run.key) {
                    existing
                } else if self.tex_snapshots.len() < 1024 {
                    let clut = if dc.clut_id != u16::MAX {
                        self.clut_snapshots.get(dc.clut_id as usize)
                    } else {
                        None
                    };
                    let hash = self.texture_content_hash_with_clut(&dc.tex0, clut);
                    if let Some(&id) = self.tex_snap_hash_index.get(&hash) {
                        self.tex_snap_index.insert(run.key, id);
                        id
                    } else {
                        let (is_raw, data) = if self.is_gpu_tex_hash_resident(hash) {
                            (false, Vec::new())
                        } else {
                            let raw_len = Self::tex_vram_raw_snap_len(&dc.tex0);
                            let mut buf = self.tex_snap_pool.pop().unwrap_or_default();
                            if dc.tex0.tbp0_bytes + raw_len <= GS_VRAM_SIZE
                                && matches!(
                                    dc.tex0.psm,
                                    0x00 | 0x01 | 0x02 | 0x0A | 0x13 | 0x14 | 0x1B | 0x24 | 0x2C
                                )
                            {
                                buf.clear();
                                buf.extend_from_slice(
                                    &self.vram[dc.tex0.tbp0_bytes..dc.tex0.tbp0_bytes + raw_len],
                                );
                                (true, buf)
                            } else {
                                self.decode_texture_rgba_into_with_clut(&dc.tex0, clut, &mut buf);
                                (false, buf)
                            }
                        };
                        let id = self.tex_snapshots.len() as u16;
                        self.tex_snapshots.push((hash, is_raw, data));
                        self.tex_snap_hash_index.insert(hash, id);
                        self.tex_snap_index.insert(run.key, id);
                        id
                    }
                } else {
                    u16::MAX
                };
                if snap_id != u16::MAX {
                    for slot in &mut self.draw_calls[first_dc..=last_dc] {
                        if slot.textured && slot.tex_snap_id == u16::MAX {
                            slot.tex_snap_id = snap_id;
                        }
                    }
                }
            }
            if self.live_tex_runs.is_empty() {
                self.tex_read_blocks.fill(0);
            }
        }

        if hit_last {
            let mut run_idx = 0usize;
            while let Some(run) =
                self.last_live_tex_runs
                    .remove_overlapping(&mut run_idx, dst_start, dst_end)
            {
                let first_dc = run.first_dc as usize;
                let last_dc = run.last_dc as usize;
                if last_dc >= self.last_completed_frame.len() {
                    continue;
                }
                let dc = self.last_completed_frame[first_dc];
                if self.is_known_gpu_rtt_tex(&dc) {
                    continue;
                }
                let snap_id = if let Some(&existing) = self.last_tex_snap_index.get(&run.key) {
                    existing
                } else if self.last_completed_tex_snaps.len() < 1024 {
                    let clut = if dc.clut_id != u16::MAX {
                        self.last_completed_cluts.get(dc.clut_id as usize)
                    } else {
                        None
                    };
                    let hash = self.texture_content_hash_with_clut(&dc.tex0, clut);
                    if let Some(&id) = self.last_tex_snap_hash_index.get(&hash) {
                        self.last_tex_snap_index.insert(run.key, id);
                        id
                    } else {
                        let (is_raw, data) = if self.is_gpu_tex_hash_resident(hash) {
                            (false, Vec::new())
                        } else {
                            let raw_len = Self::tex_vram_raw_snap_len(&dc.tex0);
                            let mut buf = self.tex_snap_pool.pop().unwrap_or_default();
                            if dc.tex0.tbp0_bytes + raw_len <= GS_VRAM_SIZE
                                && matches!(
                                    dc.tex0.psm,
                                    0x00 | 0x01 | 0x02 | 0x0A | 0x13 | 0x14 | 0x1B | 0x24 | 0x2C
                                )
                            {
                                buf.clear();
                                buf.extend_from_slice(
                                    &self.vram[dc.tex0.tbp0_bytes..dc.tex0.tbp0_bytes + raw_len],
                                );
                                (true, buf)
                            } else {
                                self.decode_texture_rgba_into_with_clut(&dc.tex0, clut, &mut buf);
                                (false, buf)
                            }
                        };
                        let id = self.last_completed_tex_snaps.len() as u16;
                        self.last_completed_tex_snaps.push((hash, is_raw, data));
                        self.last_tex_snap_hash_index.insert(hash, id);
                        self.last_tex_snap_index.insert(run.key, id);
                        id
                    }
                } else {
                    u16::MAX
                };
                if snap_id != u16::MAX {
                    for slot in &mut self.last_completed_frame[first_dc..=last_dc] {
                        if slot.textured && slot.tex_snap_id == u16::MAX {
                            slot.tex_snap_id = snap_id;
                        }
                    }
                }
            }
            if self.last_live_tex_runs.is_empty() {
                self.last_tex_read_blocks.fill(0);
            }
        }

        // A partial-block write can leave another texture in that block live.
        if hit_cur {
            Self::clear_tex_blocks(&mut self.tex_read_blocks, dst_start, dst_end);
        }
        if hit_last {
            Self::clear_tex_blocks(&mut self.last_tex_read_blocks, dst_start, dst_end);
        }
        if let Some(t) = t0 {
            self.prof_tex_snap_ns = self
                .prof_tex_snap_ns
                .wrapping_add(t.elapsed().as_nanos() as u64);
            self.prof_tex_snaps += 1;
        }
    }

    fn exec_local_to_local_blit(&mut self) {
        let w = self.trx_w as usize;
        let h = self.trx_h as usize;
        let sbp = self.src_base_bytes >> 8;
        let sbw = (self.src_stride_px >> 6).max(1) as usize;
        let dbp = self.dst_base_bytes >> 8;
        let dbw = (self.dst_stride_px >> 6).max(1) as usize;
        let mut row_buf = vec![[0u8; 4]; w];
        for y in 0..h {
            let sy = self.trx_src_y as usize + y;
            let dy = self.trx_dst_y as usize + y;
            for (x, slot) in row_buf.iter_mut().enumerate() {
                let sx = self.trx_src_x as usize + x;
                let src_off = addr_psmct32_blk(sbp, sbw, sx, sy);
                slot.copy_from_slice(&self.vram[src_off..src_off + 4]);
            }
            for (x, px) in row_buf.iter().enumerate() {
                let dx = self.trx_dst_x as usize + x;
                let dst_off = addr_psmct32_blk(dbp, dbw, dx, dy);
                self.vram[dst_off..dst_off + 4].copy_from_slice(px);
            }
            self.stats.vram_uploads += w as u64;
        }
    }

    #[inline]
    fn decode_clut_vram_entry(&self, tex0: &Tex0State, idx: usize, is_i4: bool) -> [u8; 4] {
        let cbp_blk = tex0.cbp_bytes >> 8;
        if tex0.cpsm == 0x02 || tex0.cpsm == 0x0A {
            let coff = addr_clut16_csm1(cbp_blk, idx, is_i4);
            let p = u16::from_le_bytes([self.vram[coff], self.vram[coff + 1]]);
            let r = ((p & 0x1F) as u8) << 3;
            let g = (((p >> 5) & 0x1F) as u8) << 3;
            let b = (((p >> 10) & 0x1F) as u8) << 3;
            let a = if (p & 0x8000) != 0 {
                self.tex_a.1
            } else {
                self.tex_a.0
            };
            [r, g, b, a]
        } else {
            let coff = addr_clut32_csm1(cbp_blk, idx, is_i4);
            [
                self.vram[coff],
                self.vram[coff + 1],
                self.vram[coff + 2],
                self.vram[coff + 3],
            ]
        }
    }

    fn maybe_load_clut(&mut self, tex0: Tex0State) {
        if !matches!(tex0.psm, 0x13 | 0x14 | 0x1B | 0x24 | 0x2C) {
            return;
        }
        let should_load = match tex0.cld {
            0 => false,
            1 => true,
            2 => {
                self.clut_cbp0 = tex0.cbp_bytes;
                true
            }
            3 => {
                self.clut_cbp1 = tex0.cbp_bytes;
                true
            }
            4 => {
                if tex0.cbp_bytes != self.clut_cbp0 {
                    self.clut_cbp0 = tex0.cbp_bytes;
                    true
                } else {
                    false
                }
            }
            5 if tex0.cbp_bytes != self.clut_cbp1 => {
                self.clut_cbp1 = tex0.cbp_bytes;
                true
            }
            _ => false,
        };
        if !should_load {
            return;
        }
        let is_i4 = matches!(tex0.psm, 0x14 | 0x24 | 0x2C);
        let sig = (
            tex0.cbp_bytes,
            tex0.cpsm,
            if is_i4 { tex0.csa & 0xF } else { 0 },
            is_i4,
            self.vram_gen,
        );
        if self.clut_loaded && self.last_clut_sig == sig {
            return;
        }
        let csa_off = ((tex0.csa as usize) & 0xF) * 16;
        if is_i4 {
            for i in 0..16 {
                self.clut_cache[(csa_off + i) & 255] = self.decode_clut_vram_entry(&tex0, i, true);
            }
        } else {
            for i in 0..256 {
                self.clut_cache[i] = self.decode_clut_vram_entry(&tex0, i, false);
            }
        }
        self.last_clut_sig = sig;
        self.clut_loaded = true;
        self.clut_dirty = true;
    }

    fn snapshot_active_clut(&mut self) -> (u16, u64) {
        if !self.clut_loaded {
            return (u16::MAX, 0);
        }
        if !self.clut_dirty
            && let Some(pair) = self.current_clut_id
        {
            return pair;
        }
        if self.clut_snapshots.len() >= (u16::MAX as usize) {
            return self.current_clut_id.unwrap_or((u16::MAX, 0));
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for entry in &self.clut_cache {
            h ^= u32::from_le_bytes(*entry) as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let id = self.clut_snapshots.len() as u16;
        self.clut_snapshots.push(self.clut_cache);
        self.current_clut_id = Some((id, h));
        self.clut_dirty = false;
        (id, h)
    }

    #[inline]
    fn read_clut_rgba(&self, tex0: &Tex0State, idx: usize, is_i4: bool) -> [u8; 4] {
        let slot = if is_i4 {
            (((tex0.csa as usize) & 0xF) * 16 + (idx & 0xF)) & 255
        } else {
            idx & 255
        };
        if self.clut_loaded {
            self.clut_cache[slot]
        } else {
            self.decode_clut_vram_entry(tex0, idx, is_i4)
        }
    }

    /// Reads one swizzled RGBA texel at integer coordinates `(tx, ty)` for `tex0`.
    #[inline]
    pub fn read_texel_at(&self, tex0: &Tex0State, tx: usize, ty: usize) -> [u8; 4] {
        let tbp = tex0.tbp0_bytes >> 8;
        let tbw = (tex0.tbw_px >> 6).max(1) as usize;
        match tex0.psm {
            0x01 => {
                // PSMCT24: 24-bit RGB from low 3 bytes, alpha expanded via TEXA.TA0 / TEXA.AEM
                let off = addr_psmct32_blk(tbp, tbw, tx, ty);
                let r = self.vram[off];
                let g = self.vram[off + 1];
                let b = self.vram[off + 2];
                let a = if !self.tex_a_aem || (r | g | b) != 0 {
                    self.tex_a.0
                } else {
                    0
                };
                [r, g, b, a]
            }
            0x02 | 0x0A => {
                let off = if tex0.psm == 0x0A {
                    addr_psmct16s_blk(tbp, tbw, tx, ty)
                } else {
                    addr_psmct16_blk(tbp, tbw, tx, ty)
                };
                let p = u16::from_le_bytes([self.vram[off], self.vram[off + 1]]);
                let r = ((p & 0x1F) as u8) << 3;
                let g = (((p >> 5) & 0x1F) as u8) << 3;
                let b = (((p >> 10) & 0x1F) as u8) << 3;
                let a = if (p & 0x8000) != 0 {
                    self.tex_a.1
                } else if !self.tex_a_aem || (p & 0x7FFF) != 0 {
                    self.tex_a.0
                } else {
                    0
                };
                [r, g, b, a]
            }
            0x13 => {
                let off = addr_psmt8_blk(tbp, tbw, tx, ty);
                let idx = self.vram[off] as usize;
                self.read_clut_rgba(tex0, idx, false)
            }
            0x14 => {
                let (off, hi) = addr_psmt4_blk(tbp, tbw, tx, ty);
                let byte = self.vram[off];
                let idx = if hi { byte >> 4 } else { byte & 0x0F } as usize;
                self.read_clut_rgba(tex0, idx, true)
            }
            0x1B => {
                // PSMT8H: upper byte (alpha byte) of swizzled 32-bit VRAM pixel
                let off = addr_psmct32_blk(tbp, tbw, tx, ty) + 3;
                let idx = self.vram[off] as usize;
                self.read_clut_rgba(tex0, idx, false)
            }
            0x24 => {
                // PSMT4HL: low nibble of upper byte of swizzled 32-bit VRAM pixel
                let off = addr_psmct32_blk(tbp, tbw, tx, ty) + 3;
                let idx = (self.vram[off] & 0x0F) as usize;
                self.read_clut_rgba(tex0, idx, true)
            }
            0x2C => {
                // PSMT4HH: high nibble of upper byte of swizzled 32-bit VRAM pixel
                let off = addr_psmct32_blk(tbp, tbw, tx, ty) + 3;
                let idx = (self.vram[off] >> 4) as usize;
                self.read_clut_rgba(tex0, idx, true)
            }
            _ => {
                let off = addr_psmct32_blk(tbp, tbw, tx, ty);
                [
                    self.vram[off],
                    self.vram[off + 1],
                    self.vram[off + 2],
                    self.vram[off + 3],
                ]
            }
        }
    }

    /// Samples one RGBA texel using active `TEX0` + `CLAMP` directly from swizzled VRAM (zero allocations).
    #[inline]
    pub fn sample_texel_rgba(&self, u: f32, v: f32) -> [u8; 4] {
        let tex0 = self.active_tex0();
        let clamp = self.active_clamp();
        let w = tex0.width.max(1);
        let h = tex0.height.max(1);
        let tx = clamp.wrap_u((u * (w as f32)).floor() as i32, w) as usize;
        let ty = clamp.wrap_v((v * (h as f32)).floor() as i32, h) as usize;
        self.read_texel_at(&tex0, tx, ty)
    }

    #[inline(always)]
    fn shade_texel(tex0: &Tex0State, texel: [u8; 4], frag: [u8; 4]) -> [u8; 4] {
        match tex0.tfx {
            1 => {
                // DECAL
                let a = if tex0.tcc { texel[3] } else { frag[3] };
                [texel[0], texel[1], texel[2], a]
            }
            2 | 3 => {
                // HIGHLIGHT / HIGHLIGHT2: modulate + specular add from fragment alpha
                let spec = frag[3] as u32;
                let r = ((((texel[0] as u32) * (frag[0] as u32)) >> 7) + spec).min(255) as u8;
                let g = ((((texel[1] as u32) * (frag[1] as u32)) >> 7) + spec).min(255) as u8;
                let b = ((((texel[2] as u32) * (frag[2] as u32)) >> 7) + spec).min(255) as u8;
                let a = if tex0.tfx == 2 && tex0.tcc {
                    ((texel[3] as u32) + (frag[3] as u32)).min(255) as u8
                } else if tex0.tcc {
                    texel[3]
                } else {
                    frag[3]
                };
                [r, g, b, a]
            }
            _ => {
                // MODULATE: PS2 GS uses fixed-point 0x80 == 1.0 (clamp((Ct * Cf) >> 7, 0, 255))
                let r = (((texel[0] as u32) * (frag[0] as u32)) >> 7).min(255) as u8;
                let g = (((texel[1] as u32) * (frag[1] as u32)) >> 7).min(255) as u8;
                let b = (((texel[2] as u32) * (frag[2] as u32)) >> 7).min(255) as u8;
                let a = if tex0.tcc {
                    (((texel[3] as u32) * (frag[3] as u32)) >> 7).min(255) as u8
                } else {
                    frag[3]
                };
                [r, g, b, a]
            }
        }
    }

    #[inline(always)]
    fn active_zbuf(&self) -> ZBuf1State {
        if self.is_ctxt2() {
            self.ctx2.zbuf
        } else {
            self.zbuf_1
        }
    }

    #[inline]
    fn is_ctxt2(&self) -> bool {
        ((self.active_prim_attrs() >> 9) & 1) != 0
    }

    #[inline]
    fn active_tex0(&self) -> Tex0State {
        if self.is_ctxt2() {
            self.ctx2.tex0
        } else {
            self.tex0_1
        }
    }

    #[inline]
    fn active_tex1(&self) -> Tex1State {
        if self.is_ctxt2() {
            self.ctx2.tex1
        } else {
            self.tex1_1
        }
    }

    #[inline]
    fn active_clamp(&self) -> Clamp1State {
        if self.is_ctxt2() {
            self.ctx2.clamp
        } else {
            self.clamp_1
        }
    }

    #[inline]
    fn active_alpha(&self) -> Alpha1State {
        if self.is_ctxt2() {
            self.ctx2.alpha
        } else {
            self.alpha_1
        }
    }

    #[inline]
    fn active_test(&self) -> Test1State {
        if self.is_ctxt2() {
            self.ctx2.test
        } else {
            self.test_1
        }
    }

    #[inline]
    fn active_scissor(&self) -> (i32, i32, i32, i32) {
        if self.is_ctxt2() {
            self.ctx2.scissor
        } else {
            self.scissor
        }
    }

    #[inline]
    fn active_xy_offset(&self) -> (i32, i32) {
        if self.is_ctxt2() {
            self.ctx2.xy_offset
        } else {
            self.xy_offset
        }
    }

    #[inline]
    fn active_fb(&self) -> (usize, u32, u32) {
        if self.is_ctxt2() {
            let mask = if self.ctx2.fb_psm == 0x01 {
                self.ctx2.fb_mask | 0xFF00_0000
            } else {
                self.ctx2.fb_mask
            };
            (self.ctx2.fb_base_bytes, self.ctx2.fb_width, mask)
        } else {
            let mask = if self.fb_psm == 0x01 {
                self.fb_mask | 0xFF00_0000
            } else {
                self.fb_mask
            };
            (self.fb_base_bytes, self.fb_width, mask)
        }
    }

    #[inline]
    fn active_fb_psm(&self) -> u8 {
        if self.is_ctxt2() {
            self.ctx2.fb_psm
        } else {
            self.fb_psm
        }
    }

    /// Row- and block-hoisted bulk `HWREG` writer for contiguous GIF `IMAGE` bursts.
    fn write_hwreg_bulk_bytes(&mut self, bytes: &[u8]) {
        if !self.trx_active || bytes.is_empty() {
            return;
        }
        let dbp = self.dst_base_bytes >> 8;
        let dbw = (self.dst_stride_px >> 6).max(1) as usize;
        let dst_x = self.trx_dst_x as usize;
        let dst_y = self.trx_dst_y as usize;
        let trx_w = self.trx_w as usize;
        let trx_h = self.trx_h as usize;

        match self.dst_psm {
            0x00 => {
                // PSMCT32: 4 bytes/pixel
                let mut pos = 0usize;
                let n_bytes = bytes.len();
                while self.trx_active && pos + 4 <= n_bytes {
                    let cur_x = self.trx_cur_x as usize;
                    let cur_y = self.trx_cur_y as usize;
                    let take = (trx_w - cur_x).min((n_bytes - pos) >> 2);
                    let y = dst_y + cur_y;
                    let row = Psmct32Row::new(dbp, dbw, y);
                    let row_start = usize::from(row.col_row()[0]) * 4;
                    let mut x = dst_x + cur_x;
                    let x_end = x + take;
                    while x < x_end && (x & 7) != 0 {
                        let off = row.offset(x);
                        self.vram[off..off + 4].copy_from_slice(&bytes[pos..pos + 4]);
                        pos += 4;
                        x += 1;
                    }
                    while x + 8 <= x_end {
                        let base = row.block_base(x);
                        // Each horizontal pair occupies 8 bytes in a 16-byte column.
                        let start = base + row_start;
                        let vram = &mut self.vram[start..start + 56];
                        let pairs = bytes[pos..pos + 32].as_chunks::<8>().0;
                        vram[..8].copy_from_slice(&pairs[0]);
                        vram[16..24].copy_from_slice(&pairs[1]);
                        vram[32..40].copy_from_slice(&pairs[2]);
                        vram[48..56].copy_from_slice(&pairs[3]);
                        pos += 32;
                        x += 8;
                    }
                    while x < x_end {
                        let off = row.offset(x);
                        self.vram[off..off + 4].copy_from_slice(&bytes[pos..pos + 4]);
                        pos += 4;
                        x += 1;
                    }
                    self.stats.vram_uploads += take as u64;
                    let next_x = cur_x + take;
                    if next_x >= trx_w {
                        self.trx_cur_x = 0;
                        let next_y = cur_y + 1;
                        self.trx_cur_y = next_y as u32;
                        if next_y >= trx_h {
                            self.trx_active = false;
                        }
                    } else {
                        self.trx_cur_x = next_x as u32;
                    }
                }
            }
            0x13 => {
                // PSMT8: 1 byte/pixel
                let mut pos = 0usize;
                let n_bytes = bytes.len();
                while self.trx_active && pos < n_bytes {
                    let cur_x = self.trx_cur_x as usize;
                    let cur_y = self.trx_cur_y as usize;
                    let take = (trx_w - cur_x).min(n_bytes - pos);
                    let y = dst_y + cur_y;
                    let row = Psmt8Row::new(dbp, dbw, y);
                    let col_row = row.col_row();
                    let mut x = dst_x + cur_x;
                    let x_end = x + take;
                    while x < x_end && (x & 15) != 0 {
                        let off = row.offset(x);
                        self.vram[off] = bytes[pos];
                        pos += 1;
                        x += 1;
                    }
                    while x + 16 <= x_end {
                        let base = row.block_base(x);
                        let blk: &mut [u8; 256] = (&mut self.vram[base..base + 256])
                            .try_into()
                            .expect("256-byte VRAM block");
                        let s: &[u8; 16] =
                            bytes[pos..pos + 16].try_into().expect("16-byte PSMT8 row");
                        crate::asm_kernels::swizzle_psmt8_block(blk, s, col_row);
                        pos += 16;
                        x += 16;
                    }
                    while x < x_end {
                        let off = row.offset(x);
                        self.vram[off] = bytes[pos];
                        pos += 1;
                        x += 1;
                    }
                    self.stats.vram_uploads += take as u64;
                    let next_x = cur_x + take;
                    if next_x >= trx_w {
                        self.trx_cur_x = 0;
                        let next_y = cur_y + 1;
                        self.trx_cur_y = next_y as u32;
                        if next_y >= trx_h {
                            self.trx_active = false;
                        }
                    } else {
                        self.trx_cur_x = next_x as u32;
                    }
                }
            }
            0x14 if (trx_w & 1) == 0 && (self.trx_cur_x & 1) == 0 => {
                // PSMT4: 2 pixels/byte (even row width & cursor)
                let mut pos = 0usize;
                let n_bytes = bytes.len();
                while self.trx_active && pos < n_bytes {
                    let cur_x = self.trx_cur_x as usize;
                    let cur_y = self.trx_cur_y as usize;
                    let take_bytes = ((trx_w - cur_x) >> 1).min(n_bytes - pos);
                    let y = dst_y + cur_y;
                    let row = Psmt4Row::new(dbp, dbw, y);
                    let col_row = row.col_row();
                    let mut x = dst_x + cur_x;
                    let x_end = x + (take_bytes << 1);
                    while x < x_end && (x & 31) != 0 {
                        let b = bytes[pos];
                        pos += 1;
                        for (dx, nib) in [(0usize, b & 0x0F), (1usize, b >> 4)] {
                            let (idx, hi) = row.offset(x + dx);
                            if hi {
                                self.vram[idx] = (self.vram[idx] & 0x0F) | (nib << 4);
                            } else {
                                self.vram[idx] = (self.vram[idx] & 0xF0) | nib;
                            }
                        }
                        x += 2;
                    }
                    while x + 32 <= x_end {
                        let base = row.block_base(x);
                        let blk = &mut self.vram[base..base + 256];
                        let s = &bytes[pos..pos + 16];
                        for i in 0..16 {
                            let b = s[i];
                            let n0 = col_row[i * 2] as usize;
                            let idx0 = n0 >> 1;
                            if (n0 & 1) != 0 {
                                blk[idx0] = (blk[idx0] & 0x0F) | ((b & 0x0F) << 4);
                            } else {
                                blk[idx0] = (blk[idx0] & 0xF0) | (b & 0x0F);
                            }
                            let n1 = col_row[i * 2 + 1] as usize;
                            let idx1 = n1 >> 1;
                            if (n1 & 1) != 0 {
                                blk[idx1] = (blk[idx1] & 0x0F) | (b & 0xF0);
                            } else {
                                blk[idx1] = (blk[idx1] & 0xF0) | (b >> 4);
                            }
                        }
                        pos += 16;
                        x += 32;
                    }
                    while x < x_end {
                        let b = bytes[pos];
                        pos += 1;
                        for (dx, nib) in [(0usize, b & 0x0F), (1usize, b >> 4)] {
                            let (idx, hi) = row.offset(x + dx);
                            if hi {
                                self.vram[idx] = (self.vram[idx] & 0x0F) | (nib << 4);
                            } else {
                                self.vram[idx] = (self.vram[idx] & 0xF0) | nib;
                            }
                        }
                        x += 2;
                    }
                    let take_px = take_bytes << 1;
                    self.stats.vram_uploads += take_px as u64;
                    let next_x = cur_x + take_px;
                    if next_x >= trx_w {
                        self.trx_cur_x = 0;
                        let next_y = cur_y + 1;
                        self.trx_cur_y = next_y as u32;
                        if next_y >= trx_h {
                            self.trx_active = false;
                        }
                    } else {
                        self.trx_cur_x = next_x as u32;
                    }
                }
            }
            0x02 | 0x0A => {
                // PSMCT16 / PSMCT16S: 2 bytes/pixel with 16-pixel block-unrolled fast path
                let is_16s = self.dst_psm == 0x0A;
                let mut pos = 0usize;
                let n_bytes = bytes.len();
                while self.trx_active && pos + 2 <= n_bytes {
                    let cur_x = self.trx_cur_x as usize;
                    let cur_y = self.trx_cur_y as usize;
                    let take = (trx_w - cur_x).min((n_bytes - pos) >> 1);
                    let y = dst_y + cur_y;
                    let row = Psmct16Row::new(dbp, dbw, y, is_16s);
                    let col_row = row.col_row();
                    let mut x = dst_x + cur_x;
                    let x_end = x + take;
                    while x < x_end && (x & 15) != 0 {
                        let off = row.offset(x);
                        self.vram[off] = bytes[pos];
                        self.vram[off + 1] = bytes[pos + 1];
                        pos += 2;
                        x += 1;
                    }
                    while x + 16 <= x_end {
                        let base = row.block_base(x);
                        let blk: &mut [u8; 256] = (&mut self.vram[base..base + 256])
                            .try_into()
                            .expect("256-byte VRAM block");
                        let s: &[u8; 32] = bytes[pos..pos + 32]
                            .try_into()
                            .expect("32-byte PSMCT16 row");
                        crate::asm_kernels::swizzle_psmct16_block(blk, s, y, col_row);
                        pos += 32;
                        x += 16;
                    }
                    while x < x_end {
                        let off = row.offset(x);
                        self.vram[off] = bytes[pos];
                        self.vram[off + 1] = bytes[pos + 1];
                        pos += 2;
                        x += 1;
                    }
                    self.stats.vram_uploads += take as u64;
                    let next_x = cur_x + take;
                    if next_x >= trx_w {
                        self.trx_cur_x = 0;
                        let next_y = cur_y + 1;
                        self.trx_cur_y = next_y as u32;
                        if next_y >= trx_h {
                            self.trx_active = false;
                        }
                    } else {
                        self.trx_cur_x = next_x as u32;
                    }
                }
            }
            _ => {
                for chunk in bytes.as_chunks::<8>().0 {
                    if !self.trx_active {
                        break;
                    }
                    self.write_hwreg_u64(u64::from_le_bytes(*chunk));
                }
            }
        }
    }

    fn write_hwreg_u64(&mut self, value: u64) {
        if !self.trx_active {
            return;
        }
        let dbp = self.dst_base_bytes >> 8;
        let dbw = (self.dst_stride_px >> 6).max(1) as usize;
        let bytes = value.to_le_bytes();
        match self.dst_psm {
            0x01 => {
                // PSMCT24: packed 3-byte RGB stream into low 24 bits of swizzled 32-bit VRAM words
                for &b in &bytes {
                    if !self.trx_active {
                        break;
                    }
                    self.trx_rgb24_buf[self.trx_rgb24_len as usize] = b;
                    self.trx_rgb24_len += 1;
                    if self.trx_rgb24_len == 3 {
                        self.trx_rgb24_len = 0;
                        let x = (self.trx_dst_x + self.trx_cur_x) as usize;
                        let y = (self.trx_dst_y + self.trx_cur_y) as usize;
                        let idx = addr_psmct32_blk(dbp, dbw, x, y);
                        self.vram[idx..idx + 3].copy_from_slice(&self.trx_rgb24_buf);
                        self.stats.vram_uploads += 1;
                        self.advance_trx_cursor();
                    }
                }
            }
            0x02 | 0x0A => {
                // PSMCT16 / PSMCT16S: 4 × 16-bit pixels per 64-bit HWREG write
                for chunk in bytes.as_chunks::<2>().0 {
                    if !self.trx_active {
                        break;
                    }
                    let x = (self.trx_dst_x + self.trx_cur_x) as usize;
                    let y = (self.trx_dst_y + self.trx_cur_y) as usize;
                    let idx = if self.dst_psm == 0x0A {
                        addr_psmct16s_blk(dbp, dbw, x, y)
                    } else {
                        addr_psmct16_blk(dbp, dbw, x, y)
                    };
                    self.vram[idx..idx + 2].copy_from_slice(chunk);
                    self.stats.vram_uploads += 1;
                    self.advance_trx_cursor();
                }
            }
            0x13 => {
                // PSMT8: 8 × 8-bit palette indices per 64-bit HWREG write
                for &b in &bytes {
                    if !self.trx_active {
                        break;
                    }
                    let x = (self.trx_dst_x + self.trx_cur_x) as usize;
                    let y = (self.trx_dst_y + self.trx_cur_y) as usize;
                    let idx = addr_psmt8_blk(dbp, dbw, x, y);
                    self.vram[idx] = b;
                    self.stats.vram_uploads += 1;
                    self.advance_trx_cursor();
                }
            }
            0x14 => {
                // PSMT4: 16 × 4-bit palette indices (8 bytes) per 64-bit HWREG write
                for &b in &bytes {
                    for nib in [b & 0x0F, b >> 4] {
                        if !self.trx_active {
                            break;
                        }
                        let x = (self.trx_dst_x + self.trx_cur_x) as usize;
                        let y = (self.trx_dst_y + self.trx_cur_y) as usize;
                        let (idx, hi) = addr_psmt4_blk(dbp, dbw, x, y);
                        if hi {
                            self.vram[idx] = (self.vram[idx] & 0x0F) | (nib << 4);
                        } else {
                            self.vram[idx] = (self.vram[idx] & 0xF0) | nib;
                        }
                        self.stats.vram_uploads += 1;
                        self.advance_trx_cursor();
                    }
                }
            }
            0x1B => {
                // PSMT8H: 8 bytes written into alpha byte (byte 3) of swizzled 32-bit VRAM words
                for &b in &bytes {
                    if !self.trx_active {
                        break;
                    }
                    let x = (self.trx_dst_x + self.trx_cur_x) as usize;
                    let y = (self.trx_dst_y + self.trx_cur_y) as usize;
                    let idx = addr_psmct32_blk(dbp, dbw, x, y) + 3;
                    self.vram[idx] = b;
                    self.stats.vram_uploads += 1;
                    self.advance_trx_cursor();
                }
            }
            0x24 | 0x2C => {
                // PSMT4HL / PSMT4HH: 16 nibbles into low or high nibble of alpha byte
                let high = self.dst_psm == 0x2C;
                for &b in &bytes {
                    for nib in [b & 0x0F, b >> 4] {
                        if !self.trx_active {
                            break;
                        }
                        let x = (self.trx_dst_x + self.trx_cur_x) as usize;
                        let y = (self.trx_dst_y + self.trx_cur_y) as usize;
                        let idx = addr_psmct32_blk(dbp, dbw, x, y) + 3;
                        if high {
                            self.vram[idx] = (self.vram[idx] & 0x0F) | (nib << 4);
                        } else {
                            self.vram[idx] = (self.vram[idx] & 0xF0) | nib;
                        }
                        self.stats.vram_uploads += 1;
                        self.advance_trx_cursor();
                    }
                }
            }
            _ => {
                // PSMCT32: 2 RGBA pixels per 64-bit HWREG write
                for chunk in bytes.as_chunks::<4>().0 {
                    if !self.trx_active {
                        break;
                    }
                    let x = (self.trx_dst_x + self.trx_cur_x) as usize;
                    let y = (self.trx_dst_y + self.trx_cur_y) as usize;
                    let idx = addr_psmct32_blk(dbp, dbw, x, y);
                    self.vram[idx..idx + 4].copy_from_slice(chunk);
                    self.stats.vram_uploads += 1;
                    self.advance_trx_cursor();
                }
            }
        }
    }

    #[inline]
    fn advance_trx_cursor(&mut self) {
        self.trx_cur_x += 1;
        if self.trx_cur_x >= self.trx_w {
            self.trx_cur_x = 0;
            self.trx_cur_y += 1;
            if self.trx_cur_y >= self.trx_h {
                self.trx_active = false;
            }
        }
    }

    #[inline]
    fn record_disp_fb(&mut self, base: usize) {
        if self.seen_disp_fbs[0] != Some(base) && self.seen_disp_fbs[1] != Some(base) {
            self.seen_disp_fbs[1] = self.seen_disp_fbs[0];
            self.seen_disp_fbs[0] = Some(base);
        }
    }

    #[inline(always)]
    fn should_skip_sw_raster_prim(&self, _prim: PrimKind) -> bool {
        // When hardware Vulkan rasterization is active, both the primary display framebuffer
        // and live offscreen RTTs (car/road reflections, bloom, motion blur, Z-clears) execute
        // natively on the GPU, so CPU software rasterization can be bypassed completely.
        self.skip_main_fb_sw_raster
    }

    fn push_vertex(&mut self, raw_x_fixed: i32, raw_y_fixed: i32, z: u32, kick: bool) {
        let xy_off = self.active_xy_offset();
        let attrs = self.active_prim_attrs();
        let (u, v_tex, q_vert) = if ((attrs >> 8) & 1) != 0 {
            let tex0 = self.active_tex0();
            (
                self.current_uv_px.0 / (tex0.width.max(1) as f32),
                self.current_uv_px.1 / (tex0.height.max(1) as f32),
                1.0f32,
            )
        } else {
            let q = if self.current_q != 0.0 && self.current_q.is_finite() {
                self.current_q
            } else {
                1.0
            };
            (self.current_st.0 / q, self.current_st.1 / q, q)
        };
        // In Interlaced FRAME mode (SMODE2.INT=1, FFMD=1, half-height 640x224/256 fields),
        // PS2 titles shift XYOFFSET.OFY by +8 subpixels (+0.5 px) on odd fields to cancel
        // CRT 480i scanline interlacing. On progressive host displays, removing that exact
        // 0.5-pixel field jitter locks even/odd fields together (zero vertical screen bounce).
        let ofy = match self.deinterlace_mode {
            DeinterlaceMode::Auto => {
                if (self.priv_regs.smode2 & 0x3) == 0x3 && (xy_off.1 & 0xF) == 8 {
                    xy_off.1 - 8
                } else {
                    xy_off.1
                }
            }
            DeinterlaceMode::Off => xy_off.1,
            DeinterlaceMode::Bob => {
                if (self.priv_regs.smode2 & 1) != 0 {
                    if (xy_off.1 & 0xF) == 8 {
                        xy_off.1 - 8
                    } else if self.field_odd() {
                        xy_off.1 + 8
                    } else {
                        xy_off.1
                    }
                } else {
                    xy_off.1
                }
            }
        };
        let rel_x = raw_x_fixed - xy_off.0;
        let rel_y = raw_y_fixed - ofy;
        let v = Vertex {
            x: rel_x >> 4,
            y: rel_y >> 4,
            fx: (rel_x as f32) * 0.0625,
            fy: (rel_y as f32) * 0.0625,
            z,
            rgba: self.current_rgba,
            u,
            v: v_tex,
            q: q_vert,
            fog: self.current_fog,
        };

        let kind = PrimKind::from_bits(self.prim_raw as u8);
        let gouraud = ((attrs >> 3) & 1) != 0;
        let skip_sw = self.should_skip_sw_raster_prim(kind);

        match kind {
            PrimKind::Point => {
                self.vertex_queue[0] = v;
                self.vertex_len = 1;
                if kick {
                    let pixels = if skip_sw { 0 } else { self.raster_point(v) };
                    self.record_draw(
                        kind,
                        gouraud,
                        1,
                        [v, Vertex::default(), Vertex::default()],
                        pixels,
                    );
                }
                self.vertex_len = 0;
            }
            PrimKind::Line | PrimKind::Sprite => {
                self.vertex_queue[self.vertex_len.min(1)] = v;
                self.vertex_len += 1;
                if self.vertex_len >= 2 {
                    let v0 = self.vertex_queue[0];
                    let v1 = self.vertex_queue[1];
                    if kick {
                        let pixels = if skip_sw {
                            0
                        } else if kind == PrimKind::Sprite {
                            self.raster_sprite(v0, v1)
                        } else {
                            self.raster_line(v0, v1)
                        };
                        self.record_draw(kind, gouraud, 2, [v0, v1, Vertex::default()], pixels);
                    }
                    self.vertex_len = 0;
                }
            }
            PrimKind::LineStrip => {
                if self.vertex_len == 0 {
                    self.vertex_queue[0] = v;
                    self.vertex_len = 1;
                } else {
                    let v0 = self.vertex_queue[0];
                    if kick {
                        let pixels = if skip_sw { 0 } else { self.raster_line(v0, v) };
                        self.record_draw(kind, gouraud, 2, [v0, v, Vertex::default()], pixels);
                    }
                    self.vertex_queue[0] = v;
                }
            }
            PrimKind::Triangle => {
                self.vertex_queue[self.vertex_len.min(2)] = v;
                self.vertex_len += 1;
                if self.vertex_len >= 3 {
                    let verts = self.vertex_queue;
                    if kick {
                        let pixels = if skip_sw {
                            0
                        } else {
                            self.raster_triangle(verts[0], verts[1], verts[2], gouraud)
                        };
                        self.record_draw(kind, gouraud, 3, verts, pixels);
                    }
                    self.vertex_len = 0;
                }
            }
            PrimKind::TriStrip => {
                if self.vertex_len < 2 {
                    self.vertex_queue[self.vertex_len] = v;
                    self.vertex_len += 1;
                } else {
                    let v0 = self.vertex_queue[0];
                    let v1 = self.vertex_queue[1];
                    if kick {
                        let pixels = if skip_sw {
                            0
                        } else {
                            self.raster_triangle(v0, v1, v, gouraud)
                        };
                        self.record_draw(kind, gouraud, 3, [v0, v1, v], pixels);
                    }
                    self.vertex_queue[0] = v1;
                    self.vertex_queue[1] = v;
                }
            }
            PrimKind::TriFan => {
                if self.vertex_len < 2 {
                    self.vertex_queue[self.vertex_len] = v;
                    self.vertex_len += 1;
                } else {
                    let v0 = self.vertex_queue[0];
                    let v1 = self.vertex_queue[1];
                    if kick {
                        let pixels = if skip_sw {
                            0
                        } else {
                            self.raster_triangle(v0, v1, v, gouraud)
                        };
                        self.record_draw(kind, gouraud, 3, [v0, v1, v], pixels);
                    }
                    self.vertex_queue[1] = v;
                }
            }
            PrimKind::Reserved => {}
        }
    }

    fn record_draw(
        &mut self,
        prim: PrimKind,
        gouraud: bool,
        vertex_count: u8,
        vertices: [Vertex; 3],
        pixels_written: u32,
    ) {
        self.stats.draw_calls += 1;
        self.stats.pixels_rasterized += pixels_written as u64;
        if self.draw_calls.len() < MAX_CAPTURED_DRAW_CALLS {
            let attrs = self.active_prim_attrs();
            let textured = ((attrs >> 4) & 1) != 0;
            let fog_enable = ((attrs >> 5) & 1) != 0;
            let alpha_blend = ((attrs >> 6) & 1) != 0;
            let (fb_base_bytes, fb_width, fb_mask) = self.active_fb();
            let fb_psm = self.active_fb_psm();
            let tex0 = self.active_tex0();
            let (clut_id, clut_hash) =
                if textured && matches!(tex0.psm, 0x13 | 0x14 | 0x1B | 0x24 | 0x2C) {
                    self.snapshot_active_clut()
                } else {
                    (u16::MAX, 0)
                };
            let texture_uploaded = textured && self.texture_uploaded(&tex0);
            self.record_framebuffer_write(fb_base_bytes, fb_mask);
            let dc_idx = self.draw_calls.len() as u32;
            if textured && !matches!(tex0.psm, 0x30 | 0x31 | 0x32 | 0x3A) {
                self.record_live_texture(tex0, clut_hash, dc_idx, dc_idx);
            }
            self.draw_calls.push(DrawCallRecord {
                index: self.stats.draw_calls,
                prim,
                gouraud,
                textured,
                alpha_blend,
                fog_enable,
                fog_col: self.fog_col,
                tex0,
                tex1: self.active_tex1(),
                clamp_1: self.active_clamp(),
                alpha_1: self.active_alpha(),
                test_1: self.active_test(),
                zbuf_1: self.active_zbuf(),
                scissor: self.active_scissor(),
                fb_base_bytes,
                fb_width,
                fb_psm,
                fb_mask,
                tex_a: self.tex_a,
                tex_a_aem: self.tex_a_aem,
                vram_gen: self.vram_gen,
                texture_uploaded,
                clut_id,
                clut_hash,
                tex_snap_id: u16::MAX,
                state_seq: self.state_seq,
                vertex_count,
                vertices,
                pixels_written,
                fast_vert_start: 0,
                fast_vert_len: 0,
            });
        }
    }

    #[inline]
    fn read_z(&self, x: usize, y: usize) -> u32 {
        let zbuf = if self.is_ctxt2() {
            self.ctx2.zbuf
        } else {
            self.zbuf_1
        };
        let (fb_base, fb_w, _) = self.active_fb();
        if zbuf.zbp_bytes != fb_base {
            let zbp_blk = zbuf.zbp_bytes >> 8;
            let zbw = (fb_w >> 6).max(1) as usize;
            return match zbuf.psm {
                0x02 => {
                    let off = addr_psmct16_blk(zbp_blk, zbw, x, y);
                    u16::from_le_bytes([self.vram[off], self.vram[off + 1]]) as u32
                }
                0x0A => {
                    let off = addr_psmct16s_blk(zbp_blk, zbw, x, y);
                    u16::from_le_bytes([self.vram[off], self.vram[off + 1]]) as u32
                }
                0x01 => {
                    let off = addr_psmct32_blk(zbp_blk, zbw, x, y);
                    u32::from_le_bytes([self.vram[off], self.vram[off + 1], self.vram[off + 2], 0])
                }
                _ => {
                    let off = addr_psmct32_blk(zbp_blk, zbw, x, y);
                    u32::from_le_bytes([
                        self.vram[off],
                        self.vram[off + 1],
                        self.vram[off + 2],
                        self.vram[off + 3],
                    ])
                }
            };
        }
        let px_idx = y * (fb_w as usize) + x;
        self.zbuf_shadow.get(px_idx).copied().unwrap_or(0)
    }

    #[inline]
    fn write_z(&mut self, x: usize, y: usize, z: u32) {
        let zbuf = if self.is_ctxt2() {
            self.ctx2.zbuf
        } else {
            self.zbuf_1
        };
        if zbuf.zmsk {
            return;
        }
        let (fb_base, fb_w, _) = self.active_fb();
        if zbuf.zbp_bytes != fb_base {
            let zbp_blk = zbuf.zbp_bytes >> 8;
            let zbw = (fb_w >> 6).max(1) as usize;
            match zbuf.psm {
                0x02 => {
                    let off = addr_psmct16_blk(zbp_blk, zbw, x, y);
                    self.vram[off..off + 2].copy_from_slice(&(z as u16).to_le_bytes());
                }
                0x0A => {
                    let off = addr_psmct16s_blk(zbp_blk, zbw, x, y);
                    self.vram[off..off + 2].copy_from_slice(&(z as u16).to_le_bytes());
                }
                0x01 => {
                    let off = addr_psmct32_blk(zbp_blk, zbw, x, y);
                    let b = z.to_le_bytes();
                    self.vram[off..off + 3].copy_from_slice(&b[0..3]);
                }
                _ => {
                    let off = addr_psmct32_blk(zbp_blk, zbw, x, y);
                    self.vram[off..off + 4].copy_from_slice(&z.to_le_bytes());
                }
            }
        } else {
            let px_idx = y * (fb_w as usize) + x;
            let needed = (fb_w as usize) * (self.fb_height as usize);
            if self.zbuf_shadow.len() < needed {
                self.zbuf_shadow.resize(needed, 0);
            }
            if px_idx < self.zbuf_shadow.len() {
                self.zbuf_shadow[px_idx] = z;
            }
        }
    }

    /// Clears the software Z-buffer to `0` (PS2 Reverse-Z farthest depth).
    pub fn clear_zbuffer(&mut self) {
        let pixels = (self.fb_width as usize) * (self.fb_height as usize);
        if self.zbuf_1.zbp_bytes != self.fb_base_bytes {
            let bpp = if matches!(self.zbuf_1.psm, 0x02 | 0x0A) {
                2
            } else {
                4
            };
            let end = (self.zbuf_1.zbp_bytes + pixels * bpp).min(self.vram.len());
            if self.zbuf_1.zbp_bytes < end {
                self.vram[self.zbuf_1.zbp_bytes..end].fill(0);
            }
        }
        self.zbuf_shadow.fill(0);
    }

    #[inline]
    fn write_pixel_clipped(&mut self, x: i32, y: i32, z: u32, rgba: [u8; 4]) -> bool {
        let (sx0, sy0, sx1, sy1) = self.active_scissor();
        if x < sx0 || x > sx1 || y < sy0 || y > sy1 {
            return false;
        }
        let (fb_base, fb_w, fb_mask) = self.active_fb();
        if x < 0 || y < 0 || x >= fb_w as i32 || y >= self.fb_height as i32 {
            return false;
        }
        let test = self.active_test();
        let alpha_ok = test.passes_alpha(rgba[3]);
        if !alpha_ok && test.afail == 0 {
            return false;
        }
        let xu = x as usize;
        let yu = y as usize;
        if test.zte {
            let dst_z = self.read_z(xu, yu);
            if !test.passes_depth(z, dst_z) {
                return false;
            }
        }
        let write_fb = alpha_ok || test.afail == 1 || test.afail == 3;
        let write_zb = alpha_ok || test.afail == 2;
        if write_zb && test.zte {
            self.write_z(xu, yu, z);
        }
        if !write_fb {
            return false;
        }
        let fb_psm = self.active_fb_psm();
        let fbp_blk = fb_base >> 8;
        let fbw_pages = (fb_w >> 6).max(1) as usize;
        if fb_mask == 0xFFFF_FFFF {
            return true;
        }
        let attrs = self.active_prim_attrs();
        let abe = ((attrs >> 6) & 1) != 0;
        if fb_psm == 0x02 || fb_psm == 0x0A {
            let off16 = if fb_psm == 0x0A {
                addr_psmct16s_blk(fbp_blk, fbw_pages, xu, yu)
            } else {
                addr_psmct16_blk(fbp_blk, fbw_pages, xu, yu)
            };
            let dst_p = u16::from_le_bytes([self.vram[off16], self.vram[off16 + 1]]);
            let dst = [
                ((dst_p & 0x1F) as u8) << 3,
                (((dst_p >> 5) & 0x1F) as u8) << 3,
                (((dst_p >> 10) & 0x1F) as u8) << 3,
                if (dst_p & 0x8000) != 0 { 0x80 } else { 0 },
            ];
            let blended = if abe {
                self.active_alpha().blend(rgba, dst)
            } else {
                rgba
            };
            let src_p = ((blended[0] >> 3) as u16)
                | (((blended[1] >> 3) as u16) << 5)
                | (((blended[2] >> 3) as u16) << 10)
                | if !alpha_ok && test.afail == 3 {
                    dst_p & 0x8000
                } else if blended[3] >= 0x80 {
                    0x8000
                } else {
                    0
                };
            let out_p = if fb_mask != 0 {
                let m16 = fb_mask_to_u16(fb_mask);
                (dst_p & m16) | (src_p & !m16)
            } else {
                src_p
            };
            self.vram[off16..off16 + 2].copy_from_slice(&out_p.to_le_bytes());
            return true;
        }
        let offset = addr_psmct32_blk(fbp_blk, fbw_pages, xu, yu);
        let dst = [
            self.vram[offset],
            self.vram[offset + 1],
            self.vram[offset + 2],
            self.vram[offset + 3],
        ];
        let blended = if abe {
            self.active_alpha().blend(rgba, dst)
        } else {
            rgba
        };
        let final_rgba = if fb_mask != 0 {
            let mask_b = fb_mask.to_le_bytes();
            [
                (dst[0] & mask_b[0]) | (blended[0] & !mask_b[0]),
                (dst[1] & mask_b[1]) | (blended[1] & !mask_b[1]),
                (dst[2] & mask_b[2]) | (blended[2] & !mask_b[2]),
                (dst[3] & mask_b[3]) | (blended[3] & !mask_b[3]),
            ]
        } else {
            blended
        };
        if !alpha_ok && test.afail == 3 {
            // RGB_ONLY: preserve destination alpha
            self.vram[offset..offset + 3].copy_from_slice(&final_rgba[..3]);
        } else {
            self.vram[offset..offset + 4].copy_from_slice(&final_rgba);
        }
        true
    }

    fn raster_point(&mut self, v: Vertex) -> u32 {
        u32::from(self.write_pixel_clipped(v.x, v.y, v.z, v.rgba))
    }

    /// Fast pre-clipped pixel write using hoisted row swizzle & per-draw state (zero per-pixel lookups).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn write_pixel_hoisted(
        &mut self,
        xu: usize,
        yu: usize,
        fbp_blk: usize,
        fbw_pages: usize,
        fb_psm: u8,
        zbp_blk: usize,
        z_psm: u8,
        z_shadow_row: usize,
        fb_row: &Psmct32Row,
        z_row: &Psmct32Row,
        z_in_vram: bool,
        zbuf_zmsk: bool,
        fb_mask: u32,
        abe: bool,
        alpha: Alpha1State,
        test: Test1State,
        z: u32,
        rgba: [u8; 4],
    ) -> bool {
        let alpha_ok = test.passes_alpha(rgba[3]);
        if !alpha_ok && test.afail == 0 {
            return false;
        }
        if test.zte {
            let dst_z = if z_in_vram {
                match z_psm {
                    0x02 => {
                        let off = addr_psmct16_blk(zbp_blk, fbw_pages, xu, yu);
                        u16::from_le_bytes([self.vram[off], self.vram[off + 1]]) as u32
                    }
                    0x0A => {
                        let off = addr_psmct16s_blk(zbp_blk, fbw_pages, xu, yu);
                        u16::from_le_bytes([self.vram[off], self.vram[off + 1]]) as u32
                    }
                    0x01 => {
                        let off = z_row.offset(xu);
                        u32::from_le_bytes([
                            self.vram[off],
                            self.vram[off + 1],
                            self.vram[off + 2],
                            0,
                        ])
                    }
                    _ => {
                        let off = z_row.offset(xu);
                        u32::from_le_bytes([
                            self.vram[off],
                            self.vram[off + 1],
                            self.vram[off + 2],
                            self.vram[off + 3],
                        ])
                    }
                }
            } else {
                self.zbuf_shadow
                    .get(z_shadow_row + xu)
                    .copied()
                    .unwrap_or(0)
            };
            if !test.passes_depth(z, dst_z) {
                return false;
            }
        }
        let write_fb = alpha_ok || test.afail == 1 || test.afail == 3;
        let write_zb = alpha_ok || test.afail == 2;
        if write_zb && test.zte && !zbuf_zmsk {
            if z_in_vram {
                match z_psm {
                    0x02 => {
                        let off = addr_psmct16_blk(zbp_blk, fbw_pages, xu, yu);
                        self.vram[off..off + 2].copy_from_slice(&(z as u16).to_le_bytes());
                    }
                    0x0A => {
                        let off = addr_psmct16s_blk(zbp_blk, fbw_pages, xu, yu);
                        self.vram[off..off + 2].copy_from_slice(&(z as u16).to_le_bytes());
                    }
                    0x01 => {
                        let off = z_row.offset(xu);
                        let b = z.to_le_bytes();
                        self.vram[off..off + 3].copy_from_slice(&b[0..3]);
                    }
                    _ => {
                        let off = z_row.offset(xu);
                        self.vram[off..off + 4].copy_from_slice(&z.to_le_bytes());
                    }
                }
            } else if z_shadow_row + xu < self.zbuf_shadow.len() {
                self.zbuf_shadow[z_shadow_row + xu] = z;
            }
        }
        if !write_fb {
            return false;
        }
        if fb_mask == 0xFFFF_FFFF {
            return true;
        }
        if fb_psm == 0x02 || fb_psm == 0x0A {
            let off16 = if fb_psm == 0x0A {
                addr_psmct16s_blk(fbp_blk, fbw_pages, xu, yu)
            } else {
                addr_psmct16_blk(fbp_blk, fbw_pages, xu, yu)
            };
            let dst_p = u16::from_le_bytes([self.vram[off16], self.vram[off16 + 1]]);
            let blended = if abe {
                let dst = [
                    ((dst_p & 0x1F) as u8) << 3,
                    (((dst_p >> 5) & 0x1F) as u8) << 3,
                    (((dst_p >> 10) & 0x1F) as u8) << 3,
                    if (dst_p & 0x8000) != 0 { 0x80 } else { 0 },
                ];
                alpha.blend(rgba, dst)
            } else {
                rgba
            };
            let src_p = ((blended[0] >> 3) as u16)
                | (((blended[1] >> 3) as u16) << 5)
                | (((blended[2] >> 3) as u16) << 10)
                | if !alpha_ok && test.afail == 3 {
                    dst_p & 0x8000
                } else if blended[3] >= 0x80 {
                    0x8000
                } else {
                    0
                };
            let out_p = if fb_mask != 0 {
                let m16 = fb_mask_to_u16(fb_mask);
                (dst_p & m16) | (src_p & !m16)
            } else {
                src_p
            };
            self.vram[off16..off16 + 2].copy_from_slice(&out_p.to_le_bytes());
            return true;
        }
        let offset = fb_row.offset(xu);
        let final_rgba = if !abe && fb_mask == 0 {
            rgba
        } else {
            let dst = [
                self.vram[offset],
                self.vram[offset + 1],
                self.vram[offset + 2],
                self.vram[offset + 3],
            ];
            let blended = if abe { alpha.blend(rgba, dst) } else { rgba };
            if fb_mask != 0 {
                let mask_b = fb_mask.to_le_bytes();
                [
                    (dst[0] & mask_b[0]) | (blended[0] & !mask_b[0]),
                    (dst[1] & mask_b[1]) | (blended[1] & !mask_b[1]),
                    (dst[2] & mask_b[2]) | (blended[2] & !mask_b[2]),
                    (dst[3] & mask_b[3]) | (blended[3] & !mask_b[3]),
                ]
            } else {
                blended
            }
        };
        if !alpha_ok && test.afail == 3 {
            self.vram[offset..offset + 3].copy_from_slice(&final_rgba[..3]);
        } else {
            self.vram[offset..offset + 4].copy_from_slice(&final_rgba);
        }
        true
    }

    /// A complete 8×8 PSMCT32 block is contiguous even when the page wraps
    /// around VRAM. Only the clipped borders need per-pixel addressing.
    fn fill_color_rect(
        &mut self,
        base: usize,
        pages: usize,
        xs: std::ops::Range<usize>,
        ys: std::ops::Range<usize>,
        color: [u8; 4],
    ) {
        let left = xs.start.next_multiple_of(8).min(xs.end);
        let right = (xs.end & !7).max(left);
        let mut y = ys.start;
        while y < ys.end {
            let row = Psmct32Row::new(base, pages, y);
            if y & 7 == 0 && y + 8 <= ys.end && left < right {
                for x in (left..right).step_by(8) {
                    let off = row.block_base(x);
                    self.vram[off..off + 256].as_chunks_mut::<4>().0.fill(color);
                }
                if left != xs.start || right != xs.end {
                    for yy in y..y + 8 {
                        let edge = Psmct32Row::new(base, pages, yy);
                        for x in (xs.start..left).chain(right..xs.end) {
                            let off = edge.offset(x);
                            self.vram[off..off + 4].copy_from_slice(&color);
                        }
                    }
                }
                y += 8;
            } else {
                for x in xs.clone() {
                    let off = row.offset(x);
                    self.vram[off..off + 4].copy_from_slice(&color);
                }
                y += 1;
            }
        }
    }

    /// Fast horizontal span sprite rasterizer with hoisted row swizzling & incremental UV stepping.
    fn raster_sprite(&mut self, v0: Vertex, v1: Vertex) -> u32 {
        let scissor = self.active_scissor();
        let (fb_base, fb_w, fb_mask) = self.active_fb();
        let test = self.active_test();
        let x_min = v0.x.min(v1.x).max(scissor.0).max(0);
        let x_max = v0.x.max(v1.x).min(scissor.2 + 1).min(fb_w as i32);
        let y_min = v0.y.min(v1.y).max(scissor.1).max(0);
        let y_max = v0.y.max(v1.y).min(scissor.3 + 1).min(self.fb_height as i32);

        if x_min >= x_max || y_min >= y_max {
            return 0;
        }

        let color = v1.rgba;
        let attrs = self.active_prim_attrs();
        let textured = ((attrs >> 4) & 1) != 0;
        let alpha_blend = ((attrs >> 6) & 1) != 0;
        let fbp_blk = fb_base >> 8;
        let fbw_pages = (fb_w >> 6).max(1) as usize;
        let zbuf = self.active_zbuf();
        let z_in_vram = zbuf.zbp_bytes != fb_base;
        let zbp_blk = zbuf.zbp_bytes >> 8;
        if !z_in_vram && test.zte && !zbuf.zmsk {
            let needed = (fb_w as usize) * (self.fb_height as usize);
            if self.zbuf_shadow.len() < needed {
                self.zbuf_shadow.resize(needed, 0);
            }
        }

        let fb_psm = self.active_fb_psm();
        let fb_is_16 = fb_psm == 0x02 || fb_psm == 0x0A;

        // Fast Path 1: Opaque flat sprite / full-screen color clear (+ optional Z-always clear!)
        if !fb_is_16 && !test.ate && !textured && !alpha_blend && (!test.zte || test.ztst == 1) {
            let write_z = test.zte && !zbuf.zmsk;
            let write_c = fb_mask == 0;
            if write_c || fb_mask == 0xFFFF_FFFF {
                let span = (x_max - x_min) as u32;
                let total = span * ((y_max - y_min) as u32);
                if !write_z {
                    if write_c {
                        self.fill_color_rect(
                            fbp_blk,
                            fbw_pages,
                            x_min as usize..x_max as usize,
                            y_min as usize..y_max as usize,
                            color,
                        );
                    }
                    return total;
                }
                let z_bytes = v1.z.to_le_bytes();
                let z16_bytes = (v1.z as u16).to_le_bytes();
                for y in y_min..y_max {
                    let yu = y as usize;
                    let fb_row = Psmct32Row::new(fbp_blk, fbw_pages, yu);
                    let z_row = Psmct32Row::new(zbp_blk, fbw_pages, yu);
                    let z_shadow_row = yu * (fb_w as usize);
                    for x in x_min..x_max {
                        let xu = x as usize;
                        if z_in_vram {
                            match zbuf.psm {
                                0x02 => {
                                    let zoff = addr_psmct16_blk(zbp_blk, fbw_pages, xu, yu);
                                    self.vram[zoff..zoff + 2].copy_from_slice(&z16_bytes);
                                }
                                0x0A => {
                                    let zoff = addr_psmct16s_blk(zbp_blk, fbw_pages, xu, yu);
                                    self.vram[zoff..zoff + 2].copy_from_slice(&z16_bytes);
                                }
                                0x01 => {
                                    let zoff = z_row.offset(xu);
                                    self.vram[zoff..zoff + 3].copy_from_slice(&z_bytes[0..3]);
                                }
                                _ => {
                                    let zoff = z_row.offset(xu);
                                    self.vram[zoff..zoff + 4].copy_from_slice(&z_bytes);
                                }
                            }
                        } else {
                            self.zbuf_shadow[z_shadow_row + xu] = v1.z;
                        }
                        if write_c {
                            let off = fb_row.offset(xu);
                            self.vram[off..off + 4].copy_from_slice(&color);
                        }
                    }
                }
                return total;
            }
        }

        let alpha = self.active_alpha();
        let tex0 = self.active_tex0();
        let clamp = self.active_clamp();
        let tex_w = tex0.width.max(1);
        let tex_h = tex0.height.max(1);
        let tex_wf = tex_w as f32;
        let tex_hf = tex_h as f32;
        let dx = (v1.x - v0.x) as f32;
        let dy = (v1.y - v0.y) as f32;
        let du = if dx.abs() > 0.0 {
            (v1.u - v0.u) / dx
        } else {
            0.0
        };
        let dv = if dy.abs() > 0.0 {
            (v1.v - v0.v) / dy
        } else {
            0.0
        };
        let u_start = v0.u + ((x_min - v0.x) as f32) * du;
        let mut v_coord = v0.v + ((y_min - v0.y) as f32) * dv;

        let tex_tbp = tex0.tbp0_bytes >> 8;
        let tex_tbw = (tex0.tbw_px >> 6).max(1) as usize;
        let tex_is_32_or_24 = tex0.psm == 0x00 || tex0.psm == 0x01;

        // Fast Path 2: Hoisted fixed-point 16.16 PSMCT32 textured span (offscreen RTT blur/bloom passes)
        if !fb_is_16
            && textured
            && tex0.psm == 0x00
            && !test.ate
            && (!test.zte || (test.ztst == 1 && zbuf.zmsk))
            && fb_mask == 0
            && clamp.wms <= 1
            && clamp.wmt <= 1
            && tex_w.is_power_of_two()
            && tex0.tfx <= 1
        {
            let u_mask = tex_w - 1;
            let u_max_i = (tex_w - 1) as i32;
            let u_repeat = clamp.wms == 0;
            let du_fp = ((du * tex_wf) * 65536.0) as i32;
            let u_start_fp = ((u_start * tex_wf) * 65536.0) as i32;
            let dv_fp = ((dv * tex_hf) * 65536.0) as i32;
            let mut v_fp = ((v_coord * tex_hf) * 65536.0) as i32;
            let span = (x_max - x_min) as u32;
            let total = span * ((y_max - y_min) as u32);
            let is_decal = tex0.tfx == 1;
            let tcc = tex0.tcc;
            let c0 = color[0] as u32;
            let c1 = color[1] as u32;
            let c2 = color[2] as u32;
            let c3 = color[3] as u32;

            for y in y_min..y_max {
                let yu = y as usize;
                let fb_row = Psmct32Row::new(fbp_blk, fbw_pages, yu);
                let ty = clamp.wrap_v(v_fp >> 16, tex_h) as usize;
                let tex_row = Psmct32Row::new(tex_tbp, tex_tbw, ty);
                let mut u_fp = u_start_fp;
                for x in x_min..x_max {
                    let xu = x as usize;
                    let tx = if u_repeat {
                        ((u_fp >> 16) as u32 & u_mask) as usize
                    } else {
                        (u_fp >> 16).clamp(0, u_max_i) as usize
                    };
                    let toff = tex_row.offset(tx);
                    let texel = [
                        self.vram[toff],
                        self.vram[toff + 1],
                        self.vram[toff + 2],
                        self.vram[toff + 3],
                    ];
                    let src = if is_decal {
                        [
                            texel[0],
                            texel[1],
                            texel[2],
                            if tcc { texel[3] } else { color[3] },
                        ]
                    } else {
                        [
                            (((texel[0] as u32) * c0) >> 7).min(255) as u8,
                            (((texel[1] as u32) * c1) >> 7).min(255) as u8,
                            (((texel[2] as u32) * c2) >> 7).min(255) as u8,
                            if tcc {
                                (((texel[3] as u32) * c3) >> 7).min(255) as u8
                            } else {
                                color[3]
                            },
                        ]
                    };
                    let foff = fb_row.offset(xu);
                    let out_px = if alpha_blend {
                        let dst = [
                            self.vram[foff],
                            self.vram[foff + 1],
                            self.vram[foff + 2],
                            self.vram[foff + 3],
                        ];
                        alpha.blend(src, dst)
                    } else {
                        src
                    };
                    self.vram[foff..foff + 4].copy_from_slice(&out_px);
                    u_fp = u_fp.wrapping_add(du_fp);
                }
                v_fp = v_fp.wrapping_add(dv_fp);
            }
            return total;
        }
        let mut total = 0u32;
        for y in y_min..y_max {
            let yu = y as usize;
            let fb_row = Psmct32Row::new(fbp_blk, fbw_pages, yu);
            let z_row = Psmct32Row::new(zbp_blk, fbw_pages, yu);
            let z_shadow_row = yu * (fb_w as usize);
            let ty = if textured {
                let vf = v_coord * tex_hf;
                let vi = vf as i32 - i32::from(vf < 0.0 && (vf as i32 as f32) != vf);
                clamp.wrap_v(vi, tex_h) as usize
            } else {
                0
            };
            let tex_row = Psmct32Row::new(tex_tbp, tex_tbw, ty);
            let mut u_coord = u_start;
            for x in x_min..x_max {
                let xu = x as usize;
                let px_color = if textured {
                    let uf = u_coord * tex_wf;
                    let ui = uf as i32 - i32::from(uf < 0.0 && (uf as i32 as f32) != uf);
                    let tx = clamp.wrap_u(ui, tex_w) as usize;
                    let texel = if tex_is_32_or_24 {
                        let toff = tex_row.offset(tx);
                        let r = self.vram[toff];
                        let g = self.vram[toff + 1];
                        let b = self.vram[toff + 2];
                        let a = if tex0.psm == 0x01 {
                            if !self.tex_a_aem || (r | g | b) != 0 {
                                self.tex_a.0
                            } else {
                                0
                            }
                        } else {
                            self.vram[toff + 3]
                        };
                        [r, g, b, a]
                    } else {
                        self.read_texel_at(&tex0, tx, ty)
                    };
                    Self::shade_texel(&tex0, texel, color)
                } else {
                    color
                };
                if self.write_pixel_hoisted(
                    xu,
                    yu,
                    fbp_blk,
                    fbw_pages,
                    fb_psm,
                    zbp_blk,
                    zbuf.psm,
                    z_shadow_row,
                    &fb_row,
                    &z_row,
                    z_in_vram,
                    zbuf.zmsk,
                    fb_mask,
                    alpha_blend,
                    alpha,
                    test,
                    v1.z,
                    px_color,
                ) {
                    total += 1;
                }
                u_coord += du;
            }
            v_coord += dv;
        }
        total
    }

    fn raster_line(&mut self, v0: Vertex, v1: Vertex) -> u32 {
        let mut x0 = v0.x;
        let mut y0 = v0.y;
        let x1 = v1.x;
        let y1 = v1.y;
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut count = 0u32;

        loop {
            if self.write_pixel_clipped(x0, y0, v1.z, v1.rgba) {
                count += 1;
            }
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
        count
    }

    fn raster_triangle(&mut self, v0: Vertex, v1: Vertex, v2: Vertex, gouraud: bool) -> u32 {
        let scissor = self.active_scissor();
        let (fb_base, fb_w, fb_mask) = self.active_fb();
        let test = self.active_test();
        let min_x = v0.x.min(v1.x).min(v2.x).max(scissor.0).max(0);
        let max_x = v0.x.max(v1.x).max(v2.x).min(scissor.2).min(fb_w as i32 - 1);
        let min_y = v0.y.min(v1.y).min(v2.y).max(scissor.1).max(0);
        let max_y =
            v0.y.max(v1.y)
                .max(v2.y)
                .min(scissor.3)
                .min(self.fb_height as i32 - 1);

        if min_x > max_x || min_y > max_y {
            return 0;
        }

        let edge = |ax: i32, ay: i32, bx: i32, by: i32, px: i32, py: i32| -> i64 {
            (px as i64 - ax as i64) * (by as i64 - ay as i64)
                - (py as i64 - ay as i64) * (bx as i64 - ax as i64)
        };

        let area = edge(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
        if area == 0 {
            return 0;
        }

        // The last submitted vertex supplies flat color regardless of winding.
        let flat_color = v2.rgba;
        let (v1, v2, area) = if area < 0 {
            (v2, v1, -area)
        } else {
            (v1, v2, area)
        };

        // Incremental edge deltas: 3 integer adds per pixel instead of 6 multiplies + 9 subs!
        let dy12 = (v2.y - v1.y) as i64;
        let dx12 = (v1.x - v2.x) as i64;
        let dy20 = (v0.y - v2.y) as i64;
        let dx20 = (v2.x - v0.x) as i64;
        let dy01 = (v1.y - v0.y) as i64;
        let dx01 = (v0.x - v1.x) as i64;

        // Top-left fill rule (PS2 GS / D3D tie-breaking): prevents double-rasterizing shared
        // edges on adjacent alpha-blended triangles (which otherwise produces grid/seam artifacts).
        let is_top_left = |ax: i32, ay: i32, bx: i32, by: i32| -> bool {
            let dy = by - ay;
            let dx = bx - ax;
            dy > 0 || (dy == 0 && dx < 0)
        };
        let bias0 = if is_top_left(v1.x, v1.y, v2.x, v2.y) {
            0i64
        } else {
            -1i64
        };
        let bias1 = if is_top_left(v2.x, v2.y, v0.x, v0.y) {
            0i64
        } else {
            -1i64
        };
        let bias2 = if is_top_left(v0.x, v0.y, v1.x, v1.y) {
            0i64
        } else {
            -1i64
        };

        let mut w0_row = edge(v1.x, v1.y, v2.x, v2.y, min_x, min_y);
        let mut w1_row = edge(v2.x, v2.y, v0.x, v0.y, min_x, min_y);
        let mut w2_row = edge(v0.x, v0.y, v1.x, v1.y, min_x, min_y);

        let fbp_blk = fb_base >> 8;
        let fbw_pages = (fb_w >> 6).max(1) as usize;
        let zbuf = self.active_zbuf();
        let z_in_vram = zbuf.zbp_bytes != fb_base;
        let zbp_blk = zbuf.zbp_bytes >> 8;
        if !z_in_vram && test.zte && !zbuf.zmsk {
            let needed = (fb_w as usize) * (self.fb_height as usize);
            if self.zbuf_shadow.len() < needed {
                self.zbuf_shadow.resize(needed, 0);
            }
        }
        let fb_psm = self.active_fb_psm();
        let attrs = self.active_prim_attrs();
        let textured = ((attrs >> 4) & 1) != 0;
        let alpha_blend = ((attrs >> 6) & 1) != 0;
        let use_slow_pixel = fb_psm == 0x02
            || fb_psm == 0x0A
            || test.zte
            || test.ate
            || textured
            || alpha_blend
            || fb_mask != 0;
        let alpha = self.active_alpha();
        let tex0 = self.active_tex0();
        let clamp = self.active_clamp();
        let tex_w = tex0.width.max(1);
        let tex_h = tex0.height.max(1);
        let tex_wf = tex_w as f32;
        let tex_hf = tex_h as f32;
        let inv_area = 1.0f32 / (area as f32);
        let v0_z = v0.z as f32;
        let v1_z = v1.z as f32;
        let v2_z = v2.z as f32;
        let c0 = [
            v0.rgba[0] as f32,
            v0.rgba[1] as f32,
            v0.rgba[2] as f32,
            v0.rgba[3] as f32,
        ];
        let c1 = [
            v1.rgba[0] as f32,
            v1.rgba[1] as f32,
            v1.rgba[2] as f32,
            v1.rgba[3] as f32,
        ];
        let c2 = [
            v2.rgba[0] as f32,
            v2.rgba[1] as f32,
            v2.rgba[2] as f32,
            v2.rgba[3] as f32,
        ];
        let mut count = 0u32;

        for y in min_y..=max_y {
            let yu = y as usize;
            let fb_row = Psmct32Row::new(fbp_blk, fbw_pages, yu);
            let z_row = Psmct32Row::new(zbp_blk, fbw_pages, yu);
            let z_shadow_row = yu * (fb_w as usize);
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            for x in min_x..=max_x {
                if ((w0 + bias0) | (w1 + bias1) | (w2 + bias2)) >= 0 {
                    let xu = x as usize;
                    let f0 = (w0 as f32) * inv_area;
                    let f1 = (w1 as f32) * inv_area;
                    let f2 = (w2 as f32) * inv_area;
                    let mut color = if gouraud {
                        crate::asm_kernels::pack_gouraud(std::array::from_fn(|i| {
                            f0 * c0[i] + f1 * c1[i] + f2 * c2[i]
                        }))
                    } else {
                        flat_color
                    };
                    if use_slow_pixel {
                        if textured {
                            let uf = (f0 * v0.u + f1 * v1.u + f2 * v2.u) * tex_wf;
                            let vf = (f0 * v0.v + f1 * v1.v + f2 * v2.v) * tex_hf;
                            let ui = uf as i32 - i32::from(uf < 0.0 && (uf as i32 as f32) != uf);
                            let vi = vf as i32 - i32::from(vf < 0.0 && (vf as i32 as f32) != vf);
                            let tx = clamp.wrap_u(ui, tex_w) as usize;
                            let ty = clamp.wrap_v(vi, tex_h) as usize;
                            let texel = self.read_texel_at(&tex0, tx, ty);
                            color = Self::shade_texel(&tex0, texel, color);
                        }
                        let z = (f0 * v0_z + f1 * v1_z + f2 * v2_z).max(0.0) as u32;
                        if self.write_pixel_hoisted(
                            xu,
                            yu,
                            fbp_blk,
                            fbw_pages,
                            fb_psm,
                            zbp_blk,
                            zbuf.psm,
                            z_shadow_row,
                            &fb_row,
                            &z_row,
                            z_in_vram,
                            zbuf.zmsk,
                            fb_mask,
                            alpha_blend,
                            alpha,
                            test,
                            z,
                            color,
                        ) {
                            count += 1;
                        }
                    } else {
                        let idx = fb_row.offset(xu);
                        // Subsequent blending and render-to-texture passes read GS alpha.
                        self.vram[idx..idx + 4].copy_from_slice(&color);
                        count += 1;
                    }
                }
                w0 += dy12;
                w1 += dy20;
                w2 += dy01;
            }
            w0_row += dx12;
            w1_row += dx20;
            w2_row += dx01;
        }
        count
    }

    /// Returns the two most recently observed display framebuffer bases (double-buffer pair).
    pub const fn seen_disp_fbs(&self) -> [Option<usize>; 2] {
        self.seen_disp_fbs
    }

    /// Unswizzles the active display framebuffer into linear `out_rgba` (`width * height * 4`, opaque alpha).
    pub fn scanout_rgba(&self, out_rgba: &mut Vec<u8>) {
        let width = self.fb_width as usize;
        let height = self.fb_height as usize;
        let needed = width * height * 4;
        out_rgba.resize(needed, 0);

        let base_blk = self.disp_base_bytes.unwrap_or(self.fb_base_bytes) >> 8;
        let bw_pages = (width >> 6).max(1);
        for y in 0..height {
            let row = Psmct32Row::new(base_blk, bw_pages, y);
            let row_dst = y * width * 4;
            for x in 0..width {
                let src = row.offset(x);
                let dst = row_dst + x * 4;
                out_rgba[dst] = self.vram[src];
                out_rgba[dst + 1] = self.vram[src + 1];
                out_rgba[dst + 2] = self.vram[src + 2];
                out_rgba[dst + 3] = 0xFF;
            }
        }
    }

    /// Unswizzles the active display framebuffer into linear `out_bgra` for zero-conversion GPUI `RenderImage`.
    pub fn scanout_bgra(&self, out_bgra: &mut Vec<u8>) {
        let width = self.fb_width as usize;
        let height = self.fb_height as usize;
        let needed = width * height * 4;
        out_bgra.resize(needed, 0);

        let base_blk = self.disp_base_bytes.unwrap_or(self.fb_base_bytes) >> 8;
        let bw_pages = (width >> 6).max(1);
        for y in 0..height {
            let row = Psmct32Row::new(base_blk, bw_pages, y);
            let row_dst = y * width * 4;
            for x in 0..width {
                let src = row.offset(x);
                let dst = row_dst + x * 4;
                out_bgra[dst] = self.vram[src + 2];
                out_bgra[dst + 1] = self.vram[src + 1];
                out_bgra[dst + 2] = self.vram[src];
                out_bgra[dst + 3] = 0xFF;
            }
        }
    }
}

/// Converts a 32-bit GS `FRAME.FBMSK` (`RGBA8888` bitmask) into a 16-bit `PSMCT16`/`PSMCT16S` (`RGB5A1`) bitmask.
#[inline]
const fn fb_mask_to_u16(fb_mask: u32) -> u16 {
    let r = ((fb_mask >> 3) & 0x1F) as u16;
    let g = (((fb_mask >> 11) & 0x1F) as u16) << 5;
    let b = (((fb_mask >> 19) & 0x1F) as u16) << 10;
    let a = (((fb_mask >> 31) & 1) as u16) << 15;
    r | g | b | a
}
