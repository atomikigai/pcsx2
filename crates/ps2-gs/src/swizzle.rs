//! Exact PlayStation 2 GS VRAM Page/Block/Column swizzle addressing for
//! `PSMCT32` (32-bit RGBA8888) and `PSMCT16` (16-bit RGBA5551).
//!
//! Uses L1-cache-resident `const` lookup tables matching Sony GS hardware layout
//! (`8 KiB` pages, `256 B` blocks, `64 B` columns) with O(1) branchless indexing.

#![forbid(unsafe_code)]

use crate::software::GS_VRAM_SIZE;

/// `PSMCT32` block index within a `64×32` pixel page (`4` rows × `8` cols of `8×8` blocks).
const BLOCK_TABLE_32: [[u8; 8]; 4] = [
    [0, 1, 4, 5, 16, 17, 20, 21],
    [2, 3, 6, 7, 18, 19, 22, 23],
    [8, 9, 12, 13, 24, 25, 28, 29],
    [10, 11, 14, 15, 26, 27, 30, 31],
];

/// `PSMCT32` word index (`0..16`) within an `8×2` pixel column.
const COLUMN_WORD_32: [[u8; 8]; 2] = [[0, 1, 4, 5, 8, 9, 12, 13], [2, 3, 6, 7, 10, 11, 14, 15]];

/// `PSMCT16` block index within a `64×64` pixel page (`8` rows × `4` cols of `16×8` blocks).
const BLOCK_TABLE_16: [[u8; 4]; 8] = [
    [0, 2, 8, 10],
    [1, 3, 9, 11],
    [4, 6, 12, 14],
    [5, 7, 13, 15],
    [16, 18, 24, 26],
    [17, 19, 25, 27],
    [20, 22, 28, 30],
    [21, 23, 29, 31],
];

/// `PSMCT16` 16-bit halfword index (`0..32`) within a `16×2` pixel column.
const COLUMN_HALF_16: [[u8; 16]; 2] = [
    [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29],
    [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31],
];

/// Computes the exact GS VRAM byte offset for `(x, y)` in `PSMCT32` format.
///
/// - `fbp`: frame buffer base pointer in 2048-word (8 KiB) page units (`0..512`)
/// - `fbw`: frame buffer width in 64-pixel units (`1..64`)
#[inline]
pub const fn addr_psmct32(fbp: u32, fbw: u32, x: u32, y: u32) -> usize {
    let page_x = x >> 6;
    let page_y = y >> 5;
    let page = fbp + page_y * fbw + page_x;

    let bx = ((x >> 3) & 7) as usize;
    let by = ((y >> 3) & 3) as usize;
    let block = BLOCK_TABLE_32[by][bx] as u32;

    let col = (y >> 1) & 3;
    let cx = (x & 7) as usize;
    let cy = (y & 1) as usize;
    let word = COLUMN_WORD_32[cy][cx] as u32;

    let byte_off = ((page << 13) | (block << 8) | (col << 6) | (word << 2)) as usize;
    byte_off & (GS_VRAM_SIZE - 1)
}

/// Computes the exact GS VRAM byte offset for `(x, y)` in `PSMCT16` format.
///
/// - `fbp`: base pointer in 8 KiB page units (`0..512`)
/// - `fbw`: buffer width in 64-pixel units (`1..64`)
#[inline]
pub const fn addr_psmct16(fbp: u32, fbw: u32, x: u32, y: u32) -> usize {
    let page_x = x >> 6;
    let page_y = y >> 6;
    let page = fbp + page_y * fbw + page_x;

    let bx = ((x >> 4) & 3) as usize;
    let by = ((y >> 3) & 7) as usize;
    let block = BLOCK_TABLE_16[by][bx] as u32;

    let col = (y >> 1) & 3;
    let cx = (x & 15) as usize;
    let cy = (y & 1) as usize;
    let half = COLUMN_HALF_16[cy][cx] as u32;

    let byte_off = ((page << 13) | (block << 8) | (col << 6) | (half << 1)) as usize;
    byte_off & (GS_VRAM_SIZE - 1)
}

/// Writes a linear RGBA8888 rectangle into swizzled `PSMCT32` GS VRAM.
pub fn swizzle_psmct32(
    vram: &mut [u8],
    fbp: u32,
    fbw: u32,
    width: u32,
    height: u32,
    linear_rgba: &[u8],
) {
    let w = width as usize;
    for y in 0..height {
        let row_base = (y as usize) * w * 4;
        for x in 0..width {
            let src = row_base + (x as usize) * 4;
            let dst = addr_psmct32(fbp, fbw, x, y);
            if src + 4 <= linear_rgba.len() && dst + 4 <= vram.len() {
                vram[dst..dst + 4].copy_from_slice(&linear_rgba[src..src + 4]);
            }
        }
    }
}

/// Reads a swizzled `PSMCT32` rectangle from GS VRAM back into linear RGBA8888 pixels.
pub fn unswizzle_psmct32(
    vram: &[u8],
    fbp: u32,
    fbw: u32,
    width: u32,
    height: u32,
    out_rgba: &mut [u8],
) {
    let w = width as usize;
    for y in 0..height {
        let row_base = (y as usize) * w * 4;
        for x in 0..width {
            let src = addr_psmct32(fbp, fbw, x, y);
            let dst = row_base + (x as usize) * 4;
            if src + 4 <= vram.len() && dst + 4 <= out_rgba.len() {
                out_rgba[dst..dst + 4].copy_from_slice(&vram[src..src + 4]);
            }
        }
    }
}

/// Writes linear 16-bit RGBA5551 pixels into swizzled `PSMCT16` GS VRAM.
pub fn swizzle_psmct16(
    vram: &mut [u8],
    fbp: u32,
    fbw: u32,
    width: u32,
    height: u32,
    linear_rgb5a1: &[u16],
) {
    let w = width as usize;
    for y in 0..height {
        let row_base = (y as usize) * w;
        for x in 0..width {
            let src = row_base + (x as usize);
            let dst = addr_psmct16(fbp, fbw, x, y);
            if src < linear_rgb5a1.len() && dst + 2 <= vram.len() {
                vram[dst..dst + 2].copy_from_slice(&linear_rgb5a1[src].to_le_bytes());
            }
        }
    }
}

/// Reads swizzled `PSMCT16` pixels from GS VRAM back into linear 16-bit RGBA5551 pixels.
pub fn unswizzle_psmct16(
    vram: &[u8],
    fbp: u32,
    fbw: u32,
    width: u32,
    height: u32,
    out_rgb5a1: &mut [u16],
) {
    let w = width as usize;
    for y in 0..height {
        let row_base = (y as usize) * w;
        for x in 0..width {
            let src = addr_psmct16(fbp, fbw, x, y);
            let dst = row_base + (x as usize);
            if src + 2 <= vram.len() && dst < out_rgb5a1.len() {
                out_rgb5a1[dst] = u16::from_le_bytes([vram[src], vram[src + 1]]);
            }
        }
    }
}

/// `PSMCT16S` block swizzle table (8×4 blocks per 8 KiB page).
const BLOCK_TABLE_16S: [[u8; 4]; 8] = [
    [0, 2, 16, 18],
    [1, 3, 17, 19],
    [8, 10, 24, 26],
    [9, 11, 25, 27],
    [4, 6, 20, 22],
    [5, 7, 21, 23],
    [12, 14, 28, 30],
    [13, 15, 29, 31],
];

/// Exact Sony GS `PSMCT32` pixel index within an 8×8 block (64 × 32-bit pixels = 256 bytes).
const COLUMN_TABLE_32: [[u8; 8]; 8] = [
    [0, 1, 4, 5, 8, 9, 12, 13],
    [2, 3, 6, 7, 10, 11, 14, 15],
    [16, 17, 20, 21, 24, 25, 28, 29],
    [18, 19, 22, 23, 26, 27, 30, 31],
    [32, 33, 36, 37, 40, 41, 44, 45],
    [34, 35, 38, 39, 42, 43, 46, 47],
    [48, 49, 52, 53, 56, 57, 60, 61],
    [50, 51, 54, 55, 58, 59, 62, 63],
];

/// Exact Sony GS `PSMCT16` pixel index within a 16×8 block (128 × 16-bit pixels = 256 bytes).
#[rustfmt::skip]
const COLUMN_TABLE_16: [[u8; 16]; 8] = [
    [0, 2, 8, 10, 16, 18, 24, 26, 1, 3, 9, 11, 17, 19, 25, 27],
    [4, 6, 12, 14, 20, 22, 28, 30, 5, 7, 13, 15, 21, 23, 29, 31],
    [32, 34, 40, 42, 48, 50, 56, 58, 33, 35, 41, 43, 49, 51, 57, 59],
    [36, 38, 44, 46, 52, 54, 60, 62, 37, 39, 45, 47, 53, 55, 61, 63],
    [64, 66, 72, 74, 80, 82, 88, 90, 65, 67, 73, 75, 81, 83, 89, 91],
    [68, 70, 76, 78, 84, 86, 92, 94, 69, 71, 77, 79, 85, 87, 93, 95],
    [96, 98, 104, 106, 112, 114, 120, 122, 97, 99, 105, 107, 113, 115, 121, 123],
    [100, 102, 108, 110, 116, 118, 124, 126, 101, 103, 109, 111, 117, 119, 125, 127],
];

/// Exact Sony GS `PSMT8` byte index within a 16×16 block (256 × 8-bit texels = 256 bytes).
#[rustfmt::skip]
const COLUMN_TABLE_8: [[u8; 16]; 16] = [
    [0, 4, 16, 20, 32, 36, 48, 52, 2, 6, 18, 22, 34, 38, 50, 54],
    [8, 12, 24, 28, 40, 44, 56, 60, 10, 14, 26, 30, 42, 46, 58, 62],
    [33, 37, 49, 53, 1, 5, 17, 21, 35, 39, 51, 55, 3, 7, 19, 23],
    [41, 45, 57, 61, 9, 13, 25, 29, 43, 47, 59, 63, 11, 15, 27, 31],
    [96, 100, 112, 116, 64, 68, 80, 84, 98, 102, 114, 118, 66, 70, 82, 86],
    [104, 108, 120, 124, 72, 76, 88, 92, 106, 110, 122, 126, 74, 78, 90, 94],
    [65, 69, 81, 85, 97, 101, 113, 117, 67, 71, 83, 87, 99, 103, 115, 119],
    [73, 77, 89, 93, 105, 109, 121, 125, 75, 79, 91, 95, 107, 111, 123, 127],
    [128, 132, 144, 148, 160, 164, 176, 180, 130, 134, 146, 150, 162, 166, 178, 182],
    [136, 140, 152, 156, 168, 172, 184, 188, 138, 142, 154, 158, 170, 174, 186, 190],
    [161, 165, 177, 181, 129, 133, 145, 149, 163, 167, 179, 183, 131, 135, 147, 151],
    [169, 173, 185, 189, 137, 141, 153, 157, 171, 175, 187, 191, 139, 143, 155, 159],
    [224, 228, 240, 244, 192, 196, 208, 212, 226, 230, 242, 246, 194, 198, 210, 214],
    [232, 236, 248, 252, 200, 204, 216, 220, 234, 238, 250, 254, 202, 206, 218, 222],
    [193, 197, 209, 213, 225, 229, 241, 245, 195, 199, 211, 215, 227, 231, 243, 247],
    [201, 205, 217, 221, 233, 237, 249, 253, 203, 207, 219, 223, 235, 239, 251, 255],
];

/// Exact Sony GS `PSMT4` nibble index within a 32×16 block (512 × 4-bit texels = 256 bytes).
#[rustfmt::skip]
const COLUMN_TABLE_4: [[u16; 32]; 16] = [
    [0, 8, 32, 40, 64, 72, 96, 104, 2, 10, 34, 42, 66, 74, 98, 106, 4, 12, 36, 44, 68, 76, 100, 108, 6, 14, 38, 46, 70, 78, 102, 110],
    [16, 24, 48, 56, 80, 88, 112, 120, 18, 26, 50, 58, 82, 90, 114, 122, 20, 28, 52, 60, 84, 92, 116, 124, 22, 30, 54, 62, 86, 94, 118, 126],
    [65, 73, 97, 105, 1, 9, 33, 41, 67, 75, 99, 107, 3, 11, 35, 43, 69, 77, 101, 109, 5, 13, 37, 45, 71, 79, 103, 111, 7, 15, 39, 47],
    [81, 89, 113, 121, 17, 25, 49, 57, 83, 91, 115, 123, 19, 27, 51, 59, 85, 93, 117, 125, 21, 29, 53, 61, 87, 95, 119, 127, 23, 31, 55, 63],
    [192, 200, 224, 232, 128, 136, 160, 168, 194, 202, 226, 234, 130, 138, 162, 170, 196, 204, 228, 236, 132, 140, 164, 172, 198, 206, 230, 238, 134, 142, 166, 174],
    [208, 216, 240, 248, 144, 152, 176, 184, 210, 218, 242, 250, 146, 154, 178, 186, 212, 220, 244, 252, 148, 156, 180, 188, 214, 222, 246, 254, 150, 158, 182, 190],
    [129, 137, 161, 169, 193, 201, 225, 233, 131, 139, 163, 171, 195, 203, 227, 235, 133, 141, 165, 173, 197, 205, 229, 237, 135, 143, 167, 175, 199, 207, 231, 239],
    [145, 153, 177, 185, 209, 217, 241, 249, 147, 155, 179, 187, 211, 219, 243, 251, 149, 157, 181, 189, 213, 221, 245, 253, 151, 159, 183, 191, 215, 223, 247, 255],
    [256, 264, 288, 296, 320, 328, 352, 360, 258, 266, 290, 298, 322, 330, 354, 362, 260, 268, 292, 300, 324, 332, 356, 364, 262, 270, 294, 302, 326, 334, 358, 366],
    [272, 280, 304, 312, 336, 344, 368, 376, 274, 282, 306, 314, 338, 346, 370, 378, 276, 284, 308, 316, 340, 348, 372, 380, 278, 286, 310, 318, 342, 350, 374, 382],
    [321, 329, 353, 361, 257, 265, 289, 297, 323, 331, 355, 363, 259, 267, 291, 299, 325, 333, 357, 365, 261, 269, 293, 301, 327, 335, 359, 367, 263, 271, 295, 303],
    [337, 345, 369, 377, 273, 281, 305, 313, 339, 347, 371, 379, 275, 283, 307, 315, 341, 349, 373, 381, 277, 285, 309, 317, 343, 351, 375, 383, 279, 287, 311, 319],
    [448, 456, 480, 488, 384, 392, 416, 424, 450, 458, 482, 490, 386, 394, 418, 426, 452, 460, 484, 492, 388, 396, 420, 428, 454, 462, 486, 494, 390, 398, 422, 430],
    [464, 472, 496, 504, 400, 408, 432, 440, 466, 474, 498, 506, 402, 410, 434, 442, 468, 476, 500, 508, 404, 412, 436, 444, 470, 478, 502, 510, 406, 414, 438, 446],
    [385, 393, 417, 425, 449, 457, 481, 489, 387, 395, 419, 427, 451, 459, 483, 491, 389, 397, 421, 429, 453, 461, 485, 493, 391, 399, 423, 431, 455, 463, 487, 495],
    [401, 409, 433, 441, 465, 473, 497, 505, 403, 411, 435, 443, 467, 475, 499, 507, 405, 413, 437, 445, 469, 477, 501, 509, 407, 415, 439, 447, 471, 479, 503, 511],
];

/// CSM1 256-entry `PSMCT32` CLUT word offset table for entries `0..127` (entries `128..255` add `128`).
#[rustfmt::skip]
const CLUT_TABLE_T32_I8: [u8; 128] = [
    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
    64, 65, 68, 69, 72, 73, 76, 77, 66, 67, 70, 71, 74, 75, 78, 79,
    16, 17, 20, 21, 24, 25, 28, 29, 18, 19, 22, 23, 26, 27, 30, 31,
    80, 81, 84, 85, 88, 89, 92, 93, 82, 83, 86, 87, 90, 91, 94, 95,
    32, 33, 36, 37, 40, 41, 44, 45, 34, 35, 38, 39, 42, 43, 46, 47,
    96, 97, 100, 101, 104, 105, 108, 109, 98, 99, 102, 103, 106, 107, 110, 111,
    48, 49, 52, 53, 56, 57, 60, 61, 50, 51, 54, 55, 58, 59, 62, 63,
    112, 113, 116, 117, 120, 121, 124, 125, 114, 115, 118, 119, 122, 123, 126, 127,
];

/// CSM1 16-entry `PSMCT32` CLUT word offset table.
const CLUT_TABLE_T32_I4: [u8; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];

/// CSM1 256-entry `PSMCT16` CLUT halfword offset table per 32-entry group.
#[rustfmt::skip]
const CLUT_TABLE_T16_I8: [u8; 32] = [
    0, 2, 8, 10, 16, 18, 24, 26, 4, 6, 12, 14, 20, 22, 28, 30,
    1, 3, 9, 11, 17, 19, 25, 27, 5, 7, 13, 15, 21, 23, 29, 31,
];

/// CSM1 16-entry `PSMCT16` CLUT halfword offset table.
const CLUT_TABLE_T16_I4: [u8; 16] = [0, 2, 8, 10, 16, 18, 24, 26, 4, 6, 12, 14, 20, 22, 28, 30];

/// Exact Sony GS VRAM byte offset for `PSMCT32` / `PSMCT24` / `PSMT8H` / `PSMT4HL` / `PSMT4HH`.
/// `bp_blocks` is in 256-byte block units (`fbp * 32` or `tbp0`); `bw_pages` is in 64-pixel units.
#[inline(always)]
pub const fn addr_psmct32_blk(bp_blocks: usize, bw_pages: usize, x: usize, y: usize) -> usize {
    let bw = if bw_pages == 0 { 1 } else { bw_pages };
    let page = (y >> 5) * bw + (x >> 6);
    let block = bp_blocks + (page << 5) + BLOCK_TABLE_32[(y >> 3) & 3][(x >> 3) & 7] as usize;
    let col = COLUMN_TABLE_32[y & 7][x & 7] as usize;
    (((block << 6) + col) << 2) & (GS_VRAM_SIZE - 4)
}

/// Precomputed Y-invariant row state for zero-multiply inner-loop `PSMCT32` VRAM addressing.
#[derive(Debug, Clone, Copy)]
pub struct Psmct32Row {
    bp_plus_page_y: usize,
    blk_row: &'static [u8; 8],
    col_row: &'static [u8; 8],
}

impl Psmct32Row {
    #[inline(always)]
    pub const fn new(bp_blocks: usize, bw_pages: usize, y: usize) -> Self {
        let bw = if bw_pages == 0 { 1 } else { bw_pages };
        Self {
            bp_plus_page_y: bp_blocks + (((y >> 5) * bw) << 5),
            blk_row: &BLOCK_TABLE_32[(y >> 3) & 3],
            col_row: &COLUMN_TABLE_32[y & 7],
        }
    }

    #[inline(always)]
    pub const fn offset(&self, x: usize) -> usize {
        let block = self.bp_plus_page_y + ((x >> 6) << 5) + self.blk_row[(x >> 3) & 7] as usize;
        let col = self.col_row[x & 7] as usize;
        (((block << 6) + col) << 2) & (GS_VRAM_SIZE - 4)
    }

    #[inline(always)]
    pub const fn block_base(&self, x: usize) -> usize {
        let block = self.bp_plus_page_y + ((x >> 6) << 5) + self.blk_row[(x >> 3) & 7] as usize;
        (block << 8) & (GS_VRAM_SIZE - 256)
    }

    #[inline(always)]
    pub const fn col_row(&self) -> &'static [u8; 8] {
        self.col_row
    }
}

/// Precomputed Y-invariant row state for zero-multiply inner-loop `PSMT8` VRAM addressing.
#[derive(Debug, Clone, Copy)]
pub struct Psmt8Row {
    bp_plus_page_y: usize,
    blk_row: &'static [u8; 8],
    col_row: &'static [u8; 16],
}

impl Psmt8Row {
    #[inline(always)]
    pub const fn new(bp_blocks: usize, bw_pages: usize, y: usize) -> Self {
        let half_bw = (bw_pages + 1) >> 1;
        let page_stride = if half_bw == 0 { 1 } else { half_bw };
        Self {
            bp_plus_page_y: bp_blocks + (((y >> 6) * page_stride) << 5),
            blk_row: &BLOCK_TABLE_32[(y >> 4) & 3],
            col_row: &COLUMN_TABLE_8[y & 15],
        }
    }

    #[inline(always)]
    pub const fn offset(&self, x: usize) -> usize {
        let block = self.bp_plus_page_y + ((x >> 7) << 5) + self.blk_row[(x >> 4) & 7] as usize;
        ((block << 8) + self.col_row[x & 15] as usize) & (GS_VRAM_SIZE - 1)
    }

    #[inline(always)]
    pub const fn block_base(&self, x: usize) -> usize {
        let block = self.bp_plus_page_y + ((x >> 7) << 5) + self.blk_row[(x >> 4) & 7] as usize;
        (block << 8) & (GS_VRAM_SIZE - 256)
    }

    #[inline(always)]
    pub const fn col_row(&self) -> &'static [u8; 16] {
        self.col_row
    }
}

/// Precomputed Y-invariant row state for zero-multiply inner-loop `PSMT4` VRAM addressing.
#[derive(Debug, Clone, Copy)]
pub struct Psmt4Row {
    bp_plus_page_y: usize,
    blk_row: &'static [u8; 4],
    col_row: &'static [u16; 32],
}

impl Psmt4Row {
    #[inline(always)]
    pub const fn new(bp_blocks: usize, bw_pages: usize, y: usize) -> Self {
        let half_bw = (bw_pages + 1) >> 1;
        let page_stride = if half_bw == 0 { 1 } else { half_bw };
        Self {
            bp_plus_page_y: bp_blocks + (((y >> 7) * page_stride) << 5),
            blk_row: &BLOCK_TABLE_16[(y >> 4) & 7],
            col_row: &COLUMN_TABLE_4[y & 15],
        }
    }

    #[inline(always)]
    pub const fn offset(&self, x: usize) -> (usize, bool) {
        let block = self.bp_plus_page_y + ((x >> 7) << 5) + self.blk_row[(x >> 5) & 3] as usize;
        let nib = self.col_row[x & 31] as usize;
        (
            ((block << 8) + (nib >> 1)) & (GS_VRAM_SIZE - 1),
            (nib & 1) != 0,
        )
    }

    #[inline(always)]
    pub const fn block_base(&self, x: usize) -> usize {
        let block = self.bp_plus_page_y + ((x >> 7) << 5) + self.blk_row[(x >> 5) & 3] as usize;
        (block << 8) & (GS_VRAM_SIZE - 256)
    }

    #[inline(always)]
    pub const fn col_row(&self) -> &'static [u16; 32] {
        self.col_row
    }
}

/// Precomputed Y-invariant row state for `PSMCT16` / `PSMCT16S` VRAM addressing.
#[derive(Debug, Clone, Copy)]
pub struct Psmct16Row {
    bp_plus_page_y: usize,
    blk_row: &'static [u8; 4],
    col_row: &'static [u8; 16],
}

impl Psmct16Row {
    #[inline(always)]
    pub const fn new(bp_blocks: usize, bw_pages: usize, y: usize, is_16s: bool) -> Self {
        let bw = if bw_pages == 0 { 1 } else { bw_pages };
        Self {
            bp_plus_page_y: bp_blocks + (((y >> 6) * bw) << 5),
            blk_row: if is_16s {
                &BLOCK_TABLE_16S[(y >> 3) & 7]
            } else {
                &BLOCK_TABLE_16[(y >> 3) & 7]
            },
            col_row: &COLUMN_TABLE_16[y & 7],
        }
    }

    #[inline(always)]
    pub const fn offset(&self, x: usize) -> usize {
        let block = self.bp_plus_page_y + ((x >> 6) << 5) + self.blk_row[(x >> 4) & 3] as usize;
        (((block << 7) + self.col_row[x & 15] as usize) << 1) & (GS_VRAM_SIZE - 2)
    }

    #[inline(always)]
    pub const fn block_base(&self, x: usize) -> usize {
        let block = self.bp_plus_page_y + ((x >> 6) << 5) + self.blk_row[(x >> 4) & 3] as usize;
        (block << 8) & (GS_VRAM_SIZE - 256)
    }

    #[inline(always)]
    pub const fn col_row(&self) -> &'static [u8; 16] {
        self.col_row
    }
}

/// Exact Sony GS VRAM byte offset for `PSMCT16` (`bp_blocks` in 256 B blocks, `bw_pages` in 64-pixel units).
#[inline(always)]
pub const fn addr_psmct16_blk(bp_blocks: usize, bw_pages: usize, x: usize, y: usize) -> usize {
    let bw = if bw_pages == 0 { 1 } else { bw_pages };
    let page = (y >> 6) * bw + (x >> 6);
    let block = bp_blocks + (page << 5) + BLOCK_TABLE_16[(y >> 3) & 7][(x >> 4) & 3] as usize;
    let col = COLUMN_TABLE_16[y & 7][x & 15] as usize;
    (((block << 7) + col) << 1) & (GS_VRAM_SIZE - 2)
}

/// Exact Sony GS VRAM byte offset for `PSMCT16S`.
#[inline(always)]
pub const fn addr_psmct16s_blk(bp_blocks: usize, bw_pages: usize, x: usize, y: usize) -> usize {
    let bw = if bw_pages == 0 { 1 } else { bw_pages };
    let page = (y >> 6) * bw + (x >> 6);
    let block = bp_blocks + (page << 5) + BLOCK_TABLE_16S[(y >> 3) & 7][(x >> 4) & 3] as usize;
    let col = COLUMN_TABLE_16[y & 7][x & 15] as usize;
    (((block << 7) + col) << 1) & (GS_VRAM_SIZE - 2)
}

/// Exact Sony GS VRAM byte offset for `PSMT8` (1 page = 128×64, `bw_pages` in 64-pixel units).
#[inline(always)]
pub const fn addr_psmt8_blk(bp_blocks: usize, bw_pages: usize, x: usize, y: usize) -> usize {
    let half_bw = (bw_pages + 1) >> 1;
    let page_stride = if half_bw == 0 { 1 } else { half_bw };
    let page = (y >> 6) * page_stride + (x >> 7);
    let block = bp_blocks + (page << 5) + BLOCK_TABLE_32[(y >> 4) & 3][(x >> 4) & 7] as usize;
    let col = COLUMN_TABLE_8[y & 15][x & 15] as usize;
    ((block << 8) + col) & (GS_VRAM_SIZE - 1)
}

/// Exact Sony GS VRAM `(byte_offset, high_nibble)` for `PSMT4` (1 page = 128×128).
#[inline(always)]
pub const fn addr_psmt4_blk(
    bp_blocks: usize,
    bw_pages: usize,
    x: usize,
    y: usize,
) -> (usize, bool) {
    let half_bw = (bw_pages + 1) >> 1;
    let page_stride = if half_bw == 0 { 1 } else { half_bw };
    let page = (y >> 7) * page_stride + (x >> 7);
    let block = bp_blocks + (page << 5) + BLOCK_TABLE_16[(y >> 4) & 7][(x >> 5) & 3] as usize;
    let nib = COLUMN_TABLE_4[y & 15][x & 31] as usize;
    let byte_off = ((block << 8) + (nib >> 1)) & (GS_VRAM_SIZE - 1);
    (byte_off, (nib & 1) != 0)
}

/// Exact Sony GS VRAM byte offset for a CSM1 `PSMCT32` CLUT entry.
#[inline(always)]
pub const fn addr_clut32_csm1(cbp_blocks: usize, idx: usize, is_i4: bool) -> usize {
    let word = if is_i4 {
        CLUT_TABLE_T32_I4[idx & 15] as usize
    } else {
        (CLUT_TABLE_T32_I8[idx & 0x7F] as usize) | (idx & 0x80)
    };
    (((cbp_blocks << 6) + word) << 2) & (GS_VRAM_SIZE - 4)
}

/// Exact Sony GS VRAM byte offset for a CSM1 `PSMCT16` CLUT entry.
#[inline(always)]
pub const fn addr_clut16_csm1(cbp_blocks: usize, idx: usize, is_i4: bool) -> usize {
    let half = if is_i4 {
        CLUT_TABLE_T16_I4[idx & 15] as usize
    } else {
        let group = (idx >> 5) & 7;
        group * 32 + CLUT_TABLE_T16_I8[idx & 31] as usize
    };
    (((cbp_blocks << 7) + half) << 1) & (GS_VRAM_SIZE - 2)
}
