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
