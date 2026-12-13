//! PlayStation 2 Image Processing Unit (IPU) — hardware MPEG-2 bitstream & macroblock decoder.
//!
//! Implements the EE IPU register interface (`0x1000_2000..0x1000_203F`, `toIPU`/`fromIPU` FIFOs)
//! and ISO/IEC 13818-2 MPEG-2 commands: `BCLR`, `IDEC`, `BDEC`, `VDEC`, `FDEC`, `SETIQ`,
//! `SETVQ`, `CSC`, `PACK`, and `SETTH`.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

/// Hardware capacity of the PS2 IPU input FIFO (8 qwords = 128 bytes).
pub const IPU_FIFO_IN_MAX_BYTES: usize = 128;

/// Standard ISO/IEC 13818-2 zig-zag scan order.
const SCAN_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// MPEG-2 alternate scan order (`IPU_CTRL.AS == 1`).
const SCAN_ALT: [usize; 64] = [
    0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12, 19,
    27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37, 45, 53,
    61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63,
];

/// MPEG-2 non-linear quantizer scale table (`IPU_CTRL.QST == 1`).
const NON_LINEAR_QSC: [i32; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64,
    72, 80, 88, 96, 104, 112,
];

/// Default MPEG-2 intra quantization matrix.
const DEFAULT_IQ_INTRA: [u8; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83,
];

const MB_INTRA: u8 = 1;
const MB_PATTERN: u8 = 2;
const MB_BWD: u8 = 4;
const MB_FWD: u8 = 8;
const MB_QUANT: u8 = 16;

const MB_I: [(u8, u8); 2] = [(MB_INTRA | MB_QUANT, 2), (MB_INTRA, 1)];

const MB_P: [(u8, u8); 32] = [
    (MB_INTRA | MB_QUANT, 6),
    (MB_PATTERN | MB_QUANT, 5),
    (MB_FWD | MB_PATTERN | MB_QUANT, 5),
    (MB_INTRA, 5),
    (MB_FWD, 3),
    (MB_FWD, 3),
    (MB_FWD, 3),
    (MB_FWD, 3),
    (MB_PATTERN, 2),
    (MB_PATTERN, 2),
    (MB_PATTERN, 2),
    (MB_PATTERN, 2),
    (MB_PATTERN, 2),
    (MB_PATTERN, 2),
    (MB_PATTERN, 2),
    (MB_PATTERN, 2),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
    (MB_FWD | MB_PATTERN, 1),
];

const MB_B: [(u8, u8); 64] = [
    (0, 0),
    (MB_INTRA | MB_QUANT, 6),
    (MB_BWD | MB_PATTERN | MB_QUANT, 6),
    (MB_FWD | MB_PATTERN | MB_QUANT, 6),
    (MB_FWD | MB_BWD | MB_PATTERN | MB_QUANT, 5),
    (MB_FWD | MB_BWD | MB_PATTERN | MB_QUANT, 5),
    (MB_INTRA, 5),
    (MB_INTRA, 5),
    (MB_FWD, 4),
    (MB_FWD, 4),
    (MB_FWD, 4),
    (MB_FWD, 4),
    (MB_FWD | MB_PATTERN, 4),
    (MB_FWD | MB_PATTERN, 4),
    (MB_FWD | MB_PATTERN, 4),
    (MB_FWD | MB_PATTERN, 4),
    (MB_BWD, 3),
    (MB_BWD, 3),
    (MB_BWD, 3),
    (MB_BWD, 3),
    (MB_BWD, 3),
    (MB_BWD, 3),
    (MB_BWD, 3),
    (MB_BWD, 3),
    (MB_BWD | MB_PATTERN, 3),
    (MB_BWD | MB_PATTERN, 3),
    (MB_BWD | MB_PATTERN, 3),
    (MB_BWD | MB_PATTERN, 3),
    (MB_BWD | MB_PATTERN, 3),
    (MB_BWD | MB_PATTERN, 3),
    (MB_BWD | MB_PATTERN, 3),
    (MB_BWD | MB_PATTERN, 3),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
    (MB_FWD | MB_BWD | MB_PATTERN, 2),
];

const MV_4: [(u8, u8); 8] = [
    (3, 6),
    (2, 4),
    (1, 3),
    (1, 3),
    (0, 2),
    (0, 2),
    (0, 2),
    (0, 2),
];

const MV_10: [(u8, u8); 48] = [
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (0, 10),
    (15, 10),
    (14, 10),
    (13, 10),
    (12, 10),
    (11, 10),
    (10, 10),
    (9, 9),
    (9, 9),
    (8, 9),
    (8, 9),
    (7, 9),
    (7, 9),
    (6, 7),
    (6, 7),
    (6, 7),
    (6, 7),
    (6, 7),
    (6, 7),
    (6, 7),
    (6, 7),
    (5, 7),
    (5, 7),
    (5, 7),
    (5, 7),
    (5, 7),
    (5, 7),
    (5, 7),
    (5, 7),
    (4, 7),
    (4, 7),
    (4, 7),
    (4, 7),
    (4, 7),
    (4, 7),
    (4, 7),
    (4, 7),
];

const DMV_2: [(i8, u8); 4] = [(0, 1), (0, 1), (1, 2), (-1, 2)];

const MBA_5: [(u8, u8); 30] = [
    (6, 5),
    (5, 5),
    (4, 4),
    (4, 4),
    (3, 4),
    (3, 4),
    (2, 3),
    (2, 3),
    (2, 3),
    (2, 3),
    (1, 3),
    (1, 3),
    (1, 3),
    (1, 3),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
    (0, 1),
];

const MBA_11: [(u8, u8); 104] = [
    (32, 11),
    (31, 11),
    (30, 11),
    (29, 11),
    (28, 11),
    (27, 11),
    (26, 11),
    (25, 11),
    (24, 11),
    (23, 11),
    (22, 11),
    (21, 11),
    (20, 10),
    (20, 10),
    (19, 10),
    (19, 10),
    (18, 10),
    (18, 10),
    (17, 10),
    (17, 10),
    (16, 10),
    (16, 10),
    (15, 10),
    (15, 10),
    (14, 8),
    (14, 8),
    (14, 8),
    (14, 8),
    (14, 8),
    (14, 8),
    (14, 8),
    (14, 8),
    (13, 8),
    (13, 8),
    (13, 8),
    (13, 8),
    (13, 8),
    (13, 8),
    (13, 8),
    (13, 8),
    (12, 8),
    (12, 8),
    (12, 8),
    (12, 8),
    (12, 8),
    (12, 8),
    (12, 8),
    (12, 8),
    (11, 8),
    (11, 8),
    (11, 8),
    (11, 8),
    (11, 8),
    (11, 8),
    (11, 8),
    (11, 8),
    (10, 8),
    (10, 8),
    (10, 8),
    (10, 8),
    (10, 8),
    (10, 8),
    (10, 8),
    (10, 8),
    (9, 8),
    (9, 8),
    (9, 8),
    (9, 8),
    (9, 8),
    (9, 8),
    (9, 8),
    (9, 8),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
];

const CBP_7: [(u8, u8); 112] = [
    (0x22, 7),
    (0x12, 7),
    (0x0a, 7),
    (0x06, 7),
    (0x21, 7),
    (0x11, 7),
    (0x09, 7),
    (0x05, 7),
    (0x3f, 6),
    (0x3f, 6),
    (0x03, 6),
    (0x03, 6),
    (0x24, 6),
    (0x24, 6),
    (0x18, 6),
    (0x18, 6),
    (0x3e, 5),
    (0x3e, 5),
    (0x3e, 5),
    (0x3e, 5),
    (0x02, 5),
    (0x02, 5),
    (0x02, 5),
    (0x02, 5),
    (0x3d, 5),
    (0x3d, 5),
    (0x3d, 5),
    (0x3d, 5),
    (0x01, 5),
    (0x01, 5),
    (0x01, 5),
    (0x01, 5),
    (0x38, 5),
    (0x38, 5),
    (0x38, 5),
    (0x38, 5),
    (0x34, 5),
    (0x34, 5),
    (0x34, 5),
    (0x34, 5),
    (0x2c, 5),
    (0x2c, 5),
    (0x2c, 5),
    (0x2c, 5),
    (0x1c, 5),
    (0x1c, 5),
    (0x1c, 5),
    (0x1c, 5),
    (0x28, 5),
    (0x28, 5),
    (0x28, 5),
    (0x28, 5),
    (0x14, 5),
    (0x14, 5),
    (0x14, 5),
    (0x14, 5),
    (0x30, 5),
    (0x30, 5),
    (0x30, 5),
    (0x30, 5),
    (0x0c, 5),
    (0x0c, 5),
    (0x0c, 5),
    (0x0c, 5),
    (0x20, 4),
    (0x20, 4),
    (0x20, 4),
    (0x20, 4),
    (0x20, 4),
    (0x20, 4),
    (0x20, 4),
    (0x20, 4),
    (0x10, 4),
    (0x10, 4),
    (0x10, 4),
    (0x10, 4),
    (0x10, 4),
    (0x10, 4),
    (0x10, 4),
    (0x10, 4),
    (0x08, 4),
    (0x08, 4),
    (0x08, 4),
    (0x08, 4),
    (0x08, 4),
    (0x08, 4),
    (0x08, 4),
    (0x08, 4),
    (0x04, 4),
    (0x04, 4),
    (0x04, 4),
    (0x04, 4),
    (0x04, 4),
    (0x04, 4),
    (0x04, 4),
    (0x04, 4),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
    (0x3c, 3),
];

const CBP_9: [(u8, u8); 64] = [
    (0, 0),
    (0x00, 9),
    (0x27, 9),
    (0x1b, 9),
    (0x3b, 9),
    (0x37, 9),
    (0x2f, 9),
    (0x1f, 9),
    (0x3a, 8),
    (0x3a, 8),
    (0x36, 8),
    (0x36, 8),
    (0x2e, 8),
    (0x2e, 8),
    (0x1e, 8),
    (0x1e, 8),
    (0x39, 8),
    (0x39, 8),
    (0x35, 8),
    (0x35, 8),
    (0x2d, 8),
    (0x2d, 8),
    (0x1d, 8),
    (0x1d, 8),
    (0x26, 8),
    (0x26, 8),
    (0x1a, 8),
    (0x1a, 8),
    (0x25, 8),
    (0x25, 8),
    (0x19, 8),
    (0x19, 8),
    (0x2b, 8),
    (0x2b, 8),
    (0x17, 8),
    (0x17, 8),
    (0x33, 8),
    (0x33, 8),
    (0x0f, 8),
    (0x0f, 8),
    (0x2a, 8),
    (0x2a, 8),
    (0x16, 8),
    (0x16, 8),
    (0x32, 8),
    (0x32, 8),
    (0x0e, 8),
    (0x0e, 8),
    (0x29, 8),
    (0x29, 8),
    (0x15, 8),
    (0x15, 8),
    (0x31, 8),
    (0x31, 8),
    (0x0d, 8),
    (0x0d, 8),
    (0x23, 8),
    (0x23, 8),
    (0x13, 8),
    (0x13, 8),
    (0x0b, 8),
    (0x0b, 8),
    (0x07, 8),
    (0x07, 8),
];

const DC_LUM0: [(u8, u8); 32] = [
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (0, 3),
    (0, 3),
    (0, 3),
    (0, 3),
    (3, 3),
    (3, 3),
    (3, 3),
    (3, 3),
    (4, 3),
    (4, 3),
    (4, 3),
    (4, 3),
    (5, 4),
    (5, 4),
    (6, 5),
    (0, 0),
];
const DC_LUM1: [(u8, u8); 16] = [
    (7, 6),
    (7, 6),
    (7, 6),
    (7, 6),
    (7, 6),
    (7, 6),
    (7, 6),
    (7, 6),
    (8, 7),
    (8, 7),
    (8, 7),
    (8, 7),
    (9, 8),
    (9, 8),
    (10, 9),
    (11, 9),
];
const DC_CHROM0: [(u8, u8); 32] = [
    (0, 2),
    (0, 2),
    (0, 2),
    (0, 2),
    (0, 2),
    (0, 2),
    (0, 2),
    (0, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (1, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (2, 2),
    (3, 3),
    (3, 3),
    (3, 3),
    (3, 3),
    (4, 4),
    (4, 4),
    (5, 5),
    (0, 0),
];
const DC_CHROM1: [(u8, u8); 32] = [
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (6, 6),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (7, 7),
    (8, 8),
    (8, 8),
    (8, 8),
    (8, 8),
    (9, 9),
    (9, 9),
    (10, 10),
    (11, 10),
];

// (run, level, len); run == 64 => EOB, run == 65 => Escape
const DCT_FIRST: [(u8, u8, u8); 12] = [
    (0, 2, 4),
    (2, 1, 4),
    (1, 1, 3),
    (1, 1, 3),
    (0, 1, 1),
    (0, 1, 1),
    (0, 1, 1),
    (0, 1, 1),
    (0, 1, 1),
    (0, 1, 1),
    (0, 1, 1),
    (0, 1, 1),
];
const DCT_NEXT: [(u8, u8, u8); 12] = [
    (0, 2, 4),
    (2, 1, 4),
    (1, 1, 3),
    (1, 1, 3),
    (64, 0, 2),
    (64, 0, 2),
    (64, 0, 2),
    (64, 0, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
];
const DCT_TAB0: [(u8, u8, u8); 60] = [
    (65, 0, 6),
    (65, 0, 6),
    (65, 0, 6),
    (65, 0, 6),
    (2, 2, 7),
    (2, 2, 7),
    (9, 1, 7),
    (9, 1, 7),
    (0, 4, 7),
    (0, 4, 7),
    (8, 1, 7),
    (8, 1, 7),
    (7, 1, 6),
    (7, 1, 6),
    (7, 1, 6),
    (7, 1, 6),
    (6, 1, 6),
    (6, 1, 6),
    (6, 1, 6),
    (6, 1, 6),
    (1, 2, 6),
    (1, 2, 6),
    (1, 2, 6),
    (1, 2, 6),
    (5, 1, 6),
    (5, 1, 6),
    (5, 1, 6),
    (5, 1, 6),
    (13, 1, 8),
    (0, 6, 8),
    (12, 1, 8),
    (11, 1, 8),
    (3, 2, 8),
    (1, 3, 8),
    (0, 5, 8),
    (10, 1, 8),
    (0, 3, 5),
    (0, 3, 5),
    (0, 3, 5),
    (0, 3, 5),
    (0, 3, 5),
    (0, 3, 5),
    (0, 3, 5),
    (0, 3, 5),
    (4, 1, 5),
    (4, 1, 5),
    (4, 1, 5),
    (4, 1, 5),
    (4, 1, 5),
    (4, 1, 5),
    (4, 1, 5),
    (4, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
];
const DCT_TAB0A: [(u8, u8, u8); 252] = [
    (65, 0, 6),
    (65, 0, 6),
    (65, 0, 6),
    (65, 0, 6),
    (7, 1, 7),
    (7, 1, 7),
    (8, 1, 7),
    (8, 1, 7),
    (6, 1, 7),
    (6, 1, 7),
    (2, 2, 7),
    (2, 2, 7),
    (0, 7, 6),
    (0, 7, 6),
    (0, 7, 6),
    (0, 7, 6),
    (0, 6, 6),
    (0, 6, 6),
    (0, 6, 6),
    (0, 6, 6),
    (4, 1, 6),
    (4, 1, 6),
    (4, 1, 6),
    (4, 1, 6),
    (5, 1, 6),
    (5, 1, 6),
    (5, 1, 6),
    (5, 1, 6),
    (1, 5, 8),
    (11, 1, 8),
    (0, 11, 8),
    (0, 10, 8),
    (13, 1, 8),
    (12, 1, 8),
    (3, 2, 8),
    (1, 4, 8),
    (2, 1, 5),
    (2, 1, 5),
    (2, 1, 5),
    (2, 1, 5),
    (2, 1, 5),
    (2, 1, 5),
    (2, 1, 5),
    (2, 1, 5),
    (1, 2, 5),
    (1, 2, 5),
    (1, 2, 5),
    (1, 2, 5),
    (1, 2, 5),
    (1, 2, 5),
    (1, 2, 5),
    (1, 2, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (3, 1, 5),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (1, 1, 3),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (64, 0, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 3, 4),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 2, 3),
    (0, 4, 5),
    (0, 4, 5),
    (0, 4, 5),
    (0, 4, 5),
    (0, 4, 5),
    (0, 4, 5),
    (0, 4, 5),
    (0, 4, 5),
    (0, 5, 5),
    (0, 5, 5),
    (0, 5, 5),
    (0, 5, 5),
    (0, 5, 5),
    (0, 5, 5),
    (0, 5, 5),
    (0, 5, 5),
    (9, 1, 7),
    (9, 1, 7),
    (1, 3, 7),
    (1, 3, 7),
    (10, 1, 7),
    (10, 1, 7),
    (0, 8, 7),
    (0, 8, 7),
    (0, 9, 7),
    (0, 9, 7),
    (0, 12, 8),
    (0, 13, 8),
    (2, 3, 8),
    (4, 2, 8),
    (0, 14, 8),
    (0, 15, 8),
];
const DCT_TAB1: [(u8, u8, u8); 8] = [
    (16, 1, 10),
    (5, 2, 10),
    (0, 7, 10),
    (2, 3, 10),
    (1, 4, 10),
    (15, 1, 10),
    (14, 1, 10),
    (4, 2, 10),
];
const DCT_TAB1A: [(u8, u8, u8); 8] = [
    (5, 2, 9),
    (5, 2, 9),
    (14, 1, 9),
    (14, 1, 9),
    (2, 4, 10),
    (16, 1, 10),
    (15, 1, 9),
    (15, 1, 9),
];
const DCT_TAB2: [(u8, u8, u8); 16] = [
    (0, 11, 12),
    (8, 2, 12),
    (4, 3, 12),
    (0, 10, 12),
    (2, 4, 12),
    (7, 2, 12),
    (21, 1, 12),
    (20, 1, 12),
    (0, 9, 12),
    (19, 1, 12),
    (18, 1, 12),
    (1, 5, 12),
    (3, 3, 12),
    (0, 8, 12),
    (6, 2, 12),
    (17, 1, 12),
];
const DCT_TAB3: [(u8, u8, u8); 16] = [
    (10, 2, 13),
    (9, 2, 13),
    (5, 3, 13),
    (3, 4, 13),
    (2, 5, 13),
    (1, 7, 13),
    (1, 6, 13),
    (0, 15, 13),
    (0, 14, 13),
    (0, 13, 13),
    (0, 12, 13),
    (26, 1, 13),
    (25, 1, 13),
    (24, 1, 13),
    (23, 1, 13),
    (22, 1, 13),
];
const DCT_TAB4: [(u8, u8, u8); 16] = [
    (0, 31, 14),
    (0, 30, 14),
    (0, 29, 14),
    (0, 28, 14),
    (0, 27, 14),
    (0, 26, 14),
    (0, 25, 14),
    (0, 24, 14),
    (0, 23, 14),
    (0, 22, 14),
    (0, 21, 14),
    (0, 20, 14),
    (0, 19, 14),
    (0, 18, 14),
    (0, 17, 14),
    (0, 16, 14),
];
const DCT_TAB5: [(u8, u8, u8); 16] = [
    (0, 40, 15),
    (0, 39, 15),
    (0, 38, 15),
    (0, 37, 15),
    (0, 36, 15),
    (0, 35, 15),
    (0, 34, 15),
    (0, 33, 15),
    (0, 32, 15),
    (1, 14, 15),
    (1, 13, 15),
    (1, 12, 15),
    (1, 11, 15),
    (1, 10, 15),
    (1, 9, 15),
    (1, 8, 15),
];
const DCT_TAB6: [(u8, u8, u8); 16] = [
    (1, 18, 16),
    (1, 17, 16),
    (1, 16, 16),
    (1, 15, 16),
    (6, 3, 16),
    (16, 2, 16),
    (15, 2, 16),
    (14, 2, 16),
    (13, 2, 16),
    (12, 2, 16),
    (11, 2, 16),
    (31, 1, 16),
    (30, 1, 16),
    (29, 1, 16),
    (28, 1, 16),
    (27, 1, 16),
];

/// Precomputed 1D 8-point orthonormal IDCT basis `C[x][u] = alpha(u) * cos((2x+1)*u*pi/16)`.
const IDCT_COS: [[f32; 8]; 8] = {
    // 0.35355339 = 1 / sqrt(8), 0.5 = sqrt(2/8)
    // cos(k * pi / 16) for k = 0..7
    const C0: f32 = 0.353_553_4;
    const C1: f32 = 0.490_392_63; // 0.5 * cos(pi/16)
    const C2: f32 = 0.461_939_75; // 0.5 * cos(2pi/16)
    const C3: f32 = 0.415_734_8; // 0.5 * cos(3pi/16)
    const C4: f32 = 0.353_553_4; // 0.5 * cos(4pi/16)
    const C5: f32 = 0.277_785_12; // 0.5 * cos(5pi/16)
    const C6: f32 = 0.191_341_71; // 0.5 * cos(6pi/16)
    const C7: f32 = 0.097_545_16; // 0.5 * cos(7pi/16)
    [
        [C0, C1, C2, C3, C4, C5, C6, C7],
        [C0, C3, C6, -C7, -C4, -C1, -C2, -C5],
        [C0, C5, -C6, -C1, -C4, C7, C2, C3],
        [C0, C7, -C2, -C5, C4, C3, -C6, -C1],
        [C0, -C7, -C2, C5, C4, -C3, -C6, C1],
        [C0, -C5, -C6, C1, -C4, -C7, C2, -C3],
        [C0, -C3, C6, C7, -C4, C1, -C2, C5],
        [C0, -C1, C2, -C3, C4, -C5, C6, -C7],
    ]
};

/// Separable 2D 8×8 IDCT (`dct` 64 coefficients -> 64 spatial values).
fn idct_8x8(dct: &[i16; 64]) -> [i16; 64] {
    let mut tmp = [0.0f32; 64];
    for y in 0..8 {
        let row = y * 8;
        // Fast DC-only check per row
        let mut any_ac = false;
        for u in 1..8 {
            if dct[row + u] != 0 {
                any_ac = true;
                break;
            }
        }
        if !any_ac {
            let dc = (dct[row] as f32) * IDCT_COS[0][0];
            for x in 0..8 {
                tmp[row + x] = dc;
            }
        } else {
            for x in 0..8 {
                let mut sum = 0.0f32;
                let c = &IDCT_COS[x];
                for u in 0..8 {
                    sum += (dct[row + u] as f32) * c[u];
                }
                tmp[row + x] = sum;
            }
        }
    }
    let mut out = [0i16; 64];
    for x in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0f32;
            let c = &IDCT_COS[y];
            for v in 0..8 {
                sum += tmp[v * 8 + x] * c[v];
            }
            out[y * 8 + x] = sum.round().clamp(-256.0, 255.0) as i16;
        }
    }
    out
}

/// PlayStation 2 Image Processing Unit (`0x1000_2000..0x1000_203F` + `toIPU`/`fromIPU` FIFOs).
#[derive(Debug, Clone)]
pub struct IpuState {
    /// Use the GS video levels and IPU fixed-point rounding for verified discs.
    pub limited_range_csc: bool,
    pub in_bytes: VecDeque<u8>,
    pub out_qwords: VecDeque<u128>,
    pub bit_pos: usize,
    pub bclr_skip_bits: usize,
    pub cmd_result: u32,
    pub pending_cmd: Option<u32>,
    pub ctrl: u32,
    pub cbp: u8,
    pub ecd: bool,
    pub scd: bool,
    pub th0: u16,
    pub th1: u16,
    pub dc_pred: [i32; 3],
    pub iq_intra: [u8; 64],
    pub iq_non_intra: [u8; 64],
    pub vq_clut: [u8; 32],
    pub cmds_exec: u64,
}

impl Default for IpuState {
    fn default() -> Self {
        Self {
            limited_range_csc: false,
            in_bytes: VecDeque::with_capacity(256),
            out_qwords: VecDeque::with_capacity(256),
            bit_pos: 0,
            bclr_skip_bits: 0,
            cmd_result: 0,
            pending_cmd: None,
            ctrl: 0,
            cbp: 0,
            ecd: false,
            scd: false,
            th0: 0,
            th1: 0,
            dc_pred: [128; 3],
            iq_intra: DEFAULT_IQ_INTRA,
            iq_non_intra: [16; 64],
            vq_clut: [0; 32],
            cmds_exec: 0,
        }
    }
}

#[derive(Clone)]
struct BitSnapshot {
    in_bytes: VecDeque<u8>,
    bit_pos: usize,
    dc_pred: [i32; 3],
}

impl IpuState {
    pub fn reset(&mut self) {
        self.in_bytes.clear();
        self.out_qwords.clear();
        self.bit_pos = 0;
        self.bclr_skip_bits = 0;
        self.cmd_result = 0;
        self.pending_cmd = None;
        self.cbp = 0;
        self.ecd = false;
        self.scd = false;
        self.dc_pred = [128; 3];
        self.ctrl &= !(1 << 30);
    }

    pub fn push_in_qword(&mut self, qw: u128) {
        for b in qw.to_le_bytes() {
            self.in_bytes.push_back(b);
        }
        if self.bclr_skip_bits > 0 {
            let skip = self.bclr_skip_bits;
            self.bclr_skip_bits = 0;
            self.skip_bits(skip);
        }
    }

    #[inline]
    pub const fn is_busy(&self) -> bool {
        self.pending_cmd.is_some()
    }

    #[inline]
    pub fn has_in_fifo_space(&self) -> bool {
        self.in_bytes.len() + 16 <= IPU_FIFO_IN_MAX_BYTES
    }

    pub fn pop_out_qword(&mut self) -> u128 {
        self.out_qwords.pop_front().unwrap_or(0)
    }

    #[inline]
    fn avail_bits(&self) -> usize {
        self.in_bytes
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    fn ensure_bits(&mut self, n: usize, refill: &mut dyn FnMut(&mut Self) -> bool) -> bool {
        while self.avail_bits() < n {
            if !refill(self) {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn peek_bits32(&self) -> u32 {
        let mut acc = 0u64;
        for i in 0..5 {
            let b = self.in_bytes.get(i).copied().unwrap_or(0) as u64;
            acc = (acc << 8) | b;
        }
        ((acc >> (8 - self.bit_pos)) & 0xFFFF_FFFF) as u32
    }

    #[inline]
    fn ubits(&self, n: u32) -> u32 {
        self.peek_bits32() >> (32 - n)
    }

    #[inline]
    fn sbits(&self, n: u32) -> i32 {
        (self.peek_bits32() as i32) >> (32 - n)
    }

    pub fn skip_bits(&mut self, bits: usize) {
        let total = self.bit_pos + bits;
        let drop_bytes = total / 8;
        self.bit_pos = total % 8;
        for _ in 0..drop_bytes {
            if self.in_bytes.pop_front().is_none() {
                self.bit_pos = 0;
                break;
            }
        }
    }

    fn snapshot(&self) -> BitSnapshot {
        BitSnapshot {
            in_bytes: self.in_bytes.clone(),
            bit_pos: self.bit_pos,
            dc_pred: self.dc_pred,
        }
    }

    fn restore(&mut self, snap: BitSnapshot) {
        self.in_bytes = snap.in_bytes;
        self.bit_pos = snap.bit_pos;
        self.dc_pred = snap.dc_pred;
    }

    /// Executes an IPU command without an external DMA refill callback (used by simple MMIO paths/tests).
    pub fn write_cmd(&mut self, val: u32) {
        let mut no_refill = |_: &mut Self| false;
        self.exec_cmd_with_refill(val, &mut no_refill);
    }

    /// Retries a stalled (`BUSY == 1`) command once new input bytes arrive from `toIPU` DMA.
    pub fn try_resume_pending(&mut self, refill: &mut dyn FnMut(&mut Self) -> bool) {
        while let Some(cmd) = self.pending_cmd {
            self.pending_cmd = None;
            self.exec_cmd_with_refill(cmd, refill);
            if self.pending_cmd.is_some() {
                break;
            }
        }
    }

    /// Executes an IPU command (`0x1000_2000`), pulling additional 128-bit qwords from `toIPU`
    /// via `refill` on demand and stalling with `BUSY = 1` if `toIPU` is exhausted mid-command.
    pub fn exec_cmd_with_refill(&mut self, val: u32, refill: &mut dyn FnMut(&mut Self) -> bool) {
        self.cmds_exec += 1;
        let op = (val >> 28) & 0xF;
        match op {
            0x0 => {
                // BCLR: immediately clear input FIFO (BUSY=0) and record bit offset (0..127)
                self.in_bytes.clear();
                self.pending_cmd = None;
                self.bit_pos = 0;
                self.bclr_skip_bits = (val & 0x7F) as usize;
                self.cmd_result = 0;
                self.ecd = false;
                self.scd = false;
            }
            0x4 => {
                // FDEC: skip `fb` bits and return next 32 bits from bitstream
                let fb = (val & 0x3F) as usize;
                if !self.ensure_bits(fb + 32, refill) {
                    self.pending_cmd = Some(val);
                    return;
                }
                self.skip_bits(fb);
                self.cmd_result = self.peek_bits32();
                self.scd = (self.cmd_result >> 8) == 0x0000_0001;
            }
            0x3 => {
                // VDEC: skip `fb` bits and decode MPEG-2 VLC table (0=MBAI, 1=MBType, 2=MV, 3=DMV)
                let fb = (val & 0x3F) as usize;
                if !self.ensure_bits(fb + 32, refill) {
                    self.pending_cmd = Some(val);
                    return;
                }
                self.skip_bits(fb);
                let tbl = (val >> 26) & 3;
                let res = match tbl {
                    0 => self.vdec_mbai(),
                    1 => self.vdec_mbtype(),
                    2 => self.vdec_motion_code(),
                    _ => self.vdec_dmv(),
                };
                self.cmd_result = res;
                self.ecd = res == 0;
                self.scd = (self.peek_bits32() >> 8) == 0x0000_0001;
            }
            0x2 => {
                // BDEC: decode one 4:2:0 MPEG-2 macroblock (6×8×8 i16 = 48 qwords)
                let snap = self.snapshot();
                if !self.exec_bdec(val, refill) {
                    self.restore(snap);
                    self.pending_cmd = Some(val);
                }
            }
            0x1 => {
                // IDEC: decode Intra macroblocks directly to RGBA32 (64 qw) or RGB16 (32 qw)
                let snap = self.snapshot();
                if !self.exec_idec(val, refill) {
                    self.restore(snap);
                    self.pending_cmd = Some(val);
                }
            }
            0x5 => {
                // SETIQ: skip `fb` bits and load 64-byte quantization matrix at current bit offset
                let fb = (val & 0x3F) as usize;
                if !self.ensure_bits(fb + 64 * 8, refill) {
                    self.pending_cmd = Some(val);
                    return;
                }
                self.skip_bits(fb);
                let non_intra = ((val >> 27) & 1) != 0;
                let mut mat = [0u8; 64];
                for slot in &mut mat {
                    *slot = self.ubits(8) as u8;
                    self.skip_bits(8);
                }
                if non_intra {
                    self.iq_non_intra = mat;
                } else {
                    self.iq_intra = mat;
                }
            }
            0x6 => {
                // SETVQ: skip `fb` bits and load 32-byte VQ CLUT at current bit offset
                let fb = (val & 0x3F) as usize;
                if !self.ensure_bits(fb + 32 * 8, refill) {
                    self.pending_cmd = Some(val);
                    return;
                }
                self.skip_bits(fb);
                let mut clut = [0u8; 32];
                for slot in &mut clut {
                    *slot = self.ubits(8) as u8;
                    self.skip_bits(8);
                }
                self.vq_clut = clut;
            }
            0x7 => {
                // CSC: YCbCr 4:2:0 (384 B/MB) -> RGBA32 (64 qw/MB) or RGB16 (32 qw/MB)
                let mbc = (val & 0x7FF) as usize;
                let rgb16 = ((val >> 27) & 1) != 0;
                if mbc == 0 {
                    return;
                }
                let mut rem = mbc;
                while rem > 0 {
                    if !self.ensure_bits(384 * 8, refill) {
                        self.pending_cmd = Some((val & !0x7FF) | (rem as u32));
                        return;
                    }
                    let mut raw = [0u8; 384];
                    for slot in &mut raw {
                        *slot = self.in_bytes.pop_front().unwrap_or(0);
                    }
                    self.bit_pos = 0;
                    self.push_csc_macroblock(&raw[0..256], &raw[256..320], &raw[320..384], rgb16);
                    rem -= 1;
                }
            }
            0x8 => {
                // PACK: RGB32 -> RGB16 (32 qw) or INDX4 (16 qw)
                let ofm = ((val >> 27) & 1) != 0;
                let mbc = (val & 0x7FF).max(1) as usize;
                let in_bytes = mbc * 1024;
                if !self.ensure_bits(in_bytes * 8, refill) {
                    self.pending_cmd = Some(val);
                    return;
                }
                for _ in 0..in_bytes {
                    self.in_bytes.pop_front();
                }
                self.bit_pos = 0;
                let out_qws = mbc * if ofm { 16 } else { 32 };
                for _ in 0..out_qws.min(4096) {
                    self.out_qwords.push_back(0);
                }
            }
            0x9 => {
                // SETTH: transparency thresholds
                self.th0 = (val & 0x1FF) as u16;
                self.th1 = ((val >> 16) & 0x1FF) as u16;
            }
            _ => {}
        }
    }

    fn vdec_mbai(&mut self) -> u32 {
        let code = self.ubits(16);
        if code >= 4096 {
            let idx = (self.ubits(5) as usize)
                .saturating_sub(2)
                .min(MBA_5.len() - 1);
            let (mba, len) = MBA_5[idx];
            self.skip_bits(len as usize);
            ((len as u32) << 16) | ((mba as u32) + 1)
        } else if code >= 768 {
            let idx = (self.ubits(11) as usize)
                .saturating_sub(24)
                .min(MBA_11.len() - 1);
            let (mba, len) = MBA_11[idx];
            self.skip_bits(len as usize);
            ((len as u32) << 16) | ((mba as u32) + 1)
        } else {
            match self.ubits(11) {
                8 => {
                    self.skip_bits(11);
                    0x000B_0023 // macroblock_escape
                }
                15 if ((self.ctrl >> 23) & 1) != 0 => {
                    self.skip_bits(11);
                    0x000B_0022 // MPEG-1 macroblock_stuffing
                }
                _ => 0,
            }
        }
    }

    fn vdec_mbtype(&mut self) -> u32 {
        let pct = (self.ctrl >> 24) & 7;
        match pct {
            0 | 1 => {
                // I-picture
                let code = self.ubits(2);
                if code == 0 {
                    return 0;
                }
                let (modes, len) = MB_I[(code >> 1) as usize];
                self.skip_bits(len as usize);
                ((len as u32) << 16) | (modes as u32)
            }
            2 => {
                // P-picture
                let code = self.ubits(6);
                if code == 0 {
                    return 0;
                }
                let (modes, len) = MB_P[(code >> 1) as usize];
                self.skip_bits(len as usize);
                let mut m = modes as u32;
                if (modes & MB_FWD) != 0 {
                    m |= 2 << 6; // MC_FRAME
                }
                ((len as u32) << 16) | m
            }
            3 => {
                // B-picture
                let code = self.ubits(6);
                if code == 0 {
                    return 0;
                }
                let (modes, len) = MB_B[code as usize];
                if len == 0 {
                    return 0;
                }
                self.skip_bits(len as usize);
                let m = (modes as u32) | (2 << 6); // MC_FRAME
                ((len as u32) << 16) | m
            }
            4 => {
                let b = self.ubits(1);
                self.skip_bits(1);
                if b == 0 {
                    0
                } else {
                    (1 << 16) | (MB_INTRA as u32)
                }
            }
            _ => 0,
        }
    }

    fn vdec_motion_code(&mut self) -> u32 {
        let code = self.ubits(16);
        if (code & 0x8000) != 0 {
            self.skip_bits(1);
            return 0x0001_0000;
        }
        let (delta_base, len) = if (code & 0xF000) != 0 || (code & 0xFC00) == 0x0C00 {
            let idx = (self.ubits(4) as usize).min(MV_4.len() - 1);
            MV_4[idx]
        } else {
            let idx = (self.ubits(10) as usize).min(MV_10.len() - 1);
            MV_10[idx]
        };
        self.skip_bits(len as usize);
        let sign = self.sbits(1);
        self.skip_bits(1);
        let delta = (delta_base as i32) + 1;
        let signed = ((delta ^ sign) - sign) as u16 as u32;
        (((len as u32) + 1) << 16) | signed
    }

    fn vdec_dmv(&mut self) -> u32 {
        let (dmv, len) = DMV_2[self.ubits(2) as usize];
        self.skip_bits(len as usize);
        ((len as u32) << 16) | (dmv as i16 as u16 as u32)
    }

    fn decode_dc_diff(
        &mut self,
        chroma: bool,
        refill: &mut dyn FnMut(&mut Self) -> bool,
    ) -> Option<i32> {
        if !self.ensure_bits(24, refill) {
            return None;
        }
        let code5 = self.ubits(5) as usize;
        let (size, len) = if !chroma {
            if code5 < 31 {
                DC_LUM0[code5]
            } else {
                let c9 = (self.ubits(9) as usize).saturating_sub(0x1F0).min(15);
                DC_LUM1[c9]
            }
        } else if code5 < 31 {
            DC_CHROM0[code5]
        } else {
            let c10 = (self.ubits(10) as usize).saturating_sub(0x3E0).min(31);
            DC_CHROM1[c10]
        };
        if len == 0 {
            return Some(0);
        }
        self.skip_bits(len as usize);
        if size == 0 {
            return Some(0);
        }
        if !self.ensure_bits(size as usize, refill) {
            return None;
        }
        let mut diff = self.ubits(size as u32) as i32;
        self.skip_bits(size as usize);
        if (diff & (1 << (size - 1))) == 0 {
            diff -= (1 << size) - 1;
        }
        Some(diff)
    }

    fn decode_ac_block(
        &mut self,
        intra: bool,
        qscale: i32,
        dct: &mut [i16; 64],
        refill: &mut dyn FnMut(&mut Self) -> bool,
    ) -> bool {
        let alt_scan = ((self.ctrl >> 20) & 1) != 0;
        let intra_vlc = ((self.ctrl >> 21) & 1) != 0;
        let mpeg1 = ((self.ctrl >> 23) & 1) != 0;
        let scan = if alt_scan { &SCAN_ALT } else { &SCAN_ZIGZAG };
        let qmat = if intra {
            self.iq_intra
        } else {
            self.iq_non_intra
        };

        let mut i: usize = if intra { 1 } else { 0 };
        loop {
            if !self.ensure_bits(32, refill) {
                return false;
            }
            let code = self.ubits(16);
            let (run, level, len) = if intra && intra_vlc && !mpeg1 {
                if code >= 1024 {
                    DCT_TAB0A[((code >> 8) as usize).saturating_sub(4).min(251)]
                } else if code >= 512 {
                    DCT_TAB1A[((code >> 6) as usize).saturating_sub(8).min(7)]
                } else if code >= 256 {
                    DCT_TAB2[((code >> 4) as usize).saturating_sub(16).min(15)]
                } else if code >= 128 {
                    DCT_TAB3[((code >> 3) as usize).saturating_sub(16).min(15)]
                } else if code >= 64 {
                    DCT_TAB4[((code >> 2) as usize).saturating_sub(16).min(15)]
                } else if code >= 32 {
                    DCT_TAB5[((code >> 1) as usize).saturating_sub(16).min(15)]
                } else if code >= 16 {
                    DCT_TAB6[(code as usize).saturating_sub(16).min(15)]
                } else {
                    break;
                }
            } else if code >= 16384 {
                let idx = ((code >> 12) as usize).saturating_sub(4).min(11);
                if !intra && i == 0 {
                    DCT_FIRST[idx]
                } else {
                    DCT_NEXT[idx]
                }
            } else if code >= 1024 {
                DCT_TAB0[((code >> 8) as usize).saturating_sub(4).min(59)]
            } else if code >= 512 {
                DCT_TAB1[((code >> 6) as usize).saturating_sub(8).min(7)]
            } else if code >= 256 {
                DCT_TAB2[((code >> 4) as usize).saturating_sub(16).min(15)]
            } else if code >= 128 {
                DCT_TAB3[((code >> 3) as usize).saturating_sub(16).min(15)]
            } else if code >= 64 {
                DCT_TAB4[((code >> 2) as usize).saturating_sub(16).min(15)]
            } else if code >= 32 {
                DCT_TAB5[((code >> 1) as usize).saturating_sub(16).min(15)]
            } else if code >= 16 {
                DCT_TAB6[(code as usize).saturating_sub(16).min(15)]
            } else {
                break;
            };

            self.skip_bits(len as usize);
            if run == 64 {
                // End of block
                break;
            }
            if run == 65 {
                // Escape code: 6-bit run + 12-bit signed level (MPEG-2) or 8/16-bit (MPEG-1)
                if !self.ensure_bits(24, refill) {
                    return false;
                }
                let esc_run = self.ubits(6) as usize;
                self.skip_bits(6);
                let raw_level = if !mpeg1 {
                    let v = self.sbits(12);
                    self.skip_bits(12);
                    v
                } else {
                    let mut v = self.sbits(8);
                    self.skip_bits(8);
                    if (v & 0x7F) == 0 {
                        let lo = self.ubits(8) as i32;
                        self.skip_bits(8);
                        v = lo + 2 * v;
                    }
                    v
                };
                i += esc_run;
                if i >= 64 {
                    break;
                }
                let qm = qmat[i] as i32;
                let mut val = if intra {
                    (raw_level * qscale * qm) >> 4
                } else {
                    let sgn = if raw_level > 0 {
                        1
                    } else if raw_level < 0 {
                        -1
                    } else {
                        0
                    };
                    ((2 * raw_level + sgn) * qscale * qm) >> 5
                };
                val = val.clamp(-2048, 2047);
                dct[scan[i]] = val as i16;
            } else {
                i += run as usize;
                if i >= 64 {
                    break;
                }
                if !self.ensure_bits(1, refill) {
                    return false;
                }
                let sign = self.sbits(1);
                self.skip_bits(1);
                let qm = qmat[i] as i32;
                let mag = if intra {
                    ((level as i32) * qscale * qm) >> 4
                } else {
                    ((2 * (level as i32) + 1) * qscale * qm) >> 5
                };
                let val = ((mag ^ sign) - sign).clamp(-2048, 2047);
                dct[scan[i]] = val as i16;
            }
            i += 1;
        }
        true
    }

    fn exec_bdec(&mut self, val: u32, refill: &mut dyn FnMut(&mut Self) -> bool) -> bool {
        let fb = (val & 0x3F) as usize;
        if !self.ensure_bits(fb + 8, refill) {
            return false;
        }
        self.skip_bits(fb);

        let mbi = ((val >> 27) & 1) != 0;
        let dcr = ((val >> 26) & 1) != 0;
        let dt_interlaced = ((val >> 25) & 1) != 0;
        let qsc = ((val >> 16) & 0x1F) as usize;
        let qst = ((self.ctrl >> 22) & 1) != 0;
        let qscale = if qst {
            NON_LINEAR_QSC[qsc]
        } else {
            (qsc as i32) * 2
        };
        let idp = (self.ctrl >> 16) & 3;

        if dcr {
            let init = 128 << idp;
            self.dc_pred = [init, init, init];
        }
        self.ecd = false;
        self.scd = false;

        let mut mb_y = [0i16; 256];
        let mut mb_cb = [0i16; 64];
        let mut mb_cr = [0i16; 64];

        if mbi {
            self.cbp = 0x3F;
            let (y_off, y_stride) = if dt_interlaced { (16, 32) } else { (128, 16) };
            let y_bases = [0usize, 8, y_off, y_off + 8];
            for &base in &y_bases {
                let mut dct = [0i16; 64];
                let Some(diff) = self.decode_dc_diff(false, refill) else {
                    return false;
                };
                self.dc_pred[0] += diff;
                dct[0] = (self.dc_pred[0] << (3 - idp)) as i16;
                if !self.decode_ac_block(true, qscale, &mut dct, refill) {
                    return false;
                }
                let blk = idct_8x8(&dct);
                for r in 0..8 {
                    for c in 0..8 {
                        mb_y[base + r * y_stride + c] = blk[r * 8 + c].clamp(0, 255);
                    }
                }
            }
            for (ci, dst) in [(1usize, &mut mb_cb), (2usize, &mut mb_cr)] {
                let mut dct = [0i16; 64];
                let Some(diff) = self.decode_dc_diff(true, refill) else {
                    return false;
                };
                self.dc_pred[ci] += diff;
                dct[0] = (self.dc_pred[ci] << (3 - idp)) as i16;
                if !self.decode_ac_block(true, qscale, &mut dct, refill) {
                    return false;
                }
                let blk = idct_8x8(&dct);
                for k in 0..64 {
                    dst[k] = blk[k].clamp(0, 255);
                }
            }
        } else {
            // Non-intra: decode 6-bit CBP via Table B-9
            if !self.ensure_bits(16, refill) {
                return false;
            }
            let code = self.ubits(16);
            let (cbp, len) = if code >= 0x2000 {
                let idx = (self.ubits(7) as usize)
                    .saturating_sub(16)
                    .min(CBP_7.len() - 1);
                CBP_7[idx]
            } else {
                let idx = (self.ubits(9) as usize).min(CBP_9.len() - 1);
                CBP_9[idx]
            };
            self.skip_bits(len as usize);
            self.cbp = cbp;

            let (y_off, y_stride) = if dt_interlaced { (16, 32) } else { (128, 16) };
            let y_bases = [
                (0x20u8, 0usize),
                (0x10u8, 8usize),
                (0x08u8, y_off),
                (0x04u8, y_off + 8),
            ];
            for (bit, base) in y_bases {
                if (cbp & bit) != 0 {
                    let mut dct = [0i16; 64];
                    if !self.decode_ac_block(false, qscale, &mut dct, refill) {
                        return false;
                    }
                    let blk = idct_8x8(&dct);
                    for r in 0..8 {
                        for c in 0..8 {
                            mb_y[base + r * y_stride + c] = blk[r * 8 + c];
                        }
                    }
                }
            }
            for (bit, dst) in [(0x02u8, &mut mb_cb), (0x01u8, &mut mb_cr)] {
                if (cbp & bit) != 0 {
                    let mut dct = [0i16; 64];
                    if !self.decode_ac_block(false, qscale, &mut dct, refill) {
                        return false;
                    }
                    let blk = idct_8x8(&dct);
                    dst.copy_from_slice(&blk);
                }
            }
        }

        // Emit 48 qwords: 256 i16 Y + 64 i16 Cb + 64 i16 Cr = 768 bytes
        let push_i16s = |out: &mut VecDeque<u128>, slice: &[i16]| {
            for chunk in slice.as_chunks::<8>().0 {
                let mut b = [0u8; 16];
                for (i, &v) in chunk.iter().enumerate() {
                    b[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
                }
                out.push_back(u128::from_le_bytes(b));
            }
        };
        push_i16s(&mut self.out_qwords, &mb_y);
        push_i16s(&mut self.out_qwords, &mb_cb);
        push_i16s(&mut self.out_qwords, &mb_cr);

        // Check trailing zero stuffing / start code (hardware BDEC step 4)
        if self.ensure_bits(8, refill) && self.ubits(8) == 0 {
            if self.bit_pos != 0 {
                self.skip_bits(8 - self.bit_pos);
            }
            while self.ensure_bits(24, refill) {
                let sc = self.ubits(24);
                if sc != 0 {
                    if sc == 1 {
                        self.scd = true;
                    } else {
                        self.ecd = true;
                    }
                    break;
                }
                self.skip_bits(8);
            }
        }
        true
    }

    fn exec_idec(&mut self, val: u32, refill: &mut dyn FnMut(&mut Self) -> bool) -> bool {
        let fb = (val & 0x3F) as usize;
        let rgb16 = ((val >> 27) & 1) != 0;
        let qsc = ((val >> 16) & 0x1F) as usize;
        let qst = ((self.ctrl >> 22) & 1) != 0;
        let mut qscale = if qst {
            NON_LINEAR_QSC[qsc]
        } else {
            (qsc as i32) * 2
        };
        let idp = (self.ctrl >> 16) & 3;
        if !self.ensure_bits(fb + 8, refill) {
            return false;
        }
        self.skip_bits(fb);
        let init = 128 << idp;
        self.dc_pred = [init, init, init];
        self.ecd = false;
        self.scd = false;

        // Decode at least one Intra MB (or full slice until 0x000001 start code)
        let mut decoded_any = false;
        for _ in 0..64 {
            if !self.ensure_bits(24, refill) {
                return decoded_any;
            }
            if self.ubits(23) == 0 {
                break;
            }
            let mbai = self.vdec_mbai();
            if mbai == 0 {
                break;
            }
            let mbtype = self.vdec_mbtype();
            if mbtype == 0 {
                break;
            }
            if (mbtype & (MB_QUANT as u32)) != 0 {
                if !self.ensure_bits(5, refill) {
                    return decoded_any;
                }
                let q = self.ubits(5) as usize;
                self.skip_bits(5);
                qscale = if qst {
                    NON_LINEAR_QSC[q]
                } else {
                    (q as i32) * 2
                };
            }
            let mut y_u8 = [0u8; 256];
            let mut cb_u8 = [128u8; 64];
            let mut cr_u8 = [128u8; 64];
            let y_bases = [0usize, 8, 128, 136];
            for &base in &y_bases {
                let mut dct = [0i16; 64];
                let Some(diff) = self.decode_dc_diff(false, refill) else {
                    return decoded_any;
                };
                self.dc_pred[0] += diff;
                dct[0] = (self.dc_pred[0] << (3 - idp)) as i16;
                if !self.decode_ac_block(true, qscale, &mut dct, refill) {
                    return decoded_any;
                }
                let blk = idct_8x8(&dct);
                for r in 0..8 {
                    for c in 0..8 {
                        y_u8[base + r * 16 + c] = blk[r * 8 + c].clamp(0, 255) as u8;
                    }
                }
            }
            for (ci, dst) in [(1usize, &mut cb_u8), (2usize, &mut cr_u8)] {
                let mut dct = [0i16; 64];
                let Some(diff) = self.decode_dc_diff(true, refill) else {
                    return decoded_any;
                };
                self.dc_pred[ci] += diff;
                dct[0] = (self.dc_pred[ci] << (3 - idp)) as i16;
                if !self.decode_ac_block(true, qscale, &mut dct, refill) {
                    return decoded_any;
                }
                let blk = idct_8x8(&dct);
                for k in 0..64 {
                    dst[k] = blk[k].clamp(0, 255) as u8;
                }
            }
            self.push_csc_macroblock(&y_u8, &cb_u8, &cr_u8, rgb16);
            decoded_any = true;
        }
        if self.bit_pos != 0 {
            self.skip_bits(8 - self.bit_pos);
        }
        while self.ensure_bits(24, refill) && self.ubits(24) == 0 {
            self.skip_bits(8);
        }
        self.scd = (self.peek_bits32() >> 8) == 0x0000_0001;
        true
    }

    fn push_csc_macroblock(
        &mut self,
        y_plane: &[u8],
        cb_plane: &[u8],
        cr_plane: &[u8],
        rgb16: bool,
    ) {
        // Chroma is shared by a 2x2 group. The IPU truncates each term
        // separately, then rounds the sum (see pcsx2/IPU/yuv2rgb.cpp).
        let rgb = |idx: usize| {
            let chroma = (idx / 32) * 8 + (idx % 16) / 2;
            let y = i32::from(y_plane[idx]);
            let cb = i32::from(cb_plane[chroma]) - 128;
            let cr = i32::from(cr_plane[chroma]) - 128;
            let color = if self.limited_range_csc {
                let lum = (149 * (y - 16).max(0)) >> 6;
                [
                    (204 * cr) >> 6,
                    ((-104 * cr) >> 6) + ((-50 * cb) >> 6),
                    (258 * cb) >> 6,
                ]
                .map(|delta| (lum + delta + 1) >> 1)
            } else {
                [
                    y + ((359 * cr) >> 8),
                    y - ((88 * cb + 183 * cr) >> 8),
                    y + ((454 * cb) >> 8),
                ]
            };
            color.map(|v| v.clamp(0, 255) as u8)
        };
        if rgb16 {
            let mut px = [0u16; 256];
            for (idx, pixel) in px.iter_mut().enumerate() {
                let [r, g, b] = rgb(idx).map(|v| u16::from(v >> 3));
                *pixel = r | (g << 5) | (b << 10) | 0x8000;
            }
            for chunk in px.as_chunks::<8>().0 {
                let mut bytes = [0u8; 16];
                for (i, &c) in chunk.iter().enumerate() {
                    bytes[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
                }
                self.out_qwords.push_back(u128::from_le_bytes(bytes));
            }
        } else {
            let mut rgba = [0u8; 256 * 4];
            for (idx, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let [r, g, b] = rgb(idx);
                *pixel = [r, g, b, 0x80];
            }
            for chunk in rgba.as_chunks::<16>().0 {
                self.out_qwords.push_back(u128::from_le_bytes(*chunk));
            }
        }
    }

    pub fn write_ctrl(&mut self, val: u32) {
        if (val & (1 << 30)) != 0 {
            self.reset();
        }
        self.ctrl = val & 0x3FFF_0000;
    }

    #[inline]
    pub fn read_ctrl(&self) -> u32 {
        let ifc = (self.in_bytes.len().div_ceil(16) as u32).min(8);
        let ofc = (self.out_qwords.len() as u32).min(8);
        let cbp = ((self.cbp as u32) & 0x3F) << 8;
        let ecd = u32::from(self.ecd) << 14;
        let scd = u32::from(self.scd || (self.peek_bits32() >> 8) == 0x0000_0001) << 15;
        let busy = u32::from(self.is_busy()) << 31;
        busy | (self.ctrl & 0x3FFF_0000) | scd | ecd | cbp | (ofc << 4) | ifc
    }

    #[inline]
    pub fn read_bp(&self) -> u32 {
        let total_bits = self.avail_bits();
        let qwords = total_bits.div_ceil(128).min(8);
        let bp = (qwords * 128).saturating_sub(total_bits.min(qwords * 128)) & 0x7F;
        ((qwords as u32) << 8) | (bp as u32)
    }
}
