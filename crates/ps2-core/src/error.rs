//! Structured error types for the PS2 core emulator.

#![forbid(unsafe_code)]

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid ELF image: {0}")]
    InvalidElf(&'static str),

    #[error("unsupported ELF target: {0}")]
    UnsupportedElf(&'static str),

    #[error("invalid PS2 BIOS image: {0}")]
    InvalidBios(&'static str),

    #[error("segment load address 0x{addr:08X} ({size} bytes) out of EE RAM bounds")]
    SegmentOutOfBounds { addr: u32, size: u32 },

    #[error("invalid PS2 save state: {0}")]
    InvalidSaveState(&'static str),
}

pub type CoreResult<T> = Result<T, CoreError>;
