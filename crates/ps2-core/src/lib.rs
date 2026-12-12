//! PlayStation 2 bare-metal core emulation library.
//!
//! Provides the Emotion Engine (R5900 + COP0 + FPU + MMI), EE memory bus, deterministic
//! cycle scheduler, DMAC (including GIF Path 3), hardware timers/INTC/SIF, ELF32 & BIOS
//! `ROMDIR` loaders, and a built-in R5900 demo binary for self-contained verification.

pub mod bios;
pub mod cdvd;
pub mod demo;
pub mod dmac;
pub mod ee;
pub mod elf;
pub mod error;
pub mod hw;
pub mod iop;
pub mod ipu;
pub mod kernel;
pub mod machine;
pub mod memory;
pub mod mtvu;
pub mod savestate;
pub mod scheduler;
pub mod sif;
pub mod sio2;
pub mod spu2;
pub mod tlb;
pub mod vif;
mod vif_asm;
pub mod vu;
mod widescreen;

pub use bios::{BiosInfo, RomDirEntry};
pub use cdvd::{
    CdvdController, CdvdDiscType, Iso9660Disc, IsoEntry, Ps2Rtc, SystemCnf, build_synthetic_ps2_iso,
};
pub use demo::build_builtin_demo_elf;
pub use dmac::{DmaChannelId, DmaTransferEvent, Dmac};
pub use ee::{EeCpu, GPR_NAMES, SyscallEvent, syscall_name};
pub use elf::{ElfImage, ElfSection, ElfSegment, ElfSymbol};
pub use error::{CoreError, CoreResult};
pub use hw::{EeHw, EeTimer, Intc};
pub use iop::{IopCpu, IopDmaChannel, IopTimer, iop_irq};
pub use kernel::{EeKernel, EeSema, EeThread, IrqHandlerEntry};
pub use machine::{Ps2Machine, StopReason, TraceEntry};
pub use memory::{
    BIOS_ROM_SIZE, IOP_RAM_SIZE, MAIN_RAM_SIZE, MemRegion, MemoryMap, SCRATCHPAD_SIZE,
    resolve_ee_addr,
};
pub use mtvu::MtvuProducer;
pub use ps2_gs::GsState;
pub use savestate::{SAVESTATE_MAGIC, SAVESTATE_VERSION, decode_machine, encode_machine};
pub use scheduler::{
    CYCLES_PER_FRAME_NTSC, CYCLES_PER_FRAME_PAL, EE_CLOCK_HZ, EventKind, Scheduler, VideoStandard,
};
pub use sif::SifBridge;
pub use sio2::{
    DualShock2, MEMCARD_PAGE_DATA_SIZE, MEMCARD_PAGE_RAW_SIZE, MEMCARD_RAW_SIZE, MEMCARD_SIZE,
    McTransferMode, MemoryCard, Sio2, button as pad_button,
};
pub use spu2::{
    ADMA_FIFO_CAPACITY, SPU2_RAM_SIZE, SPU2_SAMPLE_RATE_HZ, Spu2, Spu2Core, Spu2CoreDiag,
    Spu2Diagnostics, Spu2Voice, Spu2VoiceDiag, VOICES_PER_CORE, decode_adpcm_block,
    encode_adpcm_block,
};
pub use tlb::{TLB_ENTRY_COUNT, Tlb, TlbEntry, TlbLookup};
pub use vif::VifUnit;
pub use vu::{VU0_CODE_SIZE, VU0_DATA_SIZE, VU1_CODE_SIZE, VU1_DATA_SIZE, VuMicroExecutor, VuUnit};
