//! Top-level `Ps2Machine` orchestrating EE CPU, MemoryMap, DMAC, HW, GS, Scheduler,
//! breakpoints, and live reverse-engineering telemetry.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::Path;

use ps2_gs::GsState;

use crate::bios::BiosInfo;
use crate::cdvd::{CdvdController, Iso9660Disc};
use crate::demo::build_builtin_demo_elf;
use crate::dmac::Dmac;
use crate::ee::{EeCpu, SyscallEvent};
use crate::elf::ElfImage;
use crate::error::CoreResult;
use crate::hw::{EeHw, Intc};
use crate::iop::{IopCpu, iop_irq};
use crate::memory::MemoryMap;
use crate::scheduler::{EventKind, Scheduler, VideoStandard};
use crate::sio2::Sio2;
use crate::spu2::Spu2;
use crate::vif::VifUnit;
use crate::vu::VuUnit;

const MAX_SYSCALL_LOG: usize = 128;
const TRACE_RING_CAP: usize = 256;

/// Single entry in the live EE execution trace ring buffer.
#[derive(Debug, Clone, Copy)]
pub struct TraceEntry {
    pub cycle: u64,
    pub pc: u32,
    pub opcode: u32,
}

/// Reason `run_cycles` / `run_frame` returned control to the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    CycleBudgetReached,
    FrameComplete,
    BreakpointHit(u32),
    Halted,
}

/// Complete PlayStation 2 virtual machine instance.
pub struct Ps2Machine {
    pub ee: EeCpu,
    pub iop: IopCpu,
    pub vu0: VuUnit,
    pub vu1: VuUnit,
    pub vif0: VifUnit,
    pub vif1: VifUnit,
    pub spu2: Spu2,
    pub sio2: Sio2,
    pub cdvd: CdvdController,
    pub(crate) widescreen: Option<crate::widescreen::Widescreen>,
    pub mem: MemoryMap,
    pub dmac: Dmac,
    pub hw: EeHw,
    pub gs: GsState,
    pub(crate) reflection: Option<Vec<u8>>,
    pub scheduler: Scheduler,

    pub loaded_elf: Option<ElfImage>,
    pub loaded_bios: Option<BiosInfo>,
    pub loaded_iso: Option<Iso9660Disc>,
    /// Start of RAM used for executable overlays that can change without an I-cache flush.
    pub ee_overlay_start: Option<u32>,
    /// Optional `cdrom0:\SLUS_...;1` ELF path for authentic BIOS `EELOAD` FastBoot.
    pub fast_boot_elf: Option<String>,
    fast_boot_patched: bool,
    pub breakpoints: BTreeSet<u32>,
    pub trace_enabled: bool,
    trace_ring: Vec<TraceEntry>,
    trace_cursor: usize,
    syscall_log: Vec<SyscallEvent>,
}

impl Default for Ps2Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Ps2Machine {
    pub fn new() -> Self {
        Self {
            ee: EeCpu::new(),
            iop: IopCpu::new(),
            vu0: VuUnit::new_vu0(),
            vu1: VuUnit::new_vu1(),
            vif0: VifUnit::new(),
            vif1: VifUnit::new(),
            spu2: Spu2::new(),
            sio2: Sio2::new(),
            cdvd: CdvdController::new(),
            widescreen: None,
            mem: MemoryMap::new(),
            dmac: Dmac::new(),
            hw: EeHw::default(),
            gs: GsState::new(),
            reflection: None,
            scheduler: Scheduler::new(),
            loaded_elf: None,
            loaded_bios: None,
            loaded_iso: None,
            ee_overlay_start: None,
            fast_boot_elf: None,
            fast_boot_patched: false,
            breakpoints: BTreeSet::new(),
            trace_enabled: false,
            trace_ring: Vec::with_capacity(TRACE_RING_CAP),
            trace_cursor: 0,
            syscall_log: Vec::with_capacity(MAX_SYSCALL_LOG),
        }
    }

    /// Loads a PS2 BIOS ROM image from bytes and parses its `ROMDIR`.
    pub fn load_bios_bytes(&mut self, data: &[u8]) -> CoreResult<&BiosInfo> {
        let info = BiosInfo::parse(data)?;
        self.mem.load_bios_bytes(data);
        self.loaded_bios = Some(info);
        self.iop.enabled = true;
        self.reset();
        Ok(self.loaded_bios.as_ref().expect("just set"))
    }

    /// Loads a PS2 BIOS ROM file from disk.
    pub fn load_bios_file(&mut self, path: impl AsRef<Path>) -> CoreResult<&BiosInfo> {
        let bytes = std::fs::read(path)?;
        self.load_bios_bytes(&bytes)
    }

    /// Loads a PS2 ELF32 binary from bytes into EE Main RAM and prepares CPU boot state.
    pub fn load_elf_bytes(&mut self, data: &[u8]) -> CoreResult<&ElfImage> {
        let elf = ElfImage::parse(data)?;
        self.widescreen = None;
        self.gs.most_wanted = false;
        self.reflection = None;
        self.hw.ipu.limited_range_csc = false;
        self.ee_overlay_start = None;
        self.mem.reset_volatile();
        self.dmac.reset();
        self.hw.reset();
        self.gs.reset();
        self.scheduler.reset();
        self.syscall_log.clear();
        self.trace_ring.clear();
        self.trace_cursor = 0;
        self.fast_boot_patched = false;

        elf.load_into_ram(data, &mut self.mem)?;
        self.ee.reset_for_elf(elf.entry_point);
        self.loaded_elf = Some(elf);
        Ok(self.loaded_elf.as_ref().expect("just set"))
    }

    /// Loads a PS2 ELF32 binary from disk.
    pub fn load_elf_file(&mut self, path: impl AsRef<Path>) -> CoreResult<&ElfImage> {
        let bytes = std::fs::read(path)?;
        self.load_elf_bytes(&bytes)
    }

    /// Loads a PS2 ISO9660 disc image from bytes (`SYSTEM.CNF` -> `BOOT2` ELF)
    /// and mounts the raw disc image into the IOP CDVD hardware controller.
    pub fn load_iso_bytes(&mut self, data: &[u8]) -> CoreResult<(&Iso9660Disc, String)> {
        let disc = Iso9660Disc::parse(data)?;
        let sector_size = disc.sector_size;
        let (boot_name, elf_bytes) = disc.extract_boot_elf(data)?;
        self.load_elf_bytes(&elf_bytes)?;
        self.cdvd.mount_disc_bytes(data.to_vec(), sector_size);
        self.set_loaded_disc(disc);
        Ok((self.loaded_iso.as_ref().expect("just set"), boot_name))
    }

    /// Loads a PS2 ISO9660 disc image directly from disk via streaming `File` I/O
    /// (zero full-disc RAM copy — a 4.3 GB PS2 DVD uses < 64 KiB of heap RAM).
    pub fn load_iso_file(&mut self, path: impl AsRef<Path>) -> CoreResult<(&Iso9660Disc, String)> {
        let path = path.as_ref();
        let disc = Iso9660Disc::parse_file(path)?;
        let sector_size = disc.sector_size;
        let (boot_name, elf_bytes) = disc.extract_boot_elf_file(path)?;
        self.load_elf_bytes(&elf_bytes)?;
        self.cdvd.mount_disc_file(path, sector_size)?;
        self.set_loaded_disc(disc);
        Ok((self.loaded_iso.as_ref().expect("just set"), boot_name))
    }

    /// Mounts a PS2 ISO9660 disc image into the CDVD drive alongside an already-loaded BIOS
    /// (for full BIOS -> OSDSYS -> DVD game boot without resetting EE/BIOS state).
    pub fn mount_iso_file(&mut self, path: impl AsRef<Path>) -> CoreResult<&Iso9660Disc> {
        let path = path.as_ref();
        let disc = Iso9660Disc::parse_file(path)?;
        let sector_size = disc.sector_size;
        self.cdvd.mount_disc_file(path, sector_size)?;
        self.set_loaded_disc(disc);
        Ok(self.loaded_iso.as_ref().expect("just set"))
    }

    fn set_loaded_disc(&mut self, disc: Iso9660Disc) {
        self.widescreen = None;
        self.cdvd.disc_serial.clear();
        if let Some(cnf) = &disc.system_cnf {
            let clean = cnf
                .boot2_path
                .trim()
                .trim_start_matches("cdrom0:")
                .trim_start_matches('\\')
                .trim_start_matches('/');
            let serial = clean
                .split(';')
                .next()
                .unwrap_or(clean)
                .replace(['_', '.'], "");
            self.cdvd.disc_serial = serial;
        }
        self.loaded_iso = Some(disc);
        // These paths are verified only against the US Most Wanted executable.
        let elf = if self.cdvd.disc_serial == "SLUS21267"
            && let Some((bytes, 0x270F_8C03)) = self.boot_elf_with_crc()
        {
            ElfImage::parse(&bytes).ok()
        } else {
            None
        };
        let most_wanted = elf.is_some();
        self.ee_overlay_start = elf.and_then(|elf| {
            elf.segments
                .iter()
                .filter_map(|segment| segment.vaddr.checked_add(segment.mem_size as u32))
                .max()
        });
        self.gs.most_wanted = most_wanted;
        self.reflection = None;
        self.hw.ipu.limited_range_csc = most_wanted;
    }

    pub(crate) fn boot_elf_with_crc(&self) -> Option<(Vec<u8>, u32)> {
        let (_, bytes) = self
            .loaded_iso
            .as_ref()?
            .extract_boot_elf_with(|_, lba, out| self.cdvd.read_mounted_sector(lba, out))
            .ok()?;
        // PCSX2 calls this a CRC, but computes an XOR of complete LE words.
        let (words, _) = bytes.as_chunks::<4>();
        let crc = words.iter().fold(0, |acc, &w| acc ^ u32::from_le_bytes(w));
        Some((bytes, crc))
    }

    /// Enables authentic BIOS `EELOAD` FastBoot using the mounted ISO's `SYSTEM.CNF` `BOOT2` ELF.
    pub fn enable_fast_boot(&mut self) -> Option<String> {
        let boot2 = self
            .loaded_iso
            .as_ref()?
            .system_cnf
            .as_ref()?
            .boot2_path
            .trim()
            .to_string();
        self.fast_boot_elf = Some(boot2.clone());
        self.fast_boot_patched = false;
        Some(boot2)
    }

    /// Patches `EELOAD`'s default `"rom0:OSDSYS"` string in EE RAM with `fast_boot_elf`
    /// the first time `EELOAD` (`0x0008_2000`) is loaded by the BIOS kernel.
    /// Fast inline check whether `EELOAD` FastBoot patching is still armed.
    #[inline(always)]
    pub const fn needs_fast_boot_patch(&self) -> bool {
        !self.fast_boot_patched && self.fast_boot_elf.is_some()
    }

    #[inline]
    pub fn maybe_apply_eeload_fast_boot(&mut self) {
        if self.fast_boot_patched {
            return;
        }
        let Some(ref target) = self.fast_boot_elf else {
            return;
        };
        if (self.ee.pc & 0x1FFF_FFFF) != 0x0008_2000 {
            return;
        }
        const NEEDLE: &[u8] = b"rom0:OSDSYS\0";
        let ram = self.mem.ram_mut();
        let start = 0x0008_2000usize;
        let end = 0x000A_2000usize.min(ram.len());
        if let Some(rel) = ram[start..end]
            .windows(NEEDLE.len())
            .position(|w| w == NEEDLE)
        {
            let pos = start + rel;
            let bytes = target.as_bytes();
            let max_len = (end - pos).saturating_sub(1);
            let n = bytes.len().min(max_len);
            ram[pos..pos + n].copy_from_slice(&bytes[..n]);
            ram[pos + n] = 0;
            self.fast_boot_patched = true;
        }
    }

    /// Loads the built-in bare-metal PS2 R5900 demo ELF (zero external assets needed).
    pub fn load_builtin_demo(&mut self) -> CoreResult<Vec<u8>> {
        let bytes = build_builtin_demo_elf();
        self.load_elf_bytes(&bytes)?;
        Ok(bytes)
    }

    /// Enables deterministic 3-stage `EE → MTVU (VIF1+VU1) → MTGS (GsState+Vulkan)` pipelining
    /// in headless mode (CLI benchmarks).
    pub fn attach_mtvu_mtgs(&mut self, vk: ps2_gs::VulkanGsRenderer) -> Result<(), String> {
        self.attach_mtvu_mtgs_mode(vk, ps2_gs::MtgsRenderMode::Headless)
    }

    /// Seed feedback before the first draw, including single-threaded warmup.
    pub fn restore_render_history(
        &mut self,
        vk: &mut ps2_gs::VulkanGsRenderer,
    ) -> Result<(), String> {
        if self.gs.most_wanted
            && let Some(pixels) = self.reflection.take()
        {
            vk.restore_reflection(pixels)?;
        }
        Ok(())
    }

    /// Enables deterministic 3-stage `EE → MTVU (VIF1+VU1) → MTGS (GsState+Vulkan)` pipelining
    /// with explicit `mode` (`Headless` or `LiveDisplay` for PS2 Studio).
    pub fn attach_mtvu_mtgs_mode(
        &mut self,
        mut vk: ps2_gs::VulkanGsRenderer,
        mode: ps2_gs::MtgsRenderMode,
    ) -> Result<(), String> {
        self.restore_render_history(&mut vk)?;
        let mut shadow_vif1 = self.vif1.clone();
        shadow_vif1.prepare_for_mtvu_shadow();
        let worker_vif1 = std::mem::replace(&mut self.vif1, shadow_vif1);
        let worker_vu1 = std::mem::replace(&mut self.vu1, VuUnit::new_vu1());
        let ee_gs_shadow = self.gs.new_shadow_from();
        let worker_gs = Box::new(std::mem::replace(&mut self.gs, ee_gs_shadow));
        let producer = crate::mtvu::MtvuProducer::spawn_with_mode(
            worker_vif1,
            worker_vu1,
            worker_gs,
            vk,
            mode,
        )?;
        self.gs.set_sink(Box::new(producer));
        Ok(())
    }

    /// Flushes and shuts down `ps2-mtvu` and `ps2-mtgs-vk`, restoring authoritative
    /// `vif1`, `vu1`, and `gs` back into `self` for bit-exact `PS2S` savestates and stats.
    pub fn detach_mtvu_mtgs(
        &mut self,
    ) -> Result<(ps2_gs::VulkanGsRenderer, Vec<ps2_gs::MtgsFrameDone>), String> {
        let sink = self.gs.detach_sink()?;
        let producer = sink
            .into_any()
            .downcast::<crate::mtvu::MtvuProducer>()
            .map_err(|_| "attached sink is not MtvuProducer".to_string())?;
        let (mut worker_vif1, worker_vu1, worker_gs, mut vk, remaining) = producer.shutdown()?;
        if self.gs.most_wanted {
            // Only the EE shadow sees take_irq(). Replaying an already consumed VIF1
            // interrupt on a pause or state capture changes the timing of the race.
            worker_vif1.irq_pending = self.vif1.irq_pending;
        }
        self.vif1 = worker_vif1;
        self.vu1 = worker_vu1;
        self.gs = *worker_gs;
        if self.gs.most_wanted {
            self.reflection = vk.capture_reflection()?;
        }
        Ok((vk, remaining))
    }

    /// Captures a deterministic, RLE-compressed, checksummed binary snapshot of the full VM.
    pub fn save_state_bytes(&self) -> Vec<u8> {
        crate::savestate::encode_machine(self)
    }

    /// Restores full VM state from a `PS2S` binary snapshot (verifying checksum first).
    pub fn load_state_bytes(&mut self, bytes: &[u8]) -> CoreResult<()> {
        crate::savestate::decode_machine(self, bytes)?;
        if let Some(patch) = &mut self.widescreen {
            patch.after_load(self.mem.ram_mut());
        }
        Ok(())
    }

    /// Writes a binary save state snapshot to disk.
    pub fn save_state_file(&self, path: impl AsRef<Path>) -> CoreResult<usize> {
        let bytes = self.save_state_bytes();
        let len = bytes.len();
        std::fs::write(path, bytes)?;
        Ok(len)
    }

    /// Loads and validates a binary save state snapshot from disk.
    pub fn load_state_file(&mut self, path: impl AsRef<Path>) -> CoreResult<()> {
        let bytes = std::fs::read(path)?;
        self.load_state_bytes(&bytes)
    }

    /// Resets hardware subsystems and PC to either the loaded ELF entry or BIOS reset vector.
    pub fn reset(&mut self) {
        self.dmac.reset();
        let limited_range_csc = self.hw.ipu.limited_range_csc;
        self.hw.reset();
        self.hw.ipu.limited_range_csc = limited_range_csc;
        self.gs.reset();
        self.reflection = None;
        self.scheduler.reset();
        self.iop.reset();
        self.vu0.reset();
        self.vu1.reset();
        self.vif0.reset();
        self.vif1.reset();
        self.spu2.reset();
        self.sio2.reset();
        self.cdvd.reset();
        self.syscall_log.clear();
        self.trace_ring.clear();
        self.trace_cursor = 0;
        self.fast_boot_patched = false;
        if let Some(elf) = &self.loaded_elf {
            self.ee.reset_for_elf(elf.entry_point);
        } else {
            self.ee.reset_boot_state();
            if self.loaded_bios.is_some() {
                // Let the real IOP BIOS drive SIFMAN/SIFCMD boot flags (0x20000 / 0x40000) naturally.
                self.hw.sif.smflg = 0;
            }
        }
    }

    pub fn toggle_breakpoint(&mut self, addr: u32) -> bool {
        let aligned = addr & !3;
        if !self.breakpoints.remove(&aligned) {
            self.breakpoints.insert(aligned);
            true
        } else {
            false
        }
    }

    pub fn syscall_log(&self) -> &[SyscallEvent] {
        &self.syscall_log
    }

    pub fn recent_trace(&self) -> &[TraceEntry] {
        &self.trace_ring
    }

    /// Executes a single EE R5900 instruction and advances hardware timers & scheduler.
    pub fn step(&mut self) -> StopReason {
        if self.ee.halted {
            return StopReason::Halted;
        }
        self.maybe_apply_eeload_fast_boot();

        let pc = self.ee.pc;
        if self.trace_enabled {
            let entry = TraceEntry {
                cycle: self.scheduler.cycle(),
                pc,
                opcode: self.mem.fetch_u32(pc),
            };
            if self.trace_ring.len() < TRACE_RING_CAP {
                self.trace_ring.push(entry);
            } else {
                self.trace_ring[self.trace_cursor] = entry;
                self.trace_cursor = (self.trace_cursor + 1) % TRACE_RING_CAP;
            }
        }

        let cycles = self.ee.step(
            &mut self.mem,
            &mut self.dmac,
            &mut self.hw,
            &mut self.gs,
            &mut self.vif0,
            &mut self.vif1,
            &mut self.vu0,
            &mut self.vu1,
        );

        if let Some(ev) = self.ee.last_syscall.take() {
            if self.syscall_log.len() >= MAX_SYSCALL_LOG {
                self.syscall_log.remove(0);
            }
            self.syscall_log.push(ev);
        }

        self.hw.tick_timers(cycles as u32);
        if self.iop.needs_sif1_pump(&self.hw.sif) {
            self.iop.pump_sif1_dma(&mut self.mem, &mut self.hw.sif);
        }
        self.iop.sync_ee_cycles(
            cycles,
            &mut self.mem,
            &mut self.hw.sif,
            &mut self.spu2,
            &mut self.sio2,
            &mut self.cdvd,
        );
        if self.dmac.needs_sif0_pump(&self.hw.sif) {
            self.dmac.pump_sif0_dma(&mut self.mem, &mut self.hw.sif);
        }
        self.scheduler.advance(cycles);
        if self.scheduler.cycle() >= self.scheduler.next_event_cycle() {
            self.process_due_events();
        }

        if self.ee.halted {
            StopReason::Halted
        } else {
            StopReason::CycleBudgetReached
        }
    }

    /// Executes one EE instruction on the JIT slow-path without taking asynchronous external IRQs
    /// mid-block. Peripheral timers, IOP JIT, SIF DMA, and scheduler events are synced by `NativeJit`
    /// at block/slice boundaries to avoid redundant per-instruction overhead.
    pub fn step_jit_slow(&mut self) -> StopReason {
        if self.ee.halted {
            return StopReason::Halted;
        }
        self.ee.step_no_irq(
            &mut self.mem,
            &mut self.dmac,
            &mut self.hw,
            &mut self.gs,
            &mut self.vif0,
            &mut self.vif1,
            &mut self.vu0,
            &mut self.vu1,
        );
        if let Some(ev) = self.ee.last_syscall.take() {
            if self.syscall_log.len() >= MAX_SYSCALL_LOG {
                self.syscall_log.remove(0);
            }
            self.syscall_log.push(ev);
        }
        if self.ee.halted {
            StopReason::Halted
        } else {
            StopReason::CycleBudgetReached
        }
    }

    /// Runs up to `max_cycles` EE cycles, stopping early on breakpoint or halt.
    pub fn run_cycles(&mut self, max_cycles: u64) -> StopReason {
        let target_cycle = self.scheduler.cycle().saturating_add(max_cycles);
        let has_bp = !self.breakpoints.is_empty();

        while self.scheduler.cycle() < target_cycle {
            if self.ee.halted {
                return StopReason::Halted;
            }
            if has_bp && self.breakpoints.contains(&self.ee.pc) {
                return StopReason::BreakpointHit(self.ee.pc);
            }
            self.step();
        }
        StopReason::CycleBudgetReached
    }

    /// Runs until the next VBlank frame completes (or hits a breakpoint / safety cap).
    pub fn run_frame(&mut self) -> StopReason {
        self.gs.clear_frame_capture();
        let start_frame = self.gs.stats.frames_presented;
        let has_bp = !self.breakpoints.is_empty();
        // Keep per-frame step budget fast & responsive on software/interpreter mode
        // while delivering genuine VBlank timing.
        let mut steps = 0u64;
        const MAX_STEPS_PER_FRAME: u64 = 50_000;

        while self.gs.stats.frames_presented == start_frame && steps < MAX_STEPS_PER_FRAME {
            if self.ee.halted {
                return StopReason::Halted;
            }
            if has_bp && steps > 0 && self.breakpoints.contains(&self.ee.pc) {
                return StopReason::BreakpointHit(self.ee.pc);
            }

            let cycles = self.ee.step(
                &mut self.mem,
                &mut self.dmac,
                &mut self.hw,
                &mut self.gs,
                &mut self.vif0,
                &mut self.vif1,
                &mut self.vu0,
                &mut self.vu1,
            );
            if let Some(ev) = self.ee.last_syscall.take() {
                if self.syscall_log.len() >= MAX_SYSCALL_LOG {
                    self.syscall_log.remove(0);
                }
                self.syscall_log.push(ev);
            }

            // Fast-forward idle VBlank polling loops: once frame draw setup finishes and
            // CPU spins waiting for CSR.VSINT, hop directly to the next scheduled event
            // (HBlank -> ... -> VBlankStart) so every hardware event fires in exact order.
            let advance = if steps >= 512
                && (steps & 31) == 0
                && self.gs.stats.frames_presented == start_frame
            {
                self.scheduler
                    .next_event_cycle()
                    .saturating_sub(self.scheduler.cycle())
                    .max(cycles)
            } else {
                cycles
            };

            self.hw.tick_timers(cycles as u32);
            if self.iop.needs_sif1_pump(&self.hw.sif) {
                self.iop.pump_sif1_dma(&mut self.mem, &mut self.hw.sif);
            }
            self.iop.sync_ee_cycles(
                cycles,
                &mut self.mem,
                &mut self.hw.sif,
                &mut self.spu2,
                &mut self.sio2,
                &mut self.cdvd,
            );
            if self.dmac.needs_sif0_pump(&self.hw.sif) {
                self.dmac.pump_sif0_dma(&mut self.mem, &mut self.hw.sif);
            }
            self.scheduler.advance(advance);
            if self.scheduler.cycle() >= self.scheduler.next_event_cycle() {
                self.process_due_events();
            }
            steps += 1;
        }

        // Ensure a VBlank completes when stepping an interpreter frame cap
        if self.gs.stats.frames_presented == start_frame {
            self.gs.begin_vblank();
            self.hw.intc.raise(Intc::IRQ_VBLANK_START);
        }

        StopReason::FrameComplete
    }

    /// Fires any scheduler events (HBlank, VBlank) and pumps armed EE↔IOP SIF DMA channels.
    #[inline]
    pub fn pump_events(&mut self) {
        if self.iop.needs_sif1_pump(&self.hw.sif) {
            self.iop.pump_sif1_dma(&mut self.mem, &mut self.hw.sif);
        }
        if self.dmac.needs_sif0_pump(&self.hw.sif) {
            self.dmac.pump_sif0_dma(&mut self.mem, &mut self.hw.sif);
        }
        if self.scheduler.cycle() >= self.scheduler.next_event_cycle() {
            self.process_due_events();
        }
    }

    /// Detects the active PS2 video refresh standard (`59.94 Hz` NTSC vs `50.00 Hz` PAL)
    /// from GS `SetGsCrt` mode, `DISPLAY1/2` scanline height, and loaded BIOS region.
    #[inline]
    pub fn video_standard(&self) -> VideoStandard {
        match self.gs.crt_mode {
            0x03 => return VideoStandard::Pal,
            0x02 | 0x50 | 0x51 | 0x52 | 0x53 => return VideoStandard::Ntsc,
            _ => {}
        }
        let disp = if self.gs.priv_regs.display2 != 0 {
            self.gs.priv_regs.display2
        } else {
            self.gs.priv_regs.display1
        };
        if disp != 0 {
            let dh = (((disp >> 44) & 0x7FF) as u32) + 1;
            if dh >= 500 {
                return VideoStandard::Pal;
            }
            if (400..500).contains(&dh) {
                return VideoStandard::Ntsc;
            }
        }
        if self.gs.fb_height == 256 || self.gs.fb_height == 512 {
            return VideoStandard::Pal;
        }
        if let Some(bios) = &self.loaded_bios
            && bios.region.contains("PAL")
        {
            return VideoStandard::Pal;
        }
        VideoStandard::Ntsc
    }

    fn process_due_events(&mut self) {
        let video_std = self.video_standard();
        while let Some(ev) = self.scheduler.pop_due() {
            match ev.kind {
                EventKind::HBlank => {
                    self.gs.begin_hblank();
                    self.hw.tick_hblank();
                    self.scheduler
                        .schedule(video_std.hblank_cycles(), EventKind::HBlank);
                }
                EventKind::VBlankStart => {
                    if let Some(patch) = &mut self.widescreen {
                        patch.apply(self.mem.ram_mut());
                    }
                    self.gs.begin_vblank();
                    self.hw.intc.raise(Intc::IRQ_VBLANK_START);
                    self.iop.raise_irq(iop_irq::VBLANK_START);
                    self.scheduler
                        .schedule(video_std.vblank_duration_cycles(), EventKind::VBlankEnd);
                    self.scheduler
                        .schedule(video_std.frame_cycles(), EventKind::VBlankStart);
                }
                EventKind::VBlankEnd => {
                    self.hw.intc.raise(Intc::IRQ_VBLANK_END);
                    self.iop.raise_irq(iop_irq::VBLANK_END);
                }
                _ => {}
            }
        }
    }
}
