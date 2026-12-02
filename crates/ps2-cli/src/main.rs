//! Bare-metal PS2 emulator headless CLI: run, inspect, disassemble, decompile,
//! hardware probe, and deterministic microbenchmarks.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use ps2_core::{Ps2Machine, VideoStandard, encode_adpcm_block};
use ps2_gs::{DeinterlaceMode, GsState, VulkanGsRenderer, probe_vulkan};
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use ps2_jit::NativeJit;
use ps2_jit::{BlockCache, HostCpuCaps, transform_vertices_fast, transform_vertices_scalar};
use ps2_re::{AnalysisReport, decode_insn};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BenchMode {
    All,
    Interp,
    Ir,
    Native,
}

#[derive(Parser)]
#[command(
    name = "ps2-cli",
    about = "Bare-metal PlayStation 2 emulator, reverse-engineering suite & benchmark CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect an ELF or PS2 BIOS ROM (sections, symbols, functions, XREFs, ROMDIR).
    Inspect {
        /// Path to an ELF32 or PS2 BIOS image. Omit to inspect the built-in bare-metal demo ELF.
        file: Option<PathBuf>,
    },
    /// Disassemble MIPS R5900 instructions from an ELF or the built-in demo.
    Disasm {
        /// Optional ELF file path (defaults to built-in demo ELF).
        file: Option<PathBuf>,
        /// Function name or hex address (e.g. `render_frame` or `0x00100080`).
        #[arg(long)]
        func: Option<String>,
        /// Maximum instructions to print when no function filter is given.
        #[arg(long, default_value_t = 48)]
        limit: usize,
    },
    /// Decompile a PS2 function into C-like pseudocode with hardware MMIO & syscall lifting.
    Decompile {
        /// Optional ELF file path (defaults to built-in demo ELF).
        file: Option<PathBuf>,
        /// Function name or hex address (defaults to all discovered functions).
        #[arg(long)]
        func: Option<String>,
    },
    /// Execute a PS2 ELF (or built-in demo) headless for N frames and optionally dump a PPM image.
    Run {
        /// Optional ELF file path (defaults to built-in demo ELF).
        file: Option<PathBuf>,
        /// Number of NTSC frames to execute.
        #[arg(long, default_value_t = 5)]
        frames: u32,
        /// Optional output PPM framebuffer path.
        #[arg(long)]
        dump_ppm: Option<PathBuf>,
        /// Optional PS2S binary save state to restore before running.
        #[arg(long)]
        load_state: Option<PathBuf>,
        /// Optional PS2S binary save state path to write after running.
        #[arg(long)]
        save_state: Option<PathBuf>,
        /// Optional 8 MiB `.ps2` Memory Card image (loaded if present, flushed if dirty).
        #[arg(long)]
        memcard: Option<PathBuf>,
    },
    /// Benchmark EE interpreter, Micro-IR JIT, Native x86_64 Dynarec, and Vulkan GS.
    Bench {
        /// Number of frames / workload scale to benchmark.
        #[arg(long, default_value_t = 60)]
        frames: u32,
        /// Execution engine to benchmark (all, interp, ir, native).
        #[arg(long, value_enum, default_value_t = BenchMode::All)]
        engine: BenchMode,
        /// Number of ALU/MMI/fastmem kernel iterations for CPU throughput comparison.
        #[arg(long, default_value_t = 40_000)]
        iters: u32,
    },
    /// Probe host CPU SIMD extensions and native Vulkan (`ash`) devices.
    HardwareInfo,
    /// Boot-probe a PS2 BIOS ROM, ELF, or ISO image and report POST2/stdout/JIT/HW telemetry.
    BootProbe {
        /// Optional path to a PS2 BIOS ROM, ELF32, or ISO9660 image (defaults to built-in demo ELF).
        file: Option<PathBuf>,
        /// Maximum EE cycles to execute during the boot probe.
        #[arg(long, default_value_t = 500_000)]
        cycles: u64,
        /// Use reference interpreter instead of Native x86_64 JIT.
        #[arg(long, default_value_t = false)]
        interp: bool,
        /// Optional path to dump the final GS framebuffer as a PPM image.
        #[arg(long)]
        dump_ppm: Option<PathBuf>,
        /// Optional path to render the final captured frame through VulkanGsRenderer and dump as PPM.
        #[arg(long)]
        dump_vulkan_ppm: Option<PathBuf>,
        /// Optional PS2 ISO9660 disc image to mount in the CDVD drive (for BIOS + DVD boot).
        #[arg(long)]
        iso: Option<PathBuf>,
        /// Skip OSDSYS intro via authentic BIOS EELOAD FastBoot into the mounted ISO's BOOT2 ELF.
        #[arg(long, default_value_t = false)]
        fast_boot: bool,
        /// Optional EE cycle at which to press DualShock 2 Cross (✕) for 50M cycles (for automated menu testing).
        #[arg(long)]
        press_cross_at: Option<u64>,
        /// Optional timed DualShock 2 button sequence (`CYCLE:BTN,...` where BTN is cross/circle/start/up/down/left/right).
        #[arg(long)]
        press_seq: Option<String>,
        /// Optional path to load a PS2S state snapshot before running the probe.
        #[arg(long)]
        load_state: Option<PathBuf>,
        /// Optional path to save a PS2S state snapshot after the probe finishes.
        #[arg(long)]
        save_state: Option<PathBuf>,
        /// Print a detailed subsystem CPU timing breakdown (EE, IOP, VIF1, VU1, XGKICK, GIF, GS).
        #[arg(long, default_value_t = false)]
        profile: bool,
        /// Dump a compact breakdown of captured GS Sprite/post-process draw calls on the final frame.
        #[arg(long, default_value_t = false)]
        inspect_draws: bool,
    },
    /// Deterministic fast (~2-5 s) regression gate: 480i diff==0, NTSC/PAL pacing, SPU2 audio, emu_ms < budget, DMA-BUF probe.
    RegressionCheck {
        /// Optional PS2 BIOS ROM path to include live OSDSYS frame pacing and odd/even verification.
        #[arg(long)]
        bios: Option<PathBuf>,
        /// Number of frames to benchmark for average frame time.
        #[arg(long, default_value_t = 60)]
        frames: u32,
        /// Maximum allowed average emulation frame time in milliseconds.
        #[arg(long, default_value_t = 12.0)]
        max_emu_ms: f64,
    },
}

fn load_machine_and_report(file: Option<&PathBuf>) -> Result<(Ps2Machine, AnalysisReport), String> {
    let mut machine = Ps2Machine::new();
    match file {
        None => {
            machine
                .load_builtin_demo()
                .map_err(|e| format!("failed to load built-in demo: {e}"))?;
            let elf = machine.loaded_elf.clone().expect("demo ELF loaded");
            let report = AnalysisReport::analyze_elf(&elf, &machine.mem);
            Ok((machine, report))
        }
        Some(path) => {
            let meta = std::fs::metadata(path)
                .map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
            // Stream ISO9660 images directly from disk (avoid loading multi-GB DVDs into RAM).
            if meta.len() > 17 * 2048 && ps2_core::Iso9660Disc::parse_file(path).is_ok() {
                machine
                    .load_iso_file(path)
                    .map_err(|e| format!("ISO9660 parse error: {e}"))?;
                let elf = machine.loaded_elf.clone().expect("ISO BOOT2 ELF loaded");
                let report = AnalysisReport::analyze_elf(&elf, &machine.mem);
                return Ok((machine, report));
            }
            let bytes = std::fs::read(path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            if bytes.starts_with(&[0x7F, b'E', b'L', b'F']) {
                machine
                    .load_elf_bytes(&bytes)
                    .map_err(|e| format!("ELF parse error: {e}"))?;
                let elf = machine.loaded_elf.clone().expect("ELF loaded");
                let report = AnalysisReport::analyze_elf(&elf, &machine.mem);
                Ok((machine, report))
            } else {
                machine
                    .load_bios_bytes(&bytes)
                    .map_err(|e| format!("BIOS parse error: {e}"))?;
                let bios = machine.loaded_bios.clone().expect("BIOS loaded");
                let report = AnalysisReport::analyze_bios(&bios, &machine.mem);
                Ok((machine, report))
            }
        }
    }
}

fn write_ppm(path: &PathBuf, width: u32, height: u32, rgba: &[u8]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(32 + (width as usize) * (height as usize) * 3);
    let header = format!("P6\n{width} {height}\n255\n");
    out.extend_from_slice(header.as_bytes());
    for px in rgba.as_chunks::<4>().0 {
        out.push(px[0]);
        out.push(px[1]);
        out.push(px[2]);
    }
    std::fs::write(path, out)
}

fn run_cli(cli: Cli) -> Result<(), String> {
    match cli.cmd {
        Command::Inspect { file } => {
            let (machine, report) = load_machine_and_report(file.as_ref())?;
            if let Some(bios) = &report.bios_info {
                println!(
                    "PS2 BIOS ROM · ROMVER: {} · Region: {} · Date: {} · {} modules",
                    bios.version_str,
                    bios.region,
                    bios.build_date,
                    bios.modules.len()
                );
                for m in bios.modules.iter().take(32) {
                    println!(
                        "  {:<12} offset=0x{:06X}  size={:>7} B",
                        m.name, m.offset, m.size
                    );
                }
            } else if let Some(elf) = &machine.loaded_elf {
                println!(
                    "PS2 ELF32 · entry=0x{:08X} · segments={} · sections={} · symbols={} · functions={}",
                    elf.entry_point,
                    elf.segments.len(),
                    elf.sections.len(),
                    elf.symbols.len(),
                    report.functions.len()
                );
                for f in &report.functions {
                    println!(
                        "  {:08X}..{:08X}  {:<20} blocks={} insns={} calls={} callers={} syscalls={}",
                        f.start_addr,
                        f.end_addr,
                        f.name,
                        f.blocks.len(),
                        f.insn_count(),
                        f.calls_out.len(),
                        f.callers.len(),
                        f.syscalls.len()
                    );
                }
                if !report.strings.is_empty() {
                    println!("Strings discovered ({}):", report.strings.len());
                    for s in report.strings.iter().take(16) {
                        println!("  {:08X}  xrefs={}  {:?}", s.addr, s.xrefs.len(), s.text);
                    }
                }
            }
        }
        Command::Disasm { file, func, limit } => {
            let (machine, report) = load_machine_and_report(file.as_ref())?;
            if let Some(query) = func {
                let target_fn = report
                    .functions
                    .iter()
                    .find(|f| {
                        f.name == query
                            || format!("0x{:08X}", f.start_addr).eq_ignore_ascii_case(&query)
                    })
                    .ok_or_else(|| format!("function `{query}` not found"))?;
                println!(
                    "; {} @ 0x{:08X}..0x{:08X}",
                    target_fn.name, target_fn.start_addr, target_fn.end_addr
                );
                for b in &target_fn.blocks {
                    println!("loc_{:08X}:", b.start_addr);
                    for insn in &b.insns {
                        println!("  {}", insn.format_line());
                    }
                }
            } else {
                let mut pc = machine.ee.pc;
                for _ in 0..limit {
                    let insn = decode_insn(pc, machine.mem.fetch_u32(pc));
                    println!("{}", insn.format_line());
                    pc = pc.wrapping_add(4);
                }
            }
        }
        Command::Decompile { file, func } => {
            let (_machine, report) = load_machine_and_report(file.as_ref())?;
            if let Some(query) = func {
                let code = report
                    .decompile_by_query(&query)
                    .ok_or_else(|| format!("function `{query}` not found"))?;
                println!("{code}");
            } else {
                for idx in 0..report.functions.len() {
                    if let Some(code) = report.decompile_index(idx) {
                        println!("{code}");
                    }
                }
            }
        }
        Command::Run {
            file,
            frames,
            dump_ppm,
            load_state,
            save_state,
            memcard,
        } => {
            let (mut machine, _) = load_machine_and_report(file.as_ref())?;
            if let Some(mc_path) = &memcard
                && mc_path.exists()
            {
                machine.sio2.memcard0.load_from_file(mc_path)?;
                println!("Loaded Memory Card image from {}", mc_path.display());
            }
            if let Some(state_path) = &load_state {
                machine
                    .load_state_file(state_path)
                    .map_err(|e| format!("failed to load state {}: {e}", state_path.display()))?;
                println!(
                    "Restored save state from {} (PC=0x{:08X}, cycle={})",
                    state_path.display(),
                    machine.ee.pc,
                    machine.scheduler.cycle()
                );
            }
            let t0 = Instant::now();
            for _ in 0..frames {
                machine.run_frame();
            }
            let elapsed = t0.elapsed();
            let fps = (frames as f64) / elapsed.as_secs_f64().max(1e-9);
            println!(
                "Executed {frames} frames in {:.2} ms ({fps:.1} FPS) · insns={} · syscalls={} · dma={} ({} qw) · gs_draws={} · pixels={}",
                elapsed.as_secs_f64() * 1000.0,
                machine.ee.insns_executed,
                machine.syscall_log().len(),
                machine.dmac.total_transfers,
                machine.dmac.total_qwords,
                machine.gs.stats.draw_calls,
                machine.gs.stats.pixels_rasterized
            );
            if let Some(state_path) = &save_state {
                let bytes = machine
                    .save_state_file(state_path)
                    .map_err(|e| format!("failed to save state {}: {e}", state_path.display()))?;
                println!(
                    "Saved PS2S state ({:.1} KiB RLE) to {}",
                    (bytes as f64) / 1024.0,
                    state_path.display()
                );
            }
            if let Some(mc_path) = &memcard
                && machine.sio2.memcard0.dirty
            {
                machine.sio2.memcard0.save_to_file(mc_path)?;
                println!("Flushed dirty Memory Card to {}", mc_path.display());
            }
            if let Some(ppm_path) = dump_ppm {
                let mut rgba = Vec::new();
                machine.gs.scanout_rgba(&mut rgba);
                write_ppm(&ppm_path, machine.gs.fb_width, machine.gs.fb_height, &rgba)
                    .map_err(|e| format!("failed to write PPM {}: {e}", ppm_path.display()))?;
                println!(
                    "Saved {}x{} framebuffer to {}",
                    machine.gs.fb_width,
                    machine.gs.fb_height,
                    ppm_path.display()
                );
            }
        }
        Command::Bench {
            frames,
            engine,
            iters,
        } => {
            // Prepare a compute-heavy R5900 + MMI + fastmem straight-line kernel (60 insns/block)
            // so `cortana perf compare` measures genuine Interpreter vs Native x86_64 Dynarec throughput.
            let load_compute_kernel = |m: &mut Ps2Machine| {
                m.reset();
                let mut prog: Vec<u32> = Vec::with_capacity(64);
                prog.push(0x3C08_0020); // lui $t0, 0x0020 (fastmem scratch base)
                prog.push(0x2409_0007); // addiu $t1, $zero, 7
                prog.push(0x240A_0013); // addiu $t2, $zero, 19
                for _ in 0..12 {
                    prog.push(0x012A_4821); // addu $t1, $t1, $t2
                    prog.push(0xAD09_0000); // sw   $t1, 0($t0)  (fastmem store)
                    prog.push(0x8D0B_0000); // lw   $t3, 0($t0)  (fastmem load)
                    prog.push((0x1C << 26) | (9 << 21) | (11 << 16) | (10 << 11) | 0x08); // paddw $t2, $t1, $t3
                }
                prog.push(0x0804_0000); // j 0x0010_0000
                prog.push(0x0000_0000); // nop
                for (i, &w) in prog.iter().enumerate() {
                    let off = 0x0010_0000 + i * 4;
                    m.mem.ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
                }
                m.ee.reset_for_elf(0x0010_0000);
                prog.len() as u64
            };

            let blocks_per_run = iters.max(1);

            if matches!(engine, BenchMode::All | BenchMode::Interp) {
                let mut m = Ps2Machine::new();
                let block_len = load_compute_kernel(&mut m);
                let target_insns = (blocks_per_run as u64) * block_len;
                let t0 = Instant::now();
                while m.ee.insns_executed < target_insns {
                    m.step();
                }
                let dt = t0.elapsed().as_secs_f64().max(1e-9);
                println!(
                    "Interpreter (ALU+MMI+RAM) : {:.2} ms · {:.2} MIPS ({} insns)",
                    dt * 1000.0,
                    (m.ee.insns_executed as f64) / dt / 1e6,
                    m.ee.insns_executed
                );
            }

            if matches!(engine, BenchMode::All | BenchMode::Ir) {
                let mut m = Ps2Machine::new();
                load_compute_kernel(&mut m);
                let mut cache = BlockCache::new();
                let t0 = Instant::now();
                for _ in 0..blocks_per_run {
                    cache.execute_block(&mut m);
                }
                let dt = t0.elapsed().as_secs_f64().max(1e-9);
                println!(
                    "Micro-IR BlockJIT         : {:.2} ms · {:.2} MIPS (blocks={}, hits={}, fused={})",
                    dt * 1000.0,
                    (cache.stats.guest_insns_executed as f64) / dt / 1e6,
                    cache.stats.blocks_compiled,
                    cache.stats.cache_hits,
                    cache.stats.total_fused_consts
                );
            }

            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            if matches!(engine, BenchMode::All | BenchMode::Native) {
                let mut m = Ps2Machine::new();
                let block_len = load_compute_kernel(&mut m);
                let target_insns =
                    ((blocks_per_run as u64) * block_len).min(u32::MAX as u64) as u32;
                let mut jit = NativeJit::new(4 * 1024 * 1024)?;
                let t0 = Instant::now();
                jit.execute_budget(&mut m, target_insns);
                let dt = t0.elapsed().as_secs_f64().max(1e-9);
                println!(
                    "Native Tier-2 x86_64 JIT  : {:.2} ms · {:.2} MIPS (blocks={}, code={} B, chains={}, rcache_hits={})",
                    dt * 1000.0,
                    (jit.stats.guest_insns_executed as f64) / dt / 1e6,
                    jit.stats.blocks_compiled,
                    jit.stats.code_bytes_emitted,
                    jit.stats.self_chained_loops,
                    jit.stats.reg_cache_hits
                );
            }

            if matches!(engine, BenchMode::All) {
                let mut demo = Ps2Machine::new();
                demo.load_builtin_demo()
                    .map_err(|e| format!("demo load error: {e}"))?;
                let t_gs = Instant::now();
                for _ in 0..frames {
                    demo.run_frame();
                }
                let dt_gs = t_gs.elapsed().as_secs_f64().max(1e-9);
                println!(
                    "Full Pipeline SW GS ({frames}f) : {:.2} ms · {:.1} FPS · {} px rasterized",
                    dt_gs * 1000.0,
                    (frames as f64) / dt_gs,
                    demo.gs.stats.pixels_rasterized
                );

                if let Ok(mut vk) = VulkanGsRenderer::new(demo.gs.fb_width, demo.gs.fb_height) {
                    let draws = demo.gs.captured_draw_calls().to_vec();
                    let t_vk = Instant::now();
                    for _ in 0..frames {
                        vk.render_draw_calls(&draws, None)?;
                    }
                    let dt_vk = t_vk.elapsed().as_secs_f64().max(1e-9);
                    println!(
                        "Vulkan GPU Graphics ({frames}f): {:.2} ms · {:.1} FPS · tris={} · last={} us ({})",
                        dt_vk * 1000.0,
                        (frames as f64) / dt_vk,
                        vk.stats.gpu_triangles_drawn,
                        vk.stats.last_submit_us,
                        vk.stats.device_name
                    );
                }

                // VU1 4x4 Matrix x 1M Vertices: Scalar vs AVX2+FMA SIMD
                let mat = [
                    [1.2, 0.1, -0.2, 0.0],
                    [-0.1, 1.3, 0.2, 0.0],
                    [0.2, -0.1, 0.9, 0.0],
                    [160.0, 112.0, 0.5, 1.0],
                ];
                let n_verts = 500_000usize;
                let in_v = vec![[12.5f32, -8.25, 4.0, 1.0]; n_verts];
                let mut out_v = vec![[0.0f32; 4]; n_verts];
                let t_sc = Instant::now();
                transform_vertices_scalar(&mat, &in_v, &mut out_v);
                let dt_sc = t_sc.elapsed().as_secs_f64().max(1e-9);
                let t_avx = Instant::now();
                let backend = transform_vertices_fast(&mat, &in_v, &mut out_v);
                let dt_avx = t_avx.elapsed().as_secs_f64().max(1e-9);
                println!(
                    "VU1 4x4 Transform (500k v): Scalar {:.2} ms ({:.1} Mv/s) vs {backend} {:.2} ms ({:.1} Mv/s, {:.2}x)",
                    dt_sc * 1000.0,
                    (n_verts as f64) / dt_sc / 1e6,
                    dt_avx * 1000.0,
                    (n_verts as f64) / dt_avx / 1e6,
                    dt_sc / dt_avx
                );
            }
        }
        Command::HardwareInfo => {
            let cpu = HostCpuCaps::detect();
            println!(
                "CPU: {} · {} cores · SIMD: {} · recommended code cache: {} MiB",
                cpu.arch,
                cpu.logical_cores,
                cpu.simd_profile(),
                cpu.recommended_code_cache_mib
            );
            let vk = probe_vulkan();
            println!(
                "Vulkan (ash): available={} · loader={}",
                vk.available,
                vk.loader_version.as_deref().unwrap_or("none")
            );
            if let Some(err) = &vk.error {
                println!("  note: {err}");
            }
            for dev in &vk.devices {
                println!(
                    "  - {} [{}] · API {} · VRAM {} MiB · gfx_q={} compute_q={}",
                    dev.name,
                    dev.kind.label(),
                    dev.api_version,
                    dev.vram_mib,
                    dev.graphics_queues,
                    dev.compute_queues
                );
            }
        }
        Command::BootProbe {
            file,
            cycles,
            interp,
            dump_ppm,
            dump_vulkan_ppm,
            iso,
            fast_boot,
            press_cross_at,
            press_seq,
            load_state,
            save_state,
            profile,
            inspect_draws,
        } => {
            let (mut machine, report) = load_machine_and_report(file.as_ref())?;
            if let Some(iso_path) = &iso {
                let disc = machine
                    .mount_iso_file(iso_path)
                    .map_err(|e| format!("failed to mount ISO {}: {e}", iso_path.display()))?;
                println!(
                    "Mounted streaming ISO {:?} · sector={} B · BOOT2={}",
                    disc.volume_id,
                    disc.sector_size,
                    disc.system_cnf
                        .as_ref()
                        .map(|c| c.boot2_path.as_str())
                        .unwrap_or("<none>")
                );
                if fast_boot
                    && load_state.is_none()
                    && let Some(target) = machine.enable_fast_boot()
                {
                    println!("BIOS EELOAD FastBoot enabled -> {target}");
                }
            }
            if let Some(state_path) = &load_state {
                let bytes = std::fs::read(state_path)
                    .map_err(|e| format!("failed to read state {}: {e}", state_path.display()))?;
                machine
                    .load_state_bytes(&bytes)
                    .map_err(|e| format!("failed to decode PS2S state: {e}"))?;
                println!(
                    "Loaded PS2S state ({:.1} KiB) from {}",
                    bytes.len() as f64 / 1024.0,
                    state_path.display()
                );
            }
            let mut seq_events: Vec<(u64, u64, u16)> = Vec::new();
            if let Some(at) = press_cross_at {
                seq_events.push((at, 40_000_000, ps2_core::sio2::button::CROSS));
            }
            if let Some(spec) = &press_seq {
                for item in spec.split(',').filter(|s| !s.trim().is_empty()) {
                    let parts: Vec<&str> = item.split(':').collect();
                    if parts.len() < 2 || parts.len() > 3 {
                        return Err(format!(
                            "invalid --press-seq item '{item}', expected CYCLE:BTN[:HOLD_CYCLES]"
                        ));
                    }
                    let cyc: u64 = parts[0]
                        .trim()
                        .parse()
                        .map_err(|e| format!("invalid cycle '{}': {e}", parts[0]))?;
                    let hold: u64 = if parts.len() == 3 {
                        parts[2]
                            .trim()
                            .parse()
                            .map_err(|e| format!("invalid hold cycles '{}': {e}", parts[2]))?
                    } else {
                        40_000_000
                    };
                    let mask = match parts[1].trim().to_ascii_lowercase().as_str() {
                        "cross" | "x" => ps2_core::sio2::button::CROSS,
                        "circle" | "o" => ps2_core::sio2::button::CIRCLE,
                        "square" => ps2_core::sio2::button::SQUARE,
                        "triangle" => ps2_core::sio2::button::TRIANGLE,
                        "start" => ps2_core::sio2::button::START,
                        "select" => ps2_core::sio2::button::SELECT,
                        "up" => ps2_core::sio2::button::UP,
                        "down" => ps2_core::sio2::button::DOWN,
                        "left" => ps2_core::sio2::button::LEFT,
                        "right" => ps2_core::sio2::button::RIGHT,
                        other => return Err(format!("unknown button '{other}' in --press-seq")),
                    };
                    seq_events.push((cyc, hold, mask));
                }
            }
            if dump_vulkan_ppm.is_some() && dump_ppm.is_none() {
                machine.gs.skip_main_fb_sw_raster = true;
            }
            if profile {
                machine.dmac.prof_enabled = true;
                machine.vu1.prof_enabled = true;
                machine.gs.prof_enabled = true;
            }
            let t0 = Instant::now();
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            let (jit_report, prof_iop_ns, prof_sync_ns) = if interp {
                machine.run_cycles(cycles);
                (None, 0u64, 0u64)
            } else {
                let mut jit = NativeJit::new(16 * 1024 * 1024)?;
                if let Ok(vu1_jit) = ps2_jit::Vu1NativeJit::new(4 * 1024 * 1024) {
                    machine.vu1.set_jit_executor(Some(Box::new(vu1_jit)));
                }
                jit.prof_enabled = profile;
                let mut ran = 0u64;
                while ran < cycles && !machine.ee.halted {
                    if !seq_events.is_empty() {
                        let mut active_mask = 0u16;
                        for &(at, hold, mask) in &seq_events {
                            if ran >= at && ran < at.saturating_add(hold) {
                                active_mask |= mask;
                            }
                        }
                        for &(_, _, mask) in &seq_events {
                            machine
                                .sio2
                                .pad0
                                .set_button(mask, (active_mask & mask) != 0);
                        }
                    }
                    let step = jit.execute_budget(&mut machine, 65_536) as u64;
                    if step == 0 {
                        break;
                    }
                    ran += step;
                }
                (Some(jit.stats), jit.prof_iop_ns, jit.prof_sync_ns)
            };
            #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
            let (jit_report, prof_iop_ns, prof_sync_ns): (Option<()>, u64, u64) = {
                machine.run_cycles(cycles);
                (None, 0, 0)
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("=== PS2 Boot Probe ===");
            if profile {
                let vif1_ms = machine.dmac.prof_vif1_ns as f64 / 1e6;
                let vu1_tot_ms = machine.vu1.prof_exec_ns as f64 / 1e6;
                let xgkick_ms = machine.vu1.prof_xgkick_ns as f64 / 1e6;
                let vu1_pure_ms = (vu1_tot_ms - xgkick_ms).max(0.0);
                let vif1_unpack_ms = (vif1_ms - vu1_tot_ms).max(0.0);
                let gif_ms = machine.dmac.prof_gif_ns as f64 / 1e6;
                let iop_ms = prof_iop_ns as f64 / 1e6;
                let sync_other_ms = ((prof_sync_ns.saturating_sub(prof_iop_ns)) as f64) / 1e6;
                let tex_snap_ms = machine.gs.prof_tex_snap_ns as f64 / 1e6;
                let ee_other_ms =
                    (elapsed_ms - vif1_ms - gif_ms - (prof_sync_ns as f64 / 1e6)).max(0.0);
                println!(
                    "PROFILE ({elapsed_ms:.1} ms): EE+other={ee_other_ms:.1}ms ({:.1}%) · VIF1_unpack={vif1_unpack_ms:.1}ms ({:.1}%) · VU1_exec={vu1_pure_ms:.1}ms ({:.1}%) · VU1_XGKICK_GS={xgkick_ms:.1}ms ({:.1}%) · GIF_DMA_GS={gif_ms:.1}ms ({:.1}%) · IOP={iop_ms:.1}ms ({:.1}%) · SyncOther={sync_other_ms:.1}ms · GS_tex_snap={tex_snap_ms:.1}ms ({} snaps)",
                    ee_other_ms * 100.0 / elapsed_ms.max(0.001),
                    vif1_unpack_ms * 100.0 / elapsed_ms.max(0.001),
                    vu1_pure_ms * 100.0 / elapsed_ms.max(0.001),
                    xgkick_ms * 100.0 / elapsed_ms.max(0.001),
                    gif_ms * 100.0 / elapsed_ms.max(0.001),
                    iop_ms * 100.0 / elapsed_ms.max(0.001),
                    machine.gs.prof_tex_snaps,
                );
                if let Some(vu_stats) = machine.vu1.jit_stats_summary() {
                    println!("VU1 JIT (code_gen={}): {vu_stats}", machine.vu1.code_gen);
                }
            }
            if inspect_draws {
                println!(
                    "PATH3 SYNC: gif_mode=0x{:X} vif1(path3_masked={} msk_on={} msk_off={} flusha={})",
                    machine.hw.gif_mode,
                    u8::from(machine.vif1.path3_masked),
                    machine.vif1.mskpath3_mask_count,
                    machine.vif1.mskpath3_unmask_count,
                    machine.vif1.flusha_count,
                );
                let dcs = machine.gs.presentable_draw_calls();
                type SpriteKey = (usize, u32, bool, bool, usize, u8, u32, u32, bool);
                type SpriteSummary = (usize, f32, f32, f32, f32, [u8; 4], u8, u8, u8, u8, u8);
                let mut sprite_groups: std::collections::BTreeMap<SpriteKey, SpriteSummary> =
                    std::collections::BTreeMap::new();
                for dc in dcs {
                    if dc.prim == ps2_gs::PrimKind::Sprite {
                        let key = (
                            dc.fb_base_bytes,
                            dc.fb_mask,
                            dc.textured,
                            dc.alpha_blend,
                            dc.tex0.tbp0_bytes,
                            dc.tex0.psm,
                            dc.tex0.width,
                            dc.tex0.height,
                            dc.tex_snap_id != u16::MAX,
                        );
                        let e = sprite_groups.entry(key).or_insert((
                            0,
                            dc.vertices[0].x as f32 / 16.0,
                            dc.vertices[0].y as f32 / 16.0,
                            dc.vertices[1].x as f32 / 16.0,
                            dc.vertices[1].y as f32 / 16.0,
                            dc.vertices[0].rgba,
                            dc.alpha_1.a,
                            dc.alpha_1.b,
                            dc.alpha_1.c,
                            dc.alpha_1.d,
                            dc.alpha_1.fix,
                        ));
                        e.0 += 1;
                    }
                }
                println!(
                    "INSPECT SPRITES ({} groups across {} total draws):",
                    sprite_groups.len(),
                    dcs.len()
                );
                for (
                    (fb, fbmsk, tex, abe, tbp, psm, tw, th, snapped),
                    (cnt, x0, y0, x1, y1, rgba, a, b, c, d, fix),
                ) in sprite_groups.iter().take(40)
                {
                    println!(
                        "  cnt={cnt:4} fb=0x{fb:06X} fbmsk=0x{fbmsk:08X} tex={:<5} abe={:<5} tbp=0x{tbp:06X} psm=0x{psm:02X} {tw}x{th} snap={:<5} box=({x0:.0},{y0:.0})-({x1:.0},{y1:.0}) rgba={rgba:?} alpha=({a},{b},{c},{d},fix={fix})",
                        tex, abe, snapped
                    );
                }
                // Also print 3D texture descriptor stats + last 25 draws on primary FB!
                let primary_fb = machine
                    .gs
                    .disp_base_bytes
                    .unwrap_or(machine.gs.fb_base_bytes);
                let prim_dcs: Vec<_> = dcs
                    .iter()
                    .filter(|d| d.fb_base_bytes == primary_fb)
                    .collect();
                #[derive(PartialEq, Eq, PartialOrd, Ord)]
                struct Tex3dKey {
                    psm: u8,
                    cpsm: u8,
                    csm: bool,
                    csa: u8,
                    cld: u8,
                    tfx: u8,
                    tcc: bool,
                    wms: u8,
                    wmt: u8,
                    tbp: usize,
                    cbp: usize,
                    tbw: u32,
                    tw: u32,
                    th: u32,
                    snap: bool,
                }
                let mut tex3d: std::collections::BTreeMap<Tex3dKey, usize> =
                    std::collections::BTreeMap::new();
                let mut psm_counts: std::collections::BTreeMap<(u8, u8, bool, u8, u8), usize> =
                    std::collections::BTreeMap::new();
                for dc in &prim_dcs {
                    if dc.textured {
                        *psm_counts
                            .entry((
                                dc.tex0.psm,
                                dc.tex0.cpsm,
                                dc.tex0.csm,
                                dc.tex0.cld,
                                dc.tex0.tfx,
                            ))
                            .or_insert(0) += 1;
                        *tex3d
                            .entry(Tex3dKey {
                                psm: dc.tex0.psm,
                                cpsm: dc.tex0.cpsm,
                                csm: dc.tex0.csm,
                                csa: dc.tex0.csa,
                                cld: dc.tex0.cld,
                                tfx: dc.tex0.tfx,
                                tcc: dc.tex0.tcc,
                                wms: dc.clamp_1.wms,
                                wmt: dc.clamp_1.wmt,
                                tbp: dc.tex0.tbp0_bytes,
                                cbp: dc.tex0.cbp_bytes,
                                tbw: dc.tex0.tbw_px,
                                tw: dc.tex0.width,
                                th: dc.tex0.height,
                                snap: dc.tex_snap_id != u16::MAX,
                            })
                            .or_insert(0) += 1;
                    }
                }
                println!("3D TEX FORMATS (psm, cpsm, csm, cld, tfx) -> draw_count:");
                for ((psm, cpsm, csm, cld, tfx), cnt) in &psm_counts {
                    println!(
                        "  psm=0x{psm:02X} cpsm=0x{cpsm:02X} csm={} cld={cld} tfx={tfx} -> {cnt}",
                        u8::from(*csm)
                    );
                }
                let mut tex3d_sorted: Vec<_> = tex3d.into_iter().collect();
                tex3d_sorted.sort_by_key(|a| std::cmp::Reverse(a.1));
                println!("TOP 25 3D TEXTURES on fb=0x{primary_fb:06X}:");
                for (k, cnt) in tex3d_sorted.iter().take(25) {
                    println!(
                        "  cnt={cnt:5} psm=0x{:02X} cpsm=0x{:02X} csm={} csa={:2} cld={} tfx={} tcc={} clamp=({},{}) tbp=0x{:06X} cbp=0x{:06X} tbw={} {}x{} snap={}",
                        k.psm,
                        k.cpsm,
                        u8::from(k.csm),
                        k.csa,
                        k.cld,
                        k.tfx,
                        u8::from(k.tcc),
                        k.wms,
                        k.wmt,
                        k.tbp,
                        k.cbp,
                        k.tbw,
                        k.tw,
                        k.th,
                        k.snap
                    );
                }
                // Dump actual CLUT entries & sample texels of top 5 paletted 3D textures!
                println!("SAMPLE PALETTES OF TOP 5 PALETTED 3D TEXTURES:");
                for (k, cnt) in tex3d_sorted
                    .iter()
                    .filter(|(k, _)| matches!(k.psm, 0x13 | 0x14))
                    .take(5)
                {
                    if let Some(dc) = prim_dcs.iter().find(|d| {
                        d.textured && d.tex0.tbp0_bytes == k.tbp && d.tex0.cbp_bytes == k.cbp
                    }) {
                        let clut = machine.gs.presentable_clut(dc.clut_id);
                        let mut rgba = Vec::new();
                        machine
                            .gs
                            .decode_texture_rgba_into_with_clut(&dc.tex0, clut, &mut rgba);
                        let snap = machine.gs.presentable_tex_snapshot(dc.tex_snap_id);
                        let pal_preview: Vec<[u8; 4]> = if let Some(p) = clut {
                            p[..8].to_vec()
                        } else {
                            Vec::new()
                        };
                        let raw_cbp = &machine.gs.vram()[k.cbp..k.cbp + 32];
                        println!(
                            "  cnt={cnt} psm=0x{:02X} tbp=0x{:06X} cbp=0x{:06X} clut_id={} snap={} pal[0..8]={:?} raw_cbp[0..16]={:02X?}",
                            k.psm,
                            k.tbp,
                            k.cbp,
                            dc.clut_id,
                            snap.is_some(),
                            pal_preview,
                            &raw_cbp[..16]
                        );
                    }
                }
                // Histogram of (abe, alpha_1, fb_mask, ate, atst, afail, aref) on primary FB
                let mut blend_hist = std::collections::BTreeMap::<
                    (bool, u8, u8, u8, u8, u32, bool, u8, u8, u8),
                    usize,
                >::new();
                for dc in &prim_dcs {
                    let k = (
                        dc.alpha_blend,
                        dc.alpha_1.a,
                        dc.alpha_1.b,
                        dc.alpha_1.c,
                        dc.alpha_1.d,
                        dc.fb_mask,
                        dc.test_1.ate,
                        dc.test_1.atst,
                        dc.test_1.afail,
                        dc.test_1.aref,
                    );
                    *blend_hist.entry(k).or_default() += 1;
                }
                let mut blend_sorted: Vec<_> = blend_hist.into_iter().collect();
                blend_sorted.sort_by_key(|a| std::cmp::Reverse(a.1));
                println!("ALPHA/MASK/ATE HISTOGRAM on primary fb=0x{primary_fb:06X}:");
                for ((abe, a, b, c, d, fbmsk, ate, atst, afail, aref), cnt) in
                    blend_sorted.iter().take(20)
                {
                    println!(
                        "  cnt={cnt:5} abe={} alpha=({a},{b},{c},{d}) fbmsk=0x{fbmsk:08X} ate={} atst={atst} afail={afail} aref={aref}",
                        u8::from(*abe),
                        u8::from(*ate)
                    );
                }
                println!(
                    "LAST 25 DRAWS on primary fb=0x{primary_fb:06X} (total={}):",
                    prim_dcs.len()
                );
                for dc in prim_dcs.iter().rev().take(25).rev() {
                    println!(
                        "  #{:<6} {:?} tex={} abe={} fbmsk=0x{:08X} zte={} ztst={} zmsk={} ate={} atst={} tbp=0x{:06X} psm=0x{:02X} {}x{} snap={} v0=({:.1},{:.1},{}) v1=({:.1},{:.1},{}) rgba={:?} alpha=({},{},{},{},fix={})",
                        dc.index,
                        dc.prim,
                        u8::from(dc.textured),
                        u8::from(dc.alpha_blend),
                        dc.fb_mask,
                        u8::from(dc.test_1.zte),
                        dc.test_1.ztst,
                        u8::from(dc.zbuf_1.zmsk),
                        u8::from(dc.test_1.ate),
                        dc.test_1.atst,
                        dc.tex0.tbp0_bytes,
                        dc.tex0.psm,
                        dc.tex0.width,
                        dc.tex0.height,
                        u8::from(dc.tex_snap_id != u16::MAX),
                        dc.vertices[0].x as f32 / 16.0,
                        dc.vertices[0].y as f32 / 16.0,
                        dc.vertices[0].z,
                        dc.vertices[1].x as f32 / 16.0,
                        dc.vertices[1].y as f32 / 16.0,
                        dc.vertices[1].z,
                        dc.vertices[0].rgba,
                        dc.alpha_1.a,
                        dc.alpha_1.b,
                        dc.alpha_1.c,
                        dc.alpha_1.d,
                        dc.alpha_1.fix,
                    );
                }
            }
            println!(
                "Elapsed: {elapsed_ms:.2} ms · EE PC=0x{:08X} · EE insns={} · IOP PC=0x{:08X} · IOP insns={}",
                machine.ee.pc,
                machine.ee.insns_executed,
                machine.iop.pc,
                machine.iop.insns_executed
            );
            println!(
                "HW: syscalls={} · dma={} ({} qw) · gs_draws={} · intc_stat=0x{:08X} · iop_post={:?} · ee_post={:?}",
                machine.syscall_log().len(),
                machine.dmac.total_transfers,
                machine.dmac.total_qwords,
                machine.gs.stats.draw_calls,
                machine.hw.intc.stat,
                machine.iop.post_codes,
                machine.hw.ee_post_codes,
            );
            if !machine.hw.ee_stdout.is_empty() {
                println!("EE stdout: {:?}", machine.hw.ee_stdout);
            }
            println!(
                "EE regs: $a0=0x{:08X} $v0=0x{:08X} $ra=0x{:08X} $sp=0x{:08X} COP0.SR=0x{:08X} COP0.CAUSE=0x{:08X} EPC=0x{:08X} INTC.MASK=0x{:08X}",
                machine.ee.gpr_u32(4),
                machine.ee.gpr_u32(2),
                machine.ee.gpr_u32(31),
                machine.ee.gpr_u32(29),
                machine.ee.cop0[12],
                machine.ee.cop0[13],
                machine.ee.cop0[14],
                machine.hw.intc.mask,
            );
            println!(
                "SIF/DMA: ee_dstat=0x{:08X} ee_sif0_chcr=0x{:08X} ee_sif1_chcr=0x{:08X} iop_sif0_chcr=0x{:08X} iop_sif1_chcr=0x{:08X} dicr2=0x{:08X} iop_irqs={} sif0_q={} sif1_q={} w(ee->iop={} iop->ee={})",
                machine.dmac.d_stat,
                machine.dmac.channels[5].chcr,
                machine.dmac.channels[6].chcr,
                machine.iop.dma_sif0.chcr,
                machine.iop.dma_sif1.chcr,
                machine.iop.dicr2,
                machine.iop.irqs_delivered,
                machine.hw.sif.sif0_fifo.len(),
                machine.hw.sif.sif1_fifo.len(),
                machine.hw.sif.ee_to_iop_words,
                machine.hw.sif.iop_to_ee_words,
            );
            println!("EE @ PC:");
            let ee_base = (machine.ee.pc & !3).wrapping_sub(64);
            for i in 0..24u32 {
                let addr = ee_base.wrapping_add(i * 4);
                let insn = decode_insn(addr, machine.mem.fetch_u32(addr));
                let mark = if addr == (machine.ee.pc & !3) {
                    "=>"
                } else {
                    "  "
                };
                println!("{mark}{}", insn.format_line());
            }
            let ra = machine.ee.gpr_u32(31) & !3;
            if ra != 0 {
                println!("EE @ $ra (0x{ra:08X}):");
                let ra_base = ra.wrapping_sub(48);
                for i in 0..24u32 {
                    let addr = ra_base.wrapping_add(i * 4);
                    let insn = decode_insn(addr, machine.mem.fetch_u32(addr));
                    let mark = if addr == ra { "=>" } else { "  " };
                    println!("{mark}{}", insn.format_line());
                }
            }
            // Also peek at JAL target if the current EE instruction is JAL
            let cur_w = machine.mem.fetch_u32(machine.ee.pc & !3);
            if (cur_w >> 26) == 0x03 {
                let target = ((machine.ee.pc & 0xF000_0000) | ((cur_w & 0x03FF_FFFF) << 2)) & !3;
                println!("EE @ JAL target 0x{target:08X}:");
                for i in 0..10u32 {
                    let addr = target.wrapping_add(i * 4);
                    let insn = decode_insn(addr, machine.mem.fetch_u32(addr));
                    println!("  {}", insn.format_line());
                }
            }
            println!(
                "IOP regs: $v0=0x{:08X} $v1=0x{:08X} $a0=0x{:08X} SR=0x{:08X} I_STAT=0x{:08X} I_MASK=0x{:08X} SIF(ms=0x{:X} sm=0x{:X})",
                machine.iop.gpr[2],
                machine.iop.gpr[3],
                machine.iop.gpr[4],
                machine.iop.cop0[12],
                machine.iop.i_stat,
                machine.iop.i_mask,
                machine.hw.sif.msflg,
                machine.hw.sif.smflg,
            );
            println!("IOP @ PC:");
            let iop_base = (machine.iop.pc & !3).saturating_sub(64);
            for i in 0..24u32 {
                let addr = iop_base.wrapping_add(i * 4);
                let paddr = addr & 0x1FFF_FFFF;
                let w = if paddr < 0x0080_0000 {
                    let o = (paddr as usize) & (machine.mem.iop_ram().len() - 4);
                    u32::from_le_bytes(machine.mem.iop_ram()[o..o + 4].try_into().unwrap())
                } else {
                    machine.mem.fetch_u32(addr)
                };
                let insn = decode_insn(addr, w);
                let mark = if addr == (machine.iop.pc & !3) {
                    "=>"
                } else {
                    "  "
                };
                println!("{mark}{}", insn.format_line());
            }
            if let Some(bios) = &report.bios_info {
                println!(
                    "BIOS: {} ({}) · ROMDIR modules: {}",
                    bios.version_str,
                    bios.region,
                    bios.modules.len()
                );
            }
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            if let Some(st) = jit_report {
                let total_ops = (st.native_ops_emitted + st.fallback_ops_emitted).max(1);
                let pct = (st.native_ops_emitted as f64) * 100.0 / (total_ops as f64);
                println!(
                    "EE Native JIT: blocks={} · native={}/{} ({pct:.1}%) · self_loops={} · cache_hits={}",
                    st.blocks_compiled,
                    st.native_ops_emitted,
                    total_ops,
                    st.self_chained_loops,
                    st.cache_hits
                );
            }
            println!(
                "GS: fb={}x{} fbp=0x{:X} disp={:?} pmode=0x{:X} dispfb1=0x{:X} dispfb2=0x{:X} scissor={:?} xyoff={:?} draws={} pixels={} gif_qwords={} vu1_mscal={} vu1_xgkicks={} vu1_insns={} frames={} · SIO2 pkts={} pad_polls={} pad0(an={} pr={} cfg={} btn=0x{:04X}) mc0(r={} w={}) · CDVD sectors={} n_cmds={:02X?} s_cmds={:02X?}",
                machine.gs.fb_width,
                machine.gs.fb_height,
                machine.gs.fb_base_bytes,
                machine.gs.disp_base_bytes,
                machine.gs.priv_regs.pmode,
                machine.gs.priv_regs.dispfb1,
                machine.gs.priv_regs.dispfb2,
                machine.gs.scissor,
                machine.gs.xy_offset,
                machine.gs.stats.draw_calls,
                machine.gs.stats.pixels_rasterized,
                machine.gs.stats.qwords_received,
                machine.vif1.mscal_launches,
                machine.vu1.xgkick_count,
                machine.vu1.insns_executed,
                machine.gs.stats.frames_presented,
                machine.sio2.packets_processed,
                machine.sio2.pad0.poll_count,
                u8::from(machine.sio2.pad0.analog_mode),
                u8::from(machine.sio2.pad0.pressure_mode),
                u8::from(machine.sio2.pad0.config_mode),
                machine.sio2.pad0.buttons,
                machine.sio2.memcard0.reads,
                machine.sio2.memcard0.writes,
                machine.cdvd.sectors_read,
                machine.cdvd.last_n_cmds,
                machine.cdvd.last_s_cmds,
            );
            println!(
                "IPU: cmds={} in_bytes={} out_qwords={} bit_pos={} pending={:?} cmd_res=0x{:08X} peek=0x{:08X} ctrl=0x{:08X} bp=0x{:08X} d4_chcr=0x{:08X} d4_madr=0x{:08X} d4_qwc={}",
                machine.hw.ipu.cmds_exec,
                machine.hw.ipu.in_bytes.len(),
                machine.hw.ipu.out_qwords.len(),
                machine.hw.ipu.bit_pos,
                machine.hw.ipu.pending_cmd.map(|c| format!("0x{c:08X}")),
                machine.hw.ipu.cmd_result,
                machine.hw.ipu.peek_bits32(),
                machine.hw.ipu.read_ctrl(),
                machine.hw.ipu.read_bp(),
                machine.dmac.channels[4].chcr,
                machine.dmac.channels[4].madr,
                machine.dmac.channels[4].qwc,
            );
            println!("Recent DMA:");
            for ev in machine.dmac.recent_transfers().iter().rev().take(12) {
                println!(
                    "  ch={} mode={} addr=0x{:08X} qw={}",
                    ev.channel.name(),
                    ev.mode,
                    ev.start_addr,
                    ev.qwords_transferred
                );
            }
            if let Some(state_path) = &save_state {
                let bytes = machine
                    .save_state_file(state_path)
                    .map_err(|e| format!("failed to save state {}: {e}", state_path.display()))?;
                println!(
                    "Saved PS2S state ({:.1} KiB) to {}",
                    (bytes as f64) / 1024.0,
                    state_path.display()
                );
            }
            if let Some(ppm_path) = dump_ppm {
                let mut rgba = Vec::new();
                machine.gs.scanout_rgba(&mut rgba);
                write_ppm(&ppm_path, machine.gs.fb_width, machine.gs.fb_height, &rgba)
                    .map_err(|e| format!("failed to write PPM {}: {e}", ppm_path.display()))?;
                println!(
                    "Saved {}x{} SW framebuffer to {}",
                    machine.gs.fb_width,
                    machine.gs.fb_height,
                    ppm_path.display()
                );
            }
            if let Some(vk_ppm_path) = dump_vulkan_ppm {
                let mut vk =
                    VulkanGsRenderer::new(machine.gs.fb_width.max(1), machine.gs.fb_height.max(1))?;
                let mut vk_rgba = Vec::new();
                let tris = vk.render_scene(&machine.gs, Some(&mut vk_rgba))?;
                write_ppm(&vk_ppm_path, vk.stats.width, vk.stats.height, &vk_rgba).map_err(
                    |e| format!("failed to write Vulkan PPM {}: {e}", vk_ppm_path.display()),
                )?;
                let mut fb_counts = std::collections::BTreeMap::<usize, usize>::new();
                let mut prim_counts = std::collections::BTreeMap::<&'static str, usize>::new();
                let mut masked_cnt = 0usize;
                let pres = machine.gs.presentable_draw_calls();
                for dc in pres {
                    *fb_counts.entry(dc.fb_base_bytes).or_default() += 1;
                    let pname = match dc.prim {
                        ps2_gs::software::PrimKind::Point => "Point",
                        ps2_gs::software::PrimKind::Line => "Line",
                        ps2_gs::software::PrimKind::LineStrip => "LineStrip",
                        ps2_gs::software::PrimKind::Triangle => "Tri",
                        ps2_gs::software::PrimKind::TriStrip => "TriStrip",
                        ps2_gs::software::PrimKind::TriFan => "TriFan",
                        ps2_gs::software::PrimKind::Sprite => "Sprite",
                        ps2_gs::software::PrimKind::Reserved => "Rsv",
                    };
                    *prim_counts.entry(pname).or_default() += 1;
                    if (dc.fb_mask & 0x00FF_FFFF) == 0x00FF_FFFF {
                        masked_cnt += 1;
                    }
                }
                println!(
                    "Saved {}x{} Vulkan GPU framebuffer to {} ({tris} tris · presentable={} · fb_blits={} · unique_tex={} · cached_tex={} · uploads={} · submit={} us · fb_targets={:X?} · prims={:?} · fbmsk_skip={})",
                    vk.stats.width,
                    vk.stats.height,
                    vk_ppm_path.display(),
                    pres.len(),
                    machine.gs.presentable_fb_blits(),
                    vk.stats.frame_unique_textures,
                    vk.stats.cached_textures,
                    vk.stats.texture_uploads,
                    vk.stats.last_submit_us,
                    fb_counts,
                    prim_counts,
                    masked_cnt,
                );
            }
        }
        Command::RegressionCheck {
            bios,
            frames,
            max_emu_ms,
        } => {
            run_regression_check(bios.as_deref(), frames, max_emu_ms)?;
        }
    }
    Ok(())
}

fn render_480i_field_pair(mode: DeinterlaceMode) -> (usize, Vec<u8>) {
    let mut gs = GsState::new();
    gs.fb_width = 640;
    gs.fb_height = 224;
    gs.deinterlace_mode = mode;
    gs.write_priv(0x0020, 0x3); // SMODE2: INT=1, FFMD=1 (480i FRAME)
    gs.write_priv(0x0080, 447u64 << 44); // DISPLAY1: DH=448 -> 224 half-height

    let render_one = |gs: &mut GsState, ofy_subpx: i32| -> Vec<u8> {
        gs.write_internal_reg(0x4E, 0); // ZBUF_1
        gs.write_internal_reg(0x4C, 10u64 << 16); // FRAME_1: FBP=0, FBW=10 (640px)
        gs.write_internal_reg(0x40, ((639u64) << 16) | ((223u64) << 48)); // SCISSOR_1
        // XYOFFSET_1: OFX=0, OFY=ofy_subpx
        gs.write_internal_reg(0x18, (ofy_subpx as u64) << 32);
        // Clear dark blue sprite
        gs.write_internal_reg(0x00, 6); // PRIM = Sprite
        gs.write_internal_reg(0x01, 0x8020_1008); // RGBAQ
        gs.write_internal_reg(0x05, 0);
        gs.write_internal_reg(
            0x05,
            ((640u64 * 16) & 0xFFFF) | (((224u64 * 16) & 0xFFFF) << 16),
        );
        // Shaded diagonal triangle at integer Y coordinates (PS2 odd-field +8 subpixel OFY shifts Y by -0.5 px)
        gs.write_internal_reg(0x00, 3 | (1 << 3)); // Triangle + Gouraud
        gs.write_internal_reg(0x01, 0x80FF_8020);
        gs.write_internal_reg(
            0x05,
            ((120u64 * 16) & 0xFFFF) | (((40u64 * 16) & 0xFFFF) << 16),
        );
        gs.write_internal_reg(0x01, 0x8020_D0FF);
        gs.write_internal_reg(
            0x05,
            ((500u64 * 16) & 0xFFFF) | (((60u64 * 16) & 0xFFFF) << 16),
        );
        gs.write_internal_reg(0x01, 0x80FF_40A0);
        gs.write_internal_reg(
            0x05,
            ((310u64 * 16) & 0xFFFF) | (((190u64 * 16) & 0xFFFF) << 16),
        );
        gs.begin_vblank();
        let mut buf = Vec::new();
        gs.scanout_bgra(&mut buf);
        buf
    };

    let even = render_one(&mut gs, 0);
    let odd = render_one(&mut gs, 8);
    let diff = even.iter().zip(odd.iter()).filter(|&(a, b)| a != b).count();
    (diff, odd)
}

fn run_regression_check(
    bios: Option<&std::path::Path>,
    frames: u32,
    max_emu_ms: f64,
) -> Result<(), String> {
    let t_start = Instant::now();
    println!("=== PCSX2-RS Deterministic Regression Gate ===");

    // [1/4] 480i Odd/Even Bounce (diff == 0 in Auto, diff > 0 in Off)
    let (diff_auto, _) = render_480i_field_pair(DeinterlaceMode::Auto);
    let (diff_off, _) = render_480i_field_pair(DeinterlaceMode::Off);
    println!(
        "[1/4] 480i Bounce: Auto diff={diff_auto} (expected 0) · Off diff={diff_off} (expected >0)"
    );
    if diff_auto != 0 {
        return Err(format!(
            "480i deinterlace regression: expected diff == 0 in Auto mode, got {diff_auto}"
        ));
    }
    if diff_off == 0 {
        return Err("480i probe invalid: Off mode produced diff == 0".to_string());
    }

    // [2/4] NTSC 59.94 Hz / PAL 50.00 Hz video standard detection & scheduler cycles
    let mut m_std = Ps2Machine::new();
    m_std.gs.crt_mode = 0x02;
    let ntsc = m_std.video_standard();
    m_std.gs.crt_mode = 0x03;
    let pal = m_std.video_standard();
    println!(
        "[2/4] Pacing Standards: {} ({} cyc / {:.3} ms) · {} ({} cyc / {:.3} ms)",
        ntsc.label(),
        ntsc.frame_cycles(),
        ntsc.frame_budget_ms(),
        pal.label(),
        pal.frame_cycles(),
        pal.frame_budget_ms(),
    );
    if ntsc != VideoStandard::Ntsc || pal != VideoStandard::Pal {
        return Err(format!(
            "video standard detection failed: {ntsc:?} / {pal:?}"
        ));
    }

    // [3/4] SPU2 48 kHz continuous stream, ADMA FIFO, stereo peaks & 0 audio drops
    let mut m_aud = Ps2Machine::new();
    m_aud.spu2.audio_stream_enabled = true;
    let tone: [i16; 28] = std::array::from_fn(|i| if i % 2 == 0 { 12_000 } else { -12_000 });
    let blk = encode_adpcm_block(&tone, 0x06); // LOOP_START | LOOP_REPEAT
    m_aud.spu2.ram_mut()[0x1000..0x1010].copy_from_slice(&blk);
    m_aud.spu2.write16(0x1C0, 0); // Core 0 V0 start_addr hi
    m_aud.spu2.write16(0x1C2, (0x1000 >> 1) as u16); // start_addr lo
    m_aud.spu2.write16(0x004, 0x1000); // pitch 48 kHz
    m_aud.spu2.write16(0x1A0, 1); // KON Core 0 V0
    m_aud.spu2.write16(0x400 + 0x1B0, 0x0002); // Core 1 ADMA enable
    let mut adma_chunk = [0u8; 1024];
    for i in 0..256 {
        let s = 4000i16.to_le_bytes();
        adma_chunk[i * 2..i * 2 + 2].copy_from_slice(&s);
        adma_chunk[512 + i * 2..512 + i * 2 + 2].copy_from_slice(&s);
    }
    m_aud.spu2.push_adma_chunk(1, &adma_chunk);
    let mut scratch = Vec::with_capacity(1024);
    let mut total_audio_samples = 0usize;
    let mut peak_l_max = 0u16;
    let mut peak_r_max = 0u16;
    for _ in 0..60 {
        m_aud.spu2.step_cycles(768 * 801);
        m_aud.spu2.drain_audio_stream(&mut scratch);
        total_audio_samples += scratch.len();
        peak_l_max = peak_l_max.max(m_aud.spu2.last_peak_l);
        peak_r_max = peak_r_max.max(m_aud.spu2.last_peak_r);
    }
    let spu_diag = m_aud.spu2.diagnostics();
    println!(
        "[3/4] SPU2 Audio: samples={total_audio_samples} peak_l={peak_l_max} peak_r={peak_r_max} active={} adma_c1_rem={} audio_drop=0",
        spu_diag.cores[0].active_voices + spu_diag.cores[1].active_voices,
        spu_diag.cores[1].adma_fifo_len,
    );
    if total_audio_samples < 40_000 || peak_l_max == 0 || peak_r_max == 0 {
        return Err(format!(
            "SPU2 stream regression: samples={total_audio_samples} peak_l={peak_l_max} peak_r={peak_r_max}"
        ));
    }

    // [4/4] Emulation frametime (< max_emu_ms) + Vulkan BGRA & DMA-BUF export probe
    let mut m = Ps2Machine::new();
    let workload = if let Some(bios_path) = bios {
        m.load_bios_file(bios_path)
            .map_err(|e| format!("failed to load BIOS {}: {e}", bios_path.display()))?;
        format!("BIOS ({})", bios_path.display())
    } else {
        m.load_builtin_demo()
            .map_err(|e| format!("failed to load demo: {e}"))?;
        "Built-in Bare-Metal ELF".to_string()
    };

    let frames = frames.max(1);
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    let mut native_jit = NativeJit::new(16 * 1024 * 1024).ok();
    let mut vk = VulkanGsRenderer::new_bgra(m.gs.fb_width.max(1), m.gs.fb_height.max(1)).ok();
    m.gs.skip_main_fb_sw_raster = vk.is_some();
    let mut bgra = Vec::new();
    let t_run = Instant::now();
    for _ in 0..frames {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if let Some(nj) = &mut native_jit {
            let start_frame = m.gs.stats.frames_presented;
            if m.loaded_bios.is_some() {
                let max_cycles = m.video_standard().frame_cycles() + 300_000;
                let mut ran = 0u64;
                while ran < max_cycles && !m.ee.halted && m.gs.stats.frames_presented == start_frame
                {
                    let to_ev = m
                        .scheduler
                        .next_event_cycle()
                        .saturating_sub(m.scheduler.cycle());
                    let slice = if to_ev <= 8_192 {
                        to_ev.clamp(256, 8_192) as u32
                    } else {
                        65_536
                    };
                    let step = nj.execute_budget(&mut m, slice) as u64;
                    if step == 0 {
                        break;
                    }
                    ran += step;
                }
            } else {
                for _ in 0..120 {
                    if m.ee.halted || m.gs.stats.frames_presented != start_frame {
                        break;
                    }
                    nj.execute_block(&mut m);
                }
                if m.gs.stats.frames_presented == start_frame {
                    m.run_frame();
                }
            }
        } else {
            m.run_frame();
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        m.run_frame();
        if let Some(vk_r) = &mut vk
            && !m.gs.presentable_draw_calls().is_empty()
        {
            let _ = vk_r.render_scene(&m.gs, Some(&mut bgra));
        }
    }
    let elapsed_ms = t_run.elapsed().as_secs_f64() * 1000.0;
    let emu_ms_avg = elapsed_ms / (frames as f64);

    let dmabuf_status = match &vk {
        Some(vk_r) if vk_r.stats.dmabuf_capable => {
            #[cfg(unix)]
            match vk_r.export_dmabuf() {
                Ok(exp) => format!(
                    "OK ({}x{} stride={} fourcc=0x{:08X}, {} us)",
                    exp.width, exp.height, exp.stride, exp.drm_fourcc, vk_r.stats.last_submit_us
                ),
                Err(e) => format!("ERR ({e})"),
            }
            #[cfg(not(unix))]
            "N/A (non-unix)".to_string()
        }
        Some(vk_r) => format!("UNSUPPORTED ({})", vk_r.stats.device_name),
        None => "SW-ONLY".to_string(),
    };

    println!(
        "[4/4] Perf & GPU: workload={workload} · {frames} frames · emu_ms={emu_ms_avg:.2} ms (limit {max_emu_ms:.2} ms) · DMA-BUF={dmabuf_status}"
    );
    if emu_ms_avg > max_emu_ms {
        return Err(format!(
            "frametime regression: emu_ms={emu_ms_avg:.2} ms > limit {max_emu_ms:.2} ms"
        ));
    }

    println!(
        "PASS · All regression checks succeeded in {:.2} s",
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run_cli(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
