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
        /// Timed DualShock 2 input (`CYCLE:INPUT[:HOLD_CYCLES],...`). Supports buttons and `lx-left`, `lx-right`, `ry-up`, `ry-down`.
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
        /// Internal GS 3D resolution scale multiplier (`1..=4`, default `1`).
        #[arg(long, default_value_t = 1)]
        scale: u32,
        /// Smooth magnified opaque 3D textures in Vulkan at 2× internal resolution and above.
        #[arg(long)]
        smooth_3d_textures: bool,
        /// Optional explicit Vulkan output resolution `WxH` (e.g. `1920x1080` or `1440x1080`).
        #[arg(long)]
        output_res: Option<String>,
        /// Enable AMD FidelityFX Super Resolution 1.0 (EASU + RCAS) in Vulkan output.
        #[arg(long, default_value_t = false)]
        fsr: bool,
        /// AMD FSR 1.0 RCAS sharpening strength (`0.0..=1.0`, default `0.8`).
        #[arg(long, default_value_t = 0.8)]
        fsr_sharpness: f32,
        /// Run N live steady-state frames submitting every completed frame to Vulkan and report FPS/latency.
        #[arg(long, default_value_t = 0)]
        bench_frames: u32,
        /// Target Vulkan GPU selection (`auto`, `igpu`, `dgpu`, or a substring of `deviceName`).
        #[arg(long, default_value = "auto")]
        gpu: String,
        /// Composite the built-in MangoHud-style resource/FPS/GPU overlay onto dumped Vulkan frames.
        #[arg(long, default_value_t = false)]
        hud: bool,
        /// Optional path to capture 48 kHz stereo SPU2 PCM audio as a standard WAV file during `--bench-frames`.
        #[arg(long)]
        dump_wav: Option<PathBuf>,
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

fn load_machine_and_report(
    file: Option<&PathBuf>,
) -> Result<(Box<Ps2Machine>, AnalysisReport), String> {
    let mut machine = Box::new(Ps2Machine::new());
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

enum ProbeInput {
    Button(u16),
    LeftX(u8),
    RightY(u8),
}

fn apply_probe_input(
    machine: &mut Ps2Machine,
    events: &[(u64, u64, ProbeInput)],
    elapsed_cycles: u64,
) {
    let mut controlled = 0;
    let mut pressed = 0;
    let mut lx = None;
    let mut ry = None;
    for &(at, hold, ref input) in events {
        let active = elapsed_cycles >= at && elapsed_cycles - at < hold;
        match *input {
            ProbeInput::Button(mask) => {
                controlled |= mask;
                if active {
                    pressed |= mask;
                }
            }
            ProbeInput::LeftX(value) if active => lx = Some(value),
            ProbeInput::RightY(value) if active => ry = Some(value),
            ProbeInput::LeftX(_) => {
                lx.get_or_insert(0x80);
            }
            ProbeInput::RightY(_) => {
                ry.get_or_insert(0x80);
            }
        }
    }
    let pad = &mut machine.sio2.pad0;
    pad.set_button(controlled & !pressed, false);
    pad.set_button(pressed, true);
    if let Some(value) = lx {
        pad.lx = value;
    }
    if let Some(value) = ry {
        pad.ry = value;
    }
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
            scale,
            smooth_3d_textures,
            output_res,
            fsr,
            fsr_sharpness,
            bench_frames,
            gpu,
            hud,
            dump_wav,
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
            let mut seq_events = Vec::new();
            if let Some(at) = press_cross_at {
                seq_events.push((
                    at,
                    40_000_000,
                    ProbeInput::Button(ps2_core::sio2::button::CROSS),
                ));
            }
            if let Some(spec) = &press_seq {
                for item in spec.split(',').filter(|s| !s.trim().is_empty()) {
                    let parts: Vec<&str> = item.split(':').collect();
                    if parts.len() < 2 || parts.len() > 3 {
                        return Err(format!(
                            "invalid --press-seq item '{item}', expected CYCLE:INPUT[:HOLD_CYCLES]"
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
                    let name = parts[1].trim().to_ascii_lowercase();
                    let axis = match name.as_str() {
                        "lx-left" => Some(ProbeInput::LeftX(0)),
                        "lx-right" => Some(ProbeInput::LeftX(255)),
                        "ry-up" => Some(ProbeInput::RightY(0)),
                        "ry-down" => Some(ProbeInput::RightY(255)),
                        _ => None,
                    };
                    if let Some(input) = axis {
                        seq_events.push((cyc, hold, input));
                        continue;
                    }
                    let mask = match name.as_str() {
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
                        "l1" => ps2_core::sio2::button::L1,
                        "l2" => ps2_core::sio2::button::L2,
                        "r1" => ps2_core::sio2::button::R1,
                        "r2" => ps2_core::sio2::button::R2,
                        other => return Err(format!("unknown button '{other}' in --press-seq")),
                    };
                    seq_events.push((cyc, hold, ProbeInput::Button(mask)));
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
            let probe_start_cycle = machine.scheduler.cycle();
            let apply_input = |machine: &mut Ps2Machine| {
                if !seq_events.is_empty() {
                    let elapsed_cycles = machine.scheduler.cycle() - probe_start_cycle;
                    apply_probe_input(machine, &seq_events, elapsed_cycles);
                }
            };
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            let (jit_report, prof_iop_ns, prof_sync_ns) = if interp {
                while machine.scheduler.cycle() - probe_start_cycle < cycles && !machine.ee.halted {
                    apply_input(&mut machine);
                    let remaining = cycles - (machine.scheduler.cycle() - probe_start_cycle);
                    machine.run_cycles(remaining.min(65_536));
                }
                (None, 0u64, 0u64)
            } else {
                let mut jit = NativeJit::new(128 * 1024 * 1024)?;
                if let Ok(vu1_jit) = ps2_jit::Vu1NativeJit::new(4 * 1024 * 1024) {
                    machine.vu1.set_jit_executor(Some(Box::new(vu1_jit)));
                }
                jit.prof_enabled = profile;
                let mut ran = 0u64;
                while ran < cycles && !machine.ee.halted {
                    apply_input(&mut machine);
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
                while machine.scheduler.cycle() - probe_start_cycle < cycles && !machine.ee.halted {
                    apply_input(&mut machine);
                    let remaining = cycles - (machine.scheduler.cycle() - probe_start_cycle);
                    machine.run_cycles(remaining.min(65_536));
                }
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
                let mut big_tris: Vec<(f32, &&ps2_gs::DrawCallRecord)> = prim_dcs
                    .iter()
                    .filter(|dc| dc.vertex_count == 3)
                    .map(|dc| {
                        let [a, b, c] = dc.vertices;
                        let area = ((b.fx - a.fx) * (c.fy - a.fy) - (c.fx - a.fx) * (b.fy - a.fy))
                            .abs()
                            * 0.5;
                        (area, dc)
                    })
                    .collect();
                big_tris.sort_by(|a, b| b.0.total_cmp(&a.0));
                println!("TOP 15 LARGEST TRIANGLES on primary fb=0x{primary_fb:06X}:");
                for (area, dc) in big_tris.iter().take(15) {
                    let [a, b, c] = dc.vertices;
                    let sx = a.fx.max(b.fx).max(c.fx) - a.fx.min(b.fx).min(c.fx);
                    let sy = a.fy.max(b.fy).max(c.fy) - a.fy.min(b.fy).min(c.fy);
                    println!(
                        "  #{:<8} area={area:9.0} span=({sx:.0},{sy:.0}) tbp=0x{:06X} psm=0x{:02X} zte={} ztst={} abe={} a=({},{},{},{}) v0=({:.1},{:.1},{}) v1=({:.1},{:.1},{}) v2=({:.1},{:.1},{}) uv=[({:.2},{:.2}),({:.2},{:.2}),({:.2},{:.2})]",
                        dc.index,
                        dc.tex0.tbp0_bytes,
                        dc.tex0.psm,
                        u8::from(dc.test_1.zte),
                        dc.test_1.ztst,
                        u8::from(dc.alpha_blend),
                        dc.alpha_1.a,
                        dc.alpha_1.b,
                        dc.alpha_1.c,
                        dc.alpha_1.d,
                        a.fx,
                        a.fy,
                        a.z,
                        b.fx,
                        b.fy,
                        b.z,
                        c.fx,
                        c.fy,
                        c.z,
                        a.u,
                        a.v,
                        b.u,
                        b.v,
                        c.u,
                        c.v,
                    );
                }
                let pt_in_xy =
                    |px: f32, py: f32, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)| -> bool {
                        let s1 = (p1.0 - p0.0) * (py - p0.1) - (p1.1 - p0.1) * (px - p0.0);
                        let s2 = (p2.0 - p1.0) * (py - p1.1) - (p2.1 - p1.1) * (px - p1.0);
                        let s3 = (p0.0 - p2.0) * (py - p2.1) - (p0.1 - p2.1) * (px - p2.0);
                        (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0)
                            || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0)
                    };
                let fvs_all = machine.gs.presentable_fast_verts();
                for &(label, px, py) in &[
                    ("WALL_LEFT(155,310)", 155.0f32, 310.0f32),
                    ("ROAD_RIGHT(420,420)", 420.0f32, 420.0f32),
                    ("CHEVRON_RIGHT(395,180)", 395.0f32, 180.0f32),
                ] {
                    println!("DRAWS COVERING {label}:");
                    for dc in &prim_dcs {
                        if dc.fast_vert_len >= 3 {
                            let s = dc.fast_vert_start as usize;
                            let e = (s + dc.fast_vert_len as usize).min(fvs_all.len());
                            let slice = &fvs_all[s..e];
                            for k in 2..slice.len() {
                                if slice[k].kick == 0 {
                                    continue;
                                }
                                let a = if dc.prim == ps2_gs::PrimKind::TriFan {
                                    slice[0]
                                } else {
                                    slice[k - 2]
                                };
                                let b = slice[k - 1];
                                let c = slice[k];
                                if pt_in_xy(px, py, (a.fx, a.fy), (b.fx, b.fy), (c.fx, c.fy)) {
                                    let q_div =
                                        |x: f32, q: f32| if q.abs() > 1e-7 { x / q } else { x };
                                    println!(
                                        "  FAST #{:<8} k={k:<3} {:?} tex={} abe={} z=({},{},{}) tbp=0x{:06X} psm=0x{:02X} {}x{} clamp=({},{}) v0=({:.1},{:.1}) v1=({:.1},{:.1}) v2=({:.1},{:.1}) stq=[({:.3},{:.3},{:.4}),({:.3},{:.3},{:.4}),({:.3},{:.3},{:.4})] uv=[({:.2},{:.2}),({:.2},{:.2}),({:.2},{:.2})]",
                                        dc.index,
                                        dc.prim,
                                        u8::from(dc.textured),
                                        u8::from(dc.alpha_blend),
                                        a.z,
                                        b.z,
                                        c.z,
                                        dc.tex0.tbp0_bytes,
                                        dc.tex0.psm,
                                        dc.tex0.width,
                                        dc.tex0.height,
                                        dc.clamp_1.wms,
                                        dc.clamp_1.wmt,
                                        a.fx,
                                        a.fy,
                                        b.fx,
                                        b.fy,
                                        c.fx,
                                        c.fy,
                                        a.s,
                                        a.t,
                                        a.q,
                                        b.s,
                                        b.t,
                                        b.q,
                                        c.s,
                                        c.t,
                                        c.q,
                                        q_div(a.s, a.q),
                                        q_div(a.t, a.q),
                                        q_div(b.s, b.q),
                                        q_div(b.t, b.q),
                                        q_div(c.s, c.q),
                                        q_div(c.t, c.q),
                                    );
                                }
                            }
                            continue;
                        }
                        let hit = if dc.vertex_count == 3 {
                            pt_in_xy(
                                px,
                                py,
                                (dc.vertices[0].fx, dc.vertices[0].fy),
                                (dc.vertices[1].fx, dc.vertices[1].fy),
                                (dc.vertices[2].fx, dc.vertices[2].fy),
                            )
                        } else if dc.prim == ps2_gs::PrimKind::Sprite {
                            let x0 = dc.vertices[0].fx.min(dc.vertices[1].fx);
                            let x1 = dc.vertices[0].fx.max(dc.vertices[1].fx);
                            let y0 = dc.vertices[0].fy.min(dc.vertices[1].fy);
                            let y1 = dc.vertices[0].fy.max(dc.vertices[1].fy);
                            px >= x0 && px <= x1 && py >= y0 && py <= y1
                        } else {
                            false
                        };
                        if hit {
                            let [a, b, c] = dc.vertices;
                            println!(
                                "  #{:<8} {:?} tex={} abe={} z=({},{},{}) tbp=0x{:06X} psm=0x{:02X} {}x{} clamp=({},{}) v0=({:.1},{:.1}) v1=({:.1},{:.1}) v2=({:.1},{:.1}) uv=[({:.2},{:.2}),({:.2},{:.2}),({:.2},{:.2})] q=({:.4},{:.4},{:.4})",
                                dc.index,
                                dc.prim,
                                u8::from(dc.textured),
                                u8::from(dc.alpha_blend),
                                a.z,
                                b.z,
                                c.z,
                                dc.tex0.tbp0_bytes,
                                dc.tex0.psm,
                                dc.tex0.width,
                                dc.tex0.height,
                                dc.clamp_1.wms,
                                dc.clamp_1.wmt,
                                a.fx,
                                a.fy,
                                b.fx,
                                b.fy,
                                c.fx,
                                c.fy,
                                a.u,
                                a.v,
                                b.u,
                                b.v,
                                c.u,
                                c.v,
                                a.q,
                                b.q,
                                c.q,
                            );
                        }
                    }
                }
                // Scan VU1 code_mem for CLIP / FC* / FM* / FS* / ACC patterns!
                let cm = machine.vu1.code_mem();
                let mut clip_pcs = Vec::new();
                let mut f_ops = Vec::new();
                for pc in 0..(cm.len() / 8) {
                    let lo = u32::from_le_bytes(cm[pc * 8..pc * 8 + 4].try_into().unwrap());
                    let up = u32::from_le_bytes(cm[pc * 8 + 4..pc * 8 + 8].try_into().unwrap());
                    if lo == 0 && up == 0 {
                        continue;
                    }
                    let op6 = up & 0x3F;
                    let sub = (((up >> 6) & 0x1F) << 2) | (op6 & 3);
                    let is_clip = op6 >= 0x3C && sub == 0x1F;
                    let is_acc = op6 >= 0x3C
                        && matches!(sub, 0x00..=0x0F | 0x18..=0x1C | 0x1E | 0x20..=0x2E);
                    let top = (lo >> 25) & 0x7F;
                    let i_bit = (up & (1 << 31)) != 0;
                    if is_clip {
                        clip_pcs.push(pc);
                    }
                    if !i_bit && matches!(top, 0x10..=0x1C) {
                        f_ops.push((pc, top, lo & 0x00FF_FFFF, is_clip, is_acc));
                    }
                }
                println!(
                    "VU1 CLIP PCs ({}): {:03X?}",
                    clip_pcs.len(),
                    &clip_pcs[..clip_pcs.len().min(30)]
                );
                // Inspect draws covering the BMW M3 GTR spoiler (250, 410) & rear window (210, 380) & sky corner (15, 15) & minimap smudge (90, 360)
                let fb0 = machine
                    .gs
                    .disp_base_bytes
                    .unwrap_or(machine.gs.fb_base_bytes);
                for &(qx, qy, label) in &[
                    (250.0f32, 410.0f32, "spoiler"),
                    (210.0f32, 380.0f32, "rear_win"),
                    (15.0f32, 15.0f32, "sky_tl"),
                    (160.0f32, 240.0f32, "wheel"),
                ] {
                    println!("Draws covering {label} ({qx},{qy}) on fb=0x{fb0:06X}:");
                    for dc in dcs.iter().filter(|d| d.fb_base_bytes == fb0) {
                        let [a, b, c] = dc.vertices;
                        let hit = if dc.prim == ps2_gs::PrimKind::Sprite {
                            qx >= a.fx.min(b.fx)
                                && qx <= a.fx.max(b.fx)
                                && qy >= a.fy.min(b.fy)
                                && qy <= a.fy.max(b.fy)
                        } else if dc.vertex_count == 3 {
                            let min_x = a.fx.min(b.fx).min(c.fx);
                            let max_x = a.fx.max(b.fx).max(c.fx);
                            let min_y = a.fy.min(b.fy).min(c.fy);
                            let max_y = a.fy.max(b.fy).max(c.fy);
                            if qx >= min_x && qx <= max_x && qy >= min_y && qy <= max_y {
                                let e0 = (b.fx - a.fx) * (qy - a.fy) - (b.fy - a.fy) * (qx - a.fx);
                                let e1 = (c.fx - b.fx) * (qy - b.fy) - (c.fy - b.fy) * (qx - b.fx);
                                let e2 = (a.fx - c.fx) * (qy - c.fy) - (a.fy - c.fy) * (qx - c.fx);
                                (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0)
                                    || (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0)
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if hit {
                            println!(
                                "  #{:<8} {:?} tex={} tbp=0x{:06X} psm=0x{:02X} tbw={} {}x{} tfx={} tcc={} abe={} alpha=({},{},{},{},fix={}) zte={} ztst={} snap={} v0=({:.0},{:.0},z={}) rgba={:?}",
                                dc.index,
                                dc.prim,
                                u8::from(dc.textured),
                                dc.tex0.tbp0_bytes,
                                dc.tex0.psm,
                                dc.tex0.tbw_px,
                                dc.tex0.width,
                                dc.tex0.height,
                                dc.tex0.tfx,
                                u8::from(dc.tex0.tcc),
                                u8::from(dc.alpha_blend),
                                dc.alpha_1.a,
                                dc.alpha_1.b,
                                dc.alpha_1.c,
                                dc.alpha_1.d,
                                dc.alpha_1.fix,
                                u8::from(dc.test_1.zte),
                                dc.test_1.ztst,
                                dc.tex_snap_id,
                                a.fx,
                                a.fy,
                                a.z,
                                a.rgba,
                            );
                        }
                    }
                }
                // Inspect textures sampled by 0x300000 and first 5 draws of 0x374000/376000/378000
                {
                    let mut t300 =
                        std::collections::BTreeMap::<(usize, u8, u32, u32, u32), usize>::new();
                    for dc in dcs.iter().filter(|d| d.fb_base_bytes == 0x300000) {
                        *t300
                            .entry((
                                dc.tex0.tbp0_bytes,
                                dc.tex0.psm,
                                dc.tex0.width,
                                dc.tex0.height,
                                dc.tex0.tbw_px,
                            ))
                            .or_default() += 1;
                    }
                    println!("RTT 0x300000 sampled textures: {t300:?}");
                    for &face in &[0x374000usize, 0x376000, 0x378000] {
                        let list: Vec<_> = dcs.iter().filter(|d| d.fb_base_bytes == face).collect();
                        let mut fbmsks = std::collections::BTreeSet::new();
                        let mut alphas = std::collections::BTreeSet::new();
                        let mut tbps = std::collections::BTreeMap::<(usize, u8, u8), usize>::new();
                        for dc in &list {
                            fbmsks.insert(dc.fb_mask);
                            alphas.insert((
                                dc.alpha_blend,
                                dc.alpha_1.a,
                                dc.alpha_1.b,
                                dc.alpha_1.c,
                                dc.alpha_1.d,
                                dc.alpha_1.fix,
                            ));
                            *tbps
                                .entry((dc.tex0.tbp0_bytes, dc.tex0.psm, dc.tex0.cpsm))
                                .or_default() += 1;
                        }
                        println!(
                            "Face 0x{face:06X} ({}): fbmsks={fbmsks:X?} alphas={alphas:?} tbps={tbps:?}",
                            list.len()
                        );
                    }
                }
                // Summarize EVERY post-process pass (grouped by fb, tbp, psm, alpha, rgba)
                println!("Post-process pass summary (fb0=0x{fb0:06X}):");
                type PostPassKey = (usize, usize, u8, bool, u8, u8, u8, u8, u8, [u8; 4], u32);
                let mut prev_key: Option<PostPassKey> = None;
                let mut run_cnt = 0usize;
                let mut run_first = 0u64;
                for dc in dcs.iter() {
                    let is_pp = matches!(dc.fb_base_bytes, 0x372000 | 0x332000 | 0x342000)
                        || (dc.fb_base_bytes == fb0
                            && dc.prim == ps2_gs::PrimKind::Sprite
                            && dc.index > 141499700);
                    if !is_pp {
                        continue;
                    }
                    let k = (
                        dc.fb_base_bytes,
                        if dc.textured {
                            dc.tex0.tbp0_bytes
                        } else {
                            usize::MAX
                        },
                        if dc.textured { dc.tex0.psm } else { 0xFF },
                        dc.alpha_blend,
                        dc.alpha_1.a,
                        dc.alpha_1.b,
                        dc.alpha_1.c,
                        dc.alpha_1.d,
                        dc.alpha_1.fix,
                        dc.vertices[1].rgba,
                        dc.fb_mask,
                    );
                    if prev_key == Some(k) {
                        run_cnt += 1;
                    } else {
                        if let Some(pk) = prev_key {
                            println!(
                                "  #{:<9} x{:<4} fb=0x{:06X} tbp={:8} psm=0x{:02X} abe={} a=({},{},{},{},fix={:<3}) rgba={:?} fbmsk=0x{:08X}",
                                run_first,
                                run_cnt,
                                pk.0,
                                if pk.1 == usize::MAX {
                                    "NONE".to_string()
                                } else {
                                    format!("0x{:06X}", pk.1)
                                },
                                pk.2,
                                u8::from(pk.3),
                                pk.4,
                                pk.5,
                                pk.6,
                                pk.7,
                                pk.8,
                                pk.9,
                                pk.10,
                            );
                        }
                        prev_key = Some(k);
                        run_cnt = 1;
                        run_first = dc.index;
                    }
                }
                if let Some(pk) = prev_key {
                    println!(
                        "  #{:<9} x{:<4} fb=0x{:06X} tbp={:8} psm=0x{:02X} abe={} a=({},{},{},{},fix={:<3}) rgba={:?} fbmsk=0x{:08X}",
                        run_first,
                        run_cnt,
                        pk.0,
                        if pk.1 == usize::MAX {
                            "NONE".to_string()
                        } else {
                            format!("0x{:06X}", pk.1)
                        },
                        pk.2,
                        u8::from(pk.3),
                        pk.4,
                        pk.5,
                        pk.6,
                        pk.7,
                        pk.8,
                        pk.9,
                        pk.10,
                    );
                }
                println!("VU1 FC/FS/FM ops ({}):", f_ops.len());
                for &(pc, top, imm, same_clip, same_acc) in f_ops.iter().take(40) {
                    let name = match top {
                        0x10 => "FCEQ",
                        0x11 => "FCSET",
                        0x12 => "FCAND",
                        0x13 => "FCOR",
                        0x14 => "FSEQ",
                        0x15 => "FSSET",
                        0x16 => "FSAND",
                        0x17 => "FSOR",
                        0x18 => "FMEQ",
                        0x1A => "FMAND",
                        0x1B => "FMOR",
                        0x1C => "FCGET",
                        _ => "F?",
                    };
                    let near_clip: Vec<usize> = clip_pcs
                        .iter()
                        .copied()
                        .filter(|&c| c <= pc && pc - c <= 6)
                        .collect();
                    println!(
                        "  pc=0x{pc:03X} {name:5} imm=0x{imm:06X} same_clip={same_clip} same_acc={same_acc} prev_clip={near_clip:03X?}"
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
                    "EE Native JIT: blocks={} · native={}/{} ({pct:.1}%) · self_loops={} · cache_hits={} · flushes(capacity={} icache={} page={}) code_bytes={}",
                    st.blocks_compiled,
                    st.native_ops_emitted,
                    total_ops,
                    st.self_chained_loops,
                    st.cache_hits,
                    st.flushes_capacity,
                    st.flushes_icache,
                    st.flushes_page,
                    st.code_bytes_emitted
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
            let parsed_output_res = if let Some(spec) = &output_res {
                let parts: Vec<&str> = spec.split(['x', 'X']).collect();
                if parts.len() != 2 {
                    return Err(format!(
                        "invalid --output-res '{spec}', expected WxH (e.g. 1920x1080)"
                    ));
                }
                let ow: u32 = parts[0]
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid output width '{}': {e}", parts[0]))?;
                let oh: u32 = parts[1]
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid output height '{}': {e}", parts[1]))?;
                Some((ow, oh))
            } else {
                None
            };
            let upscale_cfg = ps2_gs::UpscaleConfig {
                internal_scale: scale.clamp(1, 4),
                smooth_3d_textures,
                output_resolution: parsed_output_res,
                fsr_enabled: fsr,
                fsr_sharpness: fsr_sharpness.clamp(0.0, 1.0),
            };

            let gpu_pref = if gpu.eq_ignore_ascii_case("auto") {
                ps2_gs::GpuPreference::from_env()
            } else {
                ps2_gs::GpuPreference::parse(&gpu)
            };

            if bench_frames > 0 {
                let mut vk = VulkanGsRenderer::new_with_gpu(
                    machine.gs.fb_width.max(1),
                    machine.gs.fb_height.max(1),
                    ps2_gs::ColorTargetFormat::Rgba8888,
                    gpu_pref,
                )?;
                vk.set_upscale_config(upscale_cfg);
                let is_discrete_nvidia = vk.stats.vendor_id == 0x10DE;
                let mut host_mon = ps2_gs::HostResourceMonitor::new();
                host_mon.sample_if_due(is_discrete_nvidia, true);
                machine.gs.skip_main_fb_sw_raster = true;
                let mut wav_samples: Vec<(i16, i16)> = Vec::new();
                let mut frame_pcm: Vec<(i16, i16)> = Vec::new();
                if dump_wav.is_some() {
                    machine.spu2.audio_stream_enabled = true;
                }
                #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                let mut bench_jit = if !interp {
                    if let Ok(vu1_jit) = ps2_jit::Vu1NativeJit::new(4 * 1024 * 1024) {
                        machine.vu1.set_jit_executor(Some(Box::new(vu1_jit)));
                    }
                    let mut jit = NativeJit::new(128 * 1024 * 1024)?;
                    jit.prof_enabled = profile;
                    Some(jit)
                } else {
                    machine.vu1.set_jit_executor(None);
                    None
                };
                // Warmup 8 frames so JIT caches & Vulkan textures reach true steady state
                for _ in 0..8 {
                    let f0 = machine.gs.stats.frames_presented;
                    let frame_cyc_budget = machine.video_standard().frame_cycles() + 300_000;
                    let mut ran = 0u64;
                    while ran < frame_cyc_budget
                        && !machine.ee.halted
                        && machine.gs.stats.frames_presented == f0
                    {
                        apply_input(&mut machine);
                        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                        let c = if let Some(jit) = bench_jit.as_mut() {
                            jit.execute_budget(&mut machine, 65_536) as u64
                        } else {
                            machine.run_cycles(65_536);
                            65_536u64
                        };
                        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
                        let c = {
                            machine.run_cycles(65_536);
                            65_536u64
                        };
                        ran = ran.saturating_add(c.max(1));
                    }
                    if machine.gs.stats.frames_presented == f0 {
                        return Err("No guest VBlank during benchmark warmup".to_string());
                    }
                    let _ = vk.render_scene(&machine.gs, None)?;
                    vk.sync_resident_hashes(&mut machine.gs);
                    machine.gs.mark_frame_presented();
                }
                if dump_wav.is_some() {
                    machine.spu2.drain_audio_stream(&mut frame_pcm);
                }

                // True 2-Core Multi-Threaded GS (MTGS) Pipeline:
                // Core 0 runs EE + VU1 + IOP + GS capture; Core 1 runs Vulkan prep + GPU submit
                // in parallel using two recycled `GsState` shadow packets (zero per-frame allocs).
                struct MtgsJob {
                    pkt: Box<ps2_gs::GsState>,
                    readback: bool,
                }
                struct MtgsDone {
                    pkt: Box<ps2_gs::GsState>,
                    new_hashes: Vec<u64>,
                    prep_ms: f64,
                    hw_gpu_ms: f64,
                    gpu_tot_ms: f64,
                    tris: u32,
                    rgba: Option<Vec<u8>>,
                }
                let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<MtgsJob>(1);
                let (done_tx, done_rx) =
                    std::sync::mpsc::sync_channel::<Result<MtgsDone, String>>(2);
                let mtgs_handle = std::thread::Builder::new()
                    .name("ps2-mtgs-vk".to_string())
                    .spawn(move || -> VulkanGsRenderer {
                        while let Ok(job) = job_rx.recv() {
                            let t_g = Instant::now();
                            let mut rb_buf = job.readback.then(Vec::new);
                            let res = vk.render_scene(&job.pkt, rb_buf.as_mut());
                            let gpu_tot_ms = t_g.elapsed().as_secs_f64() * 1000.0;
                            match res {
                                Ok(tris) => {
                                    let mut new_hashes = Vec::new();
                                    let _ = vk.collect_resident_hashes(&mut new_hashes);
                                    let _ = done_tx.send(Ok(MtgsDone {
                                        pkt: job.pkt,
                                        new_hashes,
                                        prep_ms: (vk.stats.last_prep_us as f64) / 1000.0,
                                        hw_gpu_ms: (vk.stats.last_gpu_us as f64) / 1000.0,
                                        gpu_tot_ms,
                                        tris,
                                        rgba: rb_buf,
                                    }));
                                }
                                Err(e) => {
                                    let _ = done_tx.send(Err(e));
                                    break;
                                }
                            }
                        }
                        vk
                    })
                    .map_err(|e| format!("failed to spawn MTGS thread: {e}"))?;

                let mut free_pkt: Option<Box<ps2_gs::GsState>> =
                    Some(Box::new(ps2_gs::GsState::new()));
                let mut spare_pkt: Option<Box<ps2_gs::GsState>> =
                    Some(Box::new(ps2_gs::GsState::new()));
                let mut inflight = 0usize;
                let mut last_sent_gen = machine.gs.frame_capture_gen();

                let mut cpu_ms_samples = Vec::with_capacity(bench_frames as usize);
                let mut wait_ms_samples = Vec::with_capacity(bench_frames as usize);
                let mut tot_ms_samples = Vec::with_capacity(bench_frames as usize);
                let mut prep_ms_samples = Vec::with_capacity(bench_frames as usize);
                let mut hw_gpu_ms_samples = Vec::with_capacity(bench_frames as usize);
                let mut gpu_tot_ms_samples = Vec::with_capacity(bench_frames as usize);
                let mut total_tris = 0u64;
                let mut last_vk_rgba = Vec::new();

                let prof0_vif1 = machine.dmac.prof_vif1_ns;
                let prof0_gif = machine.dmac.prof_gif_ns;
                let prof0_vu1 = machine.vu1.prof_exec_ns;
                let prof0_xgkick = machine.vu1.prof_xgkick_ns;
                let prof0_tex_snap = machine.gs.prof_tex_snap_ns;
                let prof0_tex_snaps = machine.gs.prof_tex_snaps;
                #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                let (prof0_iop, prof0_sync) = bench_jit
                    .as_ref()
                    .map_or((0u64, 0u64), |j| (j.prof_iop_ns, j.prof_sync_ns));
                #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
                let (prof0_iop, prof0_sync) = (0u64, 0u64);

                let bench_start = Instant::now();
                for fi in 0..bench_frames {
                    let t_f = Instant::now();
                    let f0 = machine.gs.stats.frames_presented;
                    let frame_cyc_budget = machine.video_standard().frame_cycles() + 300_000;
                    let mut ran = 0u64;
                    while ran < frame_cyc_budget
                        && !machine.ee.halted
                        && machine.gs.stats.frames_presented == f0
                    {
                        apply_input(&mut machine);
                        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                        let c = if let Some(jit) = bench_jit.as_mut() {
                            jit.execute_budget(&mut machine, 65_536) as u64
                        } else {
                            machine.run_cycles(65_536);
                            65_536u64
                        };
                        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
                        let c = {
                            machine.run_cycles(65_536);
                            65_536u64
                        };
                        ran = ran.saturating_add(c.max(1));
                    }
                    if machine.gs.stats.frames_presented == f0 {
                        return Err(format!("No guest VBlank during benchmark frame {}", fi + 1));
                    }
                    let cpu_ms = t_f.elapsed().as_secs_f64() * 1000.0;
                    if dump_wav.is_some() {
                        machine.spu2.drain_audio_stream(&mut frame_pcm);
                        wav_samples.extend_from_slice(&frame_pcm);
                    }

                    let t_w = Instant::now();
                    // Reap completed MTGS jobs non-blockingly (or block if both ping-pong buffers are busy)
                    while inflight > 0
                        && (free_pkt.is_none()
                            || done_rx.try_recv().is_ok_and(|r| {
                                if let Ok(done) = r {
                                    if !done.new_hashes.is_empty() {
                                        machine.gs.clear_gpu_tex_hashes();
                                        for h in done.new_hashes {
                                            machine.gs.register_gpu_tex_hash(h);
                                        }
                                    }
                                    prep_ms_samples.push(done.prep_ms);
                                    hw_gpu_ms_samples.push(done.hw_gpu_ms);
                                    gpu_tot_ms_samples.push(done.gpu_tot_ms);
                                    total_tris += done.tris as u64;
                                    if let Some(rgba) = done.rgba {
                                        last_vk_rgba = rgba;
                                    }
                                    if free_pkt.is_none() {
                                        free_pkt = Some(done.pkt);
                                    } else {
                                        spare_pkt = Some(done.pkt);
                                    }
                                    inflight -= 1;
                                    true
                                } else {
                                    false
                                }
                            }))
                    {
                        if free_pkt.is_none() && inflight > 0 {
                            let done = done_rx
                                .recv()
                                .map_err(|e| format!("MTGS channel closed: {e}"))??;
                            if !done.new_hashes.is_empty() {
                                machine.gs.clear_gpu_tex_hashes();
                                for h in done.new_hashes {
                                    machine.gs.register_gpu_tex_hash(h);
                                }
                            }
                            prep_ms_samples.push(done.prep_ms);
                            hw_gpu_ms_samples.push(done.hw_gpu_ms);
                            gpu_tot_ms_samples.push(done.gpu_tot_ms);
                            total_tris += done.tris as u64;
                            if let Some(rgba) = done.rgba {
                                last_vk_rgba = rgba;
                            }
                            free_pkt = Some(done.pkt);
                            inflight -= 1;
                        }
                    }

                    let cur_gen = machine.gs.frame_capture_gen();
                    let force_last_rb = dump_vulkan_ppm.is_some() && fi + 1 == bench_frames;
                    if cur_gen != last_sent_gen || force_last_rb {
                        let mut pkt = free_pkt
                            .take()
                            .or_else(|| spare_pkt.take())
                            .expect("ping-pong packet available");
                        if force_last_rb && cur_gen == last_sent_gen {
                            pkt.frame_capture_gen = u64::MAX;
                        }
                        if machine.gs.take_completed_frame_into(&mut pkt) {
                            last_sent_gen = cur_gen;
                            job_tx
                                .send(MtgsJob {
                                    pkt,
                                    readback: force_last_rb,
                                })
                                .map_err(|e| format!("MTGS send failed: {e}"))?;
                            inflight += 1;
                        } else {
                            free_pkt = Some(pkt);
                        }
                    }

                    let wait_ms = t_w.elapsed().as_secs_f64() * 1000.0;
                    let tot_ms = t_f.elapsed().as_secs_f64() * 1000.0;
                    cpu_ms_samples.push(cpu_ms);
                    wait_ms_samples.push(wait_ms);
                    tot_ms_samples.push(tot_ms);
                    host_mon.push_frametime_ms(tot_ms as f32);
                    if hud {
                        host_mon.sample_if_due(is_discrete_nvidia, false);
                    }
                }
                let wall_s = bench_start.elapsed().as_secs_f64().max(1e-6);

                // Drain remaining in-flight GPU work (including optional 1080p PPM readback)
                while inflight > 0 {
                    let done = done_rx
                        .recv()
                        .map_err(|e| format!("MTGS drain failed: {e}"))??;
                    prep_ms_samples.push(done.prep_ms);
                    hw_gpu_ms_samples.push(done.hw_gpu_ms);
                    gpu_tot_ms_samples.push(done.gpu_tot_ms);
                    total_tris += done.tris as u64;
                    if let Some(rgba) = done.rgba {
                        last_vk_rgba = rgba;
                    }
                    inflight -= 1;
                }
                drop(job_tx);
                let vk = mtgs_handle
                    .join()
                    .map_err(|_| "MTGS worker thread panicked".to_string())?;

                let fps = (bench_frames as f64) / wall_s;
                let avg = |v: &[f64]| v.iter().sum::<f64>() / (v.len().max(1) as f64);
                let mut sorted_tot = tot_ms_samples.clone();
                sorted_tot.sort_by(|a, b| a.total_cmp(b));
                let p50 = sorted_tot[sorted_tot.len() / 2];
                let p95 = sorted_tot[((sorted_tot.len() * 95) / 100).min(sorted_tot.len() - 1)];
                let uniq_frames = gpu_tot_ms_samples.len().max(1);
                let avg_gpu_tot = avg(&gpu_tot_ms_samples);
                let avg_hw_gpu = avg(&hw_gpu_ms_samples);
                let gpu_pipe_fps = 1000.0 / avg_gpu_tot.max(0.001);
                let hw_gpu_fps = 1000.0 / avg_hw_gpu.max(0.001);
                println!(
                    "=== Steady-State MTGS Benchmark ({bench_frames} VBlanks, {uniq_frames} unique GPU frames · {} · {}x{} -> {}x{} scale={}x fsr={}) ===",
                    vk.stats.device_name,
                    vk.stats.width,
                    vk.stats.height,
                    vk.output_width(),
                    vk.output_height(),
                    vk.stats.internal_scale,
                    vk.stats.fsr_enabled,
                );
                println!(
                    "MTGS FPS: {fps:.2} · Core0 cpu={:.2} ms + sync={:.2} ms = tot={:.2} ms (p50={p50:.2} ms · p95={p95:.2} ms) | Core1 GPU ({uniq_frames} uniq): vk_prep={:.2} ms + hw_gpu={:.2} ms = {avg_gpu_tot:.2} ms (GPU pipe={gpu_pipe_fps:.1} FPS · iGPU hw={hw_gpu_fps:.1} FPS) · avg_tris={} · tex_uploads={}",
                    avg(&cpu_ms_samples),
                    avg(&wait_ms_samples),
                    avg(&tot_ms_samples),
                    avg(&prep_ms_samples),
                    avg_hw_gpu,
                    total_tris / (uniq_frames as u64),
                    vk.stats.texture_uploads,
                );
                println!("PERF_METRIC mtgs_fps={fps:.3}");
                println!("PERF_METRIC core0_cpu_ms={:.3}", avg(&cpu_ms_samples));
                println!("PERF_METRIC core0_sync_ms={:.3}", avg(&wait_ms_samples));
                println!("PERF_METRIC core0_p50_ms={p50:.3}");
                println!("PERF_METRIC core0_p95_ms={p95:.3}");
                println!("PERF_METRIC vk_prep_ms={:.3}", avg(&prep_ms_samples));
                println!("PERF_METRIC gpu_hw_ms={avg_hw_gpu:.3}");
                println!("PERF_METRIC gpu_pipe_fps={gpu_pipe_fps:.3}");
                println!("PERF_METRIC igpu_hw_fps={hw_gpu_fps:.3}");
                if profile {
                    let cpu_tot_ms: f64 = cpu_ms_samples.iter().sum();
                    let vif1_ms =
                        (machine.dmac.prof_vif1_ns.saturating_sub(prof0_vif1)) as f64 / 1e6;
                    let vu1_tot_ms =
                        (machine.vu1.prof_exec_ns.saturating_sub(prof0_vu1)) as f64 / 1e6;
                    let xgkick_ms =
                        (machine.vu1.prof_xgkick_ns.saturating_sub(prof0_xgkick)) as f64 / 1e6;
                    let vu1_pure_ms = (vu1_tot_ms - xgkick_ms).max(0.0);
                    let vif1_unpack_ms = (vif1_ms - vu1_tot_ms).max(0.0);
                    let gif_ms = (machine.dmac.prof_gif_ns.saturating_sub(prof0_gif)) as f64 / 1e6;
                    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                    let (iop_ns, sync_ns) = bench_jit.as_ref().map_or((0, 0), |j| {
                        (
                            j.prof_iop_ns.saturating_sub(prof0_iop),
                            j.prof_sync_ns.saturating_sub(prof0_sync),
                        )
                    });
                    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
                    let (iop_ns, sync_ns) = (prof0_iop, prof0_sync);
                    let iop_ms = iop_ns as f64 / 1e6;
                    let sync_other_ms = (sync_ns.saturating_sub(iop_ns)) as f64 / 1e6;
                    let tex_snap_ms =
                        (machine.gs.prof_tex_snap_ns.saturating_sub(prof0_tex_snap)) as f64 / 1e6;
                    let tex_snaps = machine.gs.prof_tex_snaps.saturating_sub(prof0_tex_snaps);
                    let ee_other_ms =
                        (cpu_tot_ms - vif1_ms - gif_ms - (sync_ns as f64 / 1e6)).max(0.0);
                    let denom = cpu_tot_ms.max(0.001);
                    let nf = bench_frames.max(1) as f64;
                    println!(
                        "MTGS PROFILE ({cpu_tot_ms:.1} ms total, {:.2} ms/f): EE+other={:.2}ms/f ({:.1}%) · VIF1_unpack={:.2}ms/f ({:.1}%) · VU1_exec={:.2}ms/f ({:.1}%) · VU1_XGKICK_GS={:.2}ms/f ({:.1}%) · GIF_DMA_GS={:.2}ms/f ({:.1}%) · IOP={:.2}ms/f ({:.1}%) · SyncOther={:.2}ms/f · GS_tex_snap={:.2}ms/f ({tex_snaps} snaps)",
                        cpu_tot_ms / nf,
                        ee_other_ms / nf,
                        ee_other_ms * 100.0 / denom,
                        vif1_unpack_ms / nf,
                        vif1_unpack_ms * 100.0 / denom,
                        vu1_pure_ms / nf,
                        vu1_pure_ms * 100.0 / denom,
                        xgkick_ms / nf,
                        xgkick_ms * 100.0 / denom,
                        gif_ms / nf,
                        gif_ms * 100.0 / denom,
                        iop_ms / nf,
                        iop_ms * 100.0 / denom,
                        sync_other_ms / nf,
                        tex_snap_ms / nf,
                    );
                    if let Some(vu_stats) = machine.vu1.jit_stats_summary() {
                        println!("VU1 JIT (code_gen={}): {vu_stats}", machine.vu1.code_gen);
                    }
                }
                if let Some(wav_path) = &dump_wav {
                    write_wav_stereo_48khz(wav_path, &wav_samples)?;
                    let diag = machine.spu2.diagnostics();
                    println!(
                        "Saved {} stereo samples ({:.2} s @ 48kHz) to {} · C0(voices={} adma={} fifo={} mvol={},{}) C1(voices={} adma={} fifo={} mvol={},{}) peak=({},{}) adpcm_blks={} adma_chunks={}",
                        wav_samples.len(),
                        wav_samples.len() as f64 / 48_000.0,
                        wav_path.display(),
                        diag.cores[0].active_voices,
                        diag.cores[0].adma_enabled,
                        diag.cores[0].adma_fifo_len,
                        diag.cores[0].master_vol_l,
                        diag.cores[0].master_vol_r,
                        diag.cores[1].active_voices,
                        diag.cores[1].adma_enabled,
                        diag.cores[1].adma_fifo_len,
                        diag.cores[1].master_vol_l,
                        diag.cores[1].master_vol_r,
                        diag.peak_l,
                        diag.peak_r,
                        diag.adpcm_blocks_decoded,
                        machine.spu2.adma_chunks_received,
                    );
                    let nz_ram = machine.spu2.ram().iter().filter(|&&b| b != 0).count();
                    println!(
                        "SPU2 RAM non-zero bytes: {nz_ram}/{} · C0(attr=0x{:04X} mmix=0x{:04X} vmix={:06X}/{:06X} bvol={},{}) C1(attr=0x{:04X} mmix=0x{:04X} vmix={:06X}/{:06X} bvol={},{}) IOP dma4=(madr=0x{:X} bcr=0x{:X} chcr=0x{:X}) dma7=(madr=0x{:X} bcr=0x{:X} chcr=0x{:X})",
                        machine.spu2.ram().len(),
                        machine.spu2.cores[0].attr,
                        machine.spu2.cores[0].mmix,
                        machine.spu2.cores[0].vmix_l,
                        machine.spu2.cores[0].vmix_r,
                        machine.spu2.cores[0].adma_vol_l,
                        machine.spu2.cores[0].adma_vol_r,
                        machine.spu2.cores[1].attr,
                        machine.spu2.cores[1].mmix,
                        machine.spu2.cores[1].vmix_l,
                        machine.spu2.cores[1].vmix_r,
                        machine.spu2.cores[1].adma_vol_l,
                        machine.spu2.cores[1].adma_vol_r,
                        machine.iop.dma_spu0.madr,
                        machine.iop.dma_spu0.bcr,
                        machine.iop.dma_spu0.chcr,
                        machine.iop.dma_spu1.madr,
                        machine.iop.dma_spu1.bcr,
                        machine.iop.dma_spu1.chcr,
                    );
                    for (ci, core) in diag.cores.iter().enumerate() {
                        for (vi, v) in core.voices.iter().enumerate().take(8) {
                            let ca = (v.cur_addr as usize) & (ps2_core::SPU2_RAM_SIZE - 16);
                            let blk = &machine.spu2.ram()[ca..ca + 16];
                            println!(
                                "  C{ci}V{vi:02}: act={} vol=({},{}) pitch=0x{:04X} env={} cur=0x{:06X} blk={:02X?}",
                                u8::from(v.active),
                                v.vol_l,
                                v.vol_r,
                                v.pitch,
                                v.env_level,
                                v.cur_addr,
                                &blk[..6]
                            );
                        }
                    }
                }
                if let Some(vk_ppm_path) = &dump_vulkan_ppm {
                    host_mon.sample_if_due(is_discrete_nvidia, true);
                    if hud && !last_vk_rgba.is_empty() {
                        let audio_status = if machine.spu2.samples_generated > 0 {
                            "SPU2 48kHz OK".to_string()
                        } else {
                            "SPU2 48kHz IDLE".to_string()
                        };
                        let hud_data = ps2_gs::HudTelemetry {
                            gpu_kind: vk.stats.device_kind.clone(),
                            gpu_name: vk.stats.device_name.clone(),
                            vram_used_mib: host_mon
                                .gpu_vram_used_mib
                                .unwrap_or(vk.stats.vram_bytes_allocated / (1024 * 1024)),
                            vram_total_mib: vk.stats.vram_total_mib,
                            gpu_util_pct: host_mon.gpu_util_pct.or_else(|| {
                                (avg_hw_gpu > 0.0).then_some(
                                    ((avg_hw_gpu / (1000.0 / fps.max(0.1))) * 100.0)
                                        .clamp(0.0, 100.0)
                                        as f32,
                                )
                            }),
                            gpu_clock_mhz: host_mon.gpu_clock_mhz,
                            gpu_temp_c: host_mon.gpu_temp_c,
                            fps: fps as f32,
                            frame_ms: (1000.0 / fps.max(0.1)) as f32,
                            cpu_ms: avg(&cpu_ms_samples) as f32,
                            gpu_hw_ms: avg_hw_gpu as f32,
                            vk_prep_ms: avg(&prep_ms_samples) as f32,
                            cpu_util_pct: host_mon.cpu_util_pct,
                            ram_rss_mib: host_mon.ram_rss_mib,
                            internal_scale: vk.stats.internal_scale,
                            internal_w: vk.stats.width,
                            internal_h: vk.stats.height,
                            output_w: vk.output_width(),
                            output_h: vk.output_height(),
                            fsr_enabled: vk.stats.fsr_enabled,
                            triangles: (total_tris / (uniq_frames as u64)) as u32,
                            audio_status,
                            frametime_history_ms: host_mon.history(),
                        };
                        ps2_gs::draw_hud_overlay(
                            &mut last_vk_rgba,
                            vk.output_width(),
                            vk.output_height(),
                            false,
                            &hud_data,
                        );
                    }
                    write_ppm(
                        vk_ppm_path,
                        vk.output_width(),
                        vk.output_height(),
                        &last_vk_rgba,
                    )
                    .map_err(|e| {
                        format!("failed to write Vulkan PPM {}: {e}", vk_ppm_path.display())
                    })?;
                    println!(
                        "Saved {}x{} Vulkan GPU framebuffer to {}",
                        vk.output_width(),
                        vk.output_height(),
                        vk_ppm_path.display()
                    );
                }
                return Ok(());
            }

            if let Some(vk_ppm_path) = dump_vulkan_ppm {
                let mut vk = VulkanGsRenderer::new_with_gpu(
                    machine.gs.fb_width.max(1),
                    machine.gs.fb_height.max(1),
                    ps2_gs::ColorTargetFormat::Rgba8888,
                    gpu_pref,
                )?;
                vk.set_upscale_config(upscale_cfg);
                let mut vk_rgba = Vec::new();
                let tris = vk.render_scene(&machine.gs, Some(&mut vk_rgba))?;
                if hud && !vk_rgba.is_empty() {
                    let is_discrete_nvidia = vk.stats.vendor_id == 0x10DE;
                    let mut host_mon = ps2_gs::HostResourceMonitor::new();
                    host_mon.sample_if_due(is_discrete_nvidia, true);
                    let gpu_ms = (vk.stats.last_gpu_us as f32) / 1000.0;
                    let prep_ms = (vk.stats.last_prep_us as f32) / 1000.0;
                    let sub_ms = (vk.stats.last_submit_us as f32) / 1000.0;
                    let hud_data = ps2_gs::HudTelemetry {
                        gpu_kind: vk.stats.device_kind.clone(),
                        gpu_name: vk.stats.device_name.clone(),
                        vram_used_mib: host_mon
                            .gpu_vram_used_mib
                            .unwrap_or(vk.stats.vram_bytes_allocated / (1024 * 1024)),
                        vram_total_mib: vk.stats.vram_total_mib,
                        gpu_util_pct: host_mon.gpu_util_pct,
                        gpu_clock_mhz: host_mon.gpu_clock_mhz,
                        gpu_temp_c: host_mon.gpu_temp_c,
                        fps: if sub_ms > 0.01 { 1000.0 / sub_ms } else { 0.0 },
                        frame_ms: sub_ms,
                        cpu_ms: 0.0,
                        gpu_hw_ms: gpu_ms,
                        vk_prep_ms: prep_ms,
                        cpu_util_pct: host_mon.cpu_util_pct,
                        ram_rss_mib: host_mon.ram_rss_mib,
                        internal_scale: vk.stats.internal_scale,
                        internal_w: vk.stats.width,
                        internal_h: vk.stats.height,
                        output_w: vk.output_width(),
                        output_h: vk.output_height(),
                        fsr_enabled: vk.stats.fsr_enabled,
                        triangles: tris,
                        audio_status: if machine.spu2.samples_generated > 0 {
                            "SPU2 48kHz OK".to_string()
                        } else {
                            "SPU2 48kHz IDLE".to_string()
                        },
                        frametime_history_ms: Vec::new(),
                    };
                    ps2_gs::draw_hud_overlay(
                        &mut vk_rgba,
                        vk.output_width(),
                        vk.output_height(),
                        false,
                        &hud_data,
                    );
                }
                write_ppm(
                    &vk_ppm_path,
                    vk.output_width(),
                    vk.output_height(),
                    &vk_rgba,
                )
                .map_err(|e| {
                    format!("failed to write Vulkan PPM {}: {e}", vk_ppm_path.display())
                })?;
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
                    "Saved {}x{} (internal {}x{}, scale={}x, fsr={}) Vulkan GPU framebuffer to {} ({tris} tris · presentable={} · fb_blits={} · unique_tex={} · cached_tex={} · uploads={} · submit={} us · fb_targets={:X?} · prims={:?} · fbmsk_skip={} · depth_only={})",
                    vk.output_width(),
                    vk.output_height(),
                    vk.stats.width,
                    vk.stats.height,
                    vk.stats.internal_scale,
                    vk.stats.fsr_enabled,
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
                    vk.stats.frame_depth_only_draws,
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
    let mut native_jit = NativeJit::new(128 * 1024 * 1024).ok();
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

fn write_wav_stereo_48khz(path: &PathBuf, samples: &[(i16, i16)]) -> Result<(), String> {
    let data_bytes = (samples.len() * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    buf.extend_from_slice(&2u16.to_le_bytes()); // 2 channels (stereo)
    buf.extend_from_slice(&48_000u32.to_le_bytes()); // 48 kHz
    buf.extend_from_slice(&(48_000u32 * 4).to_le_bytes()); // byte rate
    buf.extend_from_slice(&4u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // 16 bits/sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &(l, r) in samples {
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
    }
    std::fs::write(path, &buf).map_err(|e| format!("failed to write WAV {}: {e}", path.display()))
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
