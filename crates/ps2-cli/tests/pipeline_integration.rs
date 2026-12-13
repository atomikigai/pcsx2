//! End-to-end integration tests verifying the full real PS2 hardware, JIT, GS,
//! BIOS ROMDIR, and reverse-engineering/decompilation pipelines.

#![forbid(unsafe_code)]

use ps2_core::{BiosInfo, Ps2Machine};
use ps2_gs::PrimKind;
use ps2_jit::{BlockCache, HostCpuCaps};
use ps2_re::AnalysisReport;

/// PS2 Studio stops the graphics workers to take a snapshot or pause a race.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn most_wanted_capture_keeps_race_timing() {
    let (Some(bios), Some(iso), Some(state)) = (
        std::env::var_os("PS2_BIOS_PAL"),
        std::env::var_os("PS2_NFSMW_ISO"),
        std::env::var_os("PS2_NFSMW_RACE_STATE"),
    ) else {
        eprintln!("Skipping Most Wanted capture regression. Local BIOS, ISO and race required.");
        return;
    };
    let open = |bytes: &[u8]| {
        let mut m = Ps2Machine::new();
        m.load_bios_file(&bios).unwrap();
        m.mount_iso_file(&iso).unwrap();
        m.load_state_bytes(bytes).unwrap();
        assert!(m.gs.most_wanted);
        m.gs.skip_main_fb_sw_raster = true;
        m.spu2.audio_stream_enabled = true;
        m.vu1.set_jit_executor(Some(Box::new(
            ps2_jit::Vu1NativeJit::new(4 * 1024 * 1024).unwrap(),
        )));
        m.attach_mtvu_mtgs(ps2_gs::VulkanGsRenderer::new(512, 444).unwrap())
            .unwrap();
        (m, ps2_jit::NativeJit::new(128 * 1024 * 1024).unwrap())
    };
    let state = std::fs::read(state).unwrap();
    let drive = |reload: bool| {
        let (mut m, mut jit) = open(&state);
        m.sio2.pad0.buttons = 0xffff;
        m.sio2.pad0.lx = 128;
        m.sio2.pad0.ry = 0;
        let mut pcm = Vec::new();
        let mut audio = Vec::new();
        let mut frames = Vec::new();
        for field in 0..48 {
            // Studio refills the two display buffers before presenting.
            // Compare the very first visible frame after a cold load.
            if field == 26 {
                m.gs.mtgs_request_next_vblank_readback();
            }
            let start = m.gs.stats.frames_presented;
            let mut ran = 0;
            while m.gs.stats.frames_presented == start {
                assert!(!m.ee.halted && ran < m.video_standard().frame_cycles() + 300_000);
                ran += jit.execute_budget(&mut m, 65_536).max(1) as u64;
            }
            m.spu2.drain_audio_stream(&mut pcm);
            audio.extend_from_slice(&pcm);
            m.gs.mtgs_pump_completions(&mut frames).unwrap();
            if reload && field == 23 {
                let pending = m.vif1.irq_pending;
                m.detach_mtvu_mtgs().unwrap();
                assert_eq!(
                    m.vif1.irq_pending, pending,
                    "VIF1 interrupt changed at pause"
                );
                (m, jit) = open(&m.save_state_bytes());
            }
        }
        frames.extend(m.detach_mtvu_mtgs().unwrap().1);
        let image = frames.into_iter().find_map(|f| f.rgba).unwrap();
        assert!(image.iter().any(|&v| v > 16 && v < 240));
        assert!(audio.iter().any(|&pair| pair != (0, 0)));
        (m.ee.pc, m.mem.ram().to_vec(), audio, image)
    };
    let (pc, ram, pcm, image) = drive(false);
    let (after_pc, after_ram, after_pcm, after_image) = drive(true);
    assert_eq!(image.len(), after_image.len());
    let error = image
        .iter()
        .zip(after_image)
        .map(|(&a, b)| u64::from(a.abs_diff(b)))
        .sum::<u64>();
    let mae = error as f64 / image.len() as f64;
    assert!(mae < 0.5, "visible frame changed after loading, MAE {mae}");
    assert_eq!(pc, after_pc);
    assert!(ram == after_ram, "capturing a state changed EE memory");
    assert_eq!(pcm.len(), after_pcm.len());
    for (i, samples) in pcm.iter().zip(&after_pcm).enumerate() {
        assert_eq!(samples.0, samples.1, "SPU2 sample {i} changed on reload");
    }
}

#[test]
fn full_pipeline_elf_ee_dmac_gif_gs_renders_animated_pixels() {
    let mut machine = Ps2Machine::new();
    machine
        .load_builtin_demo()
        .expect("built-in R5900 ELF must parse and load into EE RAM");

    // Run 3 real frames through EE R5900 -> DMAC GIF Path 3 -> GIFtag -> Software GS
    for _ in 0..3 {
        machine.run_frame();
    }

    assert!(
        machine.ee.insns_executed > 500,
        "EE must execute real instructions"
    );
    assert!(
        machine.syscall_log().iter().any(|s| s.name == "SetGsCrt"),
        "SetGsCrt HLE syscall must be recorded"
    );
    assert!(
        machine.syscall_log().iter().any(|s| s.name == "FlushCache"),
        "FlushCache HLE syscall must be recorded"
    );
    assert!(
        machine.dmac.total_transfers >= 3,
        "DMAC GIF Path 3 transfers must execute"
    );
    assert!(
        machine.gs.stats.draw_calls >= 9,
        "backdrop + triangle + bar must draw each frame"
    );
    assert!(
        machine
            .gs
            .captured_draw_calls()
            .iter()
            .any(|d| d.prim == PrimKind::Triangle && d.gouraud),
        "RE frame inspector must capture Gouraud triangle draw call"
    );

    // Scan out live framebuffer and verify non-black, multi-color rasterized pixels
    let mut rgba = Vec::new();
    machine.gs.scanout_rgba(&mut rgba);
    assert_eq!(rgba.len(), (320 * 224 * 4) as usize);

    // Corner pixel (2, 2) should match backdrop navy (#0D1321)
    let corner_idx = (2 * 320 + 2) * 4;
    assert_eq!(&rgba[corner_idx..corner_idx + 4], &[0x0D, 0x13, 0x21, 0xFF]);

    // Interior triangle pixel around (160, 150) should be distinctly colored (Gouraud blended)
    let tri_idx = (150 * 320 + 160) * 4;
    assert_ne!(
        &rgba[tri_idx..tri_idx + 3],
        &[0x0D, 0x13, 0x21],
        "Gouraud RGB triangle interior must differ from backdrop"
    );
}

#[test]
fn re_engine_discovers_functions_xrefs_and_decompiles_hw_registers() {
    let mut machine = Ps2Machine::new();
    machine.load_builtin_demo().expect("load demo");
    let elf = machine.loaded_elf.clone().expect("loaded elf");
    let report = AnalysisReport::analyze_elf(&elf, &machine.mem);

    let names: Vec<&str> = report.functions.iter().map(|f| f.name.as_str()).collect();
    assert!(names.contains(&"_start"));
    assert!(names.contains(&"init_gs"));
    assert!(names.contains(&"render_frame"));
    assert!(names.contains(&"submit_gif_dma"));
    assert!(names.contains(&"wait_vblank"));

    // Verify XREFs: `init_gs` must be called by `_start`
    let init_fn = report
        .functions
        .iter()
        .find(|f| f.name == "init_gs")
        .unwrap();
    assert!(
        !init_fn.callers.is_empty(),
        "XREF caller for init_gs must be populated"
    );

    // Verify C-like decompiler lifts hardware register names and EE syscalls
    let init_c = report
        .decompile_by_query("init_gs")
        .expect("decompile init_gs");
    assert!(
        init_c.contains("ee_syscall_SetGsCrt"),
        "decompiler must lift SetGsCrt:\n{init_c}"
    );
    assert!(
        init_c.contains("GS_DISPFB1"),
        "decompiler must name GS_DISPFB1:\n{init_c}"
    );

    let dma_c = report
        .decompile_by_query("submit_gif_dma")
        .expect("decompile submit_gif_dma");
    assert!(
        dma_c.contains("D2_CHCR_GIF"),
        "decompiler must name D2_CHCR_GIF:\n{dma_c}"
    );
}

#[test]
fn micro_ir_jit_matches_reference_interpreter_state() {
    let mut ref_machine = Ps2Machine::new();
    ref_machine.load_builtin_demo().expect("load demo");

    let mut jit_machine = Ps2Machine::new();
    jit_machine.load_builtin_demo().expect("load demo");
    let mut cache = BlockCache::new();

    // Run the JIT block cache through initial setup (`_start` -> `init_gs` -> `render_frame`)
    for _ in 0..8 {
        cache.execute_block(&mut jit_machine);
    }
    assert!(cache.stats.blocks_compiled >= 3);
    assert!(
        cache.stats.total_fused_consts > 0,
        "LUI+ORI pairs must be fused in Micro-IR"
    );

    // Step the reference interpreter until the exact same instruction count
    let target_insns = jit_machine.ee.insns_executed;
    while ref_machine.ee.insns_executed < target_insns {
        ref_machine.step();
    }

    assert_eq!(jit_machine.ee.pc, ref_machine.ee.pc, "PC must match 1:1");
    assert_eq!(
        jit_machine.ee.gpr, ref_machine.ee.gpr,
        "all 32 128-bit GPRs must match 1:1"
    );
    assert_eq!(
        jit_machine.gs.stats.draw_calls, ref_machine.gs.stats.draw_calls,
        "GS draw calls must match 1:1"
    );

    let caps = HostCpuCaps::detect();
    assert!(caps.logical_cores >= 1);
}

#[test]
fn bios_romdir_parser_decodes_synthetic_rom0_image() {
    // Construct a minimal synthetic 64 KiB ROM0 image containing RESET + ROMDIR + ROMVER
    let mut rom = vec![0u8; 64 * 1024];
    let romdir_off = 0x1000usize;
    let romver_bytes = b"0220AC20060210\0\0";

    // Entry 0: RESET (size = 0x1000)
    rom[romdir_off..romdir_off + 5].copy_from_slice(b"RESET");
    rom[romdir_off + 12..romdir_off + 16].copy_from_slice(&0x1000u32.to_le_bytes());

    // Entry 1: ROMDIR (size = 0x40)
    rom[romdir_off + 16..romdir_off + 22].copy_from_slice(b"ROMDIR");
    rom[romdir_off + 28..romdir_off + 32].copy_from_slice(&0x40u32.to_le_bytes());

    // Entry 2: ROMVER (size = 0x10, located at offset 0x1040)
    rom[romdir_off + 32..romdir_off + 38].copy_from_slice(b"ROMVER");
    rom[romdir_off + 44..romdir_off + 48].copy_from_slice(&0x10u32.to_le_bytes());

    rom[0x1040..0x1050].copy_from_slice(romver_bytes);

    let info = BiosInfo::parse(&rom).expect("synthetic ROMDIR must parse");
    assert_eq!(info.version_str, "02.20");
    assert_eq!(info.region, "USA (NTSC-U)");
    assert_eq!(info.build_date, "2006-02-10");
    assert_eq!(info.modules.len(), 3);
}

#[test]
fn dual_cpu_ee_iop_tlb_and_sif_dma_handshake_works_end_to_end() {
    use ps2_core::ee::cop0;

    let mut machine = Ps2Machine::new();
    machine.ee.reset_for_elf(0x0010_0000);
    // 1. Install a 4 KiB TLB mapping via COP0 registers + TLBWI:
    //    Virtual 0x4000_0000 -> Physical 0x0015_0000 (Valid=1, Dirty=1, Global=1)
    let entry_lo0 = ((0x0015_0000u32 >> 12) << 6) | 0x7; // PFN | D | V | G
    let entry_lo1 = ((0x0015_1000u32 >> 12) << 6) | 0x7;
    machine.ee.cop0[cop0::INDEX] = 0;
    machine.ee.cop0[cop0::PAGEMASK] = 0; // 4 KiB pages
    machine.ee.cop0[cop0::ENTRYHI] = 0x4000_0000;
    machine.ee.cop0[cop0::ENTRYLO0] = entry_lo0;
    machine.ee.cop0[cop0::ENTRYLO1] = entry_lo1;

    // Assemble tiny EE program at 0x0010_0000:
    //   TLBWI;
    //   write 0xCAFE_BABE to virtual 0x4000_0000 (must land in physical RAM 0x0015_0000);
    //   fire EE SIF1 DMA (1 qword from 0x0015_0000 to SIF1 FIFO);
    //   signal MSFLG = 0x1;
    //   wait loop until SMFLG bit 0 is set by IOP, then pull SIF0 DMA into 0x0016_0000 and BREAK.
    let ee_prog: [u32; 22] = [
        0x4200_0002, // tlbwi
        0x3C08_4000, // lui  $t0, 0x4000       ($t0 = 0x4000_0000 virtual!)
        0x3C09_CAFE, // lui  $t1, 0xCAFE
        0x3529_BABE, // ori  $t1, $t1, 0xBABE
        0xAD09_0000, // sw   $t1, 0($t0)       (store via TLB!)
        // Fire EE SIF1 DMA (0x1000_C400): MADR=0x0015_0000, QWC=1, CHCR=0x0101
        0x3C0A_1000, // lui  $t2, 0x1000
        0x354A_C400, // ori  $t2, $t2, 0xC400
        0x3C0B_0015, // lui  $t3, 0x0015
        0xAD4B_0010, // sw   $t3, 0x10($t2)    (D6_MADR)
        0x240C_0001, // addiu $t4, $zero, 1
        0xAD4C_0020, // sw   $t4, 0x20($t2)    (D6_QWC = 1)
        0x240D_0101, // addiu $t5, $zero, 0x101
        0xAD4D_0000, // sw   $t5, 0x00($t2)    (D6_CHCR.STR = 1 -> EE->IOP FIFO)
        // Set MSFLG bit 0 (0x1000_F220)
        0x3C0A_1000, // lui  $t2, 0x1000
        0x354A_F200, // ori  $t2, $t2, 0xF200
        0xAD4C_0020, // sw   $t4, 0x20($t2)    (MSFLG |= 1)
        // Poll SMFLG (0x1000_F230) bit 0
        0x8D4E_0030, // lw   $t6, 0x30($t2)    (loop pc = +0x40)
        0x31CE_0001, // andi $t6, $t6, 1
        0x11C0_FFFD, // beq  $t6, $zero, -3
        0x0000_0000, // nop
        // Pull SIF0 reply into 0x0016_0000 (done via DMAC SIF0) then BREAK
        0x0000_000D, // break
        0x0000_0000,
    ];
    for (i, &w) in ee_prog.iter().enumerate() {
        let off = 0x0010_0000 + i * 4;
        machine.mem.ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }

    // 2. Load real R3000A program into IOP RAM @ 0x0001_0000:
    //    Wait for MSFLG bit 0 (0x1D00_0020);
    //    Pull 4 words from SIF1 FIFO into IOP RAM 0x0002_0000 via IOP DMA ch10 (0x1F80_1530);
    //    Read word[0], add 1 (0xCAFE_BABF), store at IOP RAM 0x0003_0000;
    //    Push 4 words back to EE via IOP DMA ch9 SIF0 (0x1F80_1520);
    //    Set SMFLG bit 0 (0x1D00_0030) and BREAK!
    let iop_prog: [u32; 28] = [
        0x3C08_1D00, // lui  $t0, 0x1D00       (IOP SIF base)
        0x8D09_0020, // lw   $t1, 0x20($t0)    (MSFLG)
        0x3129_0001, // andi $t1, $t1, 1
        0x1120_FFFD, // beq  $t1, $zero, -3
        0x0000_0000, // nop
        // IOP DMA ch10 SIF1 (0x1F80_1530): MADR=0x20000, BCR=4, CHCR=0x0100_0000
        0x3C0A_1F80, // lui  $t2, 0x1F80
        0x354A_1530, // ori  $t2, $t2, 0x1530
        0x3C0B_0002, // lui  $t3, 0x0002
        0xAD4B_0000, // sw   $t3, 0($t2)       (MADR)
        0x240C_0004, // addiu $t4, $zero, 4
        0xAD4C_0004, // sw   $t4, 4($t2)       (BCR = 4 words)
        0x3C0D_0100, // lui  $t5, 0x0100       (CHCR start bit 24)
        0xAD4D_0008, // sw   $t5, 8($t2)       (trigger SIF1 -> IOP RAM)
        // Transform received payload: word[0] + 1 -> 0x0003_0000
        0x8D6E_0000, // lw   $t6, 0($t3)       ($t6 = 0xCAFE_BABE)
        0x25CE_0001, // addiu $t6, $t6, 1      ($t6 = 0xCAFE_BABF)
        0x3C0F_0003, // lui  $t7, 0x0003
        0xADEE_0000, // sw   $t6, 0($t7)
        // IOP DMA ch9 SIF0 (0x1F80_1520): push 4 words from 0x0003_0000 to EE
        0x3C0A_1F80, // lui  $t2, 0x1F80
        0x354A_1520, // ori  $t2, $t2, 0x1520
        0xAD4F_0000, // sw   $t7, 0($t2)       (MADR = 0x0003_0000)
        0xAD4C_0004, // sw   $t4, 4($t2)       (BCR = 4 words)
        0xAD4D_0008, // sw   $t5, 8($t2)       (trigger IOP RAM -> SIF0)
        // Signal SMFLG bit 0
        0x2410_0001, // addiu $s0, $zero, 1
        0xAD10_0030, // sw   $s0, 0x30($t0)    (SMFLG |= 1)
        0x0000_000D, // break
        0x0000_0000,
        0x0000_0000,
        0x0000_0000,
    ];
    machine
        .iop
        .load_program(&mut machine.mem, 0x0001_0000, &iop_prog);

    // 3. Run synchronized EE + IOP until EE breaks after receiving IOP's SMFLG handshake!
    let reason = machine.run_cycles(2000);
    assert_eq!(
        reason,
        ps2_core::StopReason::Halted,
        "EE must finish after IOP handshake"
    );
    // EE runs 8x faster than IOP, so EE halts 1 IOP cycle before IOP executes its trailing BREAK.
    machine.iop.step(
        &mut machine.mem,
        &mut machine.hw.sif,
        &mut machine.spu2,
        &mut machine.sio2,
        &mut machine.cdvd,
    );
    assert!(machine.iop.halted, "IOP must finish SIF0 reply and halt");
    assert!(
        machine.ee.tlb.hits >= 1,
        "EE TLB must have translated 0x4000_0000"
    );

    // Verify TLB write landed in physical RAM 0x0015_0000
    let phys_word = u32::from_le_bytes(
        machine.mem.ram()[0x0015_0000..0x0015_0004]
            .try_into()
            .unwrap(),
    );
    assert_eq!(phys_word, 0xCAFE_BABE);

    // Verify IOP received 0xCAFE_BABE via SIF1, transformed it to 0xCAFE_BABF, and queued SIF0!
    assert_eq!(machine.hw.sif.ee_to_iop_words, 4);
    assert_eq!(machine.hw.sif.iop_to_ee_words, 4);
    let reply_qw = machine.hw.sif.pop_sif0_qword().expect("SIF0 reply qword");
    assert_eq!(reply_qw as u32, 0xCAFE_BABF);
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn native_x86_64_dynarec_with_fastmem_and_sse2_mmi_matches_interpreter_bit_for_bit() {
    use ps2_jit::NativeJit;

    // 1. Differential test on the full built-in PS2 ELF (ALU, 64-bit shifts, fastmem SD/SW/LD/LW,
    //    MMIO GS writes, DMAC GIF Path 3 kick, and syscalls!)
    let mut ref_m = Ps2Machine::new();
    ref_m.load_builtin_demo().expect("load demo");

    let mut jit_m = Ps2Machine::new();
    jit_m.load_builtin_demo().expect("load demo");
    let mut native = NativeJit::new(4 * 1024 * 1024).expect("mmap W^X code cache");

    for _ in 0..10 {
        native.execute_block(&mut jit_m);
    }
    assert!(native.stats.blocks_compiled >= 3);
    assert!(native.stats.code_bytes_emitted > 200);
    assert!(
        native.stats.native_ops_emitted > 100,
        "must emit native x86_64 ops"
    );

    let target_insns = jit_m.ee.insns_executed;
    while ref_m.ee.insns_executed < target_insns {
        ref_m.step();
    }

    assert_eq!(
        jit_m.ee.pc, ref_m.ee.pc,
        "native x86_64 JIT PC must match interpreter"
    );
    assert_eq!(
        jit_m.ee.gpr, ref_m.ee.gpr,
        "all 32 128-bit GPRs must match bit-for-bit"
    );
    assert_eq!(
        jit_m.gs.stats.draw_calls, ref_m.gs.stats.draw_calls,
        "GS draw calls must match 1:1"
    );
    assert_eq!(
        &jit_m.mem.ram()[0x0012_0000..0x0012_0140],
        &ref_m.mem.ram()[0x0012_0000..0x0012_0140],
        "GIF packet buffer built via fastmem SD must match bit-for-bit"
    );

    // 2. Verify native SSE2 lowering for 128-bit EE `LQ`, `PADDW`, `PXOR`, `SQ`!
    let mut ref_simd = Ps2Machine::new();
    let mut jit_simd = Ps2Machine::new();
    let vec_a: u128 = 0x0001_0002_0003_0004_0005_0006_0007_0008;
    let vec_b: u128 = 0x1000_2000_3000_4000_5000_6000_7000_8000;
    for m in [&mut ref_simd, &mut jit_simd] {
        m.mem.ram_mut()[0x0020_0000..0x0020_0010].copy_from_slice(&vec_a.to_le_bytes());
        m.mem.ram_mut()[0x0020_0010..0x0020_0020].copy_from_slice(&vec_b.to_le_bytes());
        let simd_prog: [u32; 7] = [
            0x3C08_0020,                                               // lui $t0, 0x0020
            0x7909_0000, // lq  $t1, 0($t0)     (128-bit fastmem SSE2 load)
            0x790A_0010, // lq  $t2, 16($t0)
            (0x1C << 26) | (9 << 21) | (10 << 16) | (11 << 11) | 0x08, // paddw $t3, $t1, $t2
            (0x1C << 26) | (11 << 21) | (10 << 16) | (12 << 11) | (0x13 << 6) | 0x09, // pxor  $t4, $t3, $t2
            0x7D0C_0020, // sq  $t4, 32($t0)    (128-bit fastmem SSE2 store)
            0x0000_000D, // break
        ];
        for (i, &w) in simd_prog.iter().enumerate() {
            let off = 0x0010_0000 + i * 4;
            m.mem.ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        m.ee.reset_for_elf(0x0010_0000);
    }

    let mut native2 = NativeJit::new(256 * 1024).expect("code cache");
    native2.execute_block(&mut jit_simd);
    while !ref_simd.ee.halted {
        ref_simd.step();
    }

    assert!(jit_simd.ee.halted);
    assert_eq!(
        jit_simd.ee.gpr, ref_simd.ee.gpr,
        "128-bit SSE2 MMI registers must match 1:1"
    );
    assert_eq!(
        &jit_simd.mem.ram()[0x0020_0020..0x0020_0030],
        &ref_simd.mem.ram()[0x0020_0020..0x0020_0030],
        "128-bit SQ output must match 1:1"
    );
}

#[test]
fn gs_vram_swizzle_psmct32_and_psmct16_roundtrip_and_vulkan_gpu_frame_submit() {
    use ps2_gs::{
        VulkanGsRenderer, addr_psmct16, addr_psmct32, probe_vulkan, swizzle_psmct16,
        swizzle_psmct32, unswizzle_psmct16, unswizzle_psmct32,
    };

    // 1. Verify PSMCT32 swizzle is bijective across a full 128x64 (2x2 pages) region
    let mut vram = vec![0u8; 4 * 1024 * 1024];
    let (w32, h32) = (128u32, 64u32);
    let mut src32 = vec![0u8; (w32 * h32 * 4) as usize];
    for y in 0..h32 {
        for x in 0..w32 {
            let idx = ((y * w32 + x) * 4) as usize;
            src32[idx..idx + 4].copy_from_slice(&[x as u8, y as u8, (x ^ y) as u8, 0xFF]);
        }
    }
    assert_ne!(
        addr_psmct32(0, 2, 1, 0),
        4 * 2,
        "swizzle must follow GS block/column layout"
    );
    swizzle_psmct32(&mut vram, 0, 2, w32, h32, &src32);
    let mut dst32 = vec![0u8; src32.len()];
    unswizzle_psmct32(&vram, 0, 2, w32, h32, &mut dst32);
    assert_eq!(
        dst32, src32,
        "PSMCT32 swizzle/unswizzle must round-trip losslessly"
    );

    // 2. Verify PSMCT16 swizzle round-trip across a full 128x128 (2x2 pages) region
    vram.fill(0);
    let (w16, h16) = (128u32, 128u32);
    let mut src16 = vec![0u16; (w16 * h16) as usize];
    for y in 0..h16 {
        for x in 0..w16 {
            src16[(y * w16 + x) as usize] = ((y as u16) << 8) | (x as u16);
        }
    }
    assert!(
        addr_psmct16(0, 2, 63, 63) < 8192,
        "pixel (63,63) must stay within page 0"
    );
    swizzle_psmct16(&mut vram, 0, 2, w16, h16, &src16);
    let mut dst16 = vec![0u16; src16.len()];
    unswizzle_psmct16(&vram, 0, 2, w16, h16, &mut dst16);
    assert_eq!(
        dst16, src16,
        "PSMCT16 swizzle/unswizzle must round-trip losslessly"
    );

    // 3. Submit a real rendered PS2 GS frame through native Vulkan (`ash`) VkImage and verify GPU readback!
    let vk_info = probe_vulkan();
    if vk_info.available {
        let mut machine = Ps2Machine::new();
        machine.load_builtin_demo().expect("load demo");
        machine.run_frame();
        let mut rgba = Vec::new();
        machine.gs.scanout_rgba(&mut rgba);

        let mut vk_gs = VulkanGsRenderer::new(machine.gs.fb_width, machine.gs.fb_height)
            .expect("VulkanGsRenderer must initialize on available Vulkan GPU");
        let mut gpu_readback = Vec::new();
        vk_gs
            .submit_frame(&rgba, Some(&mut gpu_readback))
            .expect("GPU VkImage upload + readback must succeed");

        assert_eq!(vk_gs.stats.frames_submitted, 1);
        assert_eq!(
            gpu_readback, rgba,
            "Device-local GPU VkImage readback must match GS framebuffer bit-for-bit"
        );

        // 4. Hardware GPU Graphics Pipeline (`gs_prim.vert/frag.spv` + D32_SFLOAT Z-buffer):
        //    Rasterize the exact same PS2 GS draw calls directly on the RTX 4060 GPU!
        let mut gpu_rendered = Vec::new();
        let tris = vk_gs
            .render_draw_calls(machine.gs.captured_draw_calls(), Some(&mut gpu_rendered))
            .expect("Vulkan hardware graphics pipeline must rasterize GS draw calls");
        assert!(
            tris >= 5,
            "backdrop (2 tris) + Gouraud triangle (1) + bar (2) = 5+ GPU tris"
        );
        assert_eq!(gpu_rendered.len(), rgba.len());

        // Verify GPU-rasterized backdrop corner (#0D1321) matches Software GS
        let corner = (2 * 320 + 2) * 4;
        assert_eq!(
            &gpu_rendered[corner..corner + 4],
            &[0x0D, 0x13, 0x21, 0xFF],
            "GPU-rendered backdrop pixel must match #0D1321"
        );
        // Verify GPU-rasterized Gouraud triangle interior (160, 150) closely matches Software GS
        let tri_px = (150 * 320 + 160) * 4;
        for ch in 0..3 {
            let diff = (gpu_rendered[tri_px + ch] as i32 - rgba[tri_px + ch] as i32).abs();
            assert!(
                diff <= 6,
                "GPU Gouraud channel {ch} diverged from Software GS: gpu={} sw={}",
                gpu_rendered[tri_px + ch],
                rgba[tri_px + ch]
            );
        }
    }
}

#[test]
fn vif1_vu1_vliw_3d_transform_xgkick_to_gs_and_iso9660_boot_work_end_to_end() {
    use ps2_core::{build_builtin_demo_elf, build_synthetic_ps2_iso};
    use ps2_gs::{GifFormat, GifTag, PrimKind};

    // 1. Test real ISO9660 disc boot: synthesize ISO -> SYSTEM.CNF -> extract SLUS_999.99 ELF -> run frame!
    let demo_elf = build_builtin_demo_elf();
    let iso_bytes = build_synthetic_ps2_iso("PCSX2RS_TEST_DISC", &demo_elf);
    let mut iso_machine = Ps2Machine::new();
    let (disc, boot_name) = iso_machine
        .load_iso_bytes(&iso_bytes)
        .expect("ISO9660 disc must parse and boot BOOT2 ELF");
    assert_eq!(disc.volume_id, "PCSX2RS_TEST_DISC");
    assert_eq!(boot_name, "SLUS_999.99");
    iso_machine.run_frame();
    assert!(
        iso_machine.gs.stats.draw_calls >= 3,
        "ISO-booted ELF must draw GS frames"
    );

    // 2. Test full PS2 3D Path 1 pipeline:
    //    EE VIF1 DMA -> MPG (upload VU1 VLIW microcode) -> UNPACK V4-32 (upload 4x4 matrix,
    //    3D vertex, and GIFtag packet into VU1 Data RAM) -> MSCAL (execute VU1 VLIW matrix
    //    transform + XGKICK) -> GS renders the VU1-transformed primitive!
    let mut m = Ps2Machine::new();

    // Build a VIF1 packet stream that wraps across the end of the EE scratchpad.
    let mut vif_words: Vec<u32> = Vec::new();

    // (a) UNPACK V4-32 (cmd=0x6C, num=10 qwords, dest=0) into VU1 Data RAM[0..10]:
    //   qw 0..3: 4x4 transform matrix (scales X,Y by 2.0 and translates by (100, 50, 0))
    //   qw 4:    input 3D vertex (10.0, 20.0, 5.0, 1.0) -> expected transformed = (120.0, 90.0, 5.0, 1.0)
    //   qw 5:    GIFtag(nloop=3, eop=true, PACKED, nreg=1, A+D) for a GS Sprite at qw 5..9
    //   qw 6:    PRIM = SPRITE (6)
    //   qw 7:    RGBAQ = bright cyan (#00E5FF)
    //   qw 8:    XYZ2 v0 = (20<<4, 20<<4)
    //   qw 9:    XYZ2 v1 = (120<<4, 90<<4)
    vif_words.push((0x6C << 24) | (10 << 16)); // UNPACK V4-32, 10 qwords @ VU1 addr 0

    let push_vec4 = |v: &mut Vec<u32>, f: [f32; 4]| {
        for lane in f {
            v.push(lane.to_bits());
        }
    };
    let push_qw = |v: &mut Vec<u32>, qw: u128| {
        let b = qw.to_le_bytes();
        for c in b.as_chunks::<4>().0 {
            v.push(u32::from_le_bytes(*c));
        }
    };
    // 4x4 column-major matrix
    push_vec4(&mut vif_words, [2.0, 0.0, 0.0, 0.0]); // col 0 (qw 0)
    push_vec4(&mut vif_words, [0.0, 2.0, 0.0, 0.0]); // col 1 (qw 1)
    push_vec4(&mut vif_words, [0.0, 0.0, 1.0, 0.0]); // col 2 (qw 2)
    push_vec4(&mut vif_words, [100.0, 50.0, 0.0, 1.0]); // col 3 translation (qw 3)
    push_vec4(&mut vif_words, [10.0, 20.0, 5.0, 1.0]); // input vertex (qw 4)

    let tag = GifTag {
        nloop: 4,
        eop: true,
        pre: false,
        prim: 0,
        format: GifFormat::Packed,
        nreg: 1,
        regs: 0xE,
    }
    .encode();
    push_qw(&mut vif_words, tag); // qw 5
    push_qw(&mut vif_words, 6u128); // qw 6: PRIM = SPRITE (reg 0x00)
    push_qw(&mut vif_words, 0x80FF_E500u128 | ((0x01u128) << 64)); // qw 7: RGBAQ
    let v0 = (20u128 * 16) | ((20u128 * 16) << 16);
    let v1 = (120u128 * 16) | ((90u128 * 16) << 16);
    push_qw(&mut vif_words, v0 | ((0x05u128) << 64)); // qw 8: XYZ2 v0
    push_qw(&mut vif_words, v1 | ((0x05u128) << 64)); // qw 9: XYZ2 v1

    // (b) MPG (cmd=0x4A, num=10 VLIW insns, addr=0): upload real VU1 microprogram!
    //   Loads matrix cols into vf1..vf4, vertex into vf5, computes:
    //     MULAx ACC, vf1, vf5.x
    //     MADDAy ACC, vf2, vf5.y
    //     MADDAz ACC, vf3, vf5.z
    //     MADDw vf6, vf4, vf5.w
    //   Stores transformed vf6 into VU1 Data RAM[10], sets vi1=5, and executes XGKICK vi1!
    let vu_nop_upper: u32 = 0x0000_02FF; // special2 NOP
    let vu_nop_lower: u32 = 0x8000_033C;
    let vu_lq = |ft: u32, imm: u32| -> u32 { (0xF << 21) | (ft << 16) | (imm & 0x7FF) };
    let vu_sq =
        |fs: u32, imm: u32| -> u32 { (0x01 << 25) | (0xF << 21) | (fs << 11) | (imm & 0x7FF) };
    let vu_mula_bc = |fs: u32, ft: u32, bc: u32| -> u32 {
        let sub = 0x18 + bc;
        (0xF << 21) | (ft << 16) | (fs << 11) | ((sub >> 2) << 6) | 0x3C | (sub & 3)
    };
    let vu_madda_bc = |fs: u32, ft: u32, bc: u32| -> u32 {
        let sub = 0x08 + bc;
        (0xF << 21) | (ft << 16) | (fs << 11) | ((sub >> 2) << 6) | 0x3C | (sub & 3)
    };
    let vu_madd_bc = |fd: u32, fs: u32, ft: u32, bc: u32| -> u32 {
        (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | (0x08 + bc)
    };
    let vu_iaddiu = |it: u32, imm: u32| -> u32 { (0x08 << 25) | (it << 16) | (imm & 0x7FF) };
    let vu_xgkick = |is: u32| -> u32 {
        let sub = 0x6Cu32;
        (0x40 << 25) | (is << 11) | ((sub >> 2) << 6) | 0x3C | (sub & 3)
    };

    let micro: [(u32, u32); 10] = [
        (vu_lq(1, 0), vu_nop_upper),
        (vu_lq(2, 1), vu_nop_upper),
        (vu_lq(3, 2), vu_nop_upper),
        (vu_lq(4, 3), vu_nop_upper),
        (vu_lq(5, 4), vu_nop_upper),
        (vu_iaddiu(1, 5), vu_mula_bc(1, 5, 0)), // vi1 = 5 | MULAx ACC, vf1, vf5.x
        (vu_nop_lower, vu_madda_bc(2, 5, 1)),   // MADDAy ACC, vf2, vf5.y
        (vu_nop_lower, vu_madda_bc(3, 5, 2)),   // MADDAz ACC, vf3, vf5.z
        (vu_xgkick(1), vu_madd_bc(6, 4, 5, 3) | (1 << 30)), // XGKICK vi1 | MADDw[E] vf6, vf4, vf5.w
        (vu_sq(6, 10), vu_nop_upper),           // delay slot: SQ vf6, 10(vi0)
    ];

    vif_words.push((0x4A << 24) | ((micro.len() as u32) << 16)); // MPG @ 0
    for (lo, hi) in micro {
        vif_words.push(lo);
        vif_words.push(hi);
    }

    // (c) MSCAL 0 (cmd=0x14, imm=0): launch VU1 microprogram!
    vif_words.push(0x14 << 24);
    while !vif_words.len().is_multiple_of(4) {
        vif_words.push(0); // pad to 128-bit qword boundary with VIF NOPs
    }

    // After the last qword of the scratchpad, DMA wraps and can stream the rest in one burst.
    let scratchpad = m.mem.scratchpad_mut();
    let base = scratchpad.len() - 16;
    for (i, &word) in vif_words.iter().enumerate() {
        let offset = (base + i * 4) % scratchpad.len();
        scratchpad[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
    let qwc = (vif_words.len() / 4) as u32;
    let ee_kick: [u32; 10] = [
        0x3C08_1000,       // lui $t0, 0x1000
        0x3508_9000,       // ori $t0, $t0, 0x9000 (D1_CHCR_VIF1)
        0x3C09_8000,       // lui $t1, 0x8000
        0x3529_3FF0,       // ori $t1, $t1, 0x3ff0 (scratchpad DMA source)
        0xAD09_0010,       // sw  $t1, 0x10($t0)
        0x240A_0000 | qwc, // addiu $t2, $zero, qwc
        0xAD0A_0020,       // sw  $t2, 0x20($t0)
        0x240B_0101,       // addiu $t3, $zero, 0x0101 (DIR=1, STR=1)
        0xAD0B_0000,       // sw  $t3, 0x00($t0)   (fire VIF1 DMA!)
        0x0000_000D,       // break
    ];
    for (i, &w) in ee_kick.iter().enumerate() {
        let off = 0x0010_0000 + i * 4;
        m.mem.ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    m.ee.reset_for_elf(0x0010_0000);
    m.run_cycles(64);

    assert!(m.ee.halted);
    assert_eq!(
        m.vif1.mscal_launches, 1,
        "VIF1 must have launched VU1 via MSCAL"
    );
    assert_eq!(
        m.vu1.xgkick_count, 1,
        "VU1 must have kicked Path 1 GIF packet via XGKICK"
    );
    // Verify 4x4 matrix * (10, 20, 5, 1) == (120, 90, 5, 1) stored at VU1 Data RAM[10]!
    let transformed = m.vu1.read_data_vec4(10);
    assert_eq!(transformed, [120.0, 90.0, 5.0, 1.0]);
    // Verify GS rasterized the XGKICK sprite directly into VRAM!
    assert_eq!(m.gs.stats.draw_calls, 1);
    assert_eq!(m.gs.captured_draw_calls()[0].prim, PrimKind::Sprite);
    assert_eq!(m.gs.captured_draw_calls()[0].pixels_written, 100 * 70);

    // Cross the VU1 memory boundary with a Path 3 tag already waiting for its payload.
    let start = (m.vu1.data_mem().len() / 16 - 2) as u16;
    for i in 0..5 {
        let qword = m.vu1.read_data_qword(5 + i);
        m.vu1.write_data_qword(start + i, qword);
    }
    let path3 = GifTag {
        nloop: 1,
        ..GifTag::decode(tag)
    };
    assert!(!m.gs.push_gif_qword_is_eop(path3.encode()));
    m.vu1.execute_xgkick_pub(start, &mut m.gs);
    assert_eq!(m.gs.captured_draw_calls()[1].prim, PrimKind::Sprite);
    assert_eq!(m.gs.captured_draw_calls()[1].pixels_written, 100 * 70);
    assert!(m.gs.push_gif_qword_is_eop(0x0f_u128 << 64)); // NOP
}

#[test]
fn spu2_adpcm_decode_mix_and_sio2_dualshock2_spi_poll_via_iop() {
    use ps2_core::{encode_adpcm_block, pad_button};

    let mut m = Ps2Machine::new();

    // 1. Encode a real 28-sample triangle wave into a 16-byte Sony ADPCM block (looping)
    //    and load it into SPU2 Sound RAM @ 0x2000.
    let mut wave = [0i16; 28];
    for (i, sample) in wave.iter_mut().enumerate() {
        *sample = ((i as i16 - 14) * 1400).clamp(-20_000, 20_000);
    }
    let adpcm = encode_adpcm_block(&wave, 0x07); // LOOP_START | LOOP_REPEAT | LOOP_END
    m.spu2.ram_mut()[0x2000..0x2010].copy_from_slice(&adpcm);

    // Press CROSS + START on DualShock 2 port 0!
    m.sio2.pad0.set_button(pad_button::CROSS, true);
    m.sio2.pad0.set_button(pad_button::START, true);

    // 2. Run a real IOP R3000A program that:
    //    - Sets SPU2 Core 0 Voice 0 start addr = 0x2000 (0x1000 halfwords), pitch = 0x1000, keys on KON0
    //    - Sends a real 9-byte DualShock 2 `0x42` Read Data SPI packet through SIO2 (0x1F80_8200)
    //    - Reads back the 9-byte DualShock 2 reply from SIO2 FIFO_OUT into IOP RAM 0x0004_0000!
    let iop_prog: [u32; 36] = [
        // SPU2 Core 0 base = 0x1F90_0000
        0x3C08_1F90, // lui  $t0, 0x1F90
        0x2409_1000, // addiu $t1, $zero, 0x1000  (pitch = 1.0x = 48 kHz; also start_addr_lo = 0x1000 halfwords = 0x2000 B)
        0xA509_0004, // sh   $t1, 0x0004($t0)     (V0 pitch)
        0xA500_01C0, // sh   $zero, 0x01C0($t0)   (V0 SSAH = 0)
        0xA509_01C2, // sh   $t1, 0x01C2($t0)     (V0 SSAL = 0x1000 -> byte 0x2000)
        0x240A_0001, // addiu $t2, $zero, 1
        0xA50A_01A0, // sh   $t2, 0x01A0($t0)     (KON0 bit 0 -> key on voice 0!)
        // SIO2 base = 0x1F80_8200
        0x3C0B_1F80, // lui  $t3, 0x1F80
        0x356B_8200, // ori  $t3, $t3, 0x8200
        // SEND3[0] = port 0, len = 9 bytes -> (9 << 8) = 0x0900
        0x240C_0900, // addiu $t4, $zero, 0x0900
        0xAD6C_0000, // sw   $t4, 0x00($t3)       (SEND3[0])
        0xAD60_0004, // sw   $zero, 0x04($t3)     (SEND3[1] = 0 terminator)
        // Push 9-byte DualShock 2 poll packet: [0x01, 0x42, 0, 0, 0, 0, 0, 0, 0]
        0x240D_0001, // addiu $t5, $zero, 0x01
        0xA16D_0060, // sb   $t5, 0x60($t3)       (FIFO_IN = 0x01)
        0x240D_0042, // addiu $t5, $zero, 0x42
        0xA16D_0060, // sb   $t5, 0x60($t3)       (FIFO_IN = 0x42 Read Data)
        0xA160_0060, // sb   $zero, 0x60($t3)
        0xA160_0060, // sb   $zero, 0x60($t3)
        0xA160_0060, // sb   $zero, 0x60($t3)
        0xA160_0060, // sb   $zero, 0x60($t3)
        0xA160_0060, // sb   $zero, 0x60($t3)
        0xA160_0060, // sb   $zero, 0x60($t3)
        0xA160_0060, // sb   $zero, 0x60($t3)
        // Start SIO2 transfer (CTRL = 1)
        0xAD6A_0068, // sw   $t2, 0x68($t3)
        // Read 5 reply bytes into IOP RAM 0x0004_0000
        0x3C0E_0004, // lui  $t6, 0x0004
        0x916F_0064, // lbu  $t7, 0x64($t3)       (byte 0: 0xFF)
        0xA1CF_0000, // sb   $t7, 0($t6)
        0x916F_0064, // lbu  $t7, 0x64($t3)       (byte 1: 0x73 analog ID)
        0xA1CF_0001, // sb   $t7, 1($t6)
        0x916F_0064, // lbu  $t7, 0x64($t3)       (byte 2: 0x5A ACK)
        0xA1CF_0002, // sb   $t7, 2($t6)
        0x916F_0064, // lbu  $t7, 0x64($t3)       (byte 3: buttons lo)
        0xA1CF_0003, // sb   $t7, 3($t6)
        0x916F_0064, // lbu  $t7, 0x64($t3)       (byte 4: buttons hi)
        0xA1CF_0004, // sb   $t7, 4($t6)
        0x0000_000D, // break
    ];
    m.iop.load_program(&mut m.mem, 0x0001_0000, &iop_prog);
    while !m.iop.halted {
        m.iop.step(
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
    }

    // Verify SPU2 Voice 0 keyed on and produces non-silent stereo 48 kHz PCM audio!
    assert_eq!(m.spu2.active_voice_count(), 1);
    let pcm = m.spu2.mix_samples(64);
    assert_eq!(pcm.len(), 64);
    assert!(
        m.spu2.last_peak_level > 1000,
        "SPU2 must output real ADPCM audio"
    );

    // Verify DualShock 2 SPI reply captured by IOP matches analog ID + pressed buttons!
    let reply = &m.mem.iop_ram()[0x0004_0000..0x0004_0005];
    assert_eq!(reply[1], 0x73, "DualShock 2 Analog mode ID");
    assert_eq!(reply[2], 0x5A, "DualShock 2 ACK byte");
    let buttons = u16::from_le_bytes([reply[3], reply[4]]);
    assert_eq!(buttons, !(pad_button::CROSS | pad_button::START));
}

#[test]
fn dualshock_ports_survive_save_and_iop_dma_poll() {
    use ps2_core::pad_button;

    let mut m = Ps2Machine::new();
    m.sio2.pad0.set_button(pad_button::CROSS, true);
    m.sio2.pad0.lx = 29;
    let single = m.save_state_bytes();
    assert_eq!(&single[4..8], &2u32.to_le_bytes());
    let second = m.sio2.pad1.get_or_insert_default();
    second.set_button(pad_button::CIRCLE, true);
    second.lx = 224;
    let both = m.save_state_bytes();
    assert_eq!(&both[4..8], &3u32.to_le_bytes());

    // Two PADMAN polls, one per 32-byte DMA block. Keep DMA12 armed
    // before starting DMA11, as in the game's mixed-port transactions.
    for (state, connected) in [(&single, false), (&both, true), (&single, false)] {
        m.load_state_bytes(state).unwrap();
        assert_eq!(m.sio2.pad1.is_some(), connected);
        for addr in [0x10000, 0x10020] {
            m.mem.iop_ram_mut()[addr..addr + 2].copy_from_slice(&[0x01, 0x42]);
        }
        let poll = (9 << 8) | (9 << 18);
        let blocks = (2 << 16) | 8;
        for (addr, value) in [
            (0x1F80_8200, poll),
            (0x1F80_8204, poll | 1),
            (0x1F80_8208, 0),
            (0x1F80_1550, 0x10100),
            (0x1F80_1554, blocks),
            (0x1F80_1558, 0x4100_0200),
            (0x1F80_1540, 0x10000),
            (0x1F80_1544, blocks),
            (0x1F80_1548, 0x4100_0201),
            (0x1F80_8268, 0x03BD),
        ] {
            m.iop.write32(
                addr,
                value,
                &mut m.mem,
                &mut m.hw.sif,
                &mut m.spu2,
                &mut m.sio2,
                &mut m.cdvd,
            );
        }
        let first = &m.mem.iop_ram()[0x10100..0x10109];
        let other = &m.mem.iop_ram()[0x10120..0x10129];
        assert_eq!(m.sio2.recv1, if connected { 0x1200 } else { 0x1100 });
        assert_eq!(&first[1..5], &[0x73, 0x5a, 0xff, 0xbf]);
        assert_eq!(first[7], 29);
        if connected {
            assert_eq!(&other[1..5], &[0x73, 0x5a, 0xff, 0xdf]);
            assert_eq!(other[7], 224);
        } else {
            assert_eq!(other, &[0xff; 9]);
        }
    }
}

#[test]
fn vulkan_smooths_magnified_triangles_without_changing_sprites() {
    use ps2_gs::{
        GsState, UpscaleConfig, VulkanGsRenderer, probe_vulkan, software::reg as gs_reg,
        swizzle::addr_psmct32_blk,
    };

    if !probe_vulkan().available {
        return;
    }

    let mut gs = GsState::new();
    const TBP: usize = 2048;
    for y in 0..8 {
        for x in 0..8 {
            let offset = addr_psmct32_blk(TBP, 1, x, y);
            let gray = if x < 4 { 32 } else { 224 };
            gs.vram_mut()[offset..offset + 4].copy_from_slice(&[gray, gray, gray, 128]);
        }
    }
    let tex0 = TBP as u64 | (1 << 14) | (3 << 26) | (3 << 30) | (1 << 35);
    gs.write_internal_reg(gs_reg::TEX0_1, tex0);
    gs.write_internal_reg(gs_reg::CLAMP_1, 5);
    gs.write_internal_reg(gs_reg::RGBAQ, 0x8080_8080);
    let mut draw = |prim: u64, corners: &[(u64, u64, u64, u64)]| {
        gs.write_internal_reg(gs_reg::PRIM, prim | (1 << 4) | (1 << 8));
        for &(x, y, u, v) in corners {
            gs.write_internal_reg(gs_reg::UV, (u << 4) | (v << 20));
            gs.write_internal_reg(gs_reg::XYZ2, (x << 4) | (y << 20));
        }
    };
    draw(3, &[(16, 16, 0, 0), (144, 16, 8, 0), (16, 144, 0, 8)]);
    draw(6, &[(160, 16, 0, 0), (288, 144, 8, 8)]);
    draw(3, &[(16, 166, 0, 0), (19, 166, 7, 0), (16, 169, 0, 8)]);

    let mut vk = VulkanGsRenderer::new(320, 224).expect("Vulkan GS");
    let mut render = |scale, smooth_3d_textures| {
        vk.set_upscale_config(UpscaleConfig {
            internal_scale: scale,
            smooth_3d_textures,
            ..UpscaleConfig::default()
        });
        let mut rgba = Vec::new();
        vk.render_scene(&gs, Some(&mut rgba))
            .expect("textured GS frame");
        assert_eq!(vk.output_width(), 320 * scale);
        rgba
    };
    assert_eq!(render(1, false), render(1, true));
    let nearest = render(2, false);
    let smooth = render(2, true);
    let pixel = |x: usize, y: usize| (y * 640 + x) * 4;
    let triangle = pixel(159, 64);
    assert_eq!(nearest[triangle], 32);
    assert!((64..192).contains(&smooth[triangle]));
    let sprite = pixel(447, 64);
    assert_eq!(nearest[sprite], 32);
    assert_eq!(nearest[sprite], smooth[sprite]);
    // At 2x the integer sample at x=35 maps to u=3.5, before the edge at u=4.
    assert_eq!(nearest[pixel(35, 333)], 32);
    let minified_triangle = pixel(36, 333);
    assert_eq!(nearest[minified_triangle], 224);
    assert_eq!(nearest[minified_triangle], smooth[minified_triangle]);
}

#[test]
fn vulkan_textured_psmt8_clut_and_alpha_blending_renders_on_rtx_gpu() {
    use ps2_gs::{GsState, VulkanGsRenderer, probe_vulkan, software::reg as gs_reg};

    if !probe_vulkan().available {
        return;
    }

    let mut gs = GsState::new();
    // 1. Place texture & CLUT in GS VRAM above the 320x224 framebuffer (0x00000..0x46000):
    //    TBP0 = 2048 (0x80000) and CBP = 2112 (0x84000), matching real PS2 VRAM layout!
    //    palette[1] = bright emerald (#10E880, alpha 0xFF)
    let tbp0 = 2048u64;
    let cbp = 2112u64;
    let clut1 = ps2_gs::swizzle::addr_clut32_csm1(cbp as usize, 1, false);
    gs.vram_mut()[clut1..clut1 + 4].copy_from_slice(&[0x10, 0xE8, 0x80, 0xFF]);
    // Fill 8x8 swizzled PSMT8 texels (TBW=1) with palette index 1
    for y in 0..8 {
        for x in 0..8 {
            let off = ps2_gs::swizzle::addr_psmt8_blk(tbp0 as usize, 1, x, y);
            gs.vram_mut()[off] = 1;
        }
    }

    // 2. Program TEX0_1: TBP0=2048, TBW=1, PSM=0x13 (PSMT8), TW=3 (8px), TH=3 (8px), CBP=2112
    let tex0 = tbp0 | (1u64 << 14) | (0x13u64 << 20) | (3u64 << 26) | (3u64 << 30) | (cbp << 37);
    gs.write_internal_reg(gs_reg::TEX0_1, tex0);

    // Draw 1: Solid dark blue backdrop (320x224)
    gs.write_internal_reg(gs_reg::PRIM, 6); // SPRITE
    gs.write_internal_reg(gs_reg::RGBAQ, 0x80C0_2010); // R=0x10, G=0x20, B=0xC0
    gs.write_internal_reg(gs_reg::XYZ2, 0);
    gs.write_internal_reg(gs_reg::XYZ2, (320 * 16) | ((224 * 16) << 16));

    // Draw 2: Textured PSMT8+CLUT sprite (40..140, 40..140) with PS2 neutral modulation (0x80 == 1.0)
    gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 4)); // SPRITE | TME
    gs.write_internal_reg(gs_reg::RGBAQ, 0x8080_8080);
    gs.write_internal_reg(gs_reg::UV, 0);
    gs.write_internal_reg(gs_reg::XYZ2, (40 * 16) | ((40 * 16) << 16));
    gs.write_internal_reg(gs_reg::UV, (8 * 16) | ((8 * 16) << 16));
    gs.write_internal_reg(gs_reg::XYZ2, (140 * 16) | ((140 * 16) << 16));

    // Draw 3: 50% alpha-blended red quad (180..260, 40..140) over blue backdrop (alpha = 0x40 -> 0.5)
    gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 6)); // SPRITE | ABE
    gs.write_internal_reg(gs_reg::RGBAQ, 0x4000_00FF); // R=255, G=0, B=0, A=0x40 (50%)
    gs.write_internal_reg(gs_reg::XYZ2, (180 * 16) | ((40 * 16) << 16));
    gs.write_internal_reg(gs_reg::XYZ2, (260 * 16) | ((140 * 16) << 16));

    // 3. Render on real Vulkan RTX 4060 GPU pipeline!
    let mut vk = VulkanGsRenderer::new(320, 224).expect("VulkanGsRenderer init");
    let mut gpu_rgba = Vec::new();
    let tris = vk
        .render_scene(&gs, Some(&mut gpu_rgba))
        .expect("Vulkan textured+blended render_scene");
    assert_eq!(tris, 6);
    assert!(
        vk.stats.texture_uploads >= 2,
        "must upload decoded PSMT8+CLUT texture to GPU"
    );

    // Verify textured sprite pixel (90, 90) sampled the CLUT emerald color (#10E880)
    let tex_px = (90 * 320 + 90) * 4;
    assert_eq!(&gpu_rgba[tex_px..tex_px + 3], &[0x10, 0xE8, 0x80]);

    // Verify 50% alpha-blended red over blue pixel (220, 90): R≈135, B≈96
    let blend_px = (90 * 320 + 220) * 4;
    assert!(
        gpu_rgba[blend_px] > 110 && gpu_rgba[blend_px + 2] > 70,
        "alpha blend must combine red + blue: got {:?}",
        &gpu_rgba[blend_px..blend_px + 4]
    );
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn vu_avx2_fma_cross_block_chaining_and_structured_decompiler_work() {
    use ps2_jit::{NativeJit, transform_vertices_fast, transform_vertices_scalar};

    // 1. VU AVX2+FMA 4x4 matrix * 4096 vertices must match scalar within f32 FMA tolerance
    let mat = [
        [1.5, 0.25, -0.5, 0.0],
        [-0.25, 2.0, 0.125, 0.0],
        [0.5, -0.125, 0.75, 0.0],
        [100.0, 50.0, 10.0, 1.0],
    ];
    let in_v: Vec<[f32; 4]> = (0..4096)
        .map(|i| [i as f32 * 0.1, -(i as f32) * 0.05, 2.0, 1.0])
        .collect();
    let mut out_scalar = vec![[0.0f32; 4]; 4096];
    let mut out_simd = vec![[0.0f32; 4]; 4096];
    transform_vertices_scalar(&mat, &in_v, &mut out_scalar);
    let _backend = transform_vertices_fast(&mat, &in_v, &mut out_simd);
    for (s, v) in out_scalar.iter().zip(out_simd.iter()) {
        for lane in 0..4 {
            assert!((s[lane] - v[lane]).abs() < 1e-3);
        }
    }

    // 2. Cross-Block Native x86_64 Chaining between two distinct blocks A (0x100000) <-> B (0x100040)!
    let mut ref_m = Ps2Machine::new();
    let mut jit_m = Ps2Machine::new();
    for m in [&mut ref_m, &mut jit_m] {
        // Block A @ 0x0010_0000: addiu $t0, $t0, 3; j 0x0010_0040; nop
        let blk_a: [u32; 3] = [0x2508_0003, 0x0804_0010, 0x0000_0000];
        // Block B @ 0x0010_0040: addiu $t0, $t0, 5; j 0x0010_0000; nop
        let blk_b: [u32; 3] = [0x2508_0005, 0x0804_0000, 0x0000_0000];
        for (i, &w) in blk_a.iter().enumerate() {
            m.mem.ram_mut()[0x0010_0000 + i * 4..0x0010_0004 + i * 4]
                .copy_from_slice(&w.to_le_bytes());
        }
        for (i, &w) in blk_b.iter().enumerate() {
            m.mem.ram_mut()[0x0010_0040 + i * 4..0x0010_0044 + i * 4]
                .copy_from_slice(&w.to_le_bytes());
        }
        m.ee.reset_for_elf(0x0010_0000);
    }

    let mut nj = NativeJit::new(256 * 1024).expect("code cache");
    nj.execute_budget(&mut jit_m, 600);
    assert!(
        nj.stats.cross_block_chains >= 1,
        "Block B must directly chain into already-compiled Block A in W^X code cache"
    );
    while ref_m.ee.insns_executed < jit_m.ee.insns_executed {
        ref_m.step();
    }
    assert_eq!(jit_m.ee.pc, ref_m.ee.pc);
    assert_eq!(
        jit_m.ee.gpr[8], ref_m.ee.gpr[8],
        "cross-block chained sum must match 1:1"
    );

    // 3. Verify structured `do { ... } while (...)` decompilation on `wait_vblank`!
    let mut demo = Ps2Machine::new();
    demo.load_builtin_demo().expect("load demo");
    let elf = demo.loaded_elf.clone().expect("elf");
    let report = AnalysisReport::analyze_elf(&elf, &demo.mem);
    let vblank_c = report
        .decompile_by_query("wait_vblank")
        .expect("decompile wait_vblank");
    assert!(
        vblank_c.contains("do {") && vblank_c.contains("} while (t0 == zero);"),
        "decompiler must reconstruct structured do/while loop:\n{vblank_c}"
    );
}

#[test]
fn gs_psmt4_psmct16_texture_cache_and_native_vu1_sse2_jit_parity() {
    use ps2_core::VuUnit;
    use ps2_gs::{GsState, VulkanGsRenderer, probe_vulkan, software::reg as gs_reg};
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    use ps2_jit::Vu1NativeJit;

    // 1. Test PSMT4 (4-bit 2-texels/byte + 16-entry CLUT) & FNV-1a GPU Texture Cache Hit!
    let mut gs = GsState::new();
    let tbp0 = 2048u64;
    let cbp = 2112u64;
    // CLUT[2] = gold (#F59E0B), CLUT[3] = violet (#A855F7) in CSM1 layout
    let c2 = ps2_gs::swizzle::addr_clut32_csm1(cbp as usize, 2, true);
    let c3 = ps2_gs::swizzle::addr_clut32_csm1(cbp as usize, 3, true);
    gs.vram_mut()[c2..c2 + 4].copy_from_slice(&[0xF5, 0x9E, 0x0B, 0xFF]);
    gs.vram_mut()[c3..c3 + 4].copy_from_slice(&[0xA8, 0x55, 0xF7, 0xFF]);
    // Pack even pixel = index 2, odd pixel = index 3 in swizzled PSMT4 layout
    for y in 0..8 {
        for x in 0..8 {
            let (off, hi) = ps2_gs::swizzle::addr_psmt4_blk(tbp0 as usize, 1, x, y);
            let idx = if (x & 1) == 0 { 2u8 } else { 3u8 };
            if hi {
                gs.vram_mut()[off] = (gs.vram_mut()[off] & 0x0F) | (idx << 4);
            } else {
                gs.vram_mut()[off] = (gs.vram_mut()[off] & 0xF0) | idx;
            }
        }
    }
    let tex0 = tbp0 | (1u64 << 14) | (0x14u64 << 20) | (3u64 << 26) | (3u64 << 30) | (cbp << 37);
    gs.write_internal_reg(gs_reg::TEX0_1, tex0);
    let decoded = gs.decode_texture_rgba(&gs.tex0_1);
    assert_eq!(
        &decoded[0..4],
        &[0xF5, 0x9E, 0x0B, 0xFF],
        "even PSMT4 texel must decode CLUT[2]"
    );
    assert_eq!(
        &decoded[4..8],
        &[0xA8, 0x55, 0xF7, 0xFF],
        "odd PSMT4 texel must decode CLUT[3]"
    );

    if probe_vulkan().available {
        gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 4)); // SPRITE | TME
        gs.write_internal_reg(gs_reg::RGBAQ, 0x80FF_FFFF);
        gs.write_internal_reg(gs_reg::UV, 0);
        gs.write_internal_reg(gs_reg::XYZ2, 0);
        gs.write_internal_reg(gs_reg::UV, (8 * 16) | ((8 * 16) << 16));
        gs.write_internal_reg(gs_reg::XYZ2, (64 * 16) | ((64 * 16) << 16));

        let mut vk = VulkanGsRenderer::new(320, 224).expect("Vulkan init");
        vk.render_scene(&gs, None).expect("first textured frame");
        let uploads_after_1 = vk.stats.texture_uploads;
        vk.render_scene(&gs, None).expect("second textured frame");
        assert_eq!(
            vk.stats.texture_uploads, uploads_after_1,
            "second identical frame must hit FNV-1a GPU texture cache without re-uploading"
        );
        assert_eq!(vk.stats.texture_cache_hits, 1);
    }

    // 2. Test Native x86_64/SSE2 VU1 Microcode JIT 1:1 parity vs VU1 interpreter on 4x4 matrix transform!
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let mut vu_ref = VuUnit::new_vu1();
        let mut vu_jit = VuUnit::new_vu1();

        let vu_nop_upper: u32 = 0x0000_02FF;
        let vu_nop_lower: u32 = 0x8000_033C;
        let vu_lq = |ft: u32, imm: u32| -> u32 { (0xF << 21) | (ft << 16) | (imm & 0x7FF) };
        let vu_sq =
            |fs: u32, imm: u32| -> u32 { (0x01 << 25) | (0xF << 21) | (fs << 11) | (imm & 0x7FF) };
        let vu_mula_bc = |fs: u32, ft: u32, bc: u32| -> u32 {
            let sub = 0x18 + bc;
            (0xF << 21) | (ft << 16) | (fs << 11) | ((sub >> 2) << 6) | 0x3C | (sub & 3)
        };
        let vu_madda_bc = |fs: u32, ft: u32, bc: u32| -> u32 {
            let sub = 0x08 + bc;
            (0xF << 21) | (ft << 16) | (fs << 11) | ((sub >> 2) << 6) | 0x3C | (sub & 3)
        };
        let vu_madd_bc = |fd: u32, fs: u32, ft: u32, bc: u32| -> u32 {
            (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | (0x08 + bc)
        };

        let micro: [(u32, u32); 10] = [
            (vu_lq(1, 0), vu_nop_upper),
            (vu_lq(2, 1), vu_nop_upper),
            (vu_lq(3, 2), vu_nop_upper),
            (vu_lq(4, 3), vu_nop_upper),
            (vu_lq(5, 4), vu_nop_upper),
            (vu_nop_lower, vu_mula_bc(1, 5, 0)),
            (vu_nop_lower, vu_madda_bc(2, 5, 1)),
            (vu_nop_lower, vu_madda_bc(3, 5, 2)),
            (vu_nop_lower, vu_madd_bc(6, 4, 5, 3) | (1 << 30)), // E-bit
            (vu_sq(6, 10), vu_nop_upper),                       // delay slot
        ];

        for vu in [&mut vu_ref, &mut vu_jit] {
            vu.write_data_vec4(0, [2.0, 0.0, 0.0, 0.0]);
            vu.write_data_vec4(1, [0.0, 3.0, 0.0, 0.0]);
            vu.write_data_vec4(2, [0.0, 0.0, 4.0, 0.0]);
            vu.write_data_vec4(3, [10.0, 20.0, 30.0, 1.0]);
            vu.write_data_vec4(4, [5.0, 6.0, 7.0, 1.0]);
            for (i, &(lo, hi)) in micro.iter().enumerate() {
                vu.code_mem_mut()[i * 8..i * 8 + 4].copy_from_slice(&lo.to_le_bytes());
                vu.code_mem_mut()[i * 8 + 4..i * 8 + 8].copy_from_slice(&hi.to_le_bytes());
            }
        }

        vu_ref.run_microprogram(0, None, 256);
        let mut vu_compiler = Vu1NativeJit::new(256 * 1024).expect("VU1 code cache");
        let ran = vu_compiler
            .run_native(&mut vu_jit, 0)
            .expect("VU1 native x86_64/SSE2 compilation must succeed");
        assert_eq!(ran, 10);
        assert_eq!(vu_jit.read_data_vec4(10), [20.0, 38.0, 58.0, 1.0]);
        assert_eq!(
            vu_jit.read_data_vec4(10),
            vu_ref.read_data_vec4(10),
            "Native VU1 SSE2 JIT output must match VU1 interpreter bit-for-bit"
        );
    }
}

#[test]
fn cdvd_ns_cmd_rtc_iop_timers_and_dma_ch3_sector_read_end_to_end() {
    use ps2_core::{CdvdDiscType, build_builtin_demo_elf, build_synthetic_ps2_iso, iop_irq};

    let demo_elf = build_builtin_demo_elf();
    let iso = build_synthetic_ps2_iso("PCSX2_RS_CDVD", &demo_elf);
    let mut m = Ps2Machine::new();
    m.load_iso_bytes(&iso)
        .expect("mount synthetic ISO into CDVD");
    assert_eq!(m.cdvd.disc_type, CdvdDiscType::Ps2Cd);

    // Install a real IOP hardware IRQ handler at 0x8000_0080 (physical IOP RAM 0x0080):
    //   lui   $k0, 0x1F80
    //   sw    $zero, 0x1070($k0)    # clear I_STAT
    //   lw    $k1, 0x0200($zero)    # load IRQ counter at 0x0200
    //   addiu $k1, $k1, 1
    //   sw    $k1, 0x0200($zero)    # store incremented IRQ counter
    //   mfc0  $k0, $14              # EPC
    //   jr    $k0
    //   rfe                         # restore SR IEc/KUc in delay slot
    let irq_handler: [u32; 8] = [
        0x3C1A_1F80, // lui $k0, 0x1F80
        0xAF40_1070, // sw $zero, 0x1070($k0)
        0x8C1B_0200, // lw $k1, 0x0200($zero)
        0x277B_0001, // addiu $k1, $k1, 1
        0xAC1B_0200, // sw $k1, 0x0200($zero)
        0x401A_7000, // mfc0 $k0, $14 (EPC)
        0x0340_0008, // jr $k0
        0x4200_0010, // rfe
    ];
    for (i, &w) in irq_handler.iter().enumerate() {
        let off = 0x80 + i * 4;
        m.mem.iop_ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }

    // IOP program at 0x0001_0000:
    //  1) Query CDVD S-cmd 0x08 (ReadClock RTC) at 0x1F40_2016 and store 8 BCD bytes at 0x0001_8000
    //  2) Issue CDVD N-cmd 0x06 (ReadCD, LBA=19 SYSTEM.CNF, count=1) at 0x1F40_2005/0x1F40_2004
    //  3) Trigger IOP DMA ch3 (CDVD @ 0x1F80_10B0..10B8) into IOP RAM 0x0002_0000
    //  4) Enable IOP INTC (I_MASK = TIMER3, I_CTRL = 1, COP0 SR = 0x0401 BEV=0)
    //     and arm 32-bit IOP Timer T3 (0x1F80_1480..1488, TARGET=12, MODE=0x0018 IRQ+Reset)
    //  5) Spin until IRQ handler increments 0x0200 >= 1, then BREAK!
    let iop_prog: [u32; 38] = [
        // $s0 = 0x1F40_2000 (CDVD MMIO), $s1 = 0x1F80_0000 (IOP IO)
        0x3C10_1F40, // lui $s0, 0x1F40
        0x3610_2000, // ori $s0, $s0, 0x2000
        0x3C11_1F80, // lui $s1, 0x1F80
        // 1. S-cmd 0x08 (ReadClock) -> 8 bytes stored to 0x0001_8000
        0x2408_0008, // addiu $t0, $zero, 0x08
        0xA208_0016, // sb $t0, 0x16($s0)  (S_CMD = ReadClock)
        0x3C09_0001, // lui $t1, 0x0001
        0x3529_8000, // ori $t1, $t1, 0x8000
        0x240A_0008, // addiu $t2, $zero, 8
        // loop_rtc:
        0x920B_0018, // lbu $t3, 0x18($s0) (S_RESULT)
        0xA12B_0000, // sb $t3, 0($t1)
        0x2529_0001, // addiu $t1, $t1, 1
        0x254A_FFFF, // addiu $t2, $t2, -1
        0x1540_FFFB, // bne $t2, $zero, loop_rtc
        0x0000_0000, // nop
        // 2. N-cmd 0x06 (ReadCD: LBA=19 LE [19,0,0,0], count=1 LE [1,0,0,0])
        0x2408_0013, // addiu $t0, $zero, 19 (LBA 19 = SYSTEM.CNF)
        0xA208_0005, // sb $t0, 0x05($s0)
        0xA200_0005, // sb $zero, 0x05($s0)
        0xA200_0005, // sb $zero, 0x05($s0)
        0xA200_0005, // sb $zero, 0x05($s0)
        0x2408_0001, // addiu $t0, $zero, 1 (1 sector)
        0xA208_0005, // sb $t0, 0x05($s0)
        0xA200_0005, // sb $zero, 0x05($s0)
        0xA200_0005, // sb $zero, 0x05($s0)
        0xA200_0005, // sb $zero, 0x05($s0)
        0x2408_0006, // addiu $t0, $zero, 0x06 (ReadCD)
        0xA208_0004, // sb $t0, 0x04($s0)
        // 3. IOP DMA ch3 (CDVD) -> IOP RAM 0x0002_0000 (512 words = 2048 bytes)
        0x3C08_0002, // lui $t0, 0x0002
        0xAE28_10B0, // sw $t0, 0x10B0($s1) (MADR)
        0x3408_0200, // ori $t0, $zero, 512 (BCR: bs=512, ba=1)
        0xAE28_10B4, // sw $t0, 0x10B4($s1)
        0x3C08_0100, // lui $t0, 0x0100 (CHCR.START = bit 24)
        0xAE28_10B8, // sw $t0, 0x10B8($s1)
        // 4. Arm IOP Timer T3 (target=12, mode=0x0018) & enable TIMER3 IRQ
        0xAE20_1070, // sw $zero, 0x1070($s1) (clear pending CDVD/DMA I_STAT)
        0x3408_4000, // ori $t0, $zero, 0x4000 (TIMER3 mask)
        0xAE28_1074, // sw $t0, 0x1074($s1) (I_MASK)
        0x2408_0001, // addiu $t0, $zero, 1
        0xAE28_1078, // sw $t0, 0x1078($s1) (I_CTRL = 1)
        0x0000_0000, // placeholder replaced below
    ];
    let mut full_prog = iop_prog[..37].to_vec();
    full_prog.extend([
        0x2408_000C, // addiu $t0, $zero, 12
        0xAE28_1488, // sw $t0, 0x1488($s1) (T3_TARGET = 12)
        0x2408_0018, // addiu $t0, $zero, 0x0018 (IRQ on target + reset)
        0xAE28_1484, // sw $t0, 0x1484($s1) (T3_MODE)
        0x3408_0401, // ori $t0, $zero, 0x0401 (COP0 SR: IM2=1, IEc=1, BEV=0)
        0x4088_6000, // mtc0 $t0, $12 (SR)
        // wait_irq:
        0x8C08_0200, // lw $t0, 0x0200($zero)
        0x1100_FFFE, // beq $t0, $zero, wait_irq
        0x0000_0000, // nop
        0x0000_000D, // break
    ]);

    m.iop.load_program(&mut m.mem, 0x0001_0000, &full_prog);
    // Keep IRQ handler intact (load_program doesn't wipe 0x80)
    for (i, &w) in irq_handler.iter().enumerate() {
        let off = 0x80 + i * 4;
        m.mem.iop_ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }

    for _ in 0..400 {
        if m.iop.halted {
            break;
        }
        m.iop.step(
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
    }

    assert!(m.iop.halted, "IOP program must receive Timer3 IRQ and halt");
    assert!(
        m.iop.irqs_delivered >= 1,
        "IOP hardware IRQ must be delivered"
    );
    let irq_counter = u32::from_le_bytes(m.mem.iop_ram()[0x0200..0x0204].try_into().unwrap());
    assert!(
        irq_counter >= 1,
        "IOP IRQ handler at 0x8000_0080 must increment counter"
    );

    // Verify RTC BCD response at 0x0001_8000 ([0x00, sec, min, hour=0x12, 0x00, day=0x01, month=0x01, year=0x26])
    let rtc_out = &m.mem.iop_ram()[0x0001_8000..0x0001_8008];
    assert_eq!(rtc_out[0], 0x00);
    assert_eq!(rtc_out[3], 0x12);
    assert_eq!(rtc_out[7], 0x26);

    // Verify CDVD N-cmd + IOP DMA ch3 transferred real SYSTEM.CNF sector into IOP RAM 0x0002_0000!
    let dma_sector = &m.mem.iop_ram()[0x0002_0000..0x0002_0020];
    let text = String::from_utf8_lossy(dma_sector);
    assert!(
        text.starts_with("BOOT2 = cdrom0:"),
        "expected SYSTEM.CNF via CDVD DMA ch3, got: {text:?}"
    );
    assert_eq!(m.cdvd.sectors_read, 1);
    assert_eq!(m.cdvd.s_commands_exec, 1);
    assert_eq!(m.cdvd.n_commands_exec, 1);
    assert_eq!(iop_irq::TIMER3, 1 << 14);
}

#[test]
fn vulkan_bgra_dmabuf_zero_copy_export_and_live_ram_hot_patch_jit_invalidation() {
    use ps2_gs::{ColorTargetFormat, DRM_FORMAT_ARGB8888, GsState, VulkanGsRenderer};
    #[cfg(unix)]
    use std::os::fd::AsRawFd;

    // 1. Native zero-swizzle Vulkan BGRA8888 + Linux DMA-BUF zero-copy export on real GPU
    if let Ok(mut vk) = VulkanGsRenderer::new_bgra(320, 224) {
        assert_eq!(vk.color_format(), ColorTargetFormat::Bgra8888);
        assert!(vk.stats.native_bgra);

        #[cfg(unix)]
        if vk.stats.dmabuf_capable {
            let exported = vk
                .export_dmabuf()
                .expect("DMA-BUF zero-copy export must succeed on capable GPU");
            assert!(exported.fd.as_raw_fd() >= 0);
            assert_eq!(exported.width, 320);
            assert_eq!(exported.height, 224);
            assert_eq!(exported.stride, 320 * 4);
            assert_eq!(exported.drm_fourcc, DRM_FORMAT_ARGB8888);
            assert!(exported.size_bytes >= (320 * 224 * 4) as u64);
        }

        // Render a solid red triangle (R=255, G=0, B=0) and verify native BGRA layout [0, 0, 255, 255]
        let mut gs = GsState::new();
        gs.write_internal_reg(0x00, 0x0003); // PRIM = Triangle flat
        gs.write_internal_reg(0x01, 0x8000_00FF); // RGBAQ = R=255, G=0, B=0, A=0x80
        gs.write_internal_reg(0x05, ((40u64 << 4) << 16) | (40u64 << 4));
        gs.write_internal_reg(0x05, ((40u64 << 4) << 16) | (200u64 << 4));
        gs.write_internal_reg(0x05, ((180u64 << 4) << 16) | (120u64 << 4));

        let mut bgra = Vec::new();
        let tris = vk
            .render_scene(&gs, Some(&mut bgra))
            .expect("BGRA GPU render");
        assert_eq!(tris, 1);
        let center_off = (80 * 320 + 120) * 4;
        assert!(
            bgra[center_off + 2] >= 250 && bgra[center_off] <= 5 && bgra[center_off + 1] <= 5,
            "native BGRA8888 target must write R into byte[2] with 0 CPU swizzle, got {:?}",
            &bgra[center_off..center_off + 4]
        );
    }

    // 2. Live RAM instruction hot-patching + immediate Native x86_64 JIT cache invalidation + RE re-decompile
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        use ps2_jit::NativeJit;

        let mut m = Ps2Machine::new();
        let base = 0x0010_0000u32;
        // Original: ADDIU $v0, $zero, 1; BREAK
        assert!(m.mem.patch_u32(base, 0x2402_0001).is_some());
        assert!(m.mem.patch_u32(base + 4, 0x0000_000D).is_some());
        // Read-only BIOS address must refuse live patching
        assert!(m.mem.patch_u32(0x1FC0_0000, 0x0000_0000).is_none());

        let mut jit = NativeJit::new(256 * 1024).expect("NativeJit");
        m.ee.reset_for_elf(base);
        jit.execute_block(&mut m);
        assert_eq!(m.ee.gpr_u32(2), 1);

        // Live hot-patch instruction in RAM -> ADDIU $v0, $zero, 42 + invalidate JIT cache!
        let prev = m.mem.patch_u32(base, 0x2402_002A).expect("RAM writable");
        assert_eq!(prev, 0x2402_0001);
        jit.clear();

        m.ee.reset_for_elf(base);
        jit.execute_block(&mut m);
        assert_eq!(
            m.ee.gpr_u32(2),
            42,
            "recompiled native JIT block must execute live-patched opcode immediately"
        );

        // Verify live disassembler sees the patched immediate
        let insn = ps2_re::decode_insn(base, m.mem.fetch_u32(base));
        assert_eq!(insn.mnemonic, "addiu");
        assert!(insn.operands.contains("42"));
    }
}

#[test]
fn memory_card_sio2_protocol_erase_write_read_xor_irq_and_persistence() {
    use ps2_core::{MEMCARD_RAW_SIZE, MemoryCard, iop_irq};

    let mut m = Ps2Machine::new();
    let send_pkt = |m: &mut Ps2Machine, pkt: &[u8]| -> Vec<u8> {
        let len = pkt.len();
        m.sio2.write32(0x68, 0x0C); // reset FIFOs
        // Real PS2 MCMAN sets bit 1 (0x02 = SEND1/SEND2 memcard timing slot) on port 0.
        m.sio2.write32(0x00, 0x02 | ((len as u32) << 8));
        m.sio2.write32(0x04, 0);
        for &b in pkt {
            m.sio2.write8(0x60, b);
        }
        // Trigger SIO2 transfer via IOP MMIO bus so IOP IRQ line is exercised end-to-end!
        m.iop.i_stat = 0;
        m.iop.write32(
            0x1F80_8268,
            0x01,
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
        assert_ne!(
            m.iop.i_stat & iop_irq::SIO2,
            0,
            "SIO2 transfer must assert IOP SIO2 IRQ bit 17"
        );
        assert_eq!(m.sio2.recv1, 0x0000_1100, "MemCard port 0 must ACK");
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(m.sio2.read8(0x64));
        }
        out
    };

    // 1. Probe (0x11)
    let r_probe = send_pkt(&mut m, &[0x81, 0x11, 0x00, 0x00]);
    assert_eq!(r_probe[2], 0x2B);
    assert_eq!(r_probe[3], 0x55);

    // 2. Get Specs (0x26): 512 bytes/page, 16 pages/block, 16384 total pages = 8 MiB
    let r_specs = send_pkt(&mut m, &[0x81, 0x26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(r_specs[2], 0x2B);
    assert_eq!(u16::from_le_bytes([r_specs[3], r_specs[4]]), 512);
    assert_eq!(u16::from_le_bytes([r_specs[5], r_specs[6]]), 16);
    assert_eq!(
        u32::from_le_bytes([r_specs[7], r_specs[8], r_specs[9], r_specs[10]]),
        16_384
    );
    let specs_xor = r_specs[3..11].iter().fold(0u8, |a, &b| a ^ b);
    assert_eq!(r_specs[11], specs_xor);
    assert_eq!(r_specs[12], 0x55);

    // 3. Write Sector (0x22) -> Write Data (0x42) -> Commit (0x81) on page 42
    let page: u32 = 42;
    let pbytes = page.to_le_bytes();
    let pxor = pbytes.iter().fold(0u8, |a, &b| a ^ b);
    let r_wsec = send_pkt(
        &mut m,
        &[
            0x81, 0x22, pbytes[0], pbytes[1], pbytes[2], pbytes[3], pxor, 0, 0,
        ],
    );
    assert_eq!(r_wsec[r_wsec.len() - 2..], [0x2B, 0x55]);

    let payload = b"PS2-M7-SAVEDATA!";
    let dxor = payload.iter().fold(0u8, |a, &b| a ^ b);
    let mut wdata = vec![0x81, 0x42, payload.len() as u8];
    wdata.extend_from_slice(payload);
    wdata.push(dxor);
    wdata.extend_from_slice(&[0x00, 0x00]);
    let r_wdata = send_pkt(&mut m, &wdata);
    assert_eq!(r_wdata[0..4], [0x00, 0x00, 0x00, 0x2B]);
    assert_eq!(r_wdata[4 + payload.len()], dxor);
    assert_eq!(r_wdata[5 + payload.len()], 0x55);
    assert_eq!(m.sio2.memcard0.writes, 1);
    assert!(m.sio2.memcard0.dirty);

    // 3b. MagicGate Auth handshake (0xF3, 0xF0 Long+XOR / Long / Short, 0xF7)
    let r_f3 = send_pkt(&mut m, &[0x81, 0xF3, 0x00, 0x00, 0x00]);
    assert_eq!(r_f3, [0x00, 0x00, 0x00, 0x2B, 0x55]);
    let auth_payload = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let auth_xor = auth_payload.iter().fold(0u8, |a, &b| a ^ b);
    let mut f0_long = vec![0x81, 0xF0, 0x01];
    f0_long.extend_from_slice(&auth_payload);
    f0_long.extend_from_slice(&[0x00, 0x00, 0x00]);
    let r_f0 = send_pkt(&mut m, &f0_long);
    assert_eq!(r_f0[3], 0x2B);
    assert_eq!(r_f0[12], auth_xor);
    assert_eq!(r_f0[13], 0x55);
    let r_f7 = send_pkt(&mut m, &[0x81, 0xF7, 0x00, 0x00, 0x00]);
    assert_eq!(r_f7, [0x00, 0x00, 0x00, 0x2B, 0x55]);

    let r_end = send_pkt(&mut m, &[0x81, 0x81, 0x00, 0x00]);
    assert_eq!(r_end[2..4], [0x2B, 0x55]);

    // 4. Read Sector (0x23) -> Read Data (0x43) -> Commit (0x81)
    let r_rsec = send_pkt(
        &mut m,
        &[
            0x81, 0x23, pbytes[0], pbytes[1], pbytes[2], pbytes[3], pxor, 0, 0,
        ],
    );
    assert_eq!(r_rsec[r_rsec.len() - 2..], [0x2B, 0x55]);

    let mut rcmd = vec![0x00u8; 6 + payload.len()];
    rcmd[0] = 0x81;
    rcmd[1] = 0x43;
    rcmd[2] = payload.len() as u8;
    let r_rdata = send_pkt(&mut m, &rcmd);
    assert_eq!(r_rdata[3], 0x2B);
    assert_eq!(&r_rdata[4..4 + payload.len()], payload);
    assert_eq!(r_rdata[4 + payload.len()], dxor);
    assert_eq!(r_rdata[5 + payload.len()], 0x55);
    assert_eq!(m.sio2.memcard0.reads, 1);

    // 5. Persist raw .ps2 image to disk and reload into a fresh MemoryCard
    let tmp_mc = std::env::temp_dir().join("ps2_m7_test_memcard.ps2");
    m.sio2.memcard0.save_to_file(&tmp_mc).expect("save .ps2");
    let raw_len = std::fs::metadata(&tmp_mc).expect("stat .ps2").len() as usize;
    assert_eq!(raw_len, MEMCARD_RAW_SIZE);

    let mut fresh_mc = MemoryCard::default();
    fresh_mc.load_from_file(&tmp_mc).expect("reload .ps2");
    let _ = std::fs::remove_file(&tmp_mc);
    assert_eq!(&fresh_mc.read_page_data(page)[..payload.len()], payload);

    // 6. Erase Block (0x21) + Execute (0x82) wipes page 42 back to 0xFF
    let r_esec = send_pkt(
        &mut m,
        &[
            0x81, 0x21, pbytes[0], pbytes[1], pbytes[2], pbytes[3], pxor, 0, 0,
        ],
    );
    assert_eq!(r_esec[r_esec.len() - 2..], [0x2B, 0x55]);
    let r_eexec = send_pkt(&mut m, &[0x81, 0x82, 0x00, 0x00]);
    assert_eq!(r_eexec[2..4], [0x2B, 0x55]);
    assert_eq!(m.sio2.memcard0.erases, 1);
    assert!(
        m.sio2
            .memcard0
            .read_page_data(page)
            .iter()
            .all(|&b| b == 0xFF)
    );

    // 7. NVRAM persistence roundtrip
    let tmp_nvm = std::env::temp_dir().join("ps2_test_nvram.nvm");
    m.cdvd.nvram[0x310] = 0x42;
    m.cdvd.nvram_dirty = true;
    m.cdvd.save_nvram_file(&tmp_nvm).expect("save .nvm");
    assert!(!m.cdvd.nvram_dirty);
    let mut m2 = Ps2Machine::new();
    m2.cdvd.load_nvram_file(&tmp_nvm).expect("reload .nvm");
    let _ = std::fs::remove_file(&tmp_nvm);
    assert_eq!(m2.cdvd.nvram[0x310], 0x42);
}

#[test]
fn deterministic_binary_savestate_rle_roundtrip_and_checksum_guard() {
    let mut m = Ps2Machine::new();
    m.load_builtin_demo().expect("load demo ELF");
    for _ in 0..3 {
        m.run_frame();
    }

    // Mutate diverse subsystems (EE FPR, IOP, GS TEST_1/ZBUF_1, MemCard)
    m.ee.fpr[7] = 123.5;
    m.iop.gpr[5] = 0xCAFE_BABE;
    m.gs.write_internal_reg(0x47, (1 << 16) | (2 << 17) | 1 | (5 << 1) | (0x40 << 4));
    m.gs.write_internal_reg(0x4E, 70);
    m.sio2.memcard0.ensure_storage()[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

    let snap = m.save_state_bytes();
    assert_eq!(&snap[0..4], b"PS2S");
    assert!(
        snap.len() < 512 * 1024,
        "RLE must compress ~48 MiB of sparse VM RAM/VRAM/MemCard to < 512 KiB, got {} bytes",
        snap.len()
    );

    // Checksum corruption must fail cleanly without panicking
    let mut corrupt = snap.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x01;
    assert!(m.load_state_bytes(&corrupt).is_err());

    let expected_pc = m.ee.pc;
    let expected_cycle = m.scheduler.cycle();
    let expected_frames = m.gs.stats.frames_presented;

    // Advance 3 frames in a reference machine to compare deterministic continuation
    let mut ref_m = Ps2Machine::new();
    ref_m.load_builtin_demo().expect("load demo ELF");
    ref_m.load_state_bytes(&snap).expect("restore into ref_m");
    assert_eq!(ref_m.ee.pc, expected_pc);
    assert_eq!(ref_m.ee.fpr[7], 123.5);
    assert_eq!(ref_m.iop.gpr[5], 0xCAFE_BABE);
    assert!(ref_m.gs.test_1.zte);
    assert_eq!(ref_m.gs.zbuf_1.zbp_bytes, 70 * 2048 * 4);
    assert_eq!(
        &ref_m.sio2.memcard0.read_page_data(0)[0..4],
        &[0xDE, 0xAD, 0xBE, 0xEF]
    );

    // Diverge original machine heavily, then restore snapshot & run 2 frames identically
    for _ in 0..4 {
        m.run_frame();
    }
    assert_ne!(m.scheduler.cycle(), expected_cycle);

    m.load_state_bytes(&snap).expect("restore into m");
    assert_eq!(m.scheduler.cycle(), expected_cycle);
    assert_eq!(m.gs.stats.frames_presented, expected_frames);

    for _ in 0..2 {
        m.run_frame();
        ref_m.run_frame();
    }
    assert_eq!(m.ee.pc, ref_m.ee.pc);
    assert_eq!(m.ee.gpr, ref_m.ee.gpr);
    assert_eq!(m.scheduler.cycle(), ref_m.scheduler.cycle());
    assert_eq!(m.gs.vram(), ref_m.gs.vram());
}

#[test]
fn gs_zbuffer_reverse_z_alpha_test_and_vulkan_dynamic_scissor_parity() {
    use ps2_gs::{GsState, VulkanGsRenderer};

    let mut gs = GsState::new();
    // Configure ZBUF_1 at VRAM page 70 (non-overlapping with 320x224 framebuffer at page 0)
    gs.write_internal_reg(0x4E, 70);
    // TEST_1: ATE=1, ATST=5 (GEQUAL), AREF=0x40, AFAIL=0 (KEEP), ZTE=1, ZTST=2 (GEQUAL Reverse-Z)
    let test_val: u64 = 1 | (5 << 1) | (0x40 << 4) | (1 << 16) | (2 << 17);
    gs.write_internal_reg(0x47, test_val);
    gs.write_internal_reg(0x40, (319u64 << 16) | (223u64 << 48)); // full screen scissor

    let xyz = |x: u64, y: u64, z: u64| -> u64 {
        ((x << 4) & 0xFFFF) | (((y << 4) & 0xFFFF) << 16) | (z << 32)
    };

    // 1. Draw NEAR red triangle (Z = 0x00C0_0000, A = 0x80 >= 0x40) FIRST
    gs.write_internal_reg(0x00, 0x0003); // PRIM = flat triangle
    gs.write_internal_reg(0x01, 0x8000_00FF); // Red
    gs.write_internal_reg(0x05, xyz(60, 40, 0x00C0_0000));
    gs.write_internal_reg(0x05, xyz(220, 40, 0x00C0_0000));
    gs.write_internal_reg(0x05, xyz(140, 180, 0x00C0_0000));

    // 2. Draw FAR blue triangle (Z = 0x0040_0000 < 0x00C0_0000) SECOND -> must lose Reverse-Z test!
    gs.write_internal_reg(0x01, 0x80FF_0000); // Blue
    gs.write_internal_reg(0x05, xyz(60, 40, 0x0040_0000));
    gs.write_internal_reg(0x05, xyz(220, 40, 0x0040_0000));
    gs.write_internal_reg(0x05, xyz(140, 180, 0x0040_0000));

    // 3. Draw even-closer green triangle (Z = 0x00F0_0000) with alpha 0x10 < AREF 0x40 -> culled by alpha test!
    gs.write_internal_reg(0x01, 0x1000_FF00); // Green, A=0x10
    gs.write_internal_reg(0x05, xyz(60, 40, 0x00F0_0000));
    gs.write_internal_reg(0x05, xyz(220, 40, 0x00F0_0000));
    gs.write_internal_reg(0x05, xyz(140, 180, 0x00F0_0000));

    // 4. Shrink SCISSOR_1 to [10..=30, 10..=30] and draw a huge yellow sprite (0..100, 0..100)
    gs.write_internal_reg(0x40, 10u64 | (30u64 << 16) | (10u64 << 32) | (30u64 << 48));
    gs.write_internal_reg(0x00, 0x0006); // PRIM = Sprite
    gs.write_internal_reg(0x01, 0x8000_FFFF); // Yellow (R=255, G=255, B=0)
    gs.write_internal_reg(0x05, xyz(0, 0, 0x00E0_0000));
    gs.write_internal_reg(0x05, xyz(100, 100, 0x00E0_0000));

    // Software GS verification
    let mut sw_rgba = Vec::new();
    gs.scanout_rgba(&mut sw_rgba);
    let px = |buf: &[u8], x: usize, y: usize| -> [u8; 3] {
        let i = (y * 320 + x) * 4;
        [buf[i], buf[i + 1], buf[i + 2]]
    };
    assert_eq!(
        px(&sw_rgba, 140, 90),
        [255, 0, 0],
        "SW: NEAR red must beat FAR blue and alpha-culled green"
    );
    assert_eq!(
        px(&sw_rgba, 20, 20),
        [255, 255, 0],
        "SW: inside scissor must be yellow"
    );
    assert_eq!(
        px(&sw_rgba, 5, 5),
        [0, 0, 0],
        "SW: outside scissor must stay untouched"
    );
    assert_eq!(
        px(&sw_rgba, 50, 20),
        [0, 0, 0],
        "SW: right of scissor must stay untouched"
    );

    // Vulkan GPU verification (when a Vulkan GPU is present)
    if let Ok(mut vk) = VulkanGsRenderer::new(320, 224) {
        let mut vk_rgba = Vec::new();
        vk.render_scene(&gs, Some(&mut vk_rgba))
            .expect("Vulkan Reverse-Z + dynamic scissor render");
        let center = px(&vk_rgba, 140, 90);
        assert!(
            center[0] >= 245 && center[1] <= 10 && center[2] <= 10,
            "Vulkan: NEAR red must win Reverse-Z test over FAR blue and alpha-culled green, got {center:?}"
        );
        let inside = px(&vk_rgba, 20, 20);
        assert!(
            inside[0] >= 245 && inside[1] >= 245 && inside[2] <= 10,
            "Vulkan: inside dynamic scissor must be yellow, got {inside:?}"
        );
        assert_eq!(
            px(&vk_rgba, 5, 5),
            [0, 0, 0],
            "Vulkan: outside dynamic scissor must be clipped"
        );
        assert_eq!(
            px(&vk_rgba, 50, 20),
            [0, 0, 0],
            "Vulkan: right of dynamic scissor must be clipped"
        );
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn native_x86_64_jit_cop1_fpu_sse_and_slt_matches_interpreter_bit_for_bit() {
    use ps2_jit::{BlockCache, NativeJit};

    // Helper encoders for R5900 COP1 / integer instructions
    let r_type = |rs: u32, rt: u32, rd: u32, sa: u32, funct: u32| -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
    };
    let i_type = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    };
    let cop1_s = |ft: u32, fs: u32, fd: u32, funct: u32| -> u32 {
        (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
    };

    let program: &[u32] = &[
        // Setup fastmem base $t0 = 0x0020_0000 and integer test values
        i_type(0x0F, 0, 8, 0x0020), // lui $t0, 0x0020
        i_type(0x09, 0, 9, -5),     // addiu $t1, $zero, -5
        i_type(0x09, 0, 10, 10),    // addiu $t2, $zero, 10
        r_type(9, 10, 11, 0, 0x2A), // slt  $t3, $t1, $t2  (-5 < 10 => 1)
        r_type(9, 10, 12, 0, 0x2B), // sltu $t4, $t1, $t2  (0xFFF..FB < 10 => 0)
        i_type(0x0A, 9, 13, -1),    // slti $t5, $t1, -1   (-5 < -1 => 1)
        i_type(0x0B, 10, 14, 20),   // sltiu $t6, $t2, 20  (10 < 20 => 1)
        // Load float constants from RAM via fastmem LWC1: [0]=9.0, [4]=-16.0, [8]=2.5
        i_type(0x31, 8, 1, 0),  // lwc1 $f1, 0($t0)   = 9.0
        i_type(0x31, 8, 2, 4),  // lwc1 $f2, 4($t0)   = -16.0
        i_type(0x31, 8, 3, 8),  // lwc1 $f3, 8($t0)   = 2.5
        cop1_s(3, 1, 4, 0x00),  // add.s  $f4, $f1, $f3  = 11.5
        cop1_s(3, 4, 5, 0x01),  // sub.s  $f5, $f4, $f3  = 9.0
        cop1_s(3, 5, 6, 0x02),  // mul.s  $f6, $f5, $f3  = 22.5
        cop1_s(3, 6, 7, 0x03),  // div.s  $f7, $f6, $f3  = 9.0
        cop1_s(2, 0, 8, 0x04),  // sqrt.s $f8, $f2       = sqrt(|-16.0|) = 4.0
        cop1_s(0, 2, 9, 0x05),  // abs.s  $f9, $f2       = 16.0
        cop1_s(0, 1, 10, 0x07), // neg.s  $f10, $f1      = -9.0
        cop1_s(0, 8, 11, 0x06), // mov.s  $f11, $f8      = 4.0
        cop1_s(1, 2, 12, 0x28), // max.s  $f12, $f2, $f1 = 9.0
        cop1_s(1, 2, 13, 0x29), // min.s  $f13, $f2, $f1 = -16.0
        // Store $f8 to RAM via fastmem SWC1, read back via MFC1 & MTC1
        i_type(0x39, 8, 8, 16),                // swc1 $f8, 16($t0)
        (0x11 << 26) | (15 << 16) | (8 << 11), // mfc1 $t7, $f8 (bits of 4.0f)
        (0x11 << 26) | (0x04 << 21) | (15 << 16) | (14 << 11), // mtc1 $t7, $f14
    ];

    let setup = || -> Ps2Machine {
        let mut m = Ps2Machine::new();
        let base = 0x0010_0000usize;
        for (i, &w) in program.iter().enumerate() {
            m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let data_base = 0x0020_0000usize;
        m.mem.ram_mut()[data_base..data_base + 4].copy_from_slice(&9.0f32.to_bits().to_le_bytes());
        m.mem.ram_mut()[data_base + 4..data_base + 8]
            .copy_from_slice(&(-16.0f32).to_bits().to_le_bytes());
        m.mem.ram_mut()[data_base + 8..data_base + 12]
            .copy_from_slice(&2.5f32.to_bits().to_le_bytes());
        m.ee.reset_for_elf(base as u32);
        m
    };

    // 1. Reference interpreter
    let mut m_interp = setup();
    for _ in 0..program.len() {
        m_interp.step();
    }

    // 2. Tier-1 Micro-IR JIT
    let mut m_ir = setup();
    let mut ir_cache = BlockCache::new();
    ir_cache.execute_block(&mut m_ir);

    // 3. Tier-2 Native x86_64 SSE Dynarec
    let mut m_native = setup();
    let mut native = NativeJit::new(256 * 1024).expect("NativeJit");
    native.execute_block(&mut m_native);

    assert_eq!(
        native.stats.fallback_ops_emitted, 0,
        "all COP1 SSE + SLT/SLTU + fastmem LWC1/SWC1 ops must compile natively with 0 fallbacks!"
    );

    // Exact bit-for-bit parity across Interpreter, Tier-1 IR, and Tier-2 Native SSE!
    assert_eq!(m_native.ee.gpr, m_interp.ee.gpr);
    assert_eq!(m_ir.ee.gpr, m_interp.ee.gpr);
    for i in 0..32 {
        assert_eq!(
            m_native.ee.fpr[i].to_bits(),
            m_interp.ee.fpr[i].to_bits(),
            "FPR $f{i} mismatch between Native SSE JIT and Interpreter"
        );
        assert_eq!(
            m_ir.ee.fpr[i].to_bits(),
            m_interp.ee.fpr[i].to_bits(),
            "FPR $f{i} mismatch between Micro-IR JIT and Interpreter"
        );
    }
    assert_eq!(m_native.ee.gpr_u64(11), 1); // slt
    assert_eq!(m_native.ee.gpr_u64(12), 0); // sltu
    assert_eq!(m_native.ee.gpr_u64(13), 1); // slti
    assert_eq!(m_native.ee.gpr_u64(14), 1); // sltiu
    assert_eq!(m_native.ee.fpr[8], 4.0); // sqrt(|-16|)
    assert_eq!(m_native.ee.fpr[14], 4.0); // mfc1 + mtc1 roundtrip
    let stored = u32::from_le_bytes(
        m_native.mem.ram()[0x0020_0010..0x0020_0014]
            .try_into()
            .unwrap(),
    );
    assert_eq!(stored, 4.0f32.to_bits());
}

#[test]
fn ee_kernel_hle_threads_semaphores_sif_and_cop0_intc_hardware_irq_dispatch() {
    use ps2_core::{Intc, MAIN_RAM_SIZE};

    let mut m = Ps2Machine::new();
    let base = 0x0010_0000usize;
    let i_type = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    };
    let syscall = 0x0000_000Cu32;

    // Prepare ee_thread_t @ 0x0020_0000, ee_sema_t @ 0x0020_0100, SifDmaTransfer_t @ 0x0020_0200
    let w32 = |m: &mut Ps2Machine, addr: usize, v: u32| {
        m.mem.ram_mut()[addr..addr + 4].copy_from_slice(&v.to_le_bytes());
    };
    w32(&mut m, 0x0020_0004, 0x0010_1000);
    w32(&mut m, 0x0020_0008, 0x01F0_0000);
    w32(&mut m, 0x0020_000C, 0x4000);
    w32(&mut m, 0x0020_0010, 0x0018_0000);
    w32(&mut m, 0x0020_0014, 32);
    w32(&mut m, 0x0020_0100, 0);
    w32(&mut m, 0x0020_0104, 4);
    w32(&mut m, 0x0020_0108, 1);
    let sif_payload = b"EE_TO_IOP_SIFM8!";
    m.mem.ram_mut()[0x0020_0300..0x0020_0310].copy_from_slice(sif_payload);
    w32(&mut m, 0x0020_0200, 0x0020_0300);
    w32(&mut m, 0x0020_0204, 0x0001_0000);
    w32(&mut m, 0x0020_0208, 16);

    let program: &[u32] = &[
        // 1. GetMemorySize (0x7F) -> $s0
        i_type(0x09, 0, 3, 0x7F),
        syscall,
        0x0040_8025, // or $s0, $v0, $zero
        // 2. CreateThread -> $s1, StartThread, ChangeThreadPriority -> $s2 (old prio 32)
        i_type(0x0F, 0, 4, 0x0020),
        i_type(0x09, 0, 3, 0x20),
        syscall,
        0x0040_8825, // or $s1, $v0, $zero
        0x0220_2025, // or $a0, $s1, $zero
        i_type(0x09, 0, 3, 0x22),
        syscall,
        0x0220_2025,
        i_type(0x09, 0, 5, 16),
        i_type(0x09, 0, 3, 0x29),
        syscall,
        0x0040_9025, // or $s2, $v0, $zero
        // 3. CreateSema -> $s3, SignalSema, PollSema -> $s4
        i_type(0x0F, 0, 4, 0x0020),
        i_type(0x0D, 4, 4, 0x0100),
        i_type(0x09, 0, 3, 0x40),
        syscall,
        0x0040_9825, // or $s3, $v0, $zero
        0x0260_2025, // or $a0, $s3, $zero
        i_type(0x09, 0, 3, 0x42),
        syscall,
        0x0260_2025,
        i_type(0x09, 0, 3, 0x45),
        syscall,
        0x0040_A025, // or $s4, $v0, $zero
        // 4. SifSetDma -> copies EE RAM to IOP RAM!
        i_type(0x0F, 0, 4, 0x0020),
        i_type(0x0D, 4, 4, 0x0200),
        i_type(0x09, 0, 5, 1),
        i_type(0x09, 0, 3, 0x77),
        syscall,
        0x0040_A825, // or $s5, $v0, $zero
        // 5. Post-IRQ resume marker: addiu $s6, $zero, 77
        i_type(0x09, 0, 22, 77),
    ];

    for (i, &w) in program.iter().enumerate() {
        w32(&mut m, base + i * 4, w);
    }

    // Real R5900 COP0 interrupt handler at 0x8000_0200 (physical RAM 0x0000_0200)
    let handler: &[u32] = &[
        i_type(0x0F, 0, 26, 0x1000),
        i_type(0x0D, 26, 26, 0xF000u16 as i16),
        i_type(0x09, 0, 27, 4),
        i_type(0x2B, 26, 27, 0),
        i_type(0x09, 23, 23, 1),
        0x4200_0018, // ERET
    ];
    for (i, &w) in handler.iter().enumerate() {
        w32(&mut m, 0x0000_0200 + i * 4, w);
    }

    m.ee.reset_for_elf(base as u32);
    for _ in 0..33 {
        m.step();
    }
    assert_eq!(m.ee.gpr_u32(16), MAIN_RAM_SIZE as u32);
    assert_eq!(m.ee.gpr_u32(17), 2);
    assert_eq!(m.ee.gpr_u32(18), 32);
    assert_eq!(m.ee.gpr_u32(19), 1);
    assert_eq!(m.ee.gpr_u32(20), 1);
    assert_eq!(m.ee.kernel.semas[0].count, 1);
    assert!(m.ee.gpr_u32(21) >= 1);
    assert_eq!(&m.mem.iop_ram()[0x0001_0000..0x0001_0010], sif_payload);

    // Unmask IM2 (INT0) in COP0.STATUS and raise VBlank Start in INTC -> dispatch 0x8000_0180!
    m.ee.cop0[12] |= 1 << 10;
    m.hw.intc.mask |= Intc::IRQ_VBLANK_START;
    m.hw.intc.raise(Intc::IRQ_VBLANK_START);

    for _ in 0..7 {
        m.step();
    }
    assert_eq!(
        m.ee.gpr_u32(23),
        1,
        "$s7 must record 1 hardware INTC IRQ handled"
    );
    assert_eq!(
        m.ee.gpr_u32(22),
        77,
        "$s6 must execute right after ERET returns to EPC"
    );
    assert_eq!(m.ee.cop0[12] & 2, 0, "ERET must clear COP0.STATUS.EXL");
}

#[test]
fn gs_alpha1_blending_clamp1_textured_sampling_and_vram_local_blit() {
    use ps2_gs::GsState;

    let mut gs = GsState::new();
    let xyz = |x: u64, y: u64| -> u64 { ((x << 4) & 0xFFFF) | (((y << 4) & 0xFFFF) << 16) };

    // 1. Solid blue backdrop [0, 0, 200] at (0..64, 0..64)
    gs.write_internal_reg(0x00, 0x0006);
    gs.write_internal_reg(0x01, 0x80C8_0000);
    gs.write_internal_reg(0x05, xyz(0, 0));
    gs.write_internal_reg(0x05, xyz(64, 64));

    // 2. Alpha-blended 50% red sprite (As = 0x40 = 64/128 = 0.5) using ALPHA_1: (Cs - Cd) * As / 128 + Cd
    gs.write_internal_reg(0x42, 0x44);
    gs.write_internal_reg(0x00, 0x0006 | (1 << 6));
    gs.write_internal_reg(0x01, 0x4000_00C8);
    gs.write_internal_reg(0x05, xyz(10, 10));
    gs.write_internal_reg(0x05, xyz(40, 40));

    let mut rgba = Vec::new();
    gs.scanout_rgba(&mut rgba);
    let px = |buf: &[u8], x: usize, y: usize| -> [u8; 3] {
        let i = (y * 320 + x) * 4;
        [buf[i], buf[i + 1], buf[i + 2]]
    };
    assert_eq!(px(&rgba, 5, 5), [0, 0, 200]);
    assert_eq!(
        px(&rgba, 20, 20),
        [100, 0, 100],
        "ALPHA_1 (Cs-Cd)*As/128+Cd at As=0x40 must blend red(200) over blue(200) -> [100, 0, 100]"
    );

    // 3. Upload 2x2 swizzled PSMCT32 texture at VRAM tbp=0x400, tbw=1 (64 px)
    let tbp = 0x0400usize;
    let p00 = ps2_gs::swizzle::addr_psmct32_blk(tbp, 1, 0, 0);
    let p10 = ps2_gs::swizzle::addr_psmct32_blk(tbp, 1, 1, 0);
    let p01 = ps2_gs::swizzle::addr_psmct32_blk(tbp, 1, 0, 1);
    let p11 = ps2_gs::swizzle::addr_psmct32_blk(tbp, 1, 1, 1);
    gs.vram_mut()[p00..p00 + 4].copy_from_slice(&[255, 0, 0, 0x80]); // (0,0) Red
    gs.vram_mut()[p10..p10 + 4].copy_from_slice(&[0, 255, 0, 0x80]); // (1,0) Green
    gs.vram_mut()[p01..p01 + 4].copy_from_slice(&[0, 0, 255, 0x80]); // (0,1) Blue
    gs.vram_mut()[p11..p11 + 4].copy_from_slice(&[255, 255, 255, 0x80]); // (1,1) White

    let tex0: u64 =
        (tbp as u64) | (1u64 << 14) | (1u64 << 26) | (1u64 << 30) | (1u64 << 34) | (1u64 << 35);
    gs.write_internal_reg(0x06, tex0);
    gs.write_internal_reg(0x08, 1); // CLAMP_1: wms=CLAMP, wmt=REPEAT
    gs.write_internal_reg(0x00, 0x0006 | (1 << 4)); // Sprite + TME=1
    gs.write_internal_reg(0x01, 0x8080_8080);
    let st = |s: f32, t: f32| -> u64 { (s.to_bits() as u64) | ((t.to_bits() as u64) << 32) };
    gs.write_internal_reg(0x02, st(2.5, 2.0));
    gs.write_internal_reg(0x05, xyz(80, 10));
    gs.write_internal_reg(0x02, st(2.5, 2.0));
    gs.write_internal_reg(0x05, xyz(96, 26));

    gs.scanout_rgba(&mut rgba);
    assert_eq!(
        px(&rgba, 88, 18),
        [0, 255, 0],
        "CLAMP_1 (wms=CLAMP, wmt=REPEAT) sampling (2.5, 2.0) must hit texel (1, 0) = Green"
    );

    // 4. Local-to-Local VRAM Blit (TRXDIR = 2)
    gs.write_internal_reg(0x50, (5u64 << 16) | (5u64 << 48));
    gs.write_internal_reg(
        0x51,
        20u64 | (20u64 << 16) | (160u64 << 32) | (100u64 << 48),
    );
    gs.write_internal_reg(0x52, 16u64 | (16u64 << 32));
    gs.write_internal_reg(0x53, 2);

    gs.scanout_rgba(&mut rgba);
    assert_eq!(
        px(&rgba, 165, 105),
        [100, 0, 100],
        "TRXDIR=2 local-to-local VRAM blit must copy blended purple pixels verbatim"
    );
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn native_x86_64_jit_byte_halfword_fastmem_mult_varshifts_and_cmov_parity() {
    use ps2_jit::{BlockCache, NativeJit};

    let r_type = |rs: u32, rt: u32, rd: u32, sa: u32, funct: u32| -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
    };
    let i_type = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    };

    let program: &[u32] = &[
        i_type(0x0F, 0, 8, 0x0020),   // lui $t0, 0x0020
        i_type(0x09, 0, 9, -7),       // addiu $t1, $zero, -7
        i_type(0x09, 0, 10, 0x1234),  // addiu $t2, $zero, 0x1234
        i_type(0x28, 8, 9, 0),        // sb  $t1, 0($t0)
        i_type(0x29, 8, 10, 2),       // sh  $t2, 2($t0)
        i_type(0x20, 8, 11, 0),       // lb  $t3, 0($t0) -> -7
        i_type(0x24, 8, 12, 0),       // lbu $t4, 0($t0) -> 0xF9
        i_type(0x21, 8, 13, 2),       // lh  $t5, 2($t0) -> 0x1234
        i_type(0x25, 8, 14, 2),       // lhu $t6, 2($t0) -> 0x1234
        r_type(9, 10, 15, 0, 0x18),   // mult  $t7, $t1, $t2
        r_type(0, 0, 16, 0, 0x10),    // mfhi  $s0
        r_type(0, 0, 17, 0, 0x12),    // mflo  $s1
        r_type(9, 10, 18, 0, 0x19),   // multu $s2, $t1, $t2
        r_type(0, 0, 19, 0, 0x10),    // mfhi  $s3
        i_type(0x09, 0, 20, 4),       // $s4 = 4
        r_type(20, 10, 21, 0, 0x04),  // sllv $s5, $t2, $s4
        r_type(20, 10, 22, 0, 0x06),  // srlv $s6, $t2, $s4
        r_type(20, 9, 23, 0, 0x07),   // srav $s7, $t1, $s4
        r_type(10, 20, 24, 0, 0x27),  // nor  $t8, $t2, $s4
        i_type(0x0E, 10, 25, 0x0FF0), // xori $t9, $t2, 0x0FF0
        r_type(10, 0, 2, 0, 0x0A),    // movz $v0, $t2, $zero
        r_type(9, 20, 3, 0, 0x0B),    // movn $v1, $t1, $s4
        r_type(10, 0, 4, 0, 0x0B),    // movn $a0, $t2, $zero
    ];

    let setup = || -> Ps2Machine {
        let mut m = Ps2Machine::new();
        let base = 0x0010_0000usize;
        for (i, &w) in program.iter().enumerate() {
            m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        m.ee.reset_for_elf(base as u32);
        m
    };

    let mut m_interp = setup();
    for _ in 0..program.len() {
        m_interp.step();
    }

    let mut m_ir = setup();
    let mut ir = BlockCache::new();
    ir.execute_block(&mut m_ir);

    let mut m_native = setup();
    let mut native = NativeJit::new(256 * 1024).expect("NativeJit");
    native.execute_block(&mut m_native);

    assert_eq!(
        native.stats.fallback_ops_emitted, 0,
        "all M8 fastmem LB/LH/SB/SH, MULT/MULTU/HI/LO, SLLV/SRLV/SRAV, NOR/XORI/MOVZ/MOVN ops must compile with 0 fallbacks!"
    );
    assert_eq!(m_native.ee.gpr, m_interp.ee.gpr);
    assert_eq!(m_native.ee.hi, m_interp.ee.hi);
    assert_eq!(m_native.ee.lo, m_interp.ee.lo);
    assert_eq!(m_ir.ee.gpr, m_interp.ee.gpr);
    assert_eq!(m_ir.ee.hi, m_interp.ee.hi);
    assert_eq!(m_ir.ee.lo, m_interp.ee.lo);
    assert_eq!(m_native.ee.gpr_i64(11), -7);
    assert_eq!(m_native.ee.gpr_u64(12), 0xF9);
    assert_eq!(m_native.ee.gpr_u64(13), 0x1234);
    assert_eq!(m_native.ee.gpr_u64(2), 0x1234);
    assert_eq!(m_native.ee.gpr_i64(3), -7);
    assert_eq!(m_native.ee.gpr_u64(4), 0);
}

#[test]
fn re_engine_discovers_string_xrefs_and_lifts_inline_string_literals() {
    use ps2_core::{ElfImage, ElfSegment, ElfSymbol};

    let mut m = Ps2Machine::new();
    let base = 0x0010_0000usize;
    let str_addr = 0x0010_0100u32;

    let code: &[u32] = &[0x3C04_0010, 0x2484_0100, 0x03E0_0008, 0x0000_0000];
    for (i, &w) in code.iter().enumerate() {
        m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let text = b"BOOT_PS2_M8_OK\0";
    m.mem.ram_mut()[str_addr as usize..str_addr as usize + text.len()].copy_from_slice(text);

    let elf = ElfImage {
        entry_point: base as u32,
        segments: vec![ElfSegment {
            vaddr: base as u32,
            paddr: base as u32,
            file_offset: 0,
            file_size: 0x200,
            mem_size: 0x200,
            flags: 5,
        }],
        sections: Vec::new(),
        symbols: vec![ElfSymbol {
            name: "boot_banner".to_string(),
            addr: base as u32,
            size: 16,
            is_function: true,
        }],
        raw_len: 0x200,
    };

    let report = AnalysisReport::analyze_elf(&elf, &m.mem);
    let found = report
        .strings
        .iter()
        .find(|s| s.text == "BOOT_PS2_M8_OK")
        .expect("RE analyzer must extract ASCII string from segment");
    assert_eq!(found.addr, str_addr);
    assert_eq!(
        found.xrefs,
        vec![0x0010_0004],
        "LUI+ADDIU string XREF PC must be recorded"
    );

    let decompiled = report
        .decompile_by_query("boot_banner")
        .expect("decompile boot_banner");
    assert!(
        decompiled.contains("a0 = \"BOOT_PS2_M8_OK\";"),
        "decompiler must lift LUI+ADDIU string pointer into inline C literal:\n{decompiled}"
    );
}

#[test]
fn ee_and_iop_unaligned_lwl_lwr_swl_swr_ldl_sdl_and_vu0_lqc2_sqc2_end_to_end() {
    let mut m = Ps2Machine::new();
    let i_type = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    };

    // 1. EE unaligned 32-bit (LWL/LWR/SWL/SWR) + 64-bit (LDL/LDR/SDL/SDR) at unaligned offsets (+1, +3)
    //    and VU0 128-bit LQC2 / VADD / SQC2 macro vector pipeline
    let data = 0x0020_0000usize;
    let unaligned_u32: u32 = 0xDEAD_BEEF;
    let unaligned_u64: u64 = 0x0123_4567_89AB_CDEF;
    m.mem.ram_mut()[data + 1..data + 5].copy_from_slice(&unaligned_u32.to_le_bytes());
    m.mem.ram_mut()[data + 11..data + 19].copy_from_slice(&unaligned_u64.to_le_bytes());

    // Two 128-bit vec4s at 0x0020_0100 and 0x0020_0110 for VU0 LQC2/VADD/SQC2
    let write_vec4 = |m: &mut Ps2Machine, addr: usize, v: [f32; 4]| {
        for (i, f) in v.iter().enumerate() {
            m.mem.ram_mut()[addr + i * 4..addr + i * 4 + 4]
                .copy_from_slice(&f.to_bits().to_le_bytes());
        }
    };
    write_vec4(&mut m, 0x0020_0100, [1.5, 2.5, 3.5, 4.5]);
    write_vec4(&mut m, 0x0020_0110, [10.0, 20.0, 30.0, 40.0]);

    // COP2 VADD.xyzw vf3, vf1, vf2: op=0x12, rs=0x10|(dest=0xF -> wait: COP2 upper encoding uses bits 21..24=dest, 16..20=ft, 11..15=fs, 6..10=fd, 0..5=0x28 VADD)
    let vu0_vadd_vf3_vf1_vf2: u32 =
        (0x12 << 26) | (0x1F << 21) | (2 << 16) | (1 << 11) | (3 << 6) | 0x28;

    let ee_prog: &[u32] = &[
        i_type(0x0F, 0, 8, 0x0020), // $t0 = 0x0020_0000
        // Unaligned 32-bit load from +1 into $t1 via LWL +4, LWR +1, then store at +35 via SWL +38, SWR +35
        i_type(0x22, 8, 9, 4),  // lwl $t1, 4($t0)
        i_type(0x26, 8, 9, 1),  // lwr $t1, 1($t0)
        i_type(0x2A, 8, 9, 38), // swl $t1, 38($t0)
        i_type(0x2E, 8, 9, 35), // swr $t1, 35($t0)
        // Unaligned 64-bit load from +11 into $t2 via LDL +18, LDR +11, then store at +45 via SDL +52, SDR +45
        i_type(0x1A, 8, 10, 18), // ldl $t2, 18($t0)
        i_type(0x1B, 8, 10, 11), // ldr $t2, 11($t0)
        i_type(0x2C, 8, 10, 52), // sdl $t2, 52($t0)
        i_type(0x2D, 8, 10, 45), // sdr $t2, 45($t0)
        // VU0 LQC2 vf1, 0x100($t0); LQC2 vf2, 0x110($t0); VADD vf3, vf1, vf2; SQC2 vf3, 0x120($t0)
        i_type(0x36, 8, 1, 0x100), // lqc2 $vf1, 0x100($t0)
        i_type(0x36, 8, 2, 0x110), // lqc2 $vf2, 0x110($t0)
        vu0_vadd_vf3_vf1_vf2,      // vadd.xyzw $vf3, $vf1, $vf2
        i_type(0x3E, 8, 3, 0x120), // sqc2 $vf3, 0x120($t0)
    ];
    let base = 0x0010_0000usize;
    for (i, &w) in ee_prog.iter().enumerate() {
        m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    m.ee.reset_for_elf(base as u32);
    for _ in 0..ee_prog.len() {
        m.step();
    }

    assert_eq!(
        m.ee.gpr_u32(9),
        unaligned_u32,
        "EE LWL+LWR must reconstruct unaligned u32"
    );
    assert_eq!(
        u32::from_le_bytes(m.mem.ram()[data + 35..data + 39].try_into().unwrap()),
        unaligned_u32,
        "EE SWL+SWR must write exact unaligned u32"
    );
    assert_eq!(
        m.ee.gpr_u64(10),
        unaligned_u64,
        "EE LDL+LDR must reconstruct unaligned u64"
    );
    assert_eq!(
        u64::from_le_bytes(m.mem.ram()[data + 45..data + 53].try_into().unwrap()),
        unaligned_u64,
        "EE SDL+SDR must write exact unaligned u64"
    );
    for (i, expected) in [11.5f32, 22.5, 33.5, 44.5].iter().enumerate() {
        let got = f32::from_bits(u32::from_le_bytes(
            m.mem.ram()[0x0020_0120 + i * 4..0x0020_0124 + i * 4]
                .try_into()
                .unwrap(),
        ));
        assert_eq!(got, *expected, "VU0 LQC2+VADD+SQC2 lane {i} mismatch");
    }

    // 2. IOP R3000A unaligned LWL/LWR/SWL/SWR at IOP RAM offset +2 -> +21
    let iop_data = 0x0001_0000usize;
    let iop_val: u32 = 0xCAFE_1234;
    m.mem.iop_ram_mut()[iop_data + 2..iop_data + 6].copy_from_slice(&iop_val.to_le_bytes());
    let iop_prog: &[u32] = &[
        i_type(0x0F, 0, 8, 0x0001), // lui $t0, 0x0001
        i_type(0x22, 8, 9, 5),      // lwl $t1, 5($t0)
        i_type(0x26, 8, 9, 2),      // lwr $t1, 2($t0)
        i_type(0x2A, 8, 9, 24),     // swl $t1, 24($t0)
        i_type(0x2E, 8, 9, 21),     // swr $t1, 21($t0)
    ];
    let iop_base = 0x0000_1000usize;
    for (i, &w) in iop_prog.iter().enumerate() {
        m.mem.iop_ram_mut()[iop_base + i * 4..iop_base + i * 4 + 4]
            .copy_from_slice(&w.to_le_bytes());
    }
    m.iop.enabled = true;
    m.iop.pc = iop_base as u32;
    for _ in 0..iop_prog.len() {
        m.iop.step(
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
    }
    assert_eq!(
        m.iop.gpr[9], iop_val,
        "IOP LWL+LWR must reconstruct unaligned u32"
    );
    assert_eq!(
        u32::from_le_bytes(
            m.mem.iop_ram()[iop_data + 21..iop_data + 25]
                .try_into()
                .unwrap()
        ),
        iop_val,
        "IOP SWL+SWR must write exact unaligned u32"
    );
}

#[test]
fn vif1_double_buffer_stcycl_strow_usn_unpack_and_vu1_xtop_xitop() {
    use ps2_core::{VifUnit, VuUnit};

    let mut vif1 = VifUnit::new();
    let mut vu1 = VuUnit::new_vu1();

    // Upload a tiny VU1 microprogram at PC=0 that reads XTOP -> vi1 and XITOP -> vi2, then ends (E-bit)
    // Lower encoding: top=0x40 (bits 25..31), it=reg, fd=0x1A, op6=0x3C (XTOP) / 0x3D (XITOP)
    let nop_upper: u32 = 0x0000_02FF;
    let nop_upper_end: u32 = 0x4000_02FF; // bit 30 = E (End microprogram after delay slot!)
    let xtop_vi1: u32 = (0x40 << 25) | (1 << 16) | (0x1A << 6) | 0x3C;
    let xitop_vi2: u32 = (0x40 << 25) | (2 << 16) | (0x1A << 6) | 0x3D;
    let nop_lower: u32 = 0x8000_033C; // harmless nop-like lower (sub != known)
    let write_vliw = |vu: &mut VuUnit, idx: usize, lower: u32, upper: u32| {
        let off = idx * 8;
        vu.code_mem_mut()[off..off + 4].copy_from_slice(&lower.to_le_bytes());
        vu.code_mem_mut()[off + 4..off + 8].copy_from_slice(&upper.to_le_bytes());
    };
    write_vliw(&mut vu1, 0, xtop_vi1, nop_upper);
    write_vliw(&mut vu1, 1, xitop_vi2, nop_upper_end);
    write_vliw(&mut vu1, 2, nop_lower, nop_upper);

    // 1. Configure double-buffering: BASE=0x10, OFFSET=0x20, ITOP=12
    vif1.push_word(0x0300_0010, &mut vu1, None); // BASE = 0x10 (TOPS = 0x10)
    vif1.push_word(0x0200_0020, &mut vu1, None); // OFFSET = 0x20
    vif1.push_word(0x0400_000C, &mut vu1, None); // ITOP = 12

    // 2. STCYCL WL=1, CL=2 (skip every other qword!), STROW=[100,200,300,400], MODE=1 (add ROW)
    vif1.push_word(0x0100_0102, &mut vu1, None); // STCYCL WL=1, CL=2
    vif1.push_word(0x3000_0000, &mut vu1, None); // STROW
    vif1.push_word(100, &mut vu1, None);
    vif1.push_word(200, &mut vu1, None);
    vif1.push_word(300, &mut vu1, None);
    vif1.push_word(400, &mut vu1, None);
    vif1.push_word(0x0500_0001, &mut vu1, None); // STMOD = 1 (offset addition)

    // 3. UNPACK V4-8 (cmd=0x6E), num=2, FLG=1 (adds TOPS=0x10), USN=0 (signed!), addr=0
    //    2 vectors × 4 bytes = 2 words: [-1, 2, -3, 4] and [5, -6, 7, -8]
    vif1.push_word(0x6E02_8000, &mut vu1, None);
    vif1.push_word(u32::from_le_bytes([0xFF, 2, 0xFD, 4]), &mut vu1, None);
    vif1.push_word(u32::from_le_bytes([5, 0xFA, 7, 0xF8]), &mut vu1, None);

    // Verify signed unpack + ROW offset + STCYCL skipping stride (vec0 @ 0x10, vec1 @ 0x12!)
    let v0 = vu1.read_data_qword(0x10).to_le_bytes();
    let v0_lanes: [u32; 4] = [
        u32::from_le_bytes(v0[0..4].try_into().unwrap()),
        u32::from_le_bytes(v0[4..8].try_into().unwrap()),
        u32::from_le_bytes(v0[8..12].try_into().unwrap()),
        u32::from_le_bytes(v0[12..16].try_into().unwrap()),
    ];
    assert_eq!(
        v0_lanes,
        [99, 202, 297, 404],
        "signed V4-8 + STROW MODE=1 mismatch"
    );

    let v1 = vu1.read_data_qword(0x12).to_le_bytes();
    let v1_lanes: [u32; 4] = [
        u32::from_le_bytes(v1[0..4].try_into().unwrap()),
        u32::from_le_bytes(v1[4..8].try_into().unwrap()),
        u32::from_le_bytes(v1[8..12].try_into().unwrap()),
        u32::from_le_bytes(v1[12..16].try_into().unwrap()),
    ];
    assert_eq!(
        v1_lanes,
        [105, 194, 307, 392],
        "STCYCL WL=1/CL=2 must place vec1 at TOPS+2 (0x12)"
    );

    // 4. First MSCAL 0: latches TOP=0x10 -> VU1 XTOP=0x10, XITOP=12, and flips TOPS -> 0x30!
    vif1.push_word(0x1400_0000, &mut vu1, None);
    assert_eq!(
        vu1.vi[1], 0x10,
        "first MSCAL must expose XTOP = BASE (0x10)"
    );
    assert_eq!(vu1.vi[2], 12, "XITOP must expose latched ITOP = 12");
    assert_eq!(
        vif1.tops, 0x30,
        "MSCAL must flip double-buffer TOPS to BASE + OFFSET"
    );

    // 5. Second MSCAL 0 with new ITOP=7: latches TOP=0x30 and flips TOPS back to BASE=0x10!
    vif1.push_word(0x0400_0007, &mut vu1, None); // ITOP = 7
    vif1.push_word(0x1400_0000, &mut vu1, None);
    assert_eq!(
        vu1.vi[1], 0x30,
        "second MSCAL must expose XTOP = BASE + OFFSET (0x30)"
    );
    assert_eq!(vu1.vi[2], 7);
    assert_eq!(
        vif1.tops, 0x10,
        "second MSCAL must flip double-buffer TOPS back to BASE"
    );
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn native_x86_64_jit_cop1_madd_cvt_cmp_and_self_chained_bc1t_loop_parity() {
    use ps2_jit::{BlockCache, NativeJit};

    let i_type = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    };
    let cop1_s = |ft: u32, fs: u32, fd: u32, funct: u32| -> u32 {
        (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
    };
    let cvt_s_w =
        |fs: u32, fd: u32| -> u32 { (0x11 << 26) | (0x14 << 21) | (fs << 11) | (fd << 6) | 0x20 };
    let bc1t = |offset: i16| -> u32 {
        (0x11 << 26) | (0x08 << 21) | (0x01 << 16) | ((offset as u16) as u32)
    };

    // Block 1 (setup @ 0x0010_0000): convert ints to floats, compute MULA.S + MADD.S + CVT.W.S, fall into loop!
    // Block 2 (self-loop @ 0x0010_0030): accumulate $f1 += $f2 while $f1 < $f3 using C.LT.S + BC1T!
    let setup_prog: &[u32] = &[
        i_type(0x09, 0, 8, 5),                                // $t0 = 5
        i_type(0x09, 0, 9, 3),                                // $t1 = 3
        i_type(0x09, 0, 10, 20),                              // $t2 = 20
        (0x11 << 26) | (0x04 << 21) | (8 << 16) | (1 << 11),  // mtc1 $t0, $f1
        (0x11 << 26) | (0x04 << 21) | (9 << 16) | (2 << 11),  // mtc1 $t1, $f2
        (0x11 << 26) | (0x04 << 21) | (10 << 16) | (3 << 11), // mtc1 $t2, $f3
        cvt_s_w(1, 1),                                        // cvt.s.w $f1, $f1 (5.0)
        cvt_s_w(2, 2),                                        // cvt.s.w $f2, $f2 (3.0)
        cvt_s_w(3, 3),                                        // cvt.s.w $f3, $f3 (20.0)
        cop1_s(2, 1, 0, 0x1A),                                // mula.s  $f1, $f2  -> ACC = 15.0
        cop1_s(2, 2, 4, 0x1C), // madd.s  $f4, $f2, $f2 -> $f4 = 15.0 + 9.0 = 24.0
        cop1_s(0, 4, 5, 0x24), // cvt.w.s $f5, $f4  -> int 24
        (0x11 << 26) | (11 << 16) | (5 << 11), // mfc1 $t3, $f5     -> 24
        // Self-chained FPU loop (starts at index 13 = 0x0010_0034):
        //   add.s  $f1, $f1, $f2     (5 -> 8 -> 11 -> 14 -> 17 -> 20)
        //   c.lt.s $f1, $f3          ($f1 < 20.0)
        //   bc1t   -3                (branch back to add.s!)
        //   addiu  $t4, $t4, 1       (delay slot: counts 5 loop iterations!)
        cop1_s(2, 1, 1, 0x00),
        cop1_s(3, 1, 0, 0x34), // c.lt.s $f1, $f3
        bc1t(-3),
        i_type(0x09, 12, 12, 1), // delay slot: $t4 += 1
        i_type(0x09, 0, 13, 99), // post-loop marker $t5 = 99
    ];

    let setup = || -> Ps2Machine {
        let mut m = Ps2Machine::new();
        let base = 0x0010_0000usize;
        for (i, &w) in setup_prog.iter().enumerate() {
            m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        m.ee.reset_for_elf(base as u32);
        m
    };

    // 1. Reference interpreter (run until PC reaches end of program)
    let end_pc = 0x0010_0000u32 + (setup_prog.len() as u32) * 4;
    let mut m_interp = setup();
    while m_interp.ee.pc < end_pc {
        m_interp.step();
    }

    // 2. Tier-1 Micro-IR JIT
    let mut m_ir = setup();
    let mut ir = BlockCache::new();
    while m_ir.ee.pc < end_pc {
        ir.execute_block(&mut m_ir);
    }

    // 3. Tier-2 Native x86_64 SSE Dynarec (with native self-loop chaining on BC1T!)
    let mut m_native = setup();
    let mut native = NativeJit::new(256 * 1024).expect("NativeJit");
    while m_native.ee.pc < end_pc {
        native.execute_block(&mut m_native);
    }

    assert_eq!(
        native.stats.fallback_ops_emitted, 0,
        "all M9 COP1 MULA/MADD/CVT/C.LT/BC1T ops must compile natively with 0 fallbacks!"
    );
    assert!(
        native.stats.self_chained_loops >= 1,
        "BC1T backward loop must trigger native x86_64 self-loop chaining"
    );
    assert_eq!(m_native.ee.gpr, m_interp.ee.gpr);
    assert_eq!(m_ir.ee.gpr, m_interp.ee.gpr);
    assert_eq!(m_native.ee.fpu_acc.to_bits(), m_interp.ee.fpu_acc.to_bits());
    assert_eq!(m_native.ee.fcr31, m_interp.ee.fcr31);
    for i in 0..32 {
        assert_eq!(
            m_native.ee.fpr[i].to_bits(),
            m_interp.ee.fpr[i].to_bits(),
            "FPR $f{i} mismatch"
        );
    }
    assert_eq!(m_native.ee.gpr_u32(11), 24); // CVT.W.S(MADD.S) = 24
    assert_eq!(m_native.ee.gpr_u32(12), 5); // 5 BC1T loop iterations
    assert_eq!(m_native.ee.gpr_u32(13), 99); // post-loop marker
    assert_eq!(m_native.ee.fpr[1], 20.0);
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn native_x86_64_ee_jit_64bit_shifts_daddiu_lwu_and_div_divu_parity() {
    use ps2_jit::{BlockCache, NativeJit};

    let r_type = |rs: u32, rt: u32, rd: u32, sa: u32, funct: u32| -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
    };
    let i_type = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    };

    let program: &[u32] = &[
        i_type(0x0F, 0, 8, 0x0020), // lui $t0, 0x0020
        i_type(0x19, 0, 9, -100),   // daddiu $t1, $zero, -100 (64-bit!)
        i_type(0x09, 0, 10, 7),     // addiu $t2, $zero, 7
        // 64-bit shifts: DSLL, DSRL, DSRA, DSLL32, DSRL32, DSRA32
        r_type(0, 10, 11, 4, 0x38), // dsll   $t3, $t2, 4   (= 112)
        r_type(0, 11, 12, 2, 0x3A), // dsrl   $t4, $t3, 2   (= 28)
        r_type(0, 9, 13, 2, 0x3B),  // dsra   $t5, $t1, 2   (= -25)
        r_type(0, 10, 14, 1, 0x3C), // dsll32 $t6, $t2, 1   (= 7 << 33)
        r_type(0, 14, 15, 1, 0x3E), // dsrl32 $t7, $t6, 1   (= 7)
        r_type(0, 9, 16, 0, 0x3F),  // dsra32 $s0, $t1, 0   (= -1)
        // Fastmem LWU (zero-extended 32-bit load of 0xDEAD_BEEF)
        i_type(0x27, 8, 17, 0), // lwu $s1, 0($t0) -> 0x0000_0000_DEAD_BEEF
        // DIV normal: -100 / 7 -> lo = -14, hi = -2
        r_type(9, 10, 0, 0, 0x1A), // div $t1, $t2
        r_type(0, 0, 18, 0, 0x12), // mflo $s2 (-14)
        r_type(0, 0, 19, 0, 0x10), // mfhi $s3 (-2)
        // DIV by zero (positive num): 7 / 0 -> lo = -1, hi = 7
        r_type(10, 0, 0, 0, 0x1A), // div $t2, $zero
        r_type(0, 0, 20, 0, 0x12), // mflo $s4 (-1)
        r_type(0, 0, 21, 0, 0x10), // mfhi $s5 (7)
        // DIV overflow: i32::MIN / -1 -> lo = sign_ext(i32::MIN), hi = 0
        i_type(0x0F, 0, 22, 0x8000u16 as i16), // $s6 = 0xFFFF_FFFF_8000_0000 (i32::MIN)
        i_type(0x09, 0, 23, -1),               // $s7 = -1
        r_type(22, 23, 0, 0, 0x1A),            // div $s6, $s7
        r_type(0, 0, 24, 0, 0x12),             // mflo $t8
        r_type(0, 0, 25, 0, 0x10),             // mfhi $t9 (0)
        // DIVU normal: 0xDEAD_BEEF / 7
        r_type(17, 10, 0, 0, 0x1B), // divu $s1, $t2
        r_type(0, 0, 2, 0, 0x12),   // mflo $v0
        r_type(0, 0, 3, 0, 0x10),   // mfhi $v1
    ];

    let setup = || -> Ps2Machine {
        let mut m = Ps2Machine::new();
        let base = 0x0010_0000usize;
        for (i, &w) in program.iter().enumerate() {
            m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        m.mem.ram_mut()[0x0020_0000..0x0020_0004].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        m.ee.reset_for_elf(base as u32);
        m
    };

    let mut m_interp = setup();
    for _ in 0..program.len() {
        m_interp.step();
    }
    let mut m_ir = setup();
    let mut ir = BlockCache::new();
    ir.execute_block(&mut m_ir);
    let mut m_native = setup();
    let mut native = NativeJit::new(256 * 1024).expect("NativeJit");
    native.execute_block(&mut m_native);

    assert_eq!(
        native.stats.fallback_ops_emitted, 0,
        "all M10 64-bit shifts, DADDIU, LWU, and DIV/DIVU ops must compile natively with 0 fallbacks!"
    );
    assert_eq!(m_native.ee.gpr, m_interp.ee.gpr);
    assert_eq!(m_native.ee.hi, m_interp.ee.hi);
    assert_eq!(m_native.ee.lo, m_interp.ee.lo);
    assert_eq!(m_ir.ee.gpr, m_interp.ee.gpr);
    assert_eq!(m_native.ee.gpr_u64(17), 0x0000_0000_DEAD_BEEF); // LWU zero-extended!
    assert_eq!(m_native.ee.gpr_i64(18), -14);
    assert_eq!(m_native.ee.gpr_i64(19), -2);
    assert_eq!(m_native.ee.gpr_u64(20), u64::MAX);
    assert_eq!(m_native.ee.gpr_u64(21), 7);
    assert_eq!(m_native.ee.gpr_i32(24), i32::MIN);
    assert_eq!(m_native.ee.gpr_u64(25), 0);
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn native_x86_64_iop_r3000a_dynarec_fastmem_self_loop_and_mmio_post2_parity() {
    use ps2_jit::IopNativeJit;

    let i_type = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    };
    let r_type = |rs: u32, rt: u32, rd: u32, sa: u32, funct: u32| -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
    };

    // IOP R3000A program @ 0x0000_1000:
    //   - Writes POST2 codes 0x01 and 0x02 to MMIO 0x1F80_2070 (tests slow-path MMIO fallback!)
    //   - Loops 16 times summing i*3 into $s0 and storing bytes/words to IOP RAM @ 0x0001_0000 (self-chained!)
    let prog: &[u32] = &[
        i_type(0x0F, 0, 8, 0x1F80),  // lui  $t0, 0x1F80
        i_type(0x09, 0, 9, 0x01),    // $t1 = 0x01
        i_type(0x28, 8, 9, 0x2070),  // sb   $t1, 0x2070($t0) -> IOP POST2 = 0x01
        i_type(0x09, 0, 9, 0x02),    // $t1 = 0x02
        i_type(0x28, 8, 9, 0x2070),  // sb   $t1, 0x2070($t0) -> IOP POST2 = 0x02
        i_type(0x0F, 0, 10, 0x0001), // $t2 = 0x0001_0000 (IOP RAM buffer)
        i_type(0x09, 0, 11, 16),     // $t3 = counter 16
        i_type(0x09, 0, 16, 0),      // $s0 = accumulator 0
        // Self-chained loop @ index 8 (0x0000_1020):
        r_type(16, 11, 16, 0, 0x21), // addu $s0, $s0, $t3
        i_type(0x28, 10, 11, 0),     // sb   $t3, 0($t2)
        i_type(0x09, 10, 10, 1),     // addiu $t2, $t2, 1
        i_type(0x09, 11, 11, -1),    // addiu $t3, $t3, -1
        i_type(0x05, 11, 0, -5),     // bne  $t3, $zero, -5 (back to addu!)
        0x0000_0000,                 // nop delay slot
        // Post-loop verify load via LBU & SW @ index 14 (0x0000_1038):
        i_type(0x0F, 0, 12, 0x0001), // $t4 = 0x0001_0000
        i_type(0x24, 12, 17, 0),     // lbu  $s1, 0($t4) (= 16)
        i_type(0x2B, 12, 16, 0x40),  // sw   $s0, 0x40($t4) (= 136)
    ];

    let setup = || -> Ps2Machine {
        let mut m = Ps2Machine::new();
        let base = 0x0000_1000usize;
        for (i, &w) in prog.iter().enumerate() {
            m.mem.iop_ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        m.iop.enabled = true;
        m.iop.pc = base as u32;
        m
    };

    let end_pc = 0x0000_1000u32 + (prog.len() as u32) * 4;

    let mut m_interp = setup();
    while m_interp.iop.pc < end_pc {
        m_interp.iop.step(
            &mut m_interp.mem,
            &mut m_interp.hw.sif,
            &mut m_interp.spu2,
            &mut m_interp.sio2,
            &mut m_interp.cdvd,
        );
    }

    let mut m_jit = setup();
    let mut iop_jit = IopNativeJit::new(256 * 1024).expect("IopNativeJit");
    while m_jit.iop.pc < end_pc {
        iop_jit.execute_block(&mut m_jit, 256);
    }

    assert_eq!(iop_jit.stats.fallback_ops_emitted, 0);
    assert!(
        iop_jit.stats.self_chained_loops >= 1,
        "IOP backward BNE loop must self-chain natively"
    );
    assert_eq!(m_jit.iop.gpr, m_interp.iop.gpr);
    assert_eq!(m_jit.iop.gpr[16], 136); // sum 1..=16 = 136
    assert_eq!(m_jit.iop.gpr[17], 16);
    assert_eq!(m_jit.iop.post_codes, vec![0x01, 0x02]);
    assert_eq!(
        u32::from_le_bytes(
            m_jit.mem.iop_ram()[0x0001_0040..0x0001_0044]
                .try_into()
                .unwrap()
        ),
        136
    );
}

#[test]
fn vulkan_dual_sampler_tex1_nearest_vs_bilinear_and_ee_stdout_boot_probe() {
    use ps2_gs::{GsState, VulkanGsRenderer};

    // 1. EE BIOS KPUTCHAR stdout (0x1000_F180) + EE POST code (0x1000_F130)
    let mut m = Ps2Machine::new();
    let i_type = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    };
    let mut prog = vec![i_type(0x0F, 0, 8, 0x1000)]; // lui $t0, 0x1000
    prog.push(i_type(0x09, 0, 9, 0xAA));
    prog.push(i_type(0x28, 8, 9, 0xF130u16 as i16)); // sb $t1, -0x0ED0($t0)? Wait: use ORI for 0xF130/0xF180!
    prog.clear();
    prog.push(i_type(0x0F, 0, 8, 0x1000)); // $t0 = 0x1000_0000
    prog.push(i_type(0x0D, 8, 10, 0xF130u16 as i16)); // $t2 = 0x1000_F130 (POST)
    prog.push(i_type(0x0D, 8, 11, 0xF180u16 as i16)); // $t3 = 0x1000_F180 (KPUTCHAR)
    prog.push(i_type(0x09, 0, 9, 0xAA));
    prog.push(i_type(0x28, 10, 9, 0)); // sb 0xAA -> EE POST
    for &ch in b"PS2-M10" {
        prog.push(i_type(0x09, 0, 9, ch as i16));
        prog.push(i_type(0x28, 11, 9, 0)); // sb ch -> EE KPUTCHAR
    }
    let base = 0x0010_0000usize;
    for (i, &w) in prog.iter().enumerate() {
        m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    m.ee.reset_for_elf(base as u32);
    for _ in 0..prog.len() {
        m.step();
    }
    assert_eq!(m.hw.ee_post_codes, vec![0xAA]);
    assert_eq!(m.hw.ee_stdout, "PS2-M10");

    // 2. Vulkan hardware dual-sampler TEX1_1: NEAREST vs LINEAR bilinear filtering on RTX GPU
    if let Ok(mut vk) = VulkanGsRenderer::new(320, 224) {
        let mut gs = GsState::new();
        // 2x1 high-contrast swizzled PSMCT32 texture at tbp=0x400: texel(0,0)=Red, texel(1,0)=Blue
        let tbp = 0x0400usize;
        let p00 = ps2_gs::swizzle::addr_psmct32_blk(tbp, 1, 0, 0);
        let p10 = ps2_gs::swizzle::addr_psmct32_blk(tbp, 1, 1, 0);
        gs.vram_mut()[p00..p00 + 4].copy_from_slice(&[255, 0, 0, 0xFF]);
        gs.vram_mut()[p10..p10 + 4].copy_from_slice(&[0, 0, 255, 0xFF]);
        // TEX0_1: tbp=0x400, tbw=1, psm=0 (PSMCT32), tw=1 (2px), th=0 (1px)
        let tex0: u64 = (tbp as u64) | (1u64 << 14) | (1u64 << 26);
        gs.write_internal_reg(0x06, tex0);
        gs.write_internal_reg(0x00, 0x0006 | (1 << 4)); // Sprite + TME=1
        gs.write_internal_reg(0x01, 0x80FF_FFFF); // White modulate
        let xyz = |x: u64, y: u64| -> u64 { ((x << 4) & 0xFFFF) | (((y << 4) & 0xFFFF) << 16) };
        let st = |s: f32, t: f32| -> u64 { (s.to_bits() as u64) | ((t.to_bits() as u64) << 32) };

        // Left sprite (10..110, 20..80) with TEX1_1.mmag = 0 (NEAREST)
        gs.write_internal_reg(0x14, 0);
        gs.write_internal_reg(0x02, st(0.0, 0.5));
        gs.write_internal_reg(0x05, xyz(10, 20));
        gs.write_internal_reg(0x02, st(1.0, 0.5));
        gs.write_internal_reg(0x05, xyz(110, 80));

        // Right sprite (160..260, 20..80) with TEX1_1.mmag = 1 (LINEAR bilinear!)
        gs.write_internal_reg(0x14, 1 << 5);
        gs.write_internal_reg(0x02, st(0.0, 0.5));
        gs.write_internal_reg(0x05, xyz(160, 20));
        gs.write_internal_reg(0x02, st(1.0, 0.5));
        gs.write_internal_reg(0x05, xyz(260, 80));

        let mut rgba = Vec::new();
        vk.render_scene(&gs, Some(&mut rgba))
            .expect("Vulkan dual-sampler render");
        let px = |x: usize, y: usize| -> [u8; 3] {
            let i = (y * 320 + x) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2]]
        };
        // Midpoint of LINEAR sprite (x=210, u=0.5) must be bilinearly blended (~127, 0, ~127)!
        let lin_mid = px(210, 50);
        assert!(
            lin_mid[0] >= 80 && lin_mid[2] >= 80,
            "TEX1_1 LINEAR sampler must bilinearly blend red & blue at midpoint, got {lin_mid:?}"
        );
        // NEAREST sprite at x=35 (u=0.25) must stay pure red, x=85 (u=0.75) pure blue
        let near_l = px(35, 50);
        let near_r = px(85, 50);
        assert!(
            near_l[0] >= 240 && near_l[2] <= 10,
            "NEAREST left expected red, got {near_l:?}"
        );
        assert!(
            near_r[2] >= 240 && near_r[0] <= 10,
            "NEAREST right expected blue, got {near_r:?}"
        );
    }
}

#[test]
fn bios_sif_chain_cop2_macro_and_gs_fbmsk_context2_integration() {
    let mut m = Ps2Machine::new();

    // 1. Bidirectional SIF1 (EE ch6 chain -> IOP ch10 chain + DICR2) & SIF0 (IOP ch9 chain -> EE ch5 chain)
    let ee_payload = [0xCAFE_BABEu32, 0x1122_3344, 0x5566_7788, 0x99AA_BBCC];
    // EE SIF1 chain packet at 0x0010_0000: END tag (qwc=2):
    //   QW0 = IOP dest tag: w0 = 0x8001_2000 (madr=0x12000 | END), w1 = 4 words
    //   QW1 = payload
    let w32_ee = |m: &mut Ps2Machine, addr: usize, v: u32| {
        m.mem.ram_mut()[addr..addr + 4].copy_from_slice(&v.to_le_bytes());
    };
    w32_ee(&mut m, 0x0010_0000, 0x7000_0002); // EE END tag, qwc=2
    w32_ee(&mut m, 0x0010_0004, 0);
    w32_ee(&mut m, 0x0010_0010, 0x8001_2000); // IOP SIF1 tag: dest=0x12000, END
    w32_ee(&mut m, 0x0010_0014, 4); // 4 words
    for (i, &w) in ee_payload.iter().enumerate() {
        w32_ee(&mut m, 0x0010_0020 + i * 4, w);
    }
    // Arm IOP DMA ch10 (SIF1 chain receiver: 0x4100_0300) and unmask DICR2
    m.iop.write32(
        0x1F80_1574,
        0x00FF_0000,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.iop.write32(
        0x1F80_1538,
        0x4100_0300,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    assert_ne!(
        m.iop.dma_sif1.chcr & (1 << 24),
        0,
        "IOP SIF1 chain channel must stay armed while FIFO is empty"
    );
    // Fire EE DMAC ch6 (SIF1 chain mode: MOD=1, STR=1 -> 0x104)
    m.dmac.write32(
        0xC430,
        0x0010_0000,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32(
        0xC400,
        0x0000_0104,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.pump_events();
    assert_eq!(
        m.iop.dma_sif1.chcr & (1 << 24),
        0,
        "IOP SIF1 chain must finish"
    );
    assert_ne!(m.iop.dicr2 & (1 << 27), 0, "DICR2 ch10 flag must be raised");
    for (i, &exp) in ee_payload.iter().enumerate() {
        let off = 0x0001_2000 + i * 4;
        let got = u32::from_le_bytes(m.mem.iop_ram()[off..off + 4].try_into().unwrap());
        assert_eq!(got, exp);
    }

    // Arm EE DMAC ch5 (SIF0 chain receiver) and send 1 QW back from IOP ch9 (0x4100_0301)
    m.dmac.write32(
        0xC000,
        0x0000_0104,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    assert_ne!(m.dmac.channels[5].chcr & (1 << 8), 0);
    let w32_iop = |m: &mut Ps2Machine, addr: usize, v: u32| {
        m.mem.iop_ram_mut()[addr..addr + 4].copy_from_slice(&v.to_le_bytes());
    };
    // IOP ch9 tag at 0x0001_3000: src=0x12000 | END, words=4, EE tag=(END qwc=1, madr=0x0012_0000)
    w32_iop(&mut m, 0x0001_3000, 0x8001_2000);
    w32_iop(&mut m, 0x0001_3004, 4);
    w32_iop(&mut m, 0x0001_3008, 0x7000_0001);
    w32_iop(&mut m, 0x0001_300C, 0x0012_0000);
    m.iop.write32(
        0x1F80_152C,
        0x0001_3000,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.iop.write32(
        0x1F80_1528,
        0x4100_0301,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.pump_events();
    assert_eq!(
        m.dmac.channels[5].chcr & (1 << 8),
        0,
        "EE SIF0 chain must finish"
    );
    assert_ne!(m.dmac.d_stat & (1 << 5), 0, "EE DMAC CIS5 must be set");
    for (i, &exp) in ee_payload.iter().enumerate() {
        let off = 0x0012_0000 + i * 4;
        let got = u32::from_le_bytes(m.mem.ram()[off..off + 4].try_into().unwrap());
        assert_eq!(got, exp);
    }

    // 2. VU0 COP2 Macro Mode VDIV + VMOVE (perspective division used by OSDSYS 3D towers!)
    m.vu0.vf[1] = [10.0, 20.0, 30.0, 2.0];
    m.vu0.vf[2] = [0.0, 0.0, 0.0, 4.0];
    // VDIV Q, vf1.x, vf2.w: op=0x12, rs=0x1F (fsf=0, ftf=3 -> bits 21..25 = 0b11000 | 0x10), ft=2, fs=1, sub=0x38 (fd=0x0E, op6=0x3C)
    let vdiv = (0x12 << 26) | (0x1C << 21) | (2 << 16) | (1 << 11) | (0x0E << 6) | 0x3C;
    m.vu0.exec_macro(vdiv);
    assert!(
        (m.vu0.q - 2.5).abs() < 1e-5,
        "COP2 VDIV 10.0/4.0 must set Q=2.5"
    );

    // 3. GS FBMSK protection (Z-clear sprite with FBMSK=0xFFFF_FFFF must preserve existing color!)
    m.gs.write_internal_reg(0x4C, 5u64 << 16); // FRAME_1: fbp=0, fbw=5 (320px), fbmsk=0
    m.gs.write_internal_reg(0x00, 0x0006); // Sprite
    m.gs.write_internal_reg(0x01, 0x80EE_4422); // RGB=(0x22, 0x44, 0xEE)
    let xyz = |x: u64, y: u64| -> u64 { ((x << 4) & 0xFFFF) | (((y << 4) & 0xFFFF) << 16) };
    m.gs.write_internal_reg(0x05, xyz(0, 0));
    m.gs.write_internal_reg(0x05, xyz(32, 32));
    // Now set FBMSK=0xFFFF_FFFF and draw a black sprite over (0..32, 0..32)
    m.gs.write_internal_reg(0x4C, (5u64 << 16) | (0xFFFF_FFFFu64 << 32));
    m.gs.write_internal_reg(0x01, 0x8000_0000);
    m.gs.write_internal_reg(0x05, xyz(0, 0));
    m.gs.write_internal_reg(0x05, xyz(32, 32));
    let mut rgba = Vec::new();
    m.gs.scanout_rgba(&mut rgba);
    let idx = (16 * 320 + 16) * 4;
    assert_eq!(
        &rgba[idx..idx + 3],
        &[0x22, 0x44, 0xEE],
        "GS FBMSK=0xFFFF_FFFF must preserve color pixels during Z-clear passes"
    );
}

#[test]
fn gs_exact_swizzle_psmct24_psmt4_csm1_clut_and_ee_bc1fl_nullification() {
    use ps2_core::Ps2Machine;

    let mut m = Ps2Machine::new();
    m.gs.write_internal_reg(0x4C, 5u64 << 16); // FRAME_1: fbp=0, fbw=5 (320px), PSMCT32

    // 1. PSMCT24 (0x01) 3-byte streaming HWREG upload at tbp=0x20000 (block 0x200)
    // Upload 4x2 pixels = 8 RGB24 pixels = 24 bytes = 3 x 64-bit HWREG writes!
    let tbp_blk = 0x200u64;
    let bitblt_24 = (tbp_blk << 32) | (1u64 << 48) | (0x01u64 << 56);
    m.gs.write_internal_reg(0x50, bitblt_24);
    m.gs.write_internal_reg(0x51, 0); // TRXPOS (0,0)
    m.gs.write_internal_reg(0x52, 4u64 | (2u64 << 32)); // TRXREG 4x2
    m.gs.write_internal_reg(0x53, 0); // TRXDIR Host->Local
    let rgb24: [u8; 24] = [
        0xE0, 0x10, 0x20, 0x10, 0xE0, 0x30, 0x20, 0x30, 0xE0, 0xFF, 0xEE, 0x00, // row 0
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, // row 1
    ];
    for chunk in rgb24.as_chunks::<8>().0 {
        m.gs.write_internal_reg(0x54, u64::from_le_bytes(*chunk));
    }
    // Sample with TEX0_1: psm=0x01 (PSMCT24), tw=2 (4), th=1 (2), TEXA=(0x80, 0x80)
    m.gs.write_internal_reg(0x3B, 0x80u64 | (0x80u64 << 32));
    let tex0_24 =
        tbp_blk | (1u64 << 14) | (0x01u64 << 20) | (2u64 << 26) | (1u64 << 30) | (1u64 << 34);
    m.gs.write_internal_reg(0x06, tex0_24);
    assert_eq!(
        m.gs.read_texel_at(&m.gs.tex0_1, 0, 0),
        [0xE0, 0x10, 0x20, 0x80]
    );
    assert_eq!(
        m.gs.read_texel_at(&m.gs.tex0_1, 3, 0),
        [0xFF, 0xEE, 0x00, 0x80]
    );
    assert_eq!(
        m.gs.read_texel_at(&m.gs.tex0_1, 2, 1),
        [0x77, 0x88, 0x99, 0x80]
    );

    // 2. PSMT4 (0x14) upload + PSMCT32 8x2 CSM1 CLUT upload via HWREG + PRIM.FST=1 UV sprite
    let clut_blk = 0x300u64;
    m.gs.write_internal_reg(0x50, (clut_blk << 32) | (1u64 << 48)); // PSMCT32, DBW=1
    m.gs.write_internal_reg(0x51, 0);
    m.gs.write_internal_reg(0x52, 8u64 | (2u64 << 32)); // 8x2 = 16 CLUT entries
    m.gs.write_internal_reg(0x53, 0);
    for i in 0..8u64 {
        let c0 = 0x8000_0000u32 | ((i as u32 * 2 * 16) << 16) | 0x0000_00FF;
        let c1 = 0x8000_0000u32 | (((i as u32 * 2 + 1) * 16) << 16) | 0x0000_FF00;
        m.gs.write_internal_reg(0x54, (c0 as u64) | ((c1 as u64) << 32));
    }
    let tex4_blk = 0x320u64;
    m.gs.write_internal_reg(0x50, (tex4_blk << 32) | (1u64 << 48) | (0x14u64 << 56)); // PSMT4
    m.gs.write_internal_reg(0x51, 0);
    m.gs.write_internal_reg(0x52, 16u64 | (1u64 << 32)); // 16x1 nibbles = 8 bytes = 1 HWREG write
    m.gs.write_internal_reg(0x53, 0);
    // Nibbles: [0, 1, 2, 3, ..., 15]
    m.gs.write_internal_reg(0x54, 0xFEDC_BA98_7654_3210);
    // TEX0_1: psm=0x14 (PSMT4), tw=4 (16), th=0 (1), tcc=1, tfx=1 (DECAL), cbp=clut_blk, cpsm=0, cld=1
    let tex0_4 = tex4_blk
        | (1u64 << 14)
        | (0x14u64 << 20)
        | (4u64 << 26)
        | (1u64 << 34)
        | (1u64 << 35)
        | (clut_blk << 37)
        | (1u64 << 61);
    m.gs.write_internal_reg(0x06, tex0_4);
    assert_eq!(
        m.gs.read_texel_at(&m.gs.tex0_1, 9, 0),
        [0x00, 0xFF, 0x90, 0x80]
    );

    // 3. EE COP1 BC1FL (branch-likely when FPU condition=false -> MUST nullify delay slot when FPU cond=true!)
    let mut cpu_m = Ps2Machine::new();
    let prog: [u32; 4] = [
        (0x11 << 26) | (0x08 << 21) | (0x02 << 16) | 2, // bc1fl +2 (not taken!)
        0x2408_0099, // delay slot: addiu $t0, $zero, 0x99 (MUST be nullified!)
        0x2409_0042, // target/fallthrough: addiu $t1, $zero, 0x42
        0x0000_0000, // nop
    ];
    for (i, &w) in prog.iter().enumerate() {
        let off = 0x0010_0000 + i * 4;
        cpu_m.mem.ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    cpu_m.ee.reset_for_elf(0x0010_0000);
    cpu_m.ee.fcr31 = 1 << 23; // FPU condition = TRUE -> BC1FL must NOT branch AND must NULLIFY delay slot!
    cpu_m.step(); // BC1FL not taken -> skips delay slot -> lands at 0x0010_0008
    assert_eq!(cpu_m.ee.pc, 0x0010_0008);
    assert_eq!(
        cpu_m.ee.gpr_u32(8),
        0,
        "BC1FL not-taken MUST nullify delay slot"
    );
    cpu_m.step();
    assert_eq!(cpu_m.ee.gpr_u32(9), 0x42);
}

#[test]
fn streaming_iso_file_read_dvd_2064_dma_and_eeload_fast_boot_patch() {
    use ps2_core::{Ps2Machine, build_builtin_demo_elf, build_synthetic_ps2_iso};

    let elf = build_builtin_demo_elf();
    let iso_bytes = build_synthetic_ps2_iso("TEST_DVD_STREAM", &elf);
    let tmp_path =
        std::env::temp_dir().join(format!("pcsx2_rs_stream_test_{}.iso", std::process::id()));
    std::fs::write(&tmp_path, &iso_bytes).expect("write temp synthetic ISO");

    let mut m = Ps2Machine::new();
    let disc = m
        .mount_iso_file(&tmp_path)
        .expect("streaming mount_iso_file");
    assert_eq!(disc.volume_id, "TEST_DVD_STREAM");
    assert_eq!(m.cdvd.disc_serial, "SLUS99999");

    // 1. Arm IOP DMA ch3 (CDVD) BEFORE issuing ReadDVD (0x08) -> must pump 2064-byte raw DVD sector on N_CMD!
    m.iop.write32(
        0x1F80_10B0,
        0x0002_0000,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.iop.write32(
        0x1F80_10B4,
        (1u32 << 16) | 516, // 1 block x 516 words = 2064 bytes
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.iop.write32(
        0x1F80_10B8,
        0x4100_0200, // armed before N_CMD
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    assert_ne!(
        m.iop.dma_cdvd.chcr & (1 << 24),
        0,
        "CDVD DMA ch3 must stay armed until N_CMD fills buffer"
    );
    // Issue ReadDVD (N-cmd 0x08) for sector 16 (PVD), count=1
    for b in 16u32.to_le_bytes().into_iter().chain(1u32.to_le_bytes()) {
        m.iop.write8(
            0x1F40_2005,
            b,
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
    }
    m.iop.write8(
        0x1F40_2004,
        0x08,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    assert_eq!(
        m.iop.dma_cdvd.chcr & (1 << 24),
        0,
        "ReadDVD must pump armed CDVD DMA ch3 immediately"
    );
    // Verify 12-byte DVD header + 2048-byte PVD payload ('CD001' at +12+1)
    let iop_ram = m.mem.iop_ram();
    assert_eq!(iop_ram[0x0002_0000], 0x20, "DVD sector header byte 0");
    assert_eq!(
        &iop_ram[0x0002_0000 + 12 + 1..0x0002_0000 + 12 + 6],
        b"CD001",
        "PVD user data must land at offset +12 inside 2064-byte DVD sector"
    );

    // 2. Authentic EELOAD FastBoot string patch at 0x0008_2000..0x000A_2000
    let target = m.enable_fast_boot().expect("enable_fast_boot");
    assert_eq!(target, r"cdrom0:\SLUS_999.99;1");
    let needle = b"rom0:OSDSYS\0";
    m.mem.ram_mut()[0x0008_5000..0x0008_5000 + needle.len()].copy_from_slice(needle);
    m.ee.pc = 0x0008_2000;
    m.maybe_apply_eeload_fast_boot();
    assert_eq!(
        &m.mem.ram()[0x0008_5000..0x0008_5000 + target.len()],
        target.as_bytes()
    );
    assert_eq!(m.mem.ram()[0x0008_5000 + target.len()], 0);

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn sio2_dma_dualshock2_pressure_ipu_to_from_dma_and_vulkan_dynamic_resize() {
    use ps2_core::{Ps2Machine, sio2::button};
    use ps2_gs::{GsState, VulkanGsRenderer};

    let mut m = Ps2Machine::new();

    // 1. SIO2 DMA11 (SIO2in) + DMA12 (SIO2out) + CTRL=0x3BD (SIO2MAN_RESET | START_TRANSFER)
    // Enable DualShock 2 0x79 pressure mode (0x4F), then poll 0x42 with CROSS held!
    let pkt_4f: [u8; 9] = [0x01, 0x4F, 0x00, 0xFF, 0xFF, 0x03, 0x00, 0x00, 0x00];
    let pkt_42: [u8; 21] = {
        let mut p = [0u8; 21];
        p[0] = 0x01;
        p[1] = 0x42;
        p
    };
    m.sio2.pad0.set_button(button::CROSS, true);
    let reply_4f = m.sio2.pad0.process_packet(&pkt_4f);
    assert_eq!(reply_4f[2], 0x5A);
    assert_eq!(reply_4f[8], 0x5A);
    assert!(m.sio2.pad0.pressure_mode);

    // Put pkt_42 in IOP RAM at 0x10000 and arm DMA11 (bs=8 words=32B, ba=1) + DMA12 -> 0x10100
    m.mem.iop_ram_mut()[0x10000..0x10000 + 21].copy_from_slice(&pkt_42);
    // SEND3[0]: port=0, in_len=21 (bits 8..16), out_len=21 (bits 18..26)
    let send3_0 = (21u32 << 8) | (21u32 << 18);
    m.iop.write32(
        0x1F80_8200,
        send3_0,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    // Arm DMA12 (SIO2out) BEFORE CTRL=0x3BD
    m.iop.write32(
        0x1F80_1550,
        0x10100,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.iop.write32(
        0x1F80_1554,
        (1 << 16) | 8,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.iop.write32(
        0x1F80_1558,
        0x4100_0200,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    // Run DMA11 (SIO2in)
    m.iop.write32(
        0x1F80_1540,
        0x10000,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.iop.write32(
        0x1F80_1544,
        (1 << 16) | 8,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    m.iop.write32(
        0x1F80_1548,
        0x4100_0201,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    // Trigger SIO2_CTRL = 0x3BD (must NOT clear fifo_in before executing!)
    m.iop.write32(
        0x1F80_8268,
        0x03BD,
        &mut m.mem,
        &mut m.hw.sif,
        &mut m.spu2,
        &mut m.sio2,
        &mut m.cdvd,
    );
    assert_eq!(m.sio2.recv1, 0x0000_1100);
    assert_eq!(m.mem.iop_ram()[0x10101], 0x79, "DualShock2 0x79 mode ID");
    assert_eq!(m.mem.iop_ram()[0x10102], 0x5A);
    let btn_word = u16::from_le_bytes([m.mem.iop_ram()[0x10103], m.mem.iop_ram()[0x10104]]);
    assert_eq!(
        btn_word & button::CROSS,
        0,
        "CROSS must be active-low pressed"
    );
    assert_eq!(
        m.mem.iop_ram()[0x10109 + 6],
        0xFF,
        "CROSS pressure byte must be 0xFF"
    );
    assert_eq!(
        m.mem.iop_ram()[0x10109 + 5],
        0x00,
        "CIRCLE pressure byte must be 0x00"
    );

    // 2. IPU MPEG-2 FDEC BUSY flow control + toIPU DMA ch4 (0x1000_B400)
    m.hw.write32(0x2000, 0x4000_0000); // FDEC(0) on empty FIFO -> BUSY=1!
    assert_ne!(
        m.hw.read32(0x2010) & (1 << 31),
        0,
        "IPU_CTRL.BUSY must stall when FIFO empty"
    );
    // Place MPEG-2 sequence header start code 0x0000_01B3 in EE RAM at 0x0015_0000 and DMA via toIPU
    let mpeg_hdr: [u8; 16] = [
        0x00, 0x00, 0x01, 0xB3, 0x28, 0x01, 0xE0, 0x14, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    m.mem.ram_mut()[0x0015_0000..0x0015_0010].copy_from_slice(&mpeg_hdr);
    m.dmac.write32_with_ipu(
        0xB410,
        0x0015_0000,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32_with_ipu(
        0xB420,
        1,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32_with_ipu(
        0xB400,
        0x0101,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    assert_eq!(
        m.hw.read32(0x2010) & (1 << 31),
        0,
        "toIPU refill must resolve pending FDEC"
    );
    assert_eq!(
        m.hw.read32(0x2000),
        0x0000_01B3,
        "FDEC must latch MPEG-2 start code 0x000001B3"
    );
    assert_ne!(
        m.hw.read32(0x2010) & (1 << 15),
        0,
        "IPU_CTRL.SCD must detect 0x000001 start code"
    );

    // 3. Vulkan Dynamic Resolution Resize (320x224 -> 640x256 -> 512x512)
    if let Ok(mut vk) = VulkanGsRenderer::new(320, 224) {
        let mut gs = GsState::new();
        gs.fb_width = 640;
        gs.fb_height = 256;
        gs.write_internal_reg(0x40, (639u64 << 16) | (255u64 << 48));
        gs.write_internal_reg(0x00, 0x0006); // Sprite
        gs.write_internal_reg(0x01, 0x80FF_8020);
        gs.write_internal_reg(0x05, 0);
        gs.write_internal_reg(
            0x05,
            ((640u64 << 4) & 0xFFFF) | (((256u64 << 4) & 0xFFFF) << 16),
        );
        let mut rgba = Vec::new();
        let tris = vk
            .render_scene(&gs, Some(&mut rgba))
            .expect("Vulkan dynamic resize 640x256");
        assert_eq!(tris, 2);
        assert_eq!(vk.stats.width, 640);
        assert_eq!(vk.stats.height, 256);
        assert_eq!(rgba.len(), 640 * 256 * 4);
        let center = (128 * 640 + 320) * 4;
        assert_eq!(&rgba[center..center + 3], &[0x20, 0x80, 0xFF]);

        // Resize again to Yakuza's 512x512 PAL resolution
        gs.clear_frame_capture();
        gs.fb_width = 512;
        gs.fb_height = 512;
        gs.write_internal_reg(0x40, (511u64 << 16) | (511u64 << 48));
        gs.write_internal_reg(0x01, 0x8020_FF40);
        gs.write_internal_reg(0x05, 0);
        gs.write_internal_reg(
            0x05,
            ((512u64 << 4) & 0xFFFF) | (((512u64 << 4) & 0xFFFF) << 16),
        );
        vk.render_scene(&gs, Some(&mut rgba))
            .expect("Vulkan dynamic resize 512x512");
        assert_eq!(vk.stats.width, 512);
        assert_eq!(vk.stats.height, 512);
        assert_eq!(rgba.len(), 512 * 512 * 4);
        let c2 = (256 * 512 + 256) * 4;
        assert_eq!(&rgba[c2..c2 + 3], &[0x40, 0xFF, 0x20]);
    }
}

#[test]
fn vulkan_multi_texture_lru_cache_reverse_subtract_and_lines_on_gpu() {
    use ps2_gs::{GsState, VulkanGsRenderer, probe_vulkan, software::reg as gs_reg};

    if !probe_vulkan().available {
        return;
    }

    let mut gs = GsState::new();
    gs.write_priv(0x0070, 0); // DISPFB1 -> fbp = 0x0 (enables VBlank double-buffer presentation)

    // Texture A: 8x8 PSMT8 + CLUT A (CLD=1, emerald #10E880, PS2 opaque alpha 0x80)
    let tbp_a = 2048u64; // 0x80000
    let cbp_a = 2112u64; // 0x84000
    let clut_a = ps2_gs::swizzle::addr_clut32_csm1(cbp_a as usize, 1, false);
    gs.vram_mut()[clut_a..clut_a + 4].copy_from_slice(&[0x10, 0xE8, 0x80, 0x80]);
    for y in 0..8 {
        for x in 0..8 {
            let off = ps2_gs::swizzle::addr_psmt8_blk(tbp_a as usize, 1, x, y);
            gs.vram_mut()[off] = 1;
        }
    }

    // Texture B: 8x8 PSMT8 + CLUT B (CLD=1, coral #F04060, different CBP!)
    let tbp_b = 2176u64; // 0x88000
    let cbp_b = 2240u64; // 0x8C000
    let clut_b = ps2_gs::swizzle::addr_clut32_csm1(cbp_b as usize, 2, false);
    gs.vram_mut()[clut_b..clut_b + 4].copy_from_slice(&[0xF0, 0x40, 0x60, 0x80]);
    for y in 0..8 {
        for x in 0..8 {
            let off = ps2_gs::swizzle::addr_psmt8_blk(tbp_b as usize, 1, x, y);
            gs.vram_mut()[off] = 2;
        }
    }

    // Texture C: 512x256 PSMCT32 (> 256x256!) cyan #20C0F0 at tbp_c = 4096 (0x100000)
    let tbp_c = 4096u64;
    for y in 0..256 {
        for x in 0..512 {
            let off = ps2_gs::swizzle::addr_psmct32_blk(tbp_c as usize, 8, x, y);
            gs.vram_mut()[off..off + 4].copy_from_slice(&[0x20, 0xC0, 0xF0, 0x80]);
        }
    }

    let xyz = |x: u64, y: u64| -> u64 { ((x << 4) & 0xFFFF) | (((y << 4) & 0xFFFF) << 16) };

    // 1. Bright blue backdrop (320x224)
    gs.write_internal_reg(gs_reg::PRIM, 6);
    gs.write_internal_reg(gs_reg::RGBAQ, 0x80D0_4020);
    gs.write_internal_reg(gs_reg::XYZ2, xyz(0, 0));
    gs.write_internal_reg(gs_reg::XYZ2, xyz(320, 224));

    // 2. Left sprite: Texture A (MODULATE TFX=0, TCC=1, CLD=1, neutral 0x80)
    let tex0_a = tbp_a
        | (1u64 << 14)
        | (0x13u64 << 20)
        | (3u64 << 26)
        | (3u64 << 30)
        | (1u64 << 34)
        | (cbp_a << 37)
        | (1u64 << 61);
    gs.write_internal_reg(gs_reg::TEX0_1, tex0_a);
    gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 4));
    gs.write_internal_reg(gs_reg::RGBAQ, 0x8080_8080);
    gs.write_internal_reg(gs_reg::UV, 0);
    gs.write_internal_reg(gs_reg::XYZ2, xyz(10, 40));
    gs.write_internal_reg(gs_reg::UV, (8 * 16) | ((8 * 16) << 16));
    gs.write_internal_reg(gs_reg::XYZ2, xyz(90, 120));

    // 3. Center sprite: Texture B (separate CLUT loaded after Texture A!)
    let tex0_b = tbp_b
        | (1u64 << 14)
        | (0x13u64 << 20)
        | (3u64 << 26)
        | (3u64 << 30)
        | (1u64 << 34)
        | (cbp_b << 37)
        | (1u64 << 61);
    gs.write_internal_reg(gs_reg::TEX0_1, tex0_b);
    gs.write_internal_reg(gs_reg::UV, 0);
    gs.write_internal_reg(gs_reg::XYZ2, xyz(110, 40));
    gs.write_internal_reg(gs_reg::UV, (8 * 16) | ((8 * 16) << 16));
    gs.write_internal_reg(gs_reg::XYZ2, xyz(190, 120));

    // 4. Right sprite: 512x256 PSMCT32 Texture C (DECAL TFX=1, TCC=1)
    let tex0_c = tbp_c
        | (8u64 << 14)
        | (9u64 << 26) // TW=9 -> 512
        | (8u64 << 30) // TH=8 -> 256
        | (1u64 << 34) // TCC=1
        | (1u64 << 35); // TFX=1 DECAL
    gs.write_internal_reg(gs_reg::TEX0_1, tex0_c);
    gs.write_internal_reg(gs_reg::UV, 0);
    gs.write_internal_reg(gs_reg::XYZ2, xyz(210, 40));
    gs.write_internal_reg(gs_reg::UV, (512 * 16) | ((256 * 16) << 16));
    gs.write_internal_reg(gs_reg::XYZ2, xyz(290, 120));

    // 5. Hardware LineStrip across y=160 in bright yellow (#FFE020)
    gs.write_internal_reg(gs_reg::PRIM, 2); // LINE_STRIP
    gs.write_internal_reg(gs_reg::RGBAQ, 0x8020_E0FF);
    gs.write_internal_reg(gs_reg::XYZ2, xyz(40, 160));
    gs.write_internal_reg(gs_reg::XYZ2, xyz(280, 160));

    // 6. Reverse-subtract top letterbox bar (y=0..24): ALPHA_1 (a=2, b=0, c=2, d=1, fix=128)
    //    subtracts white (255,255,255) from blue backdrop -> pure black (0,0,0), matching OSDSYS!
    gs.write_internal_reg(gs_reg::ALPHA_1, 2 | (2 << 4) | (1 << 6) | (128u64 << 32));
    gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 6)); // SPRITE | ABE
    gs.write_internal_reg(gs_reg::RGBAQ, 0x80FF_FFFF);
    gs.write_internal_reg(gs_reg::XYZ2, xyz(0, 0));
    gs.write_internal_reg(gs_reg::XYZ2, xyz(320, 24));

    // 7. Offscreen RTT draw to fbp = 0x1A4000 (must NOT leak onto main display fbp = 0x0!)
    gs.write_internal_reg(gs_reg::FRAME_1, (0x1A4000 / 8192) | (5u64 << 16));
    gs.write_internal_reg(gs_reg::PRIM, 6);
    gs.write_internal_reg(gs_reg::RGBAQ, 0x8000_00FF);
    gs.write_internal_reg(gs_reg::XYZ2, xyz(0, 0));
    gs.write_internal_reg(gs_reg::XYZ2, xyz(320, 224));

    // Rotate completed frame at VBlank
    gs.begin_vblank();

    let mut vk = VulkanGsRenderer::new(320, 224).expect("Vulkan multi-texture init");
    let mut rgba = Vec::new();
    vk.render_scene(&gs, Some(&mut rgba))
        .expect("Vulkan multi-texture frame 1");

    assert_eq!(vk.stats.frame_unique_textures, 3);
    assert!(vk.stats.cached_textures >= 3);
    let uploads_after_f1 = vk.stats.texture_uploads;

    let px = |x: usize, y: usize| -> [u8; 3] {
        let i = (y * 320 + x) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2]]
    };
    assert_eq!(px(50, 80), [0x10, 0xE8, 0x80], "Texture A (PSMT8 CLUT A)");
    assert_eq!(px(150, 80), [0xF0, 0x40, 0x60], "Texture B (PSMT8 CLUT B)");
    assert_eq!(px(250, 80), [0x20, 0xC0, 0xF0], "Texture C (512x256 DECAL)");
    assert_eq!(
        px(160, 12),
        [0, 0, 0],
        "ALPHA_1 reverse-subtract bar must clear to pure black"
    );
    let line_px = px(160, 160);
    assert!(
        line_px[0] > 220 && line_px[1] > 200 && line_px[2] < 50,
        "LineStrip must render yellow line on GPU, got {line_px:?}"
    );

    // Frame 2: all 3 textures must hit the LRU GPU cache with 0 re-uploads!
    vk.render_scene(&gs, None)
        .expect("Vulkan multi-texture frame 2");
    assert_eq!(
        vk.stats.texture_uploads, uploads_after_f1,
        "LRU cache must avoid re-uploading identical multi-texture frame"
    );
    assert!(
        vk.stats.texture_cache_hits >= 3,
        "all 3 textures must register LRU cache hits on frame 2"
    );
}

#[test]
fn ipu_mpeg2_bclr_fdec_vdec_csc_and_from_ipu_dma_end_to_end() {
    let mut m = Ps2Machine::new();

    // 1. Test BCLR -> toIPU DMA ch4 -> FDEC (SCD) + VDEC (MBAI VLC)
    let src_hdr = 0x0012_0000u32;
    // Stream: 0x0000_01B3 (sequence header start code) followed by MBAI=1 (bit '1' = 0x8000_0000)
    let mut hdr_qw = [0u8; 16];
    hdr_qw[0..4].copy_from_slice(&0x0000_01B3u32.to_be_bytes());
    hdr_qw[4..8].copy_from_slice(&0x8000_0000u32.to_be_bytes());
    m.mem.ram_mut()[src_hdr as usize..src_hdr as usize + 16].copy_from_slice(&hdr_qw);

    m.hw.write32(0x2000, 0x0000_0000); // BCLR(bp=0)
    // DMAC ch4 (toIPU): MADR=src_hdr, QWC=1, CHCR=0x0101 (Normal, DIR=from mem, STR=1)
    m.dmac.write32_with_ipu(
        0xB410,
        src_hdr,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32_with_ipu(
        0xB420,
        1,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32_with_ipu(
        0xB400,
        0x0101,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );

    m.hw.write32(0x2000, 0x4000_0000); // FDEC(fb=0)
    assert_eq!(m.hw.read32(0x2000), 0x0000_01B3);
    assert_ne!(m.hw.read32(0x2010) & (1 << 15), 0, "SCD must be set");

    // VDEC(tbl=0 MBAI, fb=32): skips 32-bit start code, decodes single '1' bit -> MBAI=1
    m.hw.write32(0x2000, 0x3000_0020);
    let mbai_res = m.hw.read32(0x2000);
    assert_eq!(mbai_res & 0xFFFF, 1, "VDEC MBAI('1') must decode to 1");
    assert_eq!(m.hw.read32(0x2010) & (1 << 14), 0, "ECD must remain clear");

    // 2. Test CSC (YCbCr 4:2:0 384B -> RGBA32 1024B = 64 qw) via toIPU ch4 + fromIPU ch3 DMA
    let src_ycbcr = 0x0013_0000usize;
    let dst_rgba = 0x0014_0000usize;
    // Neutral full-range bright white macroblock: Y=255 (256 B), Cb=128 (64 B), Cr=128 (64 B)
    m.mem.ram_mut()[src_ycbcr..src_ycbcr + 256].fill(255);
    m.mem.ram_mut()[src_ycbcr + 256..src_ycbcr + 320].fill(128);
    m.mem.ram_mut()[src_ycbcr + 320..src_ycbcr + 384].fill(128);

    m.hw.write32(0x2000, 0x0000_0000); // BCLR(0)
    // Start toIPU ch4 (24 qwords = 384 bytes)
    m.dmac.write32_with_ipu(
        0xB410,
        src_ycbcr as u32,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32_with_ipu(
        0xB420,
        24,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32_with_ipu(
        0xB400,
        0x0101,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );

    // Issue CSC command (op=7, mbc=1, RGBA32) and pump fromIPU ch3 (64 qwords = 1024 bytes)
    m.hw.write32(0x2000, 0x7000_0001);
    // Refill remaining qwords from toIPU if CSC needs more than initial FIFO capacity (128 B)
    for _ in 0..8 {
        if m.hw.ipu.pending_cmd.is_none() {
            break;
        }
        m.dmac.pump_to_ipu_dma(&m.mem, Some(&mut m.hw.ipu));
    }
    assert_eq!(
        m.hw.ipu.out_qwords.len(),
        64,
        "CSC(mbc=1, RGBA32) must emit 64 qwords (16x16 RGBA32 pixels)"
    );

    m.dmac.write32_with_ipu(
        0xB010,
        dst_rgba as u32,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32_with_ipu(
        0xB020,
        64,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32_with_ipu(
        0xB000,
        0x0100, // fromIPU: DIR=to mem (0), STR=1
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        Some(&mut m.hw.ipu),
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );

    // Every pixel in the 16x16 RGBA32 output must be bright white (~255, 255, 255)
    let px0 = &m.mem.ram()[dst_rgba..dst_rgba + 4];
    let px_last = &m.mem.ram()[dst_rgba + 1020..dst_rgba + 1024];
    assert!(
        px0[0] >= 250 && px0[1] >= 250 && px0[2] >= 250,
        "CSC Y=235 Cb=128 Cr=128 first pixel must be white, got {px0:?}"
    );
    assert!(
        px_last[0] >= 250 && px_last[1] >= 250 && px_last[2] >= 250,
        "CSC Y=235 Cb=128 Cr=128 last pixel must be white, got {px_last:?}"
    );
}

#[test]
fn video_standard_deinterlace_and_spu2_diagnostics_integration() {
    use ps2_core::{
        ADMA_FIFO_CAPACITY, CYCLES_PER_FRAME_NTSC, CYCLES_PER_FRAME_PAL, Ps2Machine, VideoStandard,
        encode_adpcm_block,
    };
    use ps2_gs::DeinterlaceMode;

    // 1. NTSC 59.94 Hz / PAL 50.00 Hz detection & scheduler timing
    let mut m = Ps2Machine::new();
    m.gs.crt_mode = 0x02;
    assert_eq!(m.video_standard(), VideoStandard::Ntsc);
    assert_eq!(m.video_standard().frame_cycles(), CYCLES_PER_FRAME_NTSC);
    assert_eq!(m.video_standard().elapsed_ns_for_frames(60), 1_001_000_000);

    m.gs.crt_mode = 0x03;
    assert_eq!(m.video_standard(), VideoStandard::Pal);
    assert_eq!(m.video_standard().frame_cycles(), CYCLES_PER_FRAME_PAL);
    assert_eq!(m.video_standard().elapsed_ns_for_frames(50), 1_000_000_000);

    // 2. GS interlaced mode label + Auto vs Off deinterlacing (0 vertical bounce in Auto)
    let render_pair = |mode: DeinterlaceMode| -> usize {
        let mut gs = ps2_gs::GsState::new();
        gs.fb_width = 320;
        gs.fb_height = 224;
        gs.deinterlace_mode = mode;
        gs.write_priv(0x0020, 0x3); // SMODE2: INT=1, FFMD=1
        gs.write_priv(0x0080, 447u64 << 44);
        assert_eq!(gs.video_mode_label(), "480i FRAME");
        let draw = |gs: &mut ps2_gs::GsState, ofy: i32| -> Vec<u8> {
            gs.write_internal_reg(0x4C, 5u64 << 16); // FBW=5 (320px)
            gs.write_internal_reg(0x40, (319u64 << 16) | (223u64 << 48));
            gs.write_internal_reg(0x18, (ofy as u64) << 32);
            gs.write_internal_reg(0x00, 6);
            gs.write_internal_reg(0x01, 0x8010_1010);
            gs.write_internal_reg(0x05, 0);
            gs.write_internal_reg(0x05, (320u64 * 16) | ((224u64 * 16) << 16));
            gs.write_internal_reg(0x00, 3);
            gs.write_internal_reg(0x01, 0x80FF_FF00);
            gs.write_internal_reg(0x05, (40u64 * 16) | ((40u64 * 16) << 16));
            gs.write_internal_reg(0x05, (280u64 * 16) | ((50u64 * 16) << 16));
            gs.write_internal_reg(0x05, (160u64 * 16) | ((180u64 * 16) << 16));
            gs.begin_vblank();
            let mut out = Vec::new();
            gs.scanout_bgra(&mut out);
            out
        };
        let even = draw(&mut gs, 0);
        let odd = draw(&mut gs, 8);
        even.iter().zip(odd.iter()).filter(|&(a, b)| a != b).count()
    };
    assert_eq!(
        render_pair(DeinterlaceMode::Auto),
        0,
        "Auto deinterlace must produce 0 even/odd pixel bounce in 480i FRAME"
    );
    assert!(
        render_pair(DeinterlaceMode::Off) > 0,
        "Off deinterlace must expose native +8 subpixel odd-field shift"
    );

    // 3. SPU2 diagnostics: 48 voices, stereo L/R peaks, ADMA FIFO tracking
    let mut spu = ps2_core::Spu2::new();
    spu.audio_stream_enabled = true;
    let pcm: [i16; 28] = std::array::from_fn(|i| if i % 2 == 0 { 10_000 } else { -10_000 });
    let adpcm = encode_adpcm_block(&pcm, 0x06);
    spu.ram_mut()[0x2000..0x2010].copy_from_slice(&adpcm);
    spu.write16(0x1C0, 0);
    spu.write16(0x1C2, (0x2000 >> 1) as u16);
    spu.write16(0x004, 0x1000);
    spu.write16(0x1A0, 0x0001); // Core 0 Voice 0 KON
    spu.write16(0x400 + 0x1B0, 0x0002); // Core 1 ADMA ON
    let chunk = [0x10u8; 1024];
    spu.push_adma_chunk(1, &chunk);
    assert_eq!(spu.adma_fifo_len(1), 256);
    assert!(spu.adma_fifo_len(1) <= ADMA_FIFO_CAPACITY);

    let mut drained = Vec::new();
    spu.step_cycles(768 * 128);
    spu.drain_audio_stream(&mut drained);
    assert_eq!(drained.len(), 128);
    let diag = spu.diagnostics();
    assert_eq!(diag.cores[0].active_voices, 1);
    assert!(diag.cores[0].voices[0].active);
    assert!(diag.cores[1].adma_enabled);
    assert_eq!(diag.cores[1].adma_fifo_len, 128);
    assert!(diag.peak_l > 0 && diag.peak_r > 0);
}

#[test]
fn vif1_mark_irq_ds2_pressure_vu1_q_pipeline_and_gs_midframe_tex_clut_snapshots() {
    use ps2_core::{Intc, VuUnit};
    use ps2_gs::{GsState, VulkanGsRenderer, probe_vulkan, software::reg as gs_reg};

    // 1. VIF1 MARK (0x07) + bit-31 IRQ (INTC_VIF1) + VIF1_FBRST STC clear via real EE DMA & MMIO.
    let mut m = Ps2Machine::new();
    let vif_words: [u32; 4] = [
        (1u32 << 31) | (0x07 << 24) | 0xABCD, // MARK 0xABCD with i=1 (IRQ)
        0,
        0,
        0,
    ];
    let base = 0x0018_0000usize;
    for (i, &w) in vif_words.iter().enumerate() {
        m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let ee_prog: [u32; 14] = [
        0x3C08_1000, // lui  $t0, 0x1000
        0x3508_9000, // ori  $t0, $t0, 0x9000 (D1_CHCR_VIF1)
        0x3C09_0018, // lui  $t1, 0x0018
        0xAD09_0010, // sw   $t1, 0x10($t0)   (MADR)
        0x240A_0001, // addiu $t2, $zero, 1
        0xAD0A_0020, // sw   $t2, 0x20($t0)   (QWC=1)
        0x240B_0101, // addiu $t3, $zero, 0x0101
        0xAD0B_0000, // sw   $t3, 0x00($t0)   (fire VIF1 DMA!)
        0x3C0C_1000, // lui  $t4, 0x1000
        0x358C_3C00, // ori  $t4, $t4, 0x3C00 (VIF1 MMIO base)
        0x8D8D_0030, // lw   $t5, 0x30($t4)   (read VIF1_MARK -> expect 0xABCD)
        0x240E_0008, // addiu $t6, $zero, 8   (FBRST.STC)
        0xAD8E_0010, // sw   $t6, 0x10($t4)   (clear MRK/INT stall)
        0x0000_000D, // break
    ];
    for (i, &w) in ee_prog.iter().enumerate() {
        let off = 0x0010_0000 + i * 4;
        m.mem.ram_mut()[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    m.ee.reset_for_elf(0x0010_0000);
    m.run_cycles(64);
    assert!(m.ee.halted);
    assert_eq!(
        m.ee.gpr[13] as u32, 0xABCD,
        "VIF1_MARK MMIO must return 0xABCD"
    );
    assert_ne!(
        m.hw.intc.stat & Intc::IRQ_VIF1,
        0,
        "VIFcode bit 31 must raise INTC::IRQ_VIF1"
    );
    assert_eq!(
        m.vif1.read32(0x00) & ((1 << 6) | (1 << 11)),
        0,
        "VIF1_FBRST.STC must clear STAT.MRK and STAT.INT"
    );

    // 2. DualShock 2 cmd 0x41 reports 0x0003_FFFF in analog mode BEFORE cmd 0x4F enables 0x79.
    let mut pad = ps2_core::DualShock2::new();
    let cfg_enter = pad.process_packet(&[0x01, 0x43, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(cfg_enter[2], 0x5A);
    let qmask = pad.process_packet(&[0x01, 0x41, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(
        &qmask[3..9],
        &[0xFF, 0xFF, 0x03, 0x00, 0x00, 0x5A],
        "cmd 0x41 must advertise full DS2 pressure mask in analog mode before 0x4F"
    );
    let _ = pad.process_packet(&[0x01, 0x4F, 0x00, 0xFF, 0xFF, 0x03, 0x00, 0x00, 0x00]);
    let _ = pad.process_packet(&[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    let poll = pad.process_packet(&[
        0x01, 0x42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    assert_eq!(
        poll[1], 0x79,
        "after 0x4F + exit config, DS2 must report 0x79 pressure mode"
    );

    // 3. VU1 Q pipeline latency: DIV Q takes 7 cycles (or WAITQ); earlier MULq must still read old Q!
    let mut vu = VuUnit::new_vu1();
    vu.q = 2.0;
    vu.vf[1] = [10.0, 0.0, 0.0, 4.0]; // w = 4.0 -> DIV Q, vf0w, vf1w = 0.25
    let nop_u = 0x0000_02FFu32;
    let nop_l = 0x8000_033Cu32;
    // DIV Q, vf0[w], vf1[w]: top=0x40, ftf=3(bits23..24), fsf=3(bits21..22), ft=1, fs=0, sub=0x38
    let div_q = (0x40 << 25) | (3 << 23) | (3 << 21) | (1 << 16) | ((0x38 >> 2) << 6) | 0x3C;
    // WAITQ: top=0x40, sub=0x3B
    let waitq = (0x40 << 25) | ((0x3B >> 2) << 6) | 0x3C | (0x3B & 3);
    // MULq.x fd, fs, Q (op6 = 0x1C): dest=8 (x), fs=1
    let mulq_vf2 = (8 << 21) | (1 << 11) | (2 << 6) | 0x1C;
    let mulq_vf3 = (8 << 21) | (1 << 11) | (3 << 6) | 0x1C;
    let prog: [(u32, u32); 5] = [
        (div_q, nop_u),                // cycle 0: start DIV Q = 1/4 = 0.25 (7-cycle latency)
        (nop_l, mulq_vf2),             // cycle 1: MULq must still see OLD Q = 2.0 -> 20.0!
        (waitq, nop_u),                // cycle 2: WAITQ commits Q = 0.25
        (nop_l, mulq_vf3 | (1 << 30)), // cycle 3 [E]: MULq must now see NEW Q = 0.25 -> 2.5!
        (nop_l, nop_u),                // cycle 4: delay slot
    ];
    for (idx, (lo, hi)) in prog.iter().enumerate() {
        let off = idx * 8;
        vu.code_mem_mut()[off..off + 4].copy_from_slice(&lo.to_le_bytes());
        vu.code_mem_mut()[off + 4..off + 8].copy_from_slice(&hi.to_le_bytes());
    }
    vu.run_microprogram(0, None, 32);
    assert!(
        (vu.vf[2][0] - 20.0).abs() < 1e-4,
        "pipelined MULq before WAITQ must use prior Q (expected 20.0, got {})",
        vu.vf[2][0]
    );
    assert!(
        (vu.vf[3][0] - 2.5).abs() < 1e-4,
        "MULq after WAITQ must use new DIV Q (expected 2.5, got {})",
        vu.vf[3][0]
    );

    // 4. GS per-draw CLUT (CLD=0) + mid-frame TRXDIR=0 VRAM texture overwrite snapshots!
    let mut gs = GsState::new();
    let tbp0 = 2048u64;
    let cbp1 = 2112u64;
    let cbp2 = 2176u64;
    // CLUT 1[1] = bright red (#FF2020), CLUT 2[1] = bright blue (#2040FF)
    let c1 = ps2_gs::swizzle::addr_clut32_csm1(cbp1 as usize, 1, false);
    let c2 = ps2_gs::swizzle::addr_clut32_csm1(cbp2 as usize, 1, false);
    gs.vram_mut()[c1..c1 + 4].copy_from_slice(&[0xFF, 0x20, 0x20, 0x80]);
    gs.vram_mut()[c2..c2 + 4].copy_from_slice(&[0x20, 0x40, 0xFF, 0x80]);
    // Upload Texture A (8x8 PSMT8 filled with index 1) to tbp0 via TRXDIR=0
    gs.write_internal_reg(
        gs_reg::BITBLTBUF,
        (tbp0 << 32) | (1u64 << 48) | (0x13u64 << 56),
    );
    gs.write_internal_reg(gs_reg::TRXPOS, 0);
    gs.write_internal_reg(gs_reg::TRXREG, 8 | (8u64 << 32));
    gs.write_internal_reg(gs_reg::TRXDIR, 0);
    for _ in 0..8 {
        gs.write_internal_reg(gs_reg::HWREG, 0x0101_0101_0101_0101);
    }
    // Load CLUT 1 (CLD=1), then draw Sprite A on left half (0..100) with CLD=0
    let tex0_load1 = tbp0
        | (1u64 << 14)
        | (0x13u64 << 20)
        | (3u64 << 26)
        | (3u64 << 30)
        | (cbp1 << 37)
        | (1u64 << 61);
    let tex0_reuse = tbp0 | (1u64 << 14) | (0x13u64 << 20) | (3u64 << 26) | (3u64 << 30); // CLD=0, CBP=0!
    gs.write_internal_reg(gs_reg::TEX0_1, tex0_load1);
    gs.write_internal_reg(gs_reg::TEX0_1, tex0_reuse);
    gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 4));
    gs.write_internal_reg(gs_reg::RGBAQ, 0x8080_8080);
    gs.write_internal_reg(gs_reg::UV, 0);
    gs.write_internal_reg(gs_reg::XYZ2, 0);
    gs.write_internal_reg(gs_reg::UV, (8 * 16) | ((8 * 16) << 16));
    gs.write_internal_reg(gs_reg::XYZ2, (100 * 16) | ((100 * 16) << 16));

    // Record a draw whose texture sits immediately beyond A's tracked VRAM span.
    // A occupies 512 bytes (64-byte stride × 8 rows). Its overwrite must leave B live.
    let tbp_disjoint = tbp0 + 2;
    let tex0_disjoint = (tex0_reuse & !0x3fff) | tbp_disjoint;
    gs.write_internal_reg(gs_reg::TEX0_1, tex0_disjoint);
    gs.write_internal_reg(gs_reg::XYZ2, 240 * 16);
    gs.write_internal_reg(gs_reg::XYZ2, (300 * 16) | ((100 * 16) << 16));

    // Record a second A run separated by B so removal must visit the swapped-in run.
    gs.write_internal_reg(gs_reg::TEX0_1, tex0_reuse);
    gs.write_internal_reg(gs_reg::XYZ2, (110 * 16) << 16);
    gs.write_internal_reg(gs_reg::XYZ2, (100 * 16) | ((200 * 16) << 16));

    // Mid-frame overwrite the EXACT SAME tbp0 with index 0 (black) AND load CLUT 2 (blue) with index 1!
    gs.write_internal_reg(
        gs_reg::BITBLTBUF,
        (tbp0 << 32) | (1u64 << 48) | (0x13u64 << 56),
    );
    gs.write_internal_reg(gs_reg::TRXPOS, 0);
    gs.write_internal_reg(gs_reg::TRXREG, 8 | (8u64 << 32));
    gs.write_internal_reg(gs_reg::TRXDIR, 0);
    for _ in 0..8 {
        gs.write_internal_reg(gs_reg::HWREG, 0x0101_0101_0101_0101);
    }
    let tex0_load2 = tbp0
        | (1u64 << 14)
        | (0x13u64 << 20)
        | (3u64 << 26)
        | (3u64 << 30)
        | (cbp2 << 37)
        | (1u64 << 61);
    gs.write_internal_reg(gs_reg::TEX0_1, tex0_load2);
    gs.write_internal_reg(gs_reg::UV, 0);
    gs.write_internal_reg(gs_reg::XYZ2, 120 * 16);
    gs.write_internal_reg(gs_reg::UV, (8 * 16) | ((8 * 16) << 16));
    gs.write_internal_reg(gs_reg::XYZ2, (220 * 16) | ((100 * 16) << 16));

    assert_ne!(
        gs.captured_draw_calls()[0].tex_snap_id,
        u16::MAX,
        "mid-frame TRXDIR overwrite must snapshot earlier overlapping texture draw"
    );
    assert_eq!(
        gs.captured_draw_calls()[1].tex_snap_id,
        u16::MAX,
        "the adjacent texture must stay live"
    );
    assert_eq!(
        gs.captured_draw_calls()[0].tex_snap_id,
        gs.captured_draw_calls()[2].tex_snap_id,
        "both separated runs must reference the same snapshot"
    );
    gs.begin_vblank();
    gs.write_internal_reg(
        gs_reg::BITBLTBUF,
        (tbp_disjoint << 32) | (1u64 << 48) | (0x13u64 << 56),
    );
    gs.write_internal_reg(gs_reg::TRXDIR, 0);
    assert_ne!(
        gs.captured_draw_calls()[1].tex_snap_id,
        u16::MAX,
        "the adjacent texture must snapshot when overwritten after VBlank"
    );
    if probe_vulkan().available {
        let mut vk = VulkanGsRenderer::new(320, 224).expect("Vulkan init");
        let mut gpu_rgba = Vec::new();
        vk.render_scene(&gs, Some(&mut gpu_rgba))
            .expect("Vulkan render with mid-frame texture/CLUT overwrite");
        let left_px = (50 * 320 + 50) * 4;
        let right_px = (50 * 320 + 170) * 4;
        assert_eq!(
            &gpu_rgba[left_px..left_px + 3],
            &[0xFF, 0x20, 0x20],
            "left sprite must retain its snapshotted red CLUT 1 + texture"
        );
        assert_eq!(
            &gpu_rgba[right_px..right_px + 3],
            &[0x20, 0x40, 0xFF],
            "right sprite must render with new blue CLUT 2"
        );
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn vu1_native_block_jit_loops_q_pipeline_ftoi4_war_hazard_matches_interpreter_and_skips_psmz_rtt() {
    use ps2_core::VuUnit;
    use ps2_gs::{GsState, VulkanGsRenderer, probe_vulkan, software::reg as gs_reg};
    use ps2_jit::Vu1NativeJit;

    // 1. Build a real VU1 self-loop microprogram exercising:
    //    - I-bit immediate (2.0), partial `.xyz` mask, pipelined DIV Q + MULq before/after WAITQ,
    //    - FTOI4 fixed-point conversion, VLIW WAR hazard (ADD vf3 | SQ vf3), and IBNE self-loop + SQI delay slot!
    let mut vu_ref = VuUnit::new_vu1();
    let mut vu_jit = VuUnit::new_vu1();

    for vu in [&mut vu_ref, &mut vu_jit] {
        vu.q = 2.0;
        vu.vi[1] = 4; // loop counter = 4 vertices
        vu.vi[2] = 0; // input qword ptr
        vu.vi[3] = 16; // output qword ptr
        for i in 0..4u16 {
            let v = [10.0 + i as f32 * 5.0, 20.0 + i as f32 * 3.0, 4.0, 2.0];
            vu.write_data_vec4(i, v);
        }
    }

    let nop_u = 0x0000_02FFu32;
    let nop_l = 0x8000_033Cu32;
    let lqi_vf1_vi2 =
        (0x40 << 25) | (0xF << 21) | (1 << 16) | (2 << 11) | ((0x34 >> 2) << 6) | 0x3C;
    let sqi_vf4_vi3 =
        (0x40 << 25) | (0xF << 21) | (3 << 16) | (4 << 11) | ((0x35 >> 2) << 6) | 0x3C | (0x35 & 3);
    let div_q = (0x40 << 25) | (3 << 23) | (3 << 21) | (1 << 16) | ((0x38 >> 2) << 6) | 0x3C; // DIV Q, vf0w, vf1w (=0.5)
    let waitq = (0x40 << 25) | ((0x3B >> 2) << 6) | 0x3C | (0x3B & 3);
    // MULi.xyz vf2, vf1, I (op6=0x1E, dest=0xE=.xyz) + I-bit = 2.0f32
    let muli_vf2 = (1 << 31) | (0xE << 21) | (1 << 11) | (2 << 6) | 0x1E;
    // MULq.xyz vf3, vf2, Q (op6=0x1C, dest=0xE) — runs BEFORE WAITQ on iter 0 (sees Q=2.0), then Q=0.5!
    let mulq_vf3 = (0xE << 21) | (2 << 11) | (3 << 6) | 0x1C;
    // FTOI4.xyzw vf4, vf3 (sub=0x15 -> ft=4, fs=3)
    let ftoi4_vf4 = (0xF << 21) | (4 << 16) | (3 << 11) | ((0x15 >> 2) << 6) | 0x3C | (0x15 & 3);
    // ISUBIU vi1, vi1, 1
    let dec_vi1 = (0x09 << 25) | (1 << 16) | (1 << 11) | 1;
    // IBNE vi1, vi0, -6 (jumps back to pc=0 from pc=5; target = (5+1) + (-6) = 0!)
    let ibne_loop = (0x29 << 25) | (1 << 11) | ((-6i16 as u16) as u32 & 0x7FF);

    let prog: [(u32, u32); 9] = [
        (lqi_vf1_vi2, nop_u),         // pc 0: LQI vf1, (vi2++)
        (2.0f32.to_bits(), muli_vf2), // pc 1: I=2.0 | MULi.xyz vf2, vf1, I
        (div_q, mulq_vf3),            // pc 2: DIV Q=1/vf1.w | MULq.xyz vf3, vf2, Q (reads OLD Q!)
        (waitq, nop_u),               // pc 3: WAITQ (commits Q=0.5)
        (dec_vi1, ftoi4_vf4),         // pc 4: ISUBIU vi1, 1 | FTOI4 vf4, vf3
        (ibne_loop, nop_u),           // pc 5: IBNE vi1, vi0, pc 0 (self-loop!)
        (sqi_vf4_vi3, nop_u),         // pc 6: delay slot SQI vf4, (vi3++)
        (nop_l, nop_u | (1 << 30)),   // pc 7: [E]
        (nop_l, nop_u),               // pc 8: E delay slot
    ];

    for vu in [&mut vu_ref, &mut vu_jit] {
        for (idx, (lo, hi)) in prog.iter().enumerate() {
            vu.write_code_word(idx * 8, *lo);
            vu.write_code_word(idx * 8 + 4, *hi);
        }
    }

    // Run reference interpreter vs attached Vu1NativeJit!
    vu_ref.run_microprogram(0, None, 1024);
    let jit = Vu1NativeJit::new(256 * 1024).expect("VU1 JIT init");
    vu_jit.set_jit_executor(Some(Box::new(jit)));
    vu_jit.run_microprogram(0, None, 1024);

    assert_eq!(vu_jit.insns_executed, vu_ref.insns_executed);
    assert_eq!(vu_jit.vi, vu_ref.vi);
    assert!((vu_jit.q - vu_ref.q).abs() < 1e-6);
    for i in 0..4u16 {
        let a = vu_ref.read_data_vec4(16 + i);
        let b = vu_jit.read_data_vec4(16 + i);
        for lane in 0..4 {
            assert_eq!(
                b[lane].to_bits(),
                a[lane].to_bits(),
                "VU1 Native JIT output qword {i} lane {lane} diverged from interpreter"
            );
        }
    }
    let summary = vu_jit.jit_stats_summary().unwrap_or_default();
    assert!(
        summary.contains("self_loops=1"),
        "expected self-loop chaining in VU1 JIT stats: {summary}"
    );

    // 2. Verify PSMZ16 (0x32) Z-buffer read sprites are skipped when `skip_main_fb_sw_raster` is active
    //    so stale CPU VRAM depth buffers never overwrite GPU-rendered RGB pixels.
    if probe_vulkan().available {
        let mut gs = GsState::new();
        gs.skip_main_fb_sw_raster = true;
        // Draw solid emerald backdrop (#10D070)
        gs.write_internal_reg(gs_reg::PRIM, 6);
        gs.write_internal_reg(gs_reg::RGBAQ, 0x8070_D010);
        gs.write_internal_reg(gs_reg::XYZ2, 0);
        gs.write_internal_reg(gs_reg::XYZ2, (320 * 16) | ((224 * 16) << 16));
        // Now emit a PSMZ16 (psm=0x32) Sprite covering the whole screen (like NFS MW's depth fog pass)
        let tex0_z16 = (8192u64) | (8u64 << 14) | (0x32u64 << 20) | (9u64 << 26) | (9u64 << 30);
        gs.write_internal_reg(gs_reg::TEX0_1, tex0_z16);
        gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 4));
        gs.write_internal_reg(gs_reg::RGBAQ, 0x8080_8080);
        gs.write_internal_reg(gs_reg::UV, 0);
        gs.write_internal_reg(gs_reg::XYZ2, 0);
        gs.write_internal_reg(gs_reg::UV, (320 * 16) | ((224 * 16) << 16));
        gs.write_internal_reg(gs_reg::XYZ2, (320 * 16) | ((224 * 16) << 16));

        let mut vk = VulkanGsRenderer::new(320, 224).expect("Vulkan init");
        let mut rgba = Vec::new();
        vk.render_scene(&gs, Some(&mut rgba))
            .expect("Vulkan render with PSMZ16 skip");
        let mid = (112 * 320 + 160) * 4;
        assert_eq!(
            &rgba[mid..mid + 3],
            &[0x10, 0xD0, 0x70],
            "PSMZ16 Z-buffer sprite must not overwrite GPU RGB pixels with stale black VRAM"
        );
    }
}

#[test]
fn path3_mskpath3_interleaved_texture_streaming_and_vulkan_alpha_modes() {
    use ps2_core::Ps2Machine;
    use ps2_gs::{GsState, VulkanGsRenderer, probe_vulkan, software::reg as gs_reg};

    // Helper: pack an A+D GIFtag + register/data pairs + optional IMAGE transfer into qwords.
    let gif_tag = |nloop: u64, eop: bool, flg: u64, nreg: u64, regs: u64| -> u128 {
        let lo =
            (nloop & 0x7FFF) | (u64::from(eop) << 15) | ((flg & 3) << 58) | ((nreg & 0xF) << 60);
        (lo as u128) | ((regs as u128) << 64)
    };
    let ad_pair = |reg: u8, val: u64| -> u128 { (val as u128) | ((reg as u128) << 64) };
    let dma_tag_end = |qwc: u32| -> u128 { (qwc as u128) | (7u128 << 28) };

    // 1. Test VIF1 MSKPATH3(0/1) <-> GIF Path 3 lockstep streaming through a shared VRAM slot!
    //    GIF chain holds TWO EOP=1 texture upload packets writing to the SAME scratch TBP=2048:
    //    - Packet 1 uploads an 8x8 RED (#E02020) PSMCT32 texture (EOP=1)
    //    - Packet 2 uploads an 8x8 BLUE (#2040E0) PSMCT32 texture (EOP=1)
    //    VIF1 unmasks Path 3 -> masks Path 3 -> draws left half -> unmasks -> masks -> draws right half.
    let mut m = Ps2Machine::new();
    m.gs.fb_width = 320;
    m.gs.fb_height = 224;
    m.vif1.path3_masked = true; // Armed masked (same steady state as end of previous frame)

    let make_tex_upload_pkt = |r: u8, g: u8, b: u8| -> Vec<u128> {
        let mut qws = Vec::new();
        // A+D setup (4 regs, EOP=0): BITBLTBUF (DBP=2048, DBW=1, DPSM=0), TRXPOS(0), TRXREG(8x8), TRXDIR(0)
        qws.push(gif_tag(4, false, 0, 1, 0xE));
        let bitblt = (2048u64 << 32) | (1u64 << 48);
        qws.push(ad_pair(gs_reg::BITBLTBUF, bitblt));
        qws.push(ad_pair(gs_reg::TRXPOS, 0));
        qws.push(ad_pair(gs_reg::TRXREG, 8 | (8u64 << 32)));
        qws.push(ad_pair(gs_reg::TRXDIR, 0));
        // IMAGE transfer (8x8 = 64 pixels = 16 qwords, EOP=1!)
        qws.push(gif_tag(16, true, 2, 0, 0));
        let px = u32::from_le_bytes([r, g, b, 0x80]) as u128;
        let qw = px | (px << 32) | (px << 64) | (px << 96);
        for _ in 0..16 {
            qws.push(qw);
        }
        qws
    };

    let mut gif_stream = Vec::new();
    gif_stream.extend(make_tex_upload_pkt(0xE0, 0x20, 0x20)); // Batch 1: RED
    gif_stream.extend(make_tex_upload_pkt(0x20, 0x40, 0xE0)); // Batch 2: BLUE

    let gif_chain_addr = 0x0010_0000usize;
    let write_qw = |ram: &mut [u8], addr: usize, qw: u128| {
        ram[addr..addr + 16].copy_from_slice(&qw.to_le_bytes());
    };
    write_qw(
        m.mem.ram_mut(),
        gif_chain_addr,
        dma_tag_end(gif_stream.len() as u32),
    );
    for (i, &qw) in gif_stream.iter().enumerate() {
        write_qw(m.mem.ram_mut(), gif_chain_addr + 16 + i * 16, qw);
    }

    // Build VIF1 packet: MSKPATH3(0), MSKPATH3(1), DIRECT(draw left), FLUSHA, MSKPATH3(0), MSKPATH3(1), DIRECT(draw right)
    let make_direct_draw = |x0: u64, x1: u64| -> Vec<u128> {
        let mut qws = Vec::new();
        qws.push(gif_tag(6, true, 0, 1, 0xE));
        // TEX0_1: TBP0=2048, TBW=1, PSM=0 (PSMCT32), TW=3 (8px), TH=3 (8px), TCC=1
        let tex0 = 2048u64 | (1u64 << 14) | (3u64 << 26) | (3u64 << 30) | (1u64 << 34);
        qws.push(ad_pair(gs_reg::TEX0_1, tex0));
        qws.push(ad_pair(gs_reg::PRIM, 6 | (1 << 4) | (1 << 8))); // SPRITE | TME | FST
        qws.push(ad_pair(gs_reg::RGBAQ, 0x8080_8080));
        qws.push(ad_pair(gs_reg::UV, 0));
        qws.push(ad_pair(gs_reg::XYZ2, (x0 * 16) | ((20 * 16) << 16)));
        qws.push(ad_pair(gs_reg::UV, (8 * 16) | ((8 * 16) << 16)));
        qws.push(ad_pair(gs_reg::XYZ2, (x1 * 16) | ((120 * 16) << 16)));
        // Fix nloop = 7 pairs
        qws[0] = gif_tag(7, true, 0, 1, 0xE);
        qws
    };
    let left_draw = make_direct_draw(10, 140);
    let right_draw = make_direct_draw(180, 310);

    let pack_vif_words = |w0: u32, w1: u32, w2: u32, w3: u32| -> u128 {
        (w0 as u128) | ((w1 as u128) << 32) | ((w2 as u128) << 64) | ((w3 as u128) << 96)
    };
    let msk_off = 0x0600_0000u32;
    let msk_on = 0x0600_8000u32;
    let flusha = 0x1300_0000u32;
    let direct_hdr = |qwc: usize| -> u32 { 0x5000_0000u32 | (qwc as u32 & 0xFFFF) };

    let mut vif_qws = Vec::new();
    vif_qws.push(pack_vif_words(
        msk_off,
        msk_on,
        0,
        direct_hdr(left_draw.len()),
    ));
    vif_qws.extend_from_slice(&left_draw);
    vif_qws.push(pack_vif_words(
        flusha,
        msk_off,
        msk_on,
        direct_hdr(right_draw.len()),
    ));
    vif_qws.extend_from_slice(&right_draw);

    let vif_chain_addr = 0x0011_0000usize;
    write_qw(
        m.mem.ram_mut(),
        vif_chain_addr,
        dma_tag_end(vif_qws.len() as u32),
    );
    for (i, &qw) in vif_qws.iter().enumerate() {
        write_qw(m.mem.ram_mut(), vif_chain_addr + 16 + i * 16, qw);
    }

    // Kick ch=GIF FIRST (stays armed while path3_masked=true!), then ch=VIF1 SECOND!
    m.dmac.write32(
        0xA030,
        gif_chain_addr as u32,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32(
        0xA000,
        0x0105, // STR=1, MOD=1 (Chain)
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    assert_ne!(
        m.dmac.channels[2].chcr & (1 << 8),
        0,
        "ch=GIF must stay armed while VIF1 Path 3 is masked"
    );

    m.dmac.write32(
        0x9030,
        vif_chain_addr as u32,
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );
    m.dmac.write32(
        0x9000,
        0x0105, // STR=1, MOD=1 (Chain)
        &mut m.mem,
        &mut m.gs,
        &mut m.hw.sif,
        &mut m.vif0,
        &mut m.vif1,
        &mut m.vu0,
        &mut m.vu1,
    );

    assert_eq!(
        m.dmac.channels[1].chcr & (1 << 8),
        0,
        "VIF1 DMA must finish"
    );
    assert_eq!(m.dmac.channels[2].chcr & (1 << 8), 0, "GIF DMA must finish");
    assert_eq!(m.vif1.mskpath3_unmask_count, 2);
    assert_eq!(m.vif1.mskpath3_mask_count, 2);
    assert!(m.vif1.path3_masked);

    // SW framebuffer must have RED on left (x=70, y=70) and BLUE on right (x=240, y=70)!
    let mut sw_rgba = Vec::new();
    m.gs.scanout_rgba(&mut sw_rgba);
    let left_px = (70 * 320 + 70) * 4;
    let right_px = (70 * 320 + 240) * 4;
    assert_eq!(
        &sw_rgba[left_px..left_px + 3],
        &[0xE0, 0x20, 0x20],
        "left quad must sample Batch 1 RED before Batch 2 overwrote TBP=2048"
    );
    assert_eq!(
        &sw_rgba[right_px..right_px + 3],
        &[0x20, 0x40, 0xE0],
        "right quad must sample Batch 2 BLUE after second MSKPATH3(0)"
    );

    // Vulkan GPU must ALSO match (Batch 1 preserved via mid-frame tex_snapshot!)
    if probe_vulkan().available {
        let mut vk = VulkanGsRenderer::new(320, 224).expect("Vulkan init");
        let mut gpu_rgba = Vec::new();
        vk.render_scene(&m.gs, Some(&mut gpu_rgba))
            .expect("Vulkan Path 3 interleaved render");
        assert_eq!(&gpu_rgba[left_px..left_px + 3], &[0xE0, 0x20, 0x20]);
        assert_eq!(&gpu_rgba[right_px..right_px + 3], &[0x20, 0x40, 0xE0]);

        // 2. Verify PSMCT16 live offscreen RTT under `skip_main_fb_sw_raster=true` +
        //    ALPHA_1=(2,2,0,0) opaque replace + DST_ALPHA=(0,1,1,1) mask + ATE discard!
        let mut gs = GsState::new();
        gs.fb_width = 320;
        gs.fb_height = 224;
        gs.skip_main_fb_sw_raster = true;

        // Render a solid teal (#10C8A0) quad into an offscreen PSMCT16 (psm=0x02) RT at FBP=384 (0x300000)
        // FRAME_1: FBP=384, FBW=4 (256px), PSM=0x02 (PSMCT16)
        gs.write_internal_reg(gs_reg::FRAME_1, 384 | (4 << 16) | (0x02 << 24));
        gs.write_internal_reg(gs_reg::PRIM, 6);
        gs.write_internal_reg(gs_reg::RGBAQ, 0x80A0_C810);
        gs.write_internal_reg(gs_reg::XYZ2, 0);
        gs.write_internal_reg(gs_reg::XYZ2, (64 * 16) | ((64 * 16) << 16));

        // Switch back to main 32-bit FB (FBP=0, FBW=5 -> 320px, PSM=0)
        gs.write_internal_reg(gs_reg::FRAME_1, 5 << 16);
        // Draw opaque orange (#F08020) quad with ABE=1, ALPHA_1=(2,2,0,0) and vertex alpha=0x00!
        // On PS2 GS, (0-0)*As + Cs = Cs (must stay 100% opaque AND write DST_ALPHA=0x00!).
        let alpha_opaque_replace = 2u64 | (2u64 << 2); // a=2, b=2, c=0, d=0
        gs.write_internal_reg(gs_reg::ALPHA_1, alpha_opaque_replace);
        gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 6)); // SPRITE | ABE
        gs.write_internal_reg(gs_reg::RGBAQ, 0x0020_80F0); // A=0x00, R=0xF0, G=0x80, B=0x20
        gs.write_internal_reg(gs_reg::XYZ2, 0);
        gs.write_internal_reg(gs_reg::XYZ2, (320 * 16) | ((224 * 16) << 16));

        // Write DST_ALPHA = 0x80 (1.0) ONLY in x=160..320 via FBMSK=0x00FFFFFF (alpha-only!)
        gs.write_internal_reg(gs_reg::FRAME_1, (5 << 16) | (0x00FF_FFFFu64 << 32));
        gs.write_internal_reg(gs_reg::PRIM, 6);
        gs.write_internal_reg(gs_reg::RGBAQ, 0x8000_0000);
        gs.write_internal_reg(gs_reg::XYZ2, 160 * 16);
        gs.write_internal_reg(gs_reg::XYZ2, (320 * 16) | ((224 * 16) << 16));

        // Composite the live PSMCT16 offscreen RT (tbp0 = 384*32 = 12288) across the full screen
        // using ALPHA_1=(0,1,1,1) (Cs*Ad + Cd*(1-Ad)): left half (Ad=0) stays orange, right half (Ad=1) becomes teal!
        gs.write_internal_reg(gs_reg::FRAME_1, 5 << 16);
        let alpha_dst_mix = (1u64 << 2) | (1u64 << 4) | (1u64 << 6); // a=0, b=1, c=1, d=1
        gs.write_internal_reg(gs_reg::ALPHA_1, alpha_dst_mix);
        let tex0_rtt16 =
            12288u64 | (4u64 << 14) | (0x02u64 << 20) | (6u64 << 26) | (6u64 << 30) | (1u64 << 34);
        gs.write_internal_reg(gs_reg::TEX0_1, tex0_rtt16);
        gs.write_internal_reg(gs_reg::PRIM, 6 | (1 << 4) | (1 << 6) | (1 << 8));
        gs.write_internal_reg(gs_reg::RGBAQ, 0x8080_8080);
        gs.write_internal_reg(gs_reg::UV, 0);
        gs.write_internal_reg(gs_reg::XYZ2, 0);
        gs.write_internal_reg(gs_reg::UV, (64 * 16) | ((64 * 16) << 16));
        gs.write_internal_reg(gs_reg::XYZ2, (320 * 16) | ((224 * 16) << 16));

        let mut gpu2 = Vec::new();
        vk.render_scene(&gs, Some(&mut gpu2))
            .expect("Vulkan PSMCT16 RTT + DST_ALPHA render");
        let p_left = (112 * 320 + 80) * 4;
        let p_right = (112 * 320 + 240) * 4;
        assert_eq!(
            &gpu2[p_left..p_left + 4],
            &[0xF0, 0x80, 0x20, 0xFF],
            "left half (Ad=0) must remain opaque orange from ALPHA_1=(2,2,0,0) with opaque scanout alpha"
        );
        assert!(
            gpu2[p_right] <= 0x20 && gpu2[p_right + 1] >= 0xB8 && gpu2[p_right + 2] >= 0x90,
            "right half (Ad=1) must sample live PSMCT16 teal offscreen RTT: got {:?}",
            &gpu2[p_right..p_right + 4]
        );
    }
}

#[test]
fn vu1_clip_4cycle_pipeline_and_ee_vu0_macro_jit_parity_plus_vulkan_fsr_mtgs() {
    use ps2_core::{Ps2Machine, vu::VuUnit};
    use ps2_gs::{GsState, UpscaleConfig, VulkanGsRenderer, software::reg as gs_reg};

    // 1. VU1 4-cycle CLIPw.xyz pipeline latency: Interpreter vs Vu1NativeJit exact parity!
    let mk_clip_vu = || {
        let mut vu = VuUnit::new_vu1();
        // vf1 = (2.0, -3.0, 0.5, 1.0), vf2 = (0.0, 0.0, 0.0, 1.5)
        // Expected CLIPw.xyz(vf1, vf2): x > 1.5 (+x bit0), y < -1.5 (-y bit3), z in [-1.5,1.5] -> 0b001001 = 0x09!
        vu.vf[1] = [2.0, -3.0, 0.5, 1.0];
        vu.vf[2] = [0.0, 0.0, 0.0, 1.5];
        let enc_clip = |fs: u32, ft: u32| -> u32 {
            (0xE << 21) | (ft << 16) | (fs << 11) | (0x07 << 6) | 0x3F
        };
        let nop_up = 0x0000_02FFu32; // NOP (sub=0x2F)
        let nop_lo = 0x8000_033Cu32; // Lower NOP
        let fcget = |it: u32| -> u32 { (0x1Cu32 << 25) | ((it & 0xF) << 16) };
        let prog: [(u32, u32); 8] = [
            (nop_lo, enc_clip(1, 2)),     // pc=0: CLIPw.xyz vf1, vf2 -> stage 3
            (fcget(1), nop_up),           // pc=1: too early -> vi1 == 0
            (nop_lo, nop_up),             // pc=2: stage 2 -> 1
            (nop_lo, nop_up),             // pc=3: stage 1 -> 0
            (fcget(2), nop_up),           // pc=4: committed! vi2 == 0x09
            (nop_lo, nop_up | (1 << 30)), // pc=5: E-bit stop
            (nop_lo, nop_up),             // pc=6: delay slot
            (nop_lo, nop_up),
        ];
        for (i, (lo, up)) in prog.iter().enumerate() {
            vu.code_mem_mut()[i * 8..i * 8 + 4].copy_from_slice(&lo.to_le_bytes());
            vu.code_mem_mut()[i * 8 + 4..i * 8 + 8].copy_from_slice(&up.to_le_bytes());
        }
        vu.code_gen = vu.code_gen.wrapping_add(1);
        vu
    };
    let mut vu_ref = mk_clip_vu();
    vu_ref.run_microprogram(0, None, 64);
    assert_eq!(
        vu_ref.vi[1], 0,
        "CLIPw.xyz must not be visible after 1 cycle"
    );
    assert_eq!(
        vu_ref.vi[2] & 0x3F,
        0x09,
        "CLIPw.xyz must commit +x|-y (0x09) after 4 cycles"
    );

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let mut vu_jit_unit = mk_clip_vu();
        let mut vu_jit = ps2_jit::Vu1NativeJit::new(1024 * 1024).expect("Vu1NativeJit");
        vu_jit.run_native(&mut vu_jit_unit, 0).expect("run_native");
        assert_eq!(
            vu_jit_unit.vi[1], vu_ref.vi[1],
            "VU1 JIT CLIP early-read parity"
        );
        assert_eq!(
            vu_jit_unit.vi[2], vu_ref.vi[2],
            "VU1 JIT CLIP 4-cycle parity"
        );
        assert_eq!(
            vu_jit_unit.clip_flags, vu_ref.clip_flags,
            "VU1 JIT clip_flags parity"
        );
    }

    // 2. EE Native JIT parity for Uncached RAM (0x20/0x30), Scratchpad (0x7000), Branch-Likely,
    //    and native SSE2 LQC2/SQC2/QMTC2/QMFC2/VU0 Macro vector ops!
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let build_ee_test = || {
            let mut m = Ps2Machine::new();
            // Seed two 4x f32 vectors in Main RAM at 0x0001_0000 and 0x0001_0010
            let v_a: [f32; 4] = [1.5, -2.0, 3.25, 4.0];
            let v_b: [f32; 4] = [2.0, 5.0, -1.25, 0.5];
            for i in 0..4 {
                m.mem.ram_mut()[0x10000 + i * 4..0x10004 + i * 4]
                    .copy_from_slice(&v_a[i].to_le_bytes());
                m.mem.ram_mut()[0x10010 + i * 4..0x10014 + i * 4]
                    .copy_from_slice(&v_b[i].to_le_bytes());
            }
            let code: [u32; 16] = [
                0x3C08_2001, // lui $t0, 0x2001       (uncached RAM 0x2001_0000)
                0x3C09_7000, // lui $t1, 0x7000       (Scratchpad 0x7000_0000)
                0xD901_0000, // lqc2 $vf1, 0($t0)     (load v_a from uncached RAM!)
                0xD902_0010, // lqc2 $vf2, 16($t0)    (load v_b from uncached RAM!)
                0x4BE2_08E8, // vadd.xyzw $vf3, $vf1, $vf2  (op=0x12, rs=0x1F, ft=2, fs=1, fd=3, op6=0x28)
                0xF923_0000, // sqc2 $vf3, 0($t1)     (store to Scratchpad 0x7000_0000!)
                0x482A_1800, // qmfc2 $t2, $vf3
                0x48AA_2000, // qmtc2 $t2, $vf4
                0x4BE1_212A, // vmul.xyzw $vf4, $vf4, $vf1 (fd=4, fs=4, ft=1, op6=0x2A)
                0x3C0B_3001, // lui $t3, 0x3001       (uncached accelerated RAM 0x3001_0000)
                0xF964_0020, // sqc2 $vf4, 32($t3)    (store result to 0x3001_0020 -> 0x0001_0020!)
                0x240C_0000, // addiu $t4, $zero, 0
                0x5180_0001, // beql $t4, $zero, +1   (taken -> executes delay slot!)
                0x240C_002A, // addiu $t4, $zero, 42
                0x5580_0001, // bnel $t4, $zero, +1   (taken -> executes delay slot!)
                0x258C_0001, // addiu $t4, $t4, 1     ($t4 = 43)
            ];
            let base = 0x0000_2000usize;
            for (i, w) in code.iter().enumerate() {
                m.mem.ram_mut()[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            m.ee.pc = base as u32;
            m
        };
        let mut m_ref = build_ee_test();
        let mut m_jit = build_ee_test();
        for _ in 0..16 {
            m_ref.step();
        }
        let mut jit = ps2_jit::NativeJit::new(2 * 1024 * 1024).expect("NativeJit");
        let mut ran = 0u32;
        while m_jit.ee.pc < 0x0000_2040 && ran < 64 {
            ran += jit.execute_budget(&mut m_jit, 16);
        }
        assert_eq!(
            m_jit.ee.gpr_u32(12),
            43,
            "Branch-Likely delay slot execution"
        );
        assert_eq!(m_jit.ee.gpr_u32(12), m_ref.ee.gpr_u32(12));
        assert_eq!(
            &m_jit.mem.scratchpad()[0..16],
            &m_ref.mem.scratchpad()[0..16],
            "Scratchpad SQC2 parity"
        );
        assert_eq!(
            &m_jit.mem.ram()[0x10020..0x10030],
            &m_ref.mem.ram()[0x10020..0x10030],
            "Uncached-accelerated SQC2 + VU0 macro VMUL parity"
        );
    }

    // 3. MTGS `take_completed_frame_into` dirty-page VRAM sync + Vulkan 2x IR -> 1080p Fused FSR!
    let mut gs = GsState::new();
    gs.fb_width = 512;
    gs.fb_height = 448;
    gs.disp_base_bytes = Some(0);
    gs.skip_main_fb_sw_raster = true;
    gs.write_internal_reg(gs_reg::FRAME_1, 8 << 16); // FBW=8 (512px)
    gs.write_internal_reg(gs_reg::SCISSOR_1, 511u64 << 16 | (447u64 << 48));
    // Draw a crisp red-to-blue gradient sprite across the 512x448 screen
    gs.write_internal_reg(gs_reg::PRIM, 6);
    gs.write_internal_reg(gs_reg::RGBAQ, 0x8020_60E0);
    gs.write_internal_reg(gs_reg::XYZ2, 0);
    gs.write_internal_reg(gs_reg::XYZ2, (512 * 16) | ((448 * 16) << 16));
    gs.begin_vblank();

    let mut shadow = GsState::new();
    assert!(
        gs.take_completed_frame_into(&mut shadow),
        "first MTGS handoff must capture completed frame"
    );
    assert!(
        !gs.take_completed_frame_into(&mut shadow),
        "duplicate VBlank with unchanged capture_gen must skip handoff"
    );
    assert_eq!(shadow.presentable_draw_calls().len(), 1);

    if let Ok(mut vk) = VulkanGsRenderer::new(512, 448) {
        vk.set_upscale_config(UpscaleConfig {
            internal_scale: 2,
            smooth_3d_textures: false,
            output_resolution: Some((1920, 1080)),
            aspect_ratio: None,
            fsr: ps2_gs::FsrMode::Spatial,
            fsr_sharpness: 0.8,
        });
        let mut rgba = Vec::new();
        vk.render_scene(&shadow, Some(&mut rgba))
            .expect("Vulkan 2x IR -> 1080p fused FSR render");
        assert_eq!(vk.output_width(), 1920);
        assert_eq!(vk.output_height(), 1080);
        assert_eq!(rgba.len(), 1920 * 1080 * 4);
        let mid = (540 * 1920 + 960) * 4;
        assert!(
            rgba[mid] >= 0xD0
                && rgba[mid + 1] >= 0x50
                && rgba[mid + 2] <= 0x30
                && rgba[mid + 3] == 0xFF,
            "1080p FSR center pixel must preserve opaque color: got {:?}",
            &rgba[mid..mid + 4]
        );
    }
}

#[test]
fn ee_mmi_pinteh_qfsrv_unaligned_jit_parity_spu2_bcr_sweep_ds2_pressure_and_hud_overlay() {
    use ps2_gs::{GpuPreference, HudTelemetry, draw_hud_overlay};

    // 1. Native x86_64 EE JIT vs reference interpreter bit-for-bit parity on EA-MT audio MMI
    // (`PINTEH`, `PINTH`, `QFSRV`, `PCPYH`, `PPACH`) + branchless fastmem `LDL`/`LDR`/`SDL`/`SDR`
    // + coalesced `CACHE 0x07` I-cache verification (unchanged code stays cached, SMC invalidates).
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let mut m_ref = Ps2Machine::new();
        let mut m_jit = Ps2Machine::new();
        let base = 0x0000_3000u32;

        // Seed 128-bit input vectors in $t0 (8) and $t1 (9), plus unaligned RAM buffer at 0x0001_4000
        let v_rs: u128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF01;
        let v_rt: u128 = 0xA0A1_B0B1_C0C1_D0D1_E0E1_F0F1_1234_5678;
        for m in [&mut m_ref, &mut m_jit] {
            m.ee.pc = base;
            m.ee.gpr[8] = v_rs;
            m.ee.gpr[9] = v_rt;
            m.ee.gpr[4] = 0x0001_4000;
            m.ee.gpr[5] = 0x0123_4567_89AB_CDEFu128;
            for i in 0..32u32 {
                m.mem.ram_mut()[0x14000 + i as usize] = (i as u8).wrapping_mul(17).wrapping_add(3);
            }
        }

        let program: [u32; 14] = [
            // MTSAB $zero, 4 (SA = 32 bits)
            (0x01 << 26) | (0x18 << 16) | 4,
            // PINTEH $t2 (10), $t0 (8), $t1 (9) -> EA-MT stereo sample interleave
            (0x1C << 26) | (8 << 21) | (9 << 16) | (10 << 11) | (0x0A << 6) | 0x29,
            // PINTH $t3 (11), $t0 (8), $t1 (9)
            (0x1C << 26) | (8 << 21) | (9 << 16) | (11 << 11) | (0x0A << 6) | 0x28,
            // QFSRV $t4 (12), $t0 (8), $t1 (9)
            (0x1C << 26) | (8 << 21) | (9 << 16) | (12 << 11) | (0x1B << 6) | 0x28,
            // PCPYH $t5 (13), $t1 (9)
            (0x1C << 26) | (9 << 16) | (13 << 11) | (0x1B << 6) | 0x29,
            // PPACH $t6 (14), $t0 (8), $t1 (9)
            (0x1C << 26) | (8 << 21) | (9 << 16) | (14 << 11) | (0x17 << 6) | 0x09,
            // Unaligned 64-bit store/load pair: SDL/SDR $a1 (5) to 3($a0), then LDL/LDR into $t7 (15)
            (0x2C << 26) | (4 << 21) | (5 << 16) | 10, // SDL $a1, 10($a0)
            (0x2D << 26) | (4 << 21) | (5 << 16) | 3,  // SDR $a1, 3($a0)
            (0x1A << 26) | (4 << 21) | (15 << 16) | 10, // LDL $t7, 10($a0)
            (0x1B << 26) | (4 << 21) | (15 << 16) | 3, // LDR $t7, 3($a0)
            // CACHE 0x07 (IXIN) -> must verify and keep cache intact when no code changed
            (0x2F << 26) | (0x07 << 16),
            // ADDIU $s0 (16), $zero, 77
            (0x09 << 26) | (16 << 16) | 77,
            0x0000_0000,
            0x0000_0000,
        ];
        for m in [&mut m_ref, &mut m_jit] {
            for (i, &w) in program.iter().enumerate() {
                m.mem.patch_u32(base + (i as u32) * 4, w);
            }
        }
        let end_pc = base + (program.len() as u32) * 4;
        while m_ref.ee.pc < end_pc {
            m_ref.step();
        }
        let mut jit = ps2_jit::NativeJit::new(2 * 1024 * 1024).expect("NativeJit");
        let mut ran = 0u32;
        while m_jit.ee.pc < end_pc && ran < 64 {
            ran += jit.execute_budget(&mut m_jit, 16);
        }
        for reg in [10usize, 11, 12, 13, 14, 15, 16] {
            assert_eq!(
                m_jit.ee.gpr[reg], m_ref.ee.gpr[reg],
                "EE JIT vs interpreter mismatch on GPR[{reg}]"
            );
        }
        assert_eq!(
            m_jit.ee.gpr[15] as u64, 0x0123_4567_89AB_CDEFu64,
            "Unaligned SDL/SDR + LDL/LDR roundtrip must be exact"
        );
        // Verify self-modifying code + CACHE 0x07 DOES invalidate & execute the new word
        let smc_pc = base + 11 * 4; // ADDIU $s0, $zero, 77 -> patch to 99
        m_jit.mem.patch_u32(smc_pc, (0x09 << 26) | (16 << 16) | 99);
        m_jit.ee.pc = base + 10 * 4; // Re-run CACHE 0x07 then patched ADDIU
        while m_jit.ee.pc < end_pc {
            jit.execute_budget(&mut m_jit, 16);
        }
        assert_eq!(
            m_jit.ee.gpr_u32(16),
            99,
            "Coalesced I-cache verify must invalidate when a compiled RAM block is modified"
        );
    }

    // 2. SPU2 IOP 16-bit BCR DMA write into Sound RAM + BVOLL/MMIX + volume sweep (0xB01B) zero-clip
    {
        let mut m = Ps2Machine::new();
        // Stage a valid 16-byte PS-ADPCM block in IOP RAM at 0x0001_0000
        let adpcm_block: [u8; 16] = [
            0x02, 0x02, 0x33, 0x55, 0x22, 0x44, 0x11, 0x33, 0xEE, 0xCC, 0xDD, 0xBB, 0x00, 0x11,
            0xFF, 0xEE,
        ];
        m.mem.iop_ram_mut()[0x10000..0x10010].copy_from_slice(&adpcm_block);
        // Program SPU2 Core 0 TSA = 0x005000 (halfwords = 0x2800), Core 0 ATTR = DMA Write (0x0020 | 0xC000)
        m.spu2.write16(0x1A8, 0x0000); // TSAH
        m.spu2.write16(0x1AA, 0x2800); // TSAL -> byte addr 0x5000
        m.spu2.write16(0x19A, 0xC020); // Core 0 ATTR: enabled + DMA write
        // Write IOP DMA4 (SPU2 Core 0) MADR=0x10000, BCR via TWO 16-bit SH writes (BS=4 words, BA=1 block), CHCR=0x0100_0201
        m.iop.write32(
            0x1F80_10C0,
            0x0001_0000,
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
        m.iop.write16(
            0x1F80_10C4,
            0x0004,
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
        m.iop.write16(
            0x1F80_10C6,
            0x0001,
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
        m.iop.write32(
            0x1F80_10C8,
            0x0100_0201,
            &mut m.mem,
            &mut m.hw.sif,
            &mut m.spu2,
            &mut m.sio2,
            &mut m.cdvd,
        );
        assert_eq!(
            &m.spu2.ram()[0x5000..0x5010],
            &adpcm_block,
            "IOP 16-bit SH writes to DMA4 BCR.bs/ba must populate SPU2 Sound RAM"
        );

        // Configure Voice 0 with hardware sweep-decrease volume (`0xB01B`) and verify it decays cleanly without clipping
        m.spu2.write16(0x760, 0x3FFF); // Core 0 MVOLL
        m.spu2.write16(0x762, 0x3FFF); // Core 0 MVOLR
        m.spu2.write16(0x76C, 0x7FFF); // Core 0 BVOLL (ADMA volume address fix)
        m.spu2.write16(0x76E, 0x7FFF); // Core 0 BVOLR
        m.spu2.write16(0x198, 0x0FFF); // Core 0 MMIX
        m.spu2.write16(0x000, 0x3FFF); // V0 VOLL = +100%
        m.spu2.write16(0x002, 0x3FFF); // V0 VOLR = +100%
        m.spu2.write16(0x004, 0x1000); // V0 PITCH = 48 kHz
        m.spu2.write16(0x006, 0x000F); // V0 ADSR1 fast attack
        m.spu2.write16(0x008, 0x0000); // V0 ADSR2
        m.spu2.write16(0x1C0, 0x0000); // V0 SSAH
        m.spu2.write16(0x1C2, 0x2800); // V0 SSAL -> 0x5000
        m.spu2.write16(0x1A0, 0x0001); // KON Voice 0
        // Now write hardware decrease sweep 0xB01B (bit15=sweep, bit13=decrease)
        m.spu2.write16(0x000, 0xB01B);
        m.spu2.write16(0x002, 0xB01B);
        let pcm = m.spu2.mix_samples(2048);
        let tail_peak = pcm[1536..]
            .iter()
            .map(|&(l, r)| l.saturating_abs().max(r.saturating_abs()))
            .max()
            .unwrap_or(0);
        let clipped = pcm
            .iter()
            .filter(|&&(l, r)| l.saturating_abs() >= 32760 || r.saturating_abs() >= 32760)
            .count();
        assert_eq!(clipped, 0, "SPU2 sweep-decrease voice must never clip");
        assert!(
            tail_peak < 1000,
            "SPU2 decrease sweep 0xB01B must decay toward zero, got tail_peak={tail_peak}"
        );
    }

    // 3. DualShock 2 SIO2 `in_len < out_len` (5 -> 21 bytes, 0x79 pressure mode)
    {
        let mut sio2 = ps2_core::Sio2::new();
        sio2.pad0.analog_mode = true;
        sio2.pad0.pressure_mode = true;
        sio2.pad0.set_button(ps2_core::sio2::button::CROSS, true);
        // Descriptor: port=0, in_len=5, out_len=21
        let desc = (5u32 << 8) | (21u32 << 18);
        sio2.write32(0x00, desc);
        for b in [0x01u8, 0x42, 0x00, 0x00, 0x00] {
            sio2.write8(0x60, b);
        }
        sio2.write32(0x68, 0x01); // START_TRANSFER
        let mut reply = [0u8; 21];
        for slot in &mut reply {
            *slot = sio2.read8(0x64);
        }
        assert_eq!(reply[1], 0x79, "must report 0x79 DualShock 2 pressure mode");
        assert_eq!(
            &reply[5..9],
            &[0x80, 0x80, 0x80, 0x80],
            "analog sticks must stay centered when in_len < out_len"
        );
        assert_eq!(
            reply[15], 0xFF,
            "CROSS pressure byte must be 0xFF when pressed even when in_len=5, out_len=21"
        );
        assert_eq!(reply[16], 0x00, "SQUARE pressure byte must remain 0x00");
    }

    // 4. MangoHud-style resource overlay compositing + GPU preference parser
    {
        assert_eq!(GpuPreference::parse("igpu"), GpuPreference::Integrated);
        assert_eq!(GpuPreference::parse("dgpu"), GpuPreference::Discrete);
        assert_eq!(GpuPreference::parse("auto"), GpuPreference::Auto);

        let w = 640u32;
        let h = 360u32;
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        let hud = HudTelemetry {
            gpu_kind: "iGPU".to_string(),
            gpu_name: "Intel(R) Graphics (RPL-S)".to_string(),
            vram_used_mib: 120,
            vram_total_mib: 23834,
            gpu_util_pct: Some(52.0),
            gpu_clock_mhz: Some(700),
            gpu_temp_c: Some(41),
            fps: 60.2,
            frame_ms: 16.6,
            cpu_ms: 14.3,
            gpu_hw_ms: 7.4,
            vk_prep_ms: 3.1,
            cpu_util_pct: 120.0,
            ram_rss_mib: 245,
            internal_scale: 1,
            internal_w: 512,
            internal_h: 508,
            output_w: 1920,
            output_h: 1080,
            fsr: ps2_gs::FsrMode::Spatial,
            triangles: 32500,
            audio_status: "SPU2 48kHz OK".to_string(),
            frametime_history_ms: vec![16.1; 40],
        };
        draw_hud_overlay(&mut bgra, w, h, true, &hud);
        let non_zero_pixels = bgra
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        assert!(
            non_zero_pixels > 4000,
            "HUD overlay must draw visible panel, text, and sparkline (got {non_zero_pixels} px)"
        );
    }

    // 5. Real PS2 VU1 hardware parity: `WAITQ` paired with `MULq` in the same VLIW cycle
    // (as used by EA's frustum clipper at 0x596/0x598/0x59A in NFS Most Wanted) MUST commit the
    // pending `DIV` result to `Q` BEFORE `MULq` executes, in BOTH interpreter and `Vu1NativeJit`.
    {
        let nop_up = 0x0000_02FFu32;
        let nop_lo = 0x8000_033Cu32;
        // DIV Q, vf0.w, vf12.z (fs=0 fsf=3, ft=12 ftf=2, top=0x40, sub=0x38 -> (0x0E<<6)|0x3C)
        let div_vf12z = (0x40 << 25) | (2 << 23) | (3 << 21) | (12 << 16) | (0x0E << 6) | 0x3C;
        // WAITQ (top=0x40, sub=0x3B -> (0x0E<<6)|0x3F)
        let waitq_lo = (0x40 << 25) | (0x0E << 6) | 0x3F;
        // MULq.xy vf12, vf12, Q (dest=0xC, ft=0, fs=12, fd=12, op6=0x1C)
        let mulq_vf12 = (0xC << 21) | (12 << 11) | (12 << 6) | 0x1C;
        let ebit_nop = nop_up | (1 << 30);

        let prog: [(u32, u32); 4] = [
            (div_vf12z, nop_up),   // T=0: start DIV Q = 1.0 / 4.0 = 0.25 (q_delay = 7)
            (waitq_lo, mulq_vf12), // T=1: WAITQ commits 0.25 BEFORE MULq.xy vf12 *= Q!
            (nop_lo, ebit_nop),    // T=2: E-bit stop
            (nop_lo, nop_up),      // T=3: E-bit delay slot
        ];

        let run_vu1 = |use_jit: bool| -> [f32; 4] {
            let mut m = Ps2Machine::new();
            m.vu1.q = 10.0; // Stale Q from previous vertex!
            m.vu1.vf[12] = [8.0, 12.0, 4.0, 1.0];
            for (idx, &(lo, up)) in prog.iter().enumerate() {
                let off = idx * 8;
                m.vu1.code_mem_mut()[off..off + 4].copy_from_slice(&lo.to_le_bytes());
                m.vu1.code_mem_mut()[off + 4..off + 8].copy_from_slice(&up.to_le_bytes());
            }
            m.vu1.code_gen += 1;
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            if use_jit {
                let jit = ps2_jit::Vu1NativeJit::new(512 * 1024).expect("Vu1NativeJit");
                m.vu1.set_jit_executor(Some(Box::new(jit)));
            }
            let _ = use_jit;
            m.vu1.run_microprogram(0, None, 64);
            m.vu1.vf[12]
        };

        let ref_vf12 = run_vu1(false);
        let jit_vf12 = run_vu1(true);
        assert_eq!(
            ref_vf12,
            [2.0, 3.0, 4.0, 1.0],
            "VU1 interpreter: WAITQ must commit Q=0.25 before paired MULq (not stale Q=10.0)"
        );
        assert_eq!(
            jit_vf12, ref_vf12,
            "Vu1NativeJit must match interpreter bit-for-bit on MULq | WAITQ VLIW pair"
        );
    }
}
