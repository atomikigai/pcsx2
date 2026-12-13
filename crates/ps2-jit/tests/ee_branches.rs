//! Run native EE branch chains against the interpreter, including the delay slots.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use ps2_core::Ps2Machine;
use ps2_jit::NativeJit;

#[test]
fn streamed_routines_are_rechecked_on_direct_and_indirect_calls() {
    let mut native = Ps2Machine::new();
    let mut reference = Ps2Machine::new();
    let mut jit = NativeJit::new(256 * 1024).unwrap();
    let start = 0x10_0000;
    let overlay = 0x1b0_0000;
    let program: [u32; 14] = [
        0x3c08_01b0, // lui t0,0x1b0
        0x3c09_254a, // lui t1,0x254a (addiu t2,t2,imm)
        0x3529_0001, // ori t1,t1,1
        0xad09_0004, // replace the routine's delay slot in guest RAM
        0x0c6c_0000, // jal 0x1b00000
        0x2529_0001, // addiu t1,t1,1
        0xad09_0004, // replace it again before JALR
        0x0100_f809, // jalr ra,t0
        0x2529_0001, // addiu t1,t1,1
        0x256b_0001, // addiu t3,t3,1
        0x2d6c_0004, // sltiu t4,t3,4
        0x1580_fff7, // bne t4,zero,store
        0,
        0x0000_000d, // break
    ];
    for machine in [&mut native, &mut reference] {
        for (i, word) in program.into_iter().enumerate() {
            let off = start + i * 4;
            machine.mem.ram_mut()[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        machine.mem.ram_mut()[overlay..overlay + 4].copy_from_slice(&0x03e0_0008u32.to_le_bytes()); // jr ra
        machine.ee.reset_for_elf(start as u32);
    }
    native.ee_overlay_start = Some(overlay as u32);
    jit.execute_budget(&mut native, 256);
    for _ in 0..256 {
        if reference.ee.halted {
            break;
        }
        reference.step();
    }
    assert!(native.ee.halted && reference.ee.halted);
    assert_eq!(native.ee.gpr, reference.ee.gpr);
    assert_eq!(native.ee.gpr[10], 36);
    assert!(jit.stats.cache_hits > 0);
    assert_eq!(jit.stats.flushes_icache, 0);
}

#[test]
fn chained_branches_preserve_comparisons_and_delay_slots() {
    let program: [u32; 17] = [
        0x2408_0020, // addiu t0,zero,32
        0x3c09_8000, // lui t1,0x8000
        0x240a_0003, // addiu t2,zero,3
        0x2508_ffff, // loop: addiu t0,t0,-1
        0x1500_fffe, // bne t0,zero,loop
        0x2529_ffff, // addiu t1,t1,-1 (wrap and sign extend)
        0x5408_0002, // bnel zero,t0,+2 (annul)
        0x254a_0010, // addiu t2,t2,16
        0x1008_0002, // beq zero,t0,+2
        0x2508_0001, // addiu t0,t0,1 (writes a compared register)
        0x254a_0020, // skipped
        0x550a_0002, // bnel t0,t2,+2
        0x254a_ffff, // addiu t2,t2,-1
        0x254a_0040, // skipped
        0x010a_5821, // addu t3,t0,t2
        0x0168_6023, // subu t4,t3,t0
        0x0000_000d, // break
    ];
    let mut native = Ps2Machine::new();
    let mut reference = Ps2Machine::new();
    let start = 0x10_0000;
    for machine in [&mut native, &mut reference] {
        for (i, word) in program.into_iter().enumerate() {
            let off = start + i * 4;
            machine.mem.ram_mut()[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        machine.ee.reset_for_elf(start as u32);
    }
    let mut jit = NativeJit::new(256 * 1024).unwrap();
    jit.execute_budget(&mut native, 256);
    for _ in 0..256 {
        if reference.ee.halted {
            break;
        }
        reference.step();
    }
    assert!(native.ee.halted && reference.ee.halted);
    assert!(jit.stats.self_chained_loops > 0);
    assert_eq!(native.ee.pc, reference.ee.pc);
    assert_eq!(native.ee.gpr, reference.ee.gpr);
    assert_eq!(native.ee.gpr[9], 0x7fff_ffe0);
    assert_eq!(native.ee.gpr[12], 2);
}

#[test]
fn memory_chains_survive_code_cache_reuse() {
    let mut native = Ps2Machine::new();
    let mut reference = Ps2Machine::new();
    let mut jit = NativeJit::new(128 * 1024).unwrap();
    let start = 0x10_0000;
    // Enough short blocks to force several cache refills. The second pass
    // changes their contents and explicitly invalidates a resident code page.
    for increment in [1, 3] {
        let mut program: Vec<u32> = vec![
            0x2408_fff0, // addiu t0,zero,-16
            0x3c09_7000, // lui   t1,0x7000 (scratchpad)
            0x2529_0100, // addiu t1,t1,256
        ];
        for _ in 0..512 {
            program.extend([
                0x254a_0000 | increment, // addiu t2,t2,increment
                0xad0a_0110,             // sw t2,272(t0) wraps to RAM offset 256
                0x8d0b_0110,             // lw t3,272(t0)
                0xad2b_ff80,             // sw t3,-128(t1)
                0x8d2a_ff80,             // lw t2,-128(t1)
                0x1000_0001,             // beq zero,zero,next
                0x256b_0001,             // addiu t3,t3,1
            ]);
        }
        program.push(0x0000_000d); // break
        for machine in [&mut native, &mut reference] {
            for (i, word) in program.iter().enumerate() {
                let off = start + i * 4;
                machine.mem.ram_mut()[off..off + 4].copy_from_slice(&word.to_le_bytes());
            }
            machine.ee.reset_for_elf(start as u32);
        }
        jit.invalidate_page((start + program.len() * 4 - 4) as u32);
        for _ in 0..512 {
            if native.ee.halted {
                break;
            }
            let retired = jit.execute_budget(&mut native, 63);
            for _ in 0..retired {
                reference.step();
            }
            assert_eq!(native.ee.pc, reference.ee.pc);
            assert_eq!(native.ee.gpr, reference.ee.gpr);
        }
        assert!(native.ee.halted && reference.ee.halted);
        assert_eq!(native.ee.gpr[10], 512 * u128::from(increment));
        assert_eq!(native.mem.ram(), reference.mem.ram());
        assert_eq!(native.mem.scratchpad(), reference.mem.scratchpad());
    }
    assert!(jit.stats.flushes_capacity > 0);
    assert_eq!(jit.stats.flushes_page, 1);
}

#[test]
fn reused_load_store_blocks_accept_ram_aliases_and_scratchpad() {
    let program: [u32; 6] = [
        0xad09_fffc, // sw t1,-4(t0)
        0x8d0a_fffc, // lw t2,-4(t0)
        0x950b_fffe, // lhu t3,-2(t0)
        0xa10b_fffc, // sb t3,-4(t0)
        0x810c_fffc, // lb t4,-4(t0)
        0x0000_000d, // break
    ];
    let mut native = Ps2Machine::new();
    let mut reference = Ps2Machine::new();
    let mut jit = NativeJit::new(256 * 1024).unwrap();
    let start = 0x10_0000;
    for machine in [&mut native, &mut reference] {
        for (i, word) in program.into_iter().enumerate() {
            let off = start + i * 4;
            machine.mem.ram_mut()[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    for first in [0, 0x7000_0000] {
        jit.clear();
        for region in [
            first,
            0,
            0x2000_0000,
            0x3000_0000,
            0x8000_0000,
            0xa000_0000,
            0x7000_0000,
        ] {
            for machine in [&mut native, &mut reference] {
                machine.ee.reset_for_elf(start as u32);
                machine.ee.gpr[8] = region + 0x104;
                machine.ee.gpr[9] = 0x80fe_6321 ^ region;
            }
            jit.execute_budget(&mut native, 32);
            for _ in program {
                reference.step();
            }
            assert!(native.ee.halted && reference.ee.halted);
            assert_eq!(native.ee.gpr, reference.ee.gpr, "region {region:#x}");
            assert_eq!(
                &native.mem.ram()[0x100..0x104],
                &reference.mem.ram()[0x100..0x104]
            );
            assert_eq!(native.mem.scratchpad(), reference.mem.scratchpad());
        }
        assert!(jit.stats.cache_hits > 0);
    }
}
