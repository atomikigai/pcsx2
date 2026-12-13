//! Run with the same local disc and snapshot as tests/e2e/ps2-aspect.e2e.yaml.
use ps2_core::Ps2Machine;

#[test]
fn most_wanted_projection_survives_reload_without_changing_standard_saves() {
    let (Some(iso), Some(state)) = (
        std::env::var_os("PS2_NFSMW_ISO"),
        std::env::var_os("PS2_NFSMW_RACE_STATE"),
    ) else {
        eprintln!("Skipping Most Wanted regression: local ISO and race state required");
        return;
    };

    let mut machine = Ps2Machine::new();
    machine.mount_iso_file(&iso).unwrap();
    let projection = |machine: &Ps2Machine| {
        let ram = machine.mem.ram();
        let word = |i: usize| u32::from_le_bytes(ram[i..i + 4].try_into().unwrap());
        (word(0x00aa_fdd4), word(0x0054_ba38))
    };
    let before_boot = projection(&machine);
    assert_eq!(machine.enable_widescreen(), Some(0x270f_8c03));
    assert_eq!(projection(&machine), before_boot);

    machine.load_state_file(&state).unwrap();
    let wide = (1, 0.75_f32.to_bits());
    assert_eq!(projection(&machine), wide);
    assert_eq!(machine.enable_widescreen(), Some(0x270f_8c03));
    let snapshot = machine.save_state_bytes();
    assert_eq!(projection(&machine), wide);
    machine.load_state_bytes(&snapshot).unwrap();
    assert_eq!(projection(&machine), wide);

    let mut standard = Ps2Machine::new();
    standard.mount_iso_file(iso).unwrap();
    standard.load_state_file(state).unwrap();
    assert_eq!(projection(&standard), (0, 0x3f35_c28f));
    let original = standard.mem.ram().to_vec();
    machine.disable_widescreen();
    assert_eq!(projection(&machine), projection(&standard));
    assert!(machine.mem.ram() == original);
    assert_eq!(machine.enable_widescreen(), Some(0x270f_8c03));
    assert_eq!(projection(&machine), wide);
    // A subsequent game write takes precedence over restoring the old HUD flag.
    machine.mem.ram_mut()[0x00aa_fdd4] = 2;
    machine.disable_widescreen();
    assert_eq!(projection(&machine), (2, 0x3f35_c28f));
    standard.load_state_bytes(&snapshot).unwrap();
    assert!(
        standard.mem.ram() == original,
        "EE RAM changed on round trip"
    );
}
