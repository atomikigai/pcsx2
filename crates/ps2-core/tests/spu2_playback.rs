//! Exercise the public SPU2 register, DMA and 48 kHz playback paths.

use ps2_core::{Ps2Machine, Spu2, encode_adpcm_block};

fn playback() -> Spu2 {
    let mut spu = Spu2::new();
    spu.audio_stream_enabled = true;
    for (i, level) in [8_192, -12_288, 16_384].into_iter().enumerate() {
        let addr = 0x1000 + 16 * i;
        let mut block = encode_adpcm_block(&[level; 28], [4, 0, 3][i]);
        // A non-zero predictor makes stale ADPCM history audible on resume.
        block[0] |= 0x10;
        spu.ram_mut()[addr..addr + 16].copy_from_slice(&block);
    }
    spu.write16(0x1c2, 0x800);
    spu.write16(0x004, 0x1090);
    spu.write16(0x1a0, 1);
    spu
}

fn render(spu: &mut Spu2, ticks: u32) -> Vec<(i16, i16)> {
    spu.step_cycles(ticks * 768);
    let mut output = Vec::new();
    spu.drain_audio_stream(&mut output);
    output
}

#[test]
fn mid_block_save_resumes_at_the_exact_stereo_sample() {
    let mut machine = Ps2Machine::new();
    machine.spu2 = playback();
    machine.spu2.push_adma_chunk(1, &[0x13; 1024]);
    machine.spu2.write16(0x002, 0xa010);
    render(&mut machine.spu2, 38);
    machine.spu2.step_cycles(510);
    machine.spu2.write16(0x1a4, 1);
    let state = machine.save_state_bytes();
    machine.spu2.step_cycles(258);
    let expected = render(&mut machine.spu2, 512);
    assert_eq!(expected.len(), 513);
    machine.load_state_bytes(&state).unwrap();
    machine.spu2.step_cycles(258);
    assert_eq!(render(&mut machine.spu2, 512), expected);
}

#[test]
fn loading_state_discards_audio_from_the_previous_timeline() {
    let mut machine = Ps2Machine::new();
    machine.spu2 = playback();
    let state = machine.save_state_bytes();
    machine.load_state_bytes(&state).unwrap();
    let expected = render(&mut machine.spu2, 100);
    machine.spu2.write16(0x1a4, 1);
    machine.spu2.push_adma_chunk(1, &[0x24; 1024]);
    machine.spu2.step_cycles(768 * 6 + 767);
    machine.load_state_bytes(&state).unwrap();
    machine.spu2.step_cycles(1);
    assert_eq!(render(&mut machine.spu2, 100), expected);
}

#[test]
fn routing_off_then_on_preserves_predictor_and_envelope() {
    let mut reference = playback();
    let mut routed = playback();
    routed.write16(0x198, 0);
    assert_eq!(render(&mut routed, 41), vec![(0, 0); 41]);
    render(&mut reference, 41);
    routed.write16(0x198, 0xfff);
    assert_eq!(render(&mut routed, 47), render(&mut reference, 47));
}

#[test]
fn volume_sweep_is_independent_of_iop_batch_size() {
    let mut single = playback();
    let mut batch = playback();
    for spu in [&mut single, &mut batch] {
        spu.write16(0x000, 0);
        spu.write16(0x000, 0x801c);
        spu.write16(0x002, 0xa020);
    }
    let expected: Vec<_> = (0..513).flat_map(|_| render(&mut single, 1)).collect();
    assert_eq!(render(&mut batch, 513), expected);
}

#[test]
fn muted_stream_still_consumes_dma_and_finishes_releases() {
    let mut reference = playback();
    let mut muted = playback();
    for spu in [&mut reference, &mut muted] {
        spu.push_adma_chunk(0, &[0x1e; 1024]);
        spu.write16(0x1a4, 1);
    }
    muted.audio_stream_enabled = false;
    assert!(render(&mut muted, 223).is_empty());
    render(&mut reference, 223);
    assert_eq!(muted.read16(0x00a), reference.read16(0x00a));
    assert_eq!(muted.active_voice_count(), 0);
    assert_eq!(muted.adma_fifo_len(0), 33);
    muted.audio_stream_enabled = true;
    assert_eq!(render(&mut muted, 64), render(&mut reference, 64));
}

#[test]
fn loud_voices_saturate_before_master_volume() {
    let mut spu = Spu2::new();
    spu.audio_stream_enabled = true;
    spu.ram_mut()[..16].copy_from_slice(&encode_adpcm_block(&[24_576; 28], 7));
    spu.write16(0x760, 0x2000);
    spu.write16(0x762, 0x6000);
    spu.write16(0x1a0, 0xffff);
    spu.write16(0x1a2, 0xff);
    let pcm = render(&mut spu, 56);
    assert!(pcm[1..].iter().all(|&p| p == (16_383, -16_384)));
}
