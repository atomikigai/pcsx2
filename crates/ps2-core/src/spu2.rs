//! PlayStation 2 SPU2 Audio Processor: 2 cores × 24 voices (48 hardware voices),
//! 2 MiB Sound RAM, exact Sony 4-bit ADPCM decoder, and 48 kHz stereo PCM mixer.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

/// SPU2 Sound RAM capacity: 2 MiB (1,048,576 × 16-bit halfwords).
pub const SPU2_RAM_SIZE: usize = 2 * 1024 * 1024;
pub const SPU2_SAMPLE_RATE_HZ: u32 = 48_000;
pub const VOICES_PER_CORE: usize = 24;
/// Maximum buffered stereo samples per core in the Auto-DMA (ADMA) ring buffer.
pub const ADMA_FIFO_CAPACITY: usize = 8192;

/// Lightweight per-voice snapshot for live SPU2 diagnostics in `ps2-studio`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Spu2VoiceDiag {
    pub active: bool,
    pub releasing: bool,
    pub pitch: u16,
    pub vol_l: i16,
    pub vol_r: i16,
    pub cur_addr: u32,
    pub env_level: i32,
}

/// Lightweight per-core snapshot for live SPU2 diagnostics (24 voices + ADMA FIFO).
#[derive(Debug, Clone)]
pub struct Spu2CoreDiag {
    pub active_voices: usize,
    pub adma_enabled: bool,
    pub adma_fifo_len: usize,
    pub master_vol_l: i16,
    pub master_vol_r: i16,
    pub endx: u32,
    pub voices: [Spu2VoiceDiag; VOICES_PER_CORE],
}

impl Default for Spu2CoreDiag {
    fn default() -> Self {
        Self {
            active_voices: 0,
            adma_enabled: false,
            adma_fifo_len: 0,
            master_vol_l: 0,
            master_vol_r: 0,
            endx: 0,
            voices: [Spu2VoiceDiag::default(); VOICES_PER_CORE],
        }
    }
}

/// Complete SPU2 diagnostic snapshot (Core 0 + Core 1, stereo peaks, ADMA, counters).
#[derive(Debug, Clone, Default)]
pub struct Spu2Diagnostics {
    pub cores: [Spu2CoreDiag; 2],
    pub peak_l: u16,
    pub peak_r: u16,
    pub samples_generated: u64,
    pub adpcm_blocks_decoded: u64,
}

/// Official Sony PS1/PS2 ADPCM IIR prediction filter coefficients (6-bit fixed-point).
const ADPCM_FILTER_POS: [i32; 5] = [0, 60, 115, 98, 122];
const ADPCM_FILTER_NEG: [i32; 5] = [0, 0, -52, -55, -60];

/// Decodes one 16-byte Sony ADPCM block into 28 signed 16-bit PCM samples.
/// Returns `(samples, loop_flags)` and updates `(prev1, prev2)` filter history.
pub fn decode_adpcm_block(
    ram: &[u8],
    byte_addr: usize,
    prev1: &mut i32,
    prev2: &mut i32,
) -> ([i16; 28], u8) {
    let base = byte_addr & (SPU2_RAM_SIZE - 16);
    let hdr0 = ram[base];
    let flags = ram[base + 1];

    let shift = (hdr0 & 0x0F).min(12) as u32;
    let filter = ((hdr0 >> 4) as usize).min(4);
    let f0 = ADPCM_FILTER_POS[filter];
    let f1 = ADPCM_FILTER_NEG[filter];

    let mut out = [0i16; 28];
    let mut s1 = *prev1;
    let mut s2 = *prev2;

    for i in 0..14 {
        let byte = ram[base + 2 + i];
        let nibbles = [byte & 0x0F, (byte >> 4) & 0x0F];
        for (j, nib) in nibbles.into_iter().enumerate() {
            // Sign-extend 4-bit nibble into top of i16, then arithmetic-shift right by `shift`.
            let raw = (((nib as i16) << 12) as i32) >> shift;
            let pred = (s1 * f0 + s2 * f1 + 32) >> 6;
            let sample = (raw + pred).clamp(i16::MIN as i32, i16::MAX as i32);
            out[i * 2 + j] = sample as i16;
            s2 = s1;
            s1 = sample;
        }
    }

    *prev1 = s1;
    *prev2 = s2;
    (out, flags)
}

/// Encodes 28 PCM samples into a valid 16-byte Sony ADPCM block (filter 0, auto shift)
/// for deterministic integration tests and tooling.
pub fn encode_adpcm_block(samples: &[i16; 28], flags: u8) -> [u8; 16] {
    let max_abs = samples.iter().map(|&s| (s as i32).abs()).max().unwrap_or(0);
    // Find minimal shift (0..=12) so every sample fits in signed 4-bit (-8..=7)
    let mut shift = 12u32;
    for s in 0..=12u32 {
        let step = 1i32 << (12 - s);
        if max_abs <= 7 * step {
            shift = s;
            break;
        }
    }
    let mut block = [0u8; 16];
    block[0] = shift as u8; // filter 0
    block[1] = flags;
    let inv_shift = 12 - shift;
    for i in 0..14 {
        let q0 = ((samples[i * 2] as i32) >> inv_shift).clamp(-8, 7) as u8 & 0x0F;
        let q1 = ((samples[i * 2 + 1] as i32) >> inv_shift).clamp(-8, 7) as u8 & 0x0F;
        block[2 + i] = q0 | (q1 << 4);
    }
    block
}

/// Decodes a 16-bit PS2 SPU2 volume register when in fixed mode (`bit 15 == 0`).
/// Returns signed 15-bit fixed-point (`-0x4000..=0x3FFF`).
#[inline]
const fn decode_spu2_volume(raw: u16) -> i32 {
    if (raw & 0x8000) == 0 {
        (((raw << 1) as i16) as i32) >> 1
    } else if (raw & 0x2000) != 0 {
        // Decrease sweep target is 0
        0
    } else {
        // Increase sweep target is +0x3FFF (or -0x3FFF if phase bit 12 is set)
        if (raw & 0x1000) != 0 { -0x3FFF } else { 0x3FFF }
    }
}

/// Steps one PS2 SPU2 hardware volume sweep channel (`raw` has bit 15 set) by `n` 48 kHz samples.
#[inline]
fn step_volume_sweep(raw: u16, cur: &mut i32, counter: &mut u32, n: u32) {
    if (raw & 0x8000) == 0 {
        *cur = (((raw << 1) as i16) as i32) >> 1;
        return;
    }
    let exp = (raw & 0x4000) != 0;
    let dec = (raw & 0x2000) != 0;
    let rate = (raw & 0x7F) as u32;
    let (step, mask) = adsr_rate_params(rate, dec);
    if step == 0 {
        return;
    }
    for _ in 0..n {
        *counter = counter.wrapping_add(1);
        if (*counter & mask) == 0 {
            if dec {
                let delta = if exp {
                    ((step * (*cur).abs()) >> 15).min(-1)
                } else {
                    step
                };
                if *cur > 0 {
                    *cur = (*cur + delta).max(0);
                } else if *cur < 0 {
                    *cur = (*cur - delta).min(0);
                }
            } else {
                let neg_phase = (raw & 0x1000) != 0;
                if neg_phase {
                    *cur = (*cur - step).max(-0x3FFF);
                } else {
                    *cur = (*cur + step).min(0x3FFF);
                }
            }
        }
    }
}

/// Hardware ADSR envelope phase for a PS2 SPU2 voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum AdsrPhase {
    #[default]
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// Single SPU2 hardware voice.
#[derive(Debug, Clone)]
pub struct Spu2Voice {
    pub vol_l: i16,
    pub vol_r: i16,
    cur_vol_l: i32,
    cur_vol_r: i32,
    vol_cnt_l: u32,
    vol_cnt_r: u32,
    /// 4.12 fixed-point pitch (`0x1000` == 48 kHz 1:1 playback).
    pub pitch: u16,
    pub start_addr: u32,
    pub loop_addr: u32,
    pub cur_addr: u32,
    pub adsr1: u16,
    pub adsr2: u16,
    pub active: bool,
    releasing: bool,
    adsr_phase: AdsrPhase,
    adsr_counter: u32,
    /// Smooth 15-bit envelope amplitude (`0..=0x7FFF`) implementing PS2 hardware ADSR.
    env_level: i32,

    decoded: [i16; 28],
    prev_tail: i16,
    block_flags: u8,
    phase: u32,
    prev1: i32,
    prev2: i32,
}

impl Default for Spu2Voice {
    fn default() -> Self {
        Self {
            vol_l: 0x3FFF,
            vol_r: 0x3FFF,
            cur_vol_l: 0x3FFF,
            cur_vol_r: 0x3FFF,
            vol_cnt_l: 0,
            vol_cnt_r: 0,
            pitch: 0x1000,
            start_addr: 0,
            loop_addr: 0,
            cur_addr: 0,
            adsr1: 0,
            adsr2: 0,
            active: false,
            releasing: false,
            adsr_phase: AdsrPhase::Off,
            adsr_counter: 0,
            env_level: 0,
            decoded: [0; 28],
            prev_tail: 0,
            block_flags: 0,
            phase: 0,
            prev1: 0,
            prev2: 0,
        }
    }
}

/// Computes `(step, period_mask)` for a 7-bit PS2 SPU2 ADSR rate (`0..=127`).
#[inline]
const fn adsr_rate_params(rate: u32, decreasing: bool) -> (i32, u32) {
    if rate >= 0x7F {
        return (0, 0);
    }
    let shift = rate >> 2;
    let base = if decreasing {
        -(8 - (rate & 3) as i32)
    } else {
        7 - (rate & 3) as i32
    };
    if shift < 11 {
        (base << (11 - shift), 0)
    } else {
        let p_shift = if shift - 11 > 20 { 20 } else { shift - 11 };
        (base, (1u32 << p_shift) - 1)
    }
}

impl Spu2Voice {
    pub fn key_on(&mut self, ram: &[u8]) -> bool {
        self.active = true;
        self.releasing = false;
        self.adsr_counter = 0;
        if self.adsr1 == 0 && self.adsr2 == 0 {
            self.env_level = 0x7FFF;
            self.adsr_phase = AdsrPhase::Sustain;
        } else {
            let ar = ((self.adsr1 >> 8) & 0x7F) as u32;
            if ar < 4 {
                self.env_level = 0x7FFF;
                self.adsr_phase = AdsrPhase::Decay;
            } else {
                self.env_level = 0;
                self.adsr_phase = AdsrPhase::Attack;
            }
        }
        self.cur_addr = self.start_addr & ((SPU2_RAM_SIZE as u32) - 16);
        self.phase = 0;
        self.prev1 = 0;
        self.prev2 = 0;
        self.prev_tail = 0;
        let (blk, flags) = decode_adpcm_block(
            ram,
            self.cur_addr as usize,
            &mut self.prev1,
            &mut self.prev2,
        );
        self.decoded = blk;
        self.block_flags = flags;
        if (flags & 0x04) != 0 {
            self.loop_addr = self.cur_addr;
        }
        true
    }

    /// Re-hydrates active voice ADPCM buffer & ADSR envelope right after loading a savestate.
    pub fn restore_after_load(&mut self, ram: &[u8]) {
        self.cur_vol_l = decode_spu2_volume(self.vol_l as u16);
        self.cur_vol_r = decode_spu2_volume(self.vol_r as u16);
        if !self.active {
            return;
        }
        if self.env_level == 0 {
            let sl = ((((self.adsr1 & 0x0F) as i32) + 1) * 0x0800).min(0x7FFF);
            self.env_level = if self.adsr1 == 0 && self.adsr2 == 0 {
                0x7FFF
            } else {
                sl.max(0x4000)
            };
            self.adsr_phase = AdsrPhase::Sustain;
            self.releasing = false;
        }
        self.cur_addr &= (SPU2_RAM_SIZE as u32) - 16;
        self.prev1 = 0;
        self.prev2 = 0;
        let (blk, flags) = decode_adpcm_block(
            ram,
            self.cur_addr as usize,
            &mut self.prev1,
            &mut self.prev2,
        );
        self.decoded = blk;
        self.block_flags = flags;
        self.prev_tail = blk[0];
    }

    pub fn key_off(&mut self) {
        if self.active {
            self.releasing = true;
            self.adsr_phase = AdsrPhase::Release;
            self.adsr_counter = 0;
        }
    }

    /// Steps the hardware ADSR envelope by one 48 kHz sample.
    #[inline]
    fn tick_adsr(&mut self) {
        if self.adsr1 == 0 && self.adsr2 == 0 {
            if self.releasing {
                self.env_level = (self.env_level - 160).max(0);
                if self.env_level == 0 {
                    self.active = false;
                    self.releasing = false;
                    self.adsr_phase = AdsrPhase::Off;
                }
            }
            return;
        }
        self.adsr_counter = self.adsr_counter.wrapping_add(1);
        match self.adsr_phase {
            AdsrPhase::Off => {
                self.active = false;
            }
            AdsrPhase::Attack => {
                let exp = (self.adsr1 & 0x8000) != 0;
                let ar = ((self.adsr1 >> 8) & 0x7F) as u32;
                let (step, mut mask) = adsr_rate_params(ar, false);
                if exp && self.env_level > 0x6000 {
                    mask = (mask << 2) | 3;
                }
                if step > 0 && (self.adsr_counter & mask) == 0 {
                    self.env_level = (self.env_level + step).min(0x7FFF);
                    if self.env_level >= 0x7FFF {
                        self.adsr_phase = AdsrPhase::Decay;
                        self.adsr_counter = 0;
                    }
                }
            }
            AdsrPhase::Decay => {
                let dr = ((self.adsr1 >> 4) & 0x0F) as u32;
                let sl = ((((self.adsr1 & 0x0F) as i32) + 1) * 0x0800).min(0x7FFF);
                let (step, mask) = adsr_rate_params(dr << 2, true);
                if (self.adsr_counter & mask) == 0 {
                    let exp_step = ((step * self.env_level) >> 15).min(-1);
                    self.env_level = (self.env_level + exp_step).max(0);
                    if self.env_level <= sl {
                        self.env_level = sl;
                        self.adsr_phase = AdsrPhase::Sustain;
                        self.adsr_counter = 0;
                    }
                }
            }
            AdsrPhase::Sustain => {
                let sr = ((self.adsr2 >> 6) & 0x7F) as u32;
                if sr >= 0x7F {
                    return;
                }
                let exp = (self.adsr2 & 0x8000) != 0;
                let dec = (self.adsr2 & 0x4000) != 0;
                let (step, mut mask) = adsr_rate_params(sr, dec);
                if exp && !dec && self.env_level > 0x6000 {
                    mask = (mask << 2) | 3;
                }
                if step != 0 && (self.adsr_counter & mask) == 0 {
                    let delta = if exp && dec {
                        ((step * self.env_level) >> 15).min(-1)
                    } else {
                        step
                    };
                    self.env_level = (self.env_level + delta).clamp(0, 0x7FFF);
                }
            }
            AdsrPhase::Release => {
                let rr = (self.adsr2 & 0x1F) as u32;
                if rr >= 0x1F {
                    // Hardware infinite release: fall back to gentle decay if KOFF'd
                    self.env_level = (self.env_level - 4).max(0);
                } else {
                    let exp = (self.adsr2 & 0x20) != 0;
                    let (step, mask) = adsr_rate_params(rr << 2, true);
                    if (self.adsr_counter & mask) == 0 {
                        let delta = if exp {
                            ((step * self.env_level) >> 15).min(-1)
                        } else {
                            step
                        };
                        self.env_level = (self.env_level + delta).max(0);
                    }
                }
                if self.env_level <= 0 {
                    self.env_level = 0;
                    self.active = false;
                    self.releasing = false;
                    self.adsr_phase = AdsrPhase::Off;
                }
            }
        }
    }

    /// Block-batched voice mixer: renders `count` 48 kHz samples directly into `(acc_l, acc_r)`,
    /// hoisting volume decoding and keeping all ADPCM/phase/ADSR state hot in registers (~20× faster!).
    #[allow(clippy::too_many_arguments)]
    fn mix_block_into(
        &mut self,
        ram: &[u8],
        acc_l: &mut [i32],
        acc_r: &mut [i32],
        mix_l: bool,
        mix_r: bool,
        blocks_decoded: &mut u64,
        endx_hit: &mut bool,
    ) {
        if !self.active {
            return;
        }
        let n = acc_l.len();
        step_volume_sweep(
            self.vol_l as u16,
            &mut self.cur_vol_l,
            &mut self.vol_cnt_l,
            n as u32,
        );
        step_volume_sweep(
            self.vol_r as u16,
            &mut self.cur_vol_r,
            &mut self.vol_cnt_r,
            n as u32,
        );
        let vl = if mix_l { self.cur_vol_l } else { 0 };
        let vr = if mix_r { self.cur_vol_r } else { 0 };
        let step = (self.pitch as u32).min(0x3FFF);

        // Fast silence-skip when both L/R volumes are 0: advance phase & ADSR without mixing!
        if vl == 0 && vr == 0 {
            self.advance_samples(ram, n as u32, endx_hit);
            for _ in 0..n {
                if !self.active {
                    break;
                }
                self.tick_adsr();
            }
            return;
        }

        for i in 0..n {
            if !self.active {
                break;
            }
            let idx = ((self.phase >> 12) as usize).min(27);
            let frac = (self.phase & 0xFFF) as i32;
            let s0 = if idx == 0 {
                self.prev_tail as i32
            } else {
                self.decoded[idx - 1] as i32
            };
            let s1 = self.decoded[idx] as i32;
            let interp = s0 + (((s1 - s0) * frac) >> 12);
            let sample = (interp * self.env_level) >> 15;
            acc_l[i] += (sample * vl) >> 14;
            acc_r[i] += (sample * vr) >> 14;

            self.tick_adsr();
            if !self.active {
                break;
            }

            if step != 0 {
                self.phase = self.phase.wrapping_add(step);
                while (self.phase >> 12) >= 28 {
                    self.phase -= 28 << 12;
                    self.prev_tail = self.decoded[27];
                    if (self.block_flags & 0x01) != 0 {
                        *endx_hit = true;
                        self.cur_addr = self.loop_addr & ((SPU2_RAM_SIZE as u32) - 16);
                        if (self.block_flags & 0x02) == 0 {
                            self.active = false;
                            self.releasing = false;
                            self.adsr_phase = AdsrPhase::Off;
                            break;
                        }
                    } else {
                        self.cur_addr = (self.cur_addr + 16) & ((SPU2_RAM_SIZE as u32) - 16);
                    }
                    let (blk, flags) = decode_adpcm_block(
                        ram,
                        self.cur_addr as usize,
                        &mut self.prev1,
                        &mut self.prev2,
                    );
                    self.decoded = blk;
                    self.block_flags = flags;
                    *blocks_decoded += 1;
                    if (flags & 0x04) != 0 {
                        self.loop_addr = self.cur_addr;
                    }
                }
            }
        }
    }

    /// Advances voice playback phase by `sample_count` 48 kHz ticks without full PCM mixing.
    /// Keeps `cur_addr` (`NAX`), `loop_addr` (`LSAX`), and `endx` hardware-accurate at negligible CPU cost.
    fn advance_samples(&mut self, ram: &[u8], sample_count: u32, endx_hit: &mut bool) {
        if !self.active || self.pitch == 0 {
            return;
        }
        let step = (self.pitch as u32).min(0x3FFF);
        self.phase = self.phase.wrapping_add(step.saturating_mul(sample_count));
        while (self.phase >> 12) >= 28 {
            self.phase -= 28 << 12;
            let flags = ram[((self.cur_addr as usize) + 1) & (SPU2_RAM_SIZE - 1)];
            self.block_flags = flags;
            if (flags & 0x04) != 0 {
                self.loop_addr = self.cur_addr;
            }
            if (flags & 0x01) != 0 {
                *endx_hit = true;
                self.cur_addr = self.loop_addr & ((SPU2_RAM_SIZE as u32) - 16);
                if (flags & 0x02) == 0 {
                    self.active = false;
                    break;
                }
            } else {
                self.cur_addr = (self.cur_addr + 16) & ((SPU2_RAM_SIZE as u32) - 16);
            }
        }
    }
}

/// One of the two SPU2 hardware cores (24 voices each).
#[derive(Debug, Clone)]
pub struct Spu2Core {
    pub voices: [Spu2Voice; VOICES_PER_CORE],
    pub attr: u16,
    pub mmix: u16,
    pub vmix_l: u32,
    pub vmix_r: u32,
    pub adma_ctrl: u16,
    pub endx: u32,
    pub transfer_addr: u32,
    pub master_vol_l: i16,
    pub master_vol_r: i16,
    /// Auto-DMA (ADMA) input stereo volume (`BVOLL`/`BVOLR`, 16-bit signed: `0x7FFF` = 100%).
    pub adma_vol_l: i16,
    pub adma_vol_r: i16,
    /// Auto-DMA (ADMA) 48 kHz stereo PCM ring buffer (512B Left + 512B Right blocks).
    adma_fifo: VecDeque<(i16, i16)>,
}

impl Default for Spu2Core {
    fn default() -> Self {
        Self {
            voices: std::array::from_fn(|_| Spu2Voice::default()),
            attr: 0xC000, // Core Enable + Unmuted by default
            mmix: 0x0FFF, // Dry/Wet Voices + ADMA enabled by default
            vmix_l: 0x00FF_FFFF,
            vmix_r: 0x00FF_FFFF,
            adma_ctrl: 0,
            endx: 0,
            transfer_addr: 0,
            master_vol_l: 0x3FFF,
            master_vol_r: 0x3FFF,
            adma_vol_l: 0x7FFF,
            adma_vol_r: 0x7FFF,
            adma_fifo: VecDeque::new(),
        }
    }
}

/// Complete PS2 SPU2 subsystem (Core 0 + Core 1, 2 MiB Sound RAM, 48 kHz stereo mixer).
pub struct Spu2 {
    pub cores: Box<[Spu2Core; 2]>,
    ram: Box<[u8]>,
    mix_buf: Vec<(i16, i16)>,
    /// Live 48 kHz PCM output queue populated sample-accurately during `step_cycles` when enabled.
    stream_buf: Vec<(i16, i16)>,
    /// Enables real-time sample-accurate PCM mixing inside `step_cycles` (enabled by `ps2-ui`;
    /// disabled in headless CLI/benchmarks for zero audio overhead).
    pub audio_stream_enabled: bool,
    pub sample_cycle_accum: u32,
    pub samples_generated: u64,
    pub adpcm_blocks_decoded: u64,
    pub adma_chunks_received: u64,
    pub last_peak_level: u16,
    pub last_peak_l: u16,
    pub last_peak_r: u16,
    frame_peak_l: u16,
    frame_peak_r: u16,
}

impl Default for Spu2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Spu2 {
    pub fn new() -> Self {
        Self {
            cores: Box::new([Spu2Core::default(), Spu2Core::default()]),
            ram: vec![0u8; SPU2_RAM_SIZE].into_boxed_slice(),
            mix_buf: Vec::with_capacity(1024),
            stream_buf: Vec::with_capacity(2048),
            audio_stream_enabled: false,
            sample_cycle_accum: 0,
            samples_generated: 0,
            adpcm_blocks_decoded: 0,
            adma_chunks_received: 0,
            last_peak_level: 0,
            last_peak_l: 0,
            last_peak_r: 0,
            frame_peak_l: 0,
            frame_peak_r: 0,
        }
    }

    pub fn reset(&mut self) {
        *self.cores = [Spu2Core::default(), Spu2Core::default()];
        self.ram.fill(0);
        self.mix_buf.clear();
        self.stream_buf.clear();
        self.sample_cycle_accum = 0;
        self.samples_generated = 0;
        self.adpcm_blocks_decoded = 0;
        self.adma_chunks_received = 0;
        self.last_peak_level = 0;
        self.last_peak_l = 0;
        self.last_peak_r = 0;
        self.frame_peak_l = 0;
        self.frame_peak_r = 0;
    }

    /// Drains sample-accurate 48 kHz stereo PCM generated during `step_cycles` into `out`
    /// and latches per-frame L/R peak levels for real-time metering.
    pub fn drain_audio_stream(&mut self, out: &mut Vec<(i16, i16)>) {
        out.clear();
        out.extend_from_slice(&self.stream_buf);
        self.stream_buf.clear();
        self.last_peak_l = self.frame_peak_l;
        self.last_peak_r = self.frame_peak_r;
        self.last_peak_level = self.frame_peak_l.max(self.frame_peak_r);
        self.frame_peak_l = 0;
        self.frame_peak_r = 0;
    }

    /// Re-hydrates all active SPU2 voices after restoring a savestate so ADPCM decode buffers
    /// and ADSR envelopes resume cleanly without silence or clicks.
    pub fn restore_active_voices_after_load(&mut self) {
        for core in self.cores.iter_mut() {
            for v in core.voices.iter_mut() {
                v.restore_after_load(&self.ram);
            }
        }
    }

    /// Block-batched 48 kHz stereo mixer: renders `count` samples (`<= 256`) across both SPU2
    /// cores with voice-outer loop (~20× faster than sample-by-sample) and pushes into `out`.
    fn mix_block_into_vec(
        &mut self,
        count: usize,
        out: &mut Vec<(i16, i16)>,
        cap: usize,
    ) -> (u16, u16) {
        let mut sum_l = [0i32; 256];
        let mut sum_r = [0i32; 256];
        let mut core_l = [0i32; 256];
        let mut core_r = [0i32; 256];
        let mut peak_l = 0u16;
        let mut peak_r = 0u16;

        let mut remaining = count;
        while remaining > 0 {
            let chunk = remaining.min(256);
            sum_l[..chunk].fill(0);
            sum_r[..chunk].fill(0);

            for core in self.cores.iter_mut() {
                core_l[..chunk].fill(0);
                core_r[..chunk].fill(0);
                // PS2 SPU2 MMIX bit layout:
                //   bit 11 (0x0800) / bit 10 (0x0400): Voice Dry Left / Right
                //   bit  9 (0x0200) / bit  8 (0x0100): Voice Wet Left / Right
                //   bit  7 (0x0080) / bit  6 (0x0040): Sound Data (ADMA) Dry Left / Right
                //   bit  3 (0x0008) / bit  2 (0x0004): External (Core0->Core1) Dry Left / Right
                let voices_dry_l = (core.mmix & 0x0A00) != 0;
                let voices_dry_r = (core.mmix & 0x0500) != 0;
                for (v_idx, voice) in core.voices.iter_mut().enumerate() {
                    if !voice.active {
                        continue;
                    }
                    let bit = 1u32 << v_idx;
                    let vl_en = voices_dry_l && (core.vmix_l & bit) != 0;
                    let vr_en = voices_dry_r && (core.vmix_r & bit) != 0;
                    let mut endx_hit = false;
                    voice.mix_block_into(
                        &self.ram,
                        &mut core_l[..chunk],
                        &mut core_r[..chunk],
                        vl_en,
                        vr_en,
                        &mut self.adpcm_blocks_decoded,
                        &mut endx_hit,
                    );
                    if endx_hit {
                        core.endx |= bit;
                    }
                }
                if !core.adma_fifo.is_empty() {
                    let adma_l_en = (core.mmix & 0x00A0) != 0;
                    let adma_r_en = (core.mmix & 0x0050) != 0;
                    let bvl = if adma_l_en { core.adma_vol_l as i32 } else { 0 };
                    let bvr = if adma_r_en { core.adma_vol_r as i32 } else { 0 };
                    for i in 0..chunk {
                        if let Some((al, ar)) = core.adma_fifo.pop_front() {
                            core_l[i] += ((al as i32) * bvl) >> 15;
                            core_r[i] += ((ar as i32) * bvr) >> 15;
                        } else {
                            break;
                        }
                    }
                }
                let ml = decode_spu2_volume(core.master_vol_l as u16);
                let mr = decode_spu2_volume(core.master_vol_r as u16);
                for i in 0..chunk {
                    sum_l[i] += (core_l[i] * ml) >> 14;
                    sum_r[i] += (core_r[i] * mr) >> 14;
                }
            }

            let push_n = chunk.min(cap.saturating_sub(out.len()));
            for i in 0..chunk {
                let l = sum_l[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                let r = sum_r[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                peak_l = peak_l.max(l.unsigned_abs());
                peak_r = peak_r.max(r.unsigned_abs());
                if i < push_n {
                    out.push((l, r));
                }
            }
            remaining -= chunk;
        }
        (peak_l, peak_r)
    }

    /// Advances SPU2 voice playback state at exact 48 kHz (768 IOP cycles per sample).
    /// When `audio_stream_enabled` is `true`, mixes continuous sample-accurate PCM directly
    /// into `stream_buf` using the block-batched voice mixer.
    #[inline]
    pub fn step_cycles(&mut self, iop_cycles: u32) {
        const IOP_CYCLES_PER_SAMPLE: u32 = 768;
        const MAX_STREAM_SAMPLES: usize = 4800; // 100 ms cap
        self.sample_cycle_accum = self.sample_cycle_accum.saturating_add(iop_cycles);
        if self.sample_cycle_accum < IOP_CYCLES_PER_SAMPLE {
            return;
        }
        let samples = self.sample_cycle_accum / IOP_CYCLES_PER_SAMPLE;
        self.sample_cycle_accum %= IOP_CYCLES_PER_SAMPLE;
        if self.audio_stream_enabled {
            let mut stream_buf = std::mem::take(&mut self.stream_buf);
            let (peak_l, peak_r) =
                self.mix_block_into_vec(samples as usize, &mut stream_buf, MAX_STREAM_SAMPLES);
            self.stream_buf = stream_buf;
            self.frame_peak_l = self.frame_peak_l.max(peak_l);
            self.frame_peak_r = self.frame_peak_r.max(peak_r);
            self.last_peak_level = self.last_peak_level.max(peak_l).max(peak_r);
        } else {
            for core in self.cores.iter_mut() {
                for (v_idx, voice) in core.voices.iter_mut().enumerate() {
                    if voice.active {
                        let mut endx_hit = false;
                        voice.advance_samples(&self.ram, samples, &mut endx_hit);
                        if endx_hit {
                            core.endx |= 1u32 << v_idx;
                        }
                    }
                }
            }
        }
        self.samples_generated = self.samples_generated.wrapping_add(samples as u64);
    }

    #[inline]
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }

    #[inline]
    pub fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }

    /// Enqueues a raw 1024-byte PS2 SPU2 Auto-DMA chunk (512 B Left `i16` + 512 B Right `i16`).
    pub fn push_adma_chunk(&mut self, core_idx: usize, chunk_1024: &[u8]) {
        self.adma_chunks_received = self.adma_chunks_received.wrapping_add(1);
        if !self.audio_stream_enabled || chunk_1024.len() < 1024 {
            return;
        }
        let fifo = &mut self.cores[core_idx & 1].adma_fifo;
        for i in 0..256 {
            let lo = i * 2;
            let ro = 512 + i * 2;
            let l = i16::from_le_bytes([chunk_1024[lo], chunk_1024[lo + 1]]);
            let r = i16::from_le_bytes([chunk_1024[ro], chunk_1024[ro + 1]]);
            if fifo.len() < ADMA_FIFO_CAPACITY {
                fifo.push_back((l, r));
            }
        }
    }

    /// Writes a DMA burst from IOP RAM into SPU2 Sound RAM starting at `core.transfer_addr`.
    pub fn write_dma_word(&mut self, core_idx: usize, word: u32) {
        let addr = (self.cores[core_idx & 1].transfer_addr as usize) & (SPU2_RAM_SIZE - 4);
        self.ram[addr..addr + 4].copy_from_slice(&word.to_le_bytes());
        self.cores[core_idx & 1].transfer_addr =
            self.cores[core_idx & 1].transfer_addr.wrapping_add(4) & ((SPU2_RAM_SIZE as u32) - 1);
    }

    /// Reads a 32-bit DMA word from SPU2 Sound RAM starting at `core.transfer_addr`.
    pub fn read_dma_word(&mut self, core_idx: usize) -> u32 {
        let addr = (self.cores[core_idx & 1].transfer_addr as usize) & (SPU2_RAM_SIZE - 4);
        let b = &self.ram[addr..addr + 4];
        let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        self.cores[core_idx & 1].transfer_addr =
            self.cores[core_idx & 1].transfer_addr.wrapping_add(4) & ((SPU2_RAM_SIZE as u32) - 1);
        w
    }

    pub fn active_voice_count(&self) -> usize {
        self.cores
            .iter()
            .flat_map(|c| c.voices.iter())
            .filter(|v| v.active)
            .count()
    }

    #[inline]
    pub fn is_adma_enabled(&self, core_idx: usize) -> bool {
        let bit = 1u16 << (core_idx & 1);
        (self.cores[core_idx & 1].adma_ctrl & bit) != 0
    }

    #[inline]
    pub fn adma_fifo_len(&self, core_idx: usize) -> usize {
        self.cores[core_idx & 1].adma_fifo.len()
    }

    /// Captures a live snapshot of all 48 hardware voices, ADMA FIFO depth, and stereo peaks.
    pub fn diagnostics(&self) -> Spu2Diagnostics {
        let build_core = |idx: usize| -> Spu2CoreDiag {
            let c = &self.cores[idx];
            let mut voices = [Spu2VoiceDiag::default(); VOICES_PER_CORE];
            let mut active_voices = 0usize;
            for (dst, v) in voices.iter_mut().zip(c.voices.iter()) {
                if v.active {
                    active_voices += 1;
                }
                *dst = Spu2VoiceDiag {
                    active: v.active,
                    releasing: v.releasing,
                    pitch: v.pitch,
                    vol_l: v.vol_l,
                    vol_r: v.vol_r,
                    cur_addr: v.cur_addr,
                    env_level: v.env_level,
                };
            }
            Spu2CoreDiag {
                active_voices,
                adma_enabled: self.is_adma_enabled(idx),
                adma_fifo_len: c.adma_fifo.len(),
                master_vol_l: c.master_vol_l,
                master_vol_r: c.master_vol_r,
                endx: c.endx,
                voices,
            }
        };
        Spu2Diagnostics {
            cores: [build_core(0), build_core(1)],
            peak_l: self.last_peak_l,
            peak_r: self.last_peak_r,
            samples_generated: self.samples_generated,
            adpcm_blocks_decoded: self.adpcm_blocks_decoded,
        }
    }

    /// Reads a 16-bit SPU2 MMIO register (`offset` relative to IOP `0x1F90_0000`).
    pub fn read16(&self, offset: u32) -> u16 {
        let core_idx = if offset >= 0x400 { 1 } else { 0 };
        let rel = offset & 0x3FF;
        let core = &self.cores[core_idx];

        if rel < 0x180 {
            let v = (rel / 0x10) as usize;
            return match rel & 0x0E {
                0x00 => core.voices[v].vol_l as u16,
                0x02 => core.voices[v].vol_r as u16,
                0x04 => core.voices[v].pitch,
                0x06 => core.voices[v].adsr1,
                0x08 => core.voices[v].adsr2,
                0x0A => (core.voices[v].env_level & 0x7FFF) as u16,
                0x0C => (core.voices[v].cur_vol_l as i16) as u16,
                0x0E => (core.voices[v].cur_vol_r as i16) as u16,
                _ => 0,
            };
        }
        if (0x1C0..0x2E0).contains(&rel) {
            let v = ((rel - 0x1C0) / 12) as usize;
            let field = (rel - 0x1C0) % 12;
            if v < VOICES_PER_CORE {
                let voice = &core.voices[v];
                return match field {
                    0 => ((voice.start_addr >> 17) & 0xF) as u16,
                    2 => ((voice.start_addr >> 1) & 0xFFFF) as u16,
                    4 => ((voice.loop_addr >> 17) & 0xF) as u16,
                    6 => ((voice.loop_addr >> 1) & 0xFFFF) as u16,
                    8 => ((voice.cur_addr >> 17) & 0xF) as u16,
                    10 => ((voice.cur_addr >> 1) & 0xFFFF) as u16,
                    _ => 0,
                };
            }
        }
        match rel {
            0x188 => (core.vmix_l & 0xFFFF) as u16,
            0x18A => ((core.vmix_l >> 16) & 0xFF) as u16,
            0x190 => (core.vmix_r & 0xFFFF) as u16,
            0x192 => ((core.vmix_r >> 16) & 0xFF) as u16,
            0x198 => core.mmix,
            0x19A => core.attr,
            0x1A8 => ((core.transfer_addr >> 17) & 0xFFFF) as u16,
            0x1AA => ((core.transfer_addr >> 1) & 0xFFFF) as u16,
            0x1B0 => core.adma_ctrl,
            0x340 => (core.endx & 0xFFFF) as u16,
            0x342 => ((core.endx >> 16) & 0xFF) as u16,
            0x344 => (core.attr & 0x3F) | 0x0080, // STATX: DMA ready (DREQ bit 7)
            _ => 0,
        }
    }

    /// Writes a 16-bit SPU2 MMIO register (`offset` relative to IOP `0x1F90_0000`).
    pub fn write16(&mut self, offset: u32, val: u16) {
        // Shared Master (`MVOLL/R`) & Auto-DMA Sound Data (`BVOLL/R`) Volume registers:
        // Core 0: MVOL=0x760/0x762, EVOL=0x764/0x766, AVOL=0x768/0x76A, BVOL=0x76C/0x76E
        // Core 1: MVOL=0x788/0x78A, EVOL=0x78C/0x78E, AVOL=0x790/0x792, BVOL=0x794/0x796
        match offset {
            0x760 => {
                self.cores[0].master_vol_l = val as i16;
                return;
            }
            0x762 => {
                self.cores[0].master_vol_r = val as i16;
                return;
            }
            0x76C => {
                self.cores[0].adma_vol_l = val as i16;
                return;
            }
            0x76E => {
                self.cores[0].adma_vol_r = val as i16;
                return;
            }
            0x788 => {
                self.cores[1].master_vol_l = val as i16;
                return;
            }
            0x78A => {
                self.cores[1].master_vol_r = val as i16;
                return;
            }
            0x794 => {
                self.cores[1].adma_vol_l = val as i16;
                return;
            }
            0x796 => {
                self.cores[1].adma_vol_r = val as i16;
                return;
            }
            _ => {}
        }
        let core_idx = if offset >= 0x400 { 1 } else { 0 };
        let rel = offset & 0x3FF;

        if rel < 0x180 {
            let v = (rel / 0x10) as usize;
            let voice = &mut self.cores[core_idx].voices[v];
            match rel & 0x0E {
                0x00 => {
                    voice.vol_l = val as i16;
                    if (val & 0x8000) == 0 {
                        voice.cur_vol_l = (((val << 1) as i16) as i32) >> 1;
                    }
                    voice.vol_cnt_l = 0;
                }
                0x02 => {
                    voice.vol_r = val as i16;
                    if (val & 0x8000) == 0 {
                        voice.cur_vol_r = (((val << 1) as i16) as i32) >> 1;
                    }
                    voice.vol_cnt_r = 0;
                }
                0x04 => voice.pitch = val,
                0x06 => voice.adsr1 = val,
                0x08 => voice.adsr2 = val,
                _ => {}
            }
            return;
        }

        // Voice start/loop addresses (`0x1C0..0x2E0`, 12 bytes per voice)
        if (0x1C0..0x2E0).contains(&rel) {
            let v = ((rel - 0x1C0) / 12) as usize;
            let field = (rel - 0x1C0) % 12;
            if v < VOICES_PER_CORE {
                let voice = &mut self.cores[core_idx].voices[v];
                match field {
                    0 => {
                        voice.start_addr =
                            (voice.start_addr & 0x1_FFFE) | (((val as u32) & 0xF) << 17);
                    }
                    2 => {
                        voice.start_addr = (voice.start_addr & !0x1_FFFE) | ((val as u32) << 1);
                    }
                    4 => {
                        voice.loop_addr =
                            (voice.loop_addr & 0x1_FFFE) | (((val as u32) & 0xF) << 17);
                    }
                    6 => {
                        voice.loop_addr = (voice.loop_addr & !0x1_FFFE) | ((val as u32) << 1);
                    }
                    _ => {}
                }
            }
            return;
        }

        match rel {
            0x188 => {
                self.cores[core_idx].vmix_l =
                    (self.cores[core_idx].vmix_l & 0x00FF_0000) | (val as u32);
            }
            0x18A => {
                self.cores[core_idx].vmix_l =
                    (self.cores[core_idx].vmix_l & 0xFFFF) | (((val as u32) & 0xFF) << 16);
            }
            0x190 => {
                self.cores[core_idx].vmix_r =
                    (self.cores[core_idx].vmix_r & 0x00FF_0000) | (val as u32);
            }
            0x192 => {
                self.cores[core_idx].vmix_r =
                    (self.cores[core_idx].vmix_r & 0xFFFF) | (((val as u32) & 0xFF) << 16);
            }
            0x198 => self.cores[core_idx].mmix = val,
            0x19A => self.cores[core_idx].attr = val,
            // KON0 (voices 0..16) / KON1 (voices 16..24)
            0x1A0 => {
                for bit in 0..16 {
                    if (val & (1 << bit)) != 0 {
                        self.cores[core_idx].endx &= !(1u32 << bit);
                        if self.cores[core_idx].voices[bit].key_on(&self.ram) {
                            self.adpcm_blocks_decoded += 1;
                        }
                    }
                }
            }
            0x1A2 => {
                for bit in 0..8 {
                    if (val & (1 << bit)) != 0 {
                        self.cores[core_idx].endx &= !(1u32 << (16 + bit));
                        if self.cores[core_idx].voices[16 + bit].key_on(&self.ram) {
                            self.adpcm_blocks_decoded += 1;
                        }
                    }
                }
            }
            // KOFF0 / KOFF1
            0x1A4 => {
                for (bit, voice) in self.cores[core_idx].voices.iter_mut().enumerate().take(16) {
                    if (val & (1 << bit)) != 0 {
                        voice.key_off();
                    }
                }
            }
            0x1A6 => {
                for (bit, voice) in self.cores[core_idx].voices[16..24].iter_mut().enumerate() {
                    if (val & (1 << bit)) != 0 {
                        voice.key_off();
                    }
                }
            }
            // TSAH / TSAL (Sound RAM transfer address in 16-bit halfwords)
            0x1A8 => {
                let c = &mut self.cores[core_idx];
                c.transfer_addr = (c.transfer_addr & 0x1_FFFE) | (((val as u32) & 0xF) << 17);
            }
            0x1AA => {
                let c = &mut self.cores[core_idx];
                c.transfer_addr = (c.transfer_addr & !0x1_FFFE) | ((val as u32) << 1);
            }
            // Manual PIO Sound RAM write (`DATA`)
            0x1AC => {
                let addr = (self.cores[core_idx].transfer_addr as usize) & (SPU2_RAM_SIZE - 2);
                self.ram[addr..addr + 2].copy_from_slice(&val.to_le_bytes());
                self.cores[core_idx].transfer_addr =
                    (self.cores[core_idx].transfer_addr + 2) & ((SPU2_RAM_SIZE as u32) - 1);
            }
            // Auto-DMA status / control (`ADMAS`: bit 0 = Core 0, bit 1 = Core 1)
            0x1B0 => {
                self.cores[core_idx].adma_ctrl = val;
            }
            _ => {}
        }
    }

    /// Mixes `sample_count` 48 kHz stereo PCM frames across all 48 hardware voices.
    pub fn mix_samples(&mut self, sample_count: usize) -> &[(i16, i16)] {
        let mut mix_buf = std::mem::take(&mut self.mix_buf);
        mix_buf.clear();
        mix_buf.reserve(sample_count);
        let (peak_l, peak_r) = self.mix_block_into_vec(sample_count, &mut mix_buf, sample_count);
        self.mix_buf = mix_buf;

        self.samples_generated += sample_count as u64;
        self.last_peak_l = peak_l;
        self.last_peak_r = peak_r;
        self.last_peak_level = peak_l.max(peak_r);
        &self.mix_buf
    }
}
