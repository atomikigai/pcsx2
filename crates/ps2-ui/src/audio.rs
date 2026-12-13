//! Low-latency non-blocking 48 kHz stereo host audio output for `Spu2::mix_samples`.
//!
//! Streams `s16le` stereo PCM to PipeWire/PulseAudio (`pacat` / `pw-play`) from a
//! dedicated bounded-channel worker thread so audio I/O never stalls the emulation loop.

#![forbid(unsafe_code)]

use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Fast-forward generates more PCM than the 48 kHz sink can play. Smooth
/// scheduler jitter over eight packets and carry sub-sample rounding forward.
#[derive(Default)]
struct FastForwardClock {
    last: Option<Instant>,
    period: f64,
    fraction: f64,
}

impl FastForwardClock {
    fn output_len(&mut self, input: usize) -> usize {
        let now = Instant::now();
        let Some(prev) = self.last.replace(now) else {
            self.period = input as f64;
            return input;
        };
        let elapsed = now.duration_since(prev).as_secs_f64() * 48_000.0;
        // A pause or a slow frame cannot bank extra audio for later playback.
        self.period = (self.period + (elapsed - self.period) / 8.0).min(input as f64);
        let exact = self.period.max(1.0) + self.fraction;
        self.fraction = exact.fract();
        exact as usize
    }
}

/// Non-blocking host audio sink consuming 48 kHz stereo `i16` PCM frames from `Spu2`.
pub struct HostAudioOut {
    volume: u8,
    tx: Option<SyncSender<Vec<u8>>>,
    worker: Option<JoinHandle<()>>,
    clock: FastForwardClock,
    pub muted: bool,
    pub backend_name: &'static str,
    pub frames_sent: u64,
    pub frames_dropped: u64,
}

impl Default for HostAudioOut {
    fn default() -> Self {
        Self::new(100)
    }
}

impl HostAudioOut {
    pub fn volume(&self) -> u8 {
        self.volume
    }

    pub fn adjust_volume(&mut self, delta: i8) {
        self.volume = self.volume.saturating_add_signed(delta).min(100);
        self.muted = self.volume == 0 || self.tx.is_none();
    }

    pub fn toggle_mute(&mut self) {
        if self.tx.is_some() {
            self.muted = !self.muted;
            if !self.muted && self.volume == 0 {
                self.volume = 10;
            }
        }
    }

    /// Starts the background 48 kHz stereo audio thread (falls back gracefully if headless).
    pub fn new(volume: u8) -> Self {
        let (backend_name, child) = spawn_audio_sink();
        let Some(mut child) = child else {
            return Self {
                volume,
                tx: None,
                worker: None,
                clock: FastForwardClock::default(),
                muted: true,
                backend_name: "Headless (Silent)",
                frames_sent: 0,
                frames_dropped: 0,
            };
        };

        // Bounded to 8 frames (~133 ms) so PipeWire never starves on brief jitter while keeping latency low.
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(8);
        let worker = thread::Builder::new()
            .name("ps2-spu2-audio".to_string())
            .spawn(move || {
                if let Some(mut stdin) = child.stdin.take() {
                    while let Ok(bytes) = rx.recv() {
                        if stdin.write_all(&bytes).is_err() {
                            break;
                        }
                    }
                }
                let _ = child.kill();
                let _ = child.wait();
            })
            .ok();

        Self {
            volume,
            tx: Some(tx),
            worker,
            clock: FastForwardClock::default(),
            muted: false,
            backend_name,
            frames_sent: 0,
            frames_dropped: 0,
        }
    }

    /// Pushes one frame of stereo 48 kHz `(i16, i16)` samples without blocking the UI/emulator.
    pub fn push_stereo(&mut self, samples: &[(i16, i16)], uncapped: bool) {
        if self.muted || samples.is_empty() {
            return;
        }
        let Some(tx) = &self.tx else {
            return;
        };
        let len = if uncapped {
            self.clock.output_len(samples.len())
        } else {
            self.clock = FastForwardClock::default();
            samples.len()
        };
        let mut bytes = Vec::with_capacity(len * 4);
        let volume = i32::from(self.volume.min(100));
        let mut write = |(l, r): (i16, i16)| {
            let (l, r) = if volume == 100 {
                (l, r)
            } else {
                (
                    ((i32::from(l) * volume) / 100) as i16,
                    ((i32::from(r) * volume) / 100) as i16,
                )
            };
            bytes.extend_from_slice(&l.to_le_bytes());
            bytes.extend_from_slice(&r.to_le_bytes());
        };
        if len == samples.len() {
            samples.iter().copied().for_each(write);
        } else {
            // Box filter with fractional endpoints. Include every input sample
            // instead of discarding whole blocks when the output queue fills.
            let mut weight = 0;
            let mut left = 0i64;
            let mut right = 0i64;
            for &(l, r) in samples {
                let take = len.min(samples.len() - weight);
                left += i64::from(l) * take as i64;
                right += i64::from(r) * take as i64;
                weight += take;
                if weight == samples.len() {
                    let total = weight as i64;
                    write(((left / total) as i16, (right / total) as i16));
                    weight = len - take;
                    left = i64::from(l) * weight as i64;
                    right = i64::from(r) * weight as i64;
                }
            }
        }
        match tx.try_send(bytes) {
            Ok(()) => self.frames_sent += 1,
            Err(TrySendError::Full(_)) => self.frames_dropped += 1,
            Err(TrySendError::Disconnected(_)) => self.tx = None,
        }
    }
}

impl Drop for HostAudioOut {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn spawn_audio_sink() -> (&'static str, Option<Child>) {
    // Prefer PulseAudio/PipeWire `pacat` (integrates directly with PipeWire-Pulse & Cortana Audio)
    if let Ok(child) = Command::new("pacat")
        .args([
            "--playback",
            "--raw",
            "--format=s16le",
            "--rate=48000",
            "--channels=2",
            "--latency-msec=60",
            "--client-name=PCSX2-RS",
            "--stream-name=SPU2 48kHz",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        return ("PipeWire/Pulse", Some(child));
    }

    if let Ok(child) = Command::new("pw-play")
        .args([
            "--raw",
            "--format",
            "s16",
            "--rate",
            "48000",
            "--channels",
            "2",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        return ("PipeWire", Some(child));
    }

    ("Headless", None)
}
