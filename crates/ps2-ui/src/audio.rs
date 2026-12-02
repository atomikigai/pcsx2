//! Low-latency non-blocking 48 kHz stereo host audio output for `Spu2::mix_samples`.
//!
//! Streams `s16le` stereo PCM to PipeWire/PulseAudio (`pacat` / `pw-play`) from a
//! dedicated bounded-channel worker thread so audio I/O never stalls the emulation loop.

#![forbid(unsafe_code)]

use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};

/// Non-blocking host audio sink consuming 48 kHz stereo `i16` PCM frames from `Spu2`.
pub struct HostAudioOut {
    tx: Option<SyncSender<Vec<u8>>>,
    worker: Option<JoinHandle<()>>,
    pub muted: bool,
    pub backend_name: &'static str,
    pub frames_sent: u64,
    pub frames_dropped: u64,
}

impl Default for HostAudioOut {
    fn default() -> Self {
        Self::new()
    }
}

impl HostAudioOut {
    /// Starts the background 48 kHz stereo audio thread (falls back gracefully if headless).
    pub fn new() -> Self {
        let (backend_name, child) = spawn_audio_sink();
        let Some(mut child) = child else {
            return Self {
                tx: None,
                worker: None,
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
            tx: Some(tx),
            worker,
            muted: false,
            backend_name,
            frames_sent: 0,
            frames_dropped: 0,
        }
    }

    /// Pushes one frame of stereo 48 kHz `(i16, i16)` samples without blocking the UI/emulator.
    pub fn push_stereo(&mut self, samples: &[(i16, i16)]) {
        if self.muted || samples.is_empty() {
            return;
        }
        let Some(tx) = &self.tx else {
            return;
        };
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for &(l, r) in samples {
            bytes.extend_from_slice(&l.to_le_bytes());
            bytes.extend_from_slice(&r.to_le_bytes());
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
