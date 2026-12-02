//! Deterministic fixed-capacity cycle-accurate Event Scheduler (zero heap allocation).

#![forbid(unsafe_code)]

/// PS2 Emotion Engine CPU frequency (294.912 MHz).
pub const EE_CLOCK_HZ: u64 = 294_912_000;

/// NTSC 59.94006 Hz (`60000 / 1001` Hz) frame duration in EE cycles (`4,920,115` cycles).
pub const CYCLES_PER_FRAME_NTSC: u64 = (EE_CLOCK_HZ * 1_001) / 60_000;

/// PAL 50.00 Hz frame duration in EE cycles (`5,898,240` cycles).
pub const CYCLES_PER_FRAME_PAL: u64 = EE_CLOCK_HZ / 50;

/// Approximate HBlank period in EE cycles (~262.5 scanlines per NTSC field).
pub const CYCLES_PER_HBLANK: u64 = CYCLES_PER_FRAME_NTSC / 262;

/// Approximate HBlank period in EE cycles (~312.5 scanlines per PAL field).
pub const CYCLES_PER_HBLANK_PAL: u64 = CYCLES_PER_FRAME_PAL / 312;

/// VBlank active duration in EE cycles (~22 scanlines per NTSC field, ~1.4 ms).
pub const CYCLES_VBLANK_DURATION: u64 = CYCLES_PER_HBLANK * 22;

/// VBlank active duration in EE cycles (~26 scanlines per PAL field, ~1.67 ms).
pub const CYCLES_VBLANK_DURATION_PAL: u64 = CYCLES_PER_HBLANK_PAL * 26;

/// Hardware PS2 television refresh standard (`59.94 Hz` NTSC vs `50.00 Hz` PAL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoStandard {
    Ntsc,
    Pal,
}

impl VideoStandard {
    /// Exact EE cycles between consecutive VBlank starts.
    #[inline]
    pub const fn frame_cycles(self) -> u64 {
        match self {
            Self::Ntsc => CYCLES_PER_FRAME_NTSC,
            Self::Pal => CYCLES_PER_FRAME_PAL,
        }
    }

    /// Approximate EE cycles per horizontal scanline (HBlank).
    #[inline]
    pub const fn hblank_cycles(self) -> u64 {
        match self {
            Self::Ntsc => CYCLES_PER_HBLANK,
            Self::Pal => CYCLES_PER_HBLANK_PAL,
        }
    }

    /// EE cycles spent in VBlank before `VBlankEnd`.
    #[inline]
    pub const fn vblank_duration_cycles(self) -> u64 {
        match self {
            Self::Ntsc => CYCLES_VBLANK_DURATION,
            Self::Pal => CYCLES_VBLANK_DURATION_PAL,
        }
    }

    /// Zero-drift cumulative nanoseconds elapsed after `frames` fields.
    #[inline]
    pub const fn elapsed_ns_for_frames(self, frames: u64) -> u64 {
        match self {
            // 60000 / 1001 Hz => 1_001_000_000 / 60 ns per frame (~16,683,333.33 ns)
            Self::Ntsc => frames.saturating_mul(1_001_000_000) / 60,
            // 50.000000 Hz => exact 20,000,000 ns per frame
            Self::Pal => frames.saturating_mul(20_000_000),
        }
    }

    /// Nominal refresh rate in Hz.
    #[inline]
    pub const fn target_hz(self) -> f32 {
        match self {
            Self::Ntsc => 60_000.0 / 1_001.0,
            Self::Pal => 50.0,
        }
    }

    /// Frame time budget in milliseconds.
    #[inline]
    pub const fn frame_budget_ms(self) -> f32 {
        match self {
            Self::Ntsc => 1001.0 / 60.0,
            Self::Pal => 20.0,
        }
    }

    /// SPU2 48 kHz stereo samples generated per video field.
    #[inline]
    pub const fn audio_samples_per_frame(self) -> usize {
        match self {
            Self::Ntsc => 801,
            Self::Pal => 960,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ntsc => "59.94 Hz NTSC",
            Self::Pal => "50.00 Hz PAL",
        }
    }
}

/// Maximum simultaneous pending hardware events in the inline queue.
const MAX_EVENTS: usize = 32;

/// Hardware subsystem event fired at an exact EE cycle timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    HBlank,
    VBlankStart,
    VBlankEnd,
    TimerCompare(u8),
    DmaComplete(u8),
    IopSync,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduledEvent {
    pub cycle: u64,
    pub kind: EventKind,
}

/// Inline array-backed priority queue for deterministic zero-allocation hardware scheduling.
#[derive(Debug, Clone)]
pub struct Scheduler {
    cycle: u64,
    events: [Option<ScheduledEvent>; MAX_EVENTS],
    len: usize,
    next_cycle: u64,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Scheduler {
    pub fn new() -> Self {
        let mut sched = Self {
            cycle: 0,
            events: [None; MAX_EVENTS],
            len: 0,
            next_cycle: u64::MAX,
        };
        sched.seed_default_events();
        sched
    }

    pub fn reset(&mut self) {
        self.cycle = 0;
        self.events = [None; MAX_EVENTS];
        self.len = 0;
        self.next_cycle = u64::MAX;
        self.seed_default_events();
    }

    fn seed_default_events(&mut self) {
        self.schedule(CYCLES_PER_HBLANK, EventKind::HBlank);
        self.schedule(CYCLES_PER_FRAME_NTSC, EventKind::VBlankStart);
    }

    #[inline]
    pub const fn cycle(&self) -> u64 {
        self.cycle
    }

    #[inline]
    pub const fn next_event_cycle(&self) -> u64 {
        self.next_cycle
    }

    #[inline]
    pub fn advance(&mut self, delta: u64) {
        self.cycle = self.cycle.wrapping_add(delta);
    }

    /// Schedules an event at `current_cycle + delay`. Replaces an existing event of the same kind.
    pub fn schedule(&mut self, delay: u64, kind: EventKind) {
        let target = self.cycle.saturating_add(delay.max(1));
        for slot in self.events[..self.len].iter_mut() {
            if let Some(ev) = slot
                && ev.kind == kind
            {
                ev.cycle = target;
                self.recompute_next();
                return;
            }
        }
        if self.len < MAX_EVENTS {
            self.events[self.len] = Some(ScheduledEvent {
                cycle: target,
                kind,
            });
            self.len += 1;
            self.recompute_next();
        }
    }

    /// Pops the earliest event whose scheduled cycle is `<= self.cycle`.
    #[inline]
    pub fn pop_due(&mut self) -> Option<ScheduledEvent> {
        if self.cycle < self.next_cycle || self.len == 0 {
            return None;
        }
        let mut best_idx = None;
        let mut best_cycle = u64::MAX;
        for (i, slot) in self.events[..self.len].iter().enumerate() {
            if let Some(ev) = slot
                && ev.cycle <= self.cycle
                && ev.cycle < best_cycle
            {
                best_cycle = ev.cycle;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let ev = self.events[idx].take()?;
        self.len -= 1;
        if idx < self.len {
            self.events[idx] = self.events[self.len].take();
        }
        self.recompute_next();
        Some(ev)
    }

    fn recompute_next(&mut self) {
        let mut min_cycle = u64::MAX;
        for slot in self.events[..self.len].iter().flatten() {
            if slot.cycle < min_cycle {
                min_cycle = slot.cycle;
            }
        }
        self.next_cycle = min_cycle;
    }

    pub fn snapshot(&self) -> (u64, Vec<ScheduledEvent>) {
        let mut out = Vec::with_capacity(self.len);
        for ev in self.events[..self.len].iter().flatten() {
            out.push(*ev);
        }
        (self.cycle, out)
    }

    pub fn restore(&mut self, cycle: u64, events: &[ScheduledEvent]) {
        self.cycle = cycle;
        self.events = [None; MAX_EVENTS];
        self.len = 0;
        for &ev in events.iter().take(MAX_EVENTS) {
            self.events[self.len] = Some(ev);
            self.len += 1;
        }
        self.recompute_next();
    }
}
