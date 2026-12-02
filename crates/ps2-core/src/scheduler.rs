//! Deterministic fixed-capacity cycle-accurate Event Scheduler (zero heap allocation).

#![forbid(unsafe_code)]

/// PS2 Emotion Engine CPU frequency (294.912 MHz).
pub const EE_CLOCK_HZ: u64 = 294_912_000;

/// NTSC 60 Hz frame duration in EE cycles (~4,915,200 cycles).
pub const CYCLES_PER_FRAME_NTSC: u64 = EE_CLOCK_HZ / 60;

/// Approximate HBlank period in EE cycles (~262.5 scanlines per NTSC field).
pub const CYCLES_PER_HBLANK: u64 = CYCLES_PER_FRAME_NTSC / 262;

/// VBlank active duration in EE cycles (~22 scanlines per field, ~1.4 ms).
pub const CYCLES_VBLANK_DURATION: u64 = CYCLES_PER_HBLANK * 22;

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
