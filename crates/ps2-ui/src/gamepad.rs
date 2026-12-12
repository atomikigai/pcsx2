//! Linux evdev gamepad input for pad 0.
//!
//! A background thread finds the first `/dev/input/event*` node that looks like a
//! gamepad (BTN_SOUTH + ABS_X), reads raw `input_event`s and forwards changes to
//! the emulator as `EmuCommand`s. It rescans once per second, so hot-plugging
//! works. Mapping is positional (Xbox A/B/X/Y -> Cross/Circle/Square/Triangle).
//! Tested with the xpad driver (Xbox Series controller over USB); other drivers
//! needs proper testing.

#![allow(unsafe_code)] // evdev ioctls (EVIOCGBIT/EVIOCGABS/EVIOCGNAME)

use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::sync::mpsc::Sender;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use ps2_core::pad_button;

use crate::emu_thread::EmuCommand;

const EV_SYN: u16 = 0x00;
const EV_KEY: u16 = 0x01;
const EV_ABS: u16 = 0x03;
const SYN_REPORT: u16 = 0;
const SYN_DROPPED: u16 = 3;

const ABS_X: u16 = 0x00;
const ABS_Y: u16 = 0x01;
const ABS_Z: u16 = 0x02;
const ABS_RX: u16 = 0x03;
const ABS_RY: u16 = 0x04;
const ABS_RZ: u16 = 0x05;
const ABS_HAT0X: u16 = 0x10;
const ABS_HAT0Y: u16 = 0x11;
const ABS_COUNT: usize = 0x40;

const BTN_SOUTH: u16 = 0x130;
const KEY_BYTES: usize = 0x2ff / 8 + 1;

/// Analog trigger travel that counts as pressing L2/R2.
const TRIGGER_THRESHOLD: f32 = 0.3;

const fn ioc_read(nr: u32, size: usize) -> libc::c_ulong {
    ((2u32 << 30) | ((size as u32) << 16) | ((b'E' as u32) << 8) | nr) as libc::c_ulong
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct AbsInfo {
    value: i32,
    minimum: i32,
    maximum: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}

fn bit(bits: &[u8], n: usize) -> bool {
    bits.get(n / 8).is_some_and(|b| b & (1 << (n % 8)) != 0)
}

fn ev_bits(file: &File, ev: u32, out: &mut [u8]) -> bool {
    // SAFETY: EVIOCGBIT writes at most `out.len()` bytes into `out`.
    unsafe {
        libc::ioctl(
            file.as_raw_fd(),
            ioc_read(0x20 + ev, out.len()),
            out.as_mut_ptr(),
        ) >= 0
    }
}

fn abs_info(file: &File, code: u16) -> Option<AbsInfo> {
    let mut info = AbsInfo::default();
    // SAFETY: EVIOCGABS fills exactly one `input_absinfo` (6 x i32).
    let ok = unsafe {
        libc::ioctl(
            file.as_raw_fd(),
            ioc_read(0x40 + code as u32, size_of::<AbsInfo>()),
            &mut info as *mut AbsInfo,
        ) >= 0
    };
    (ok && info.maximum > info.minimum).then_some(info)
}

fn device_name(file: &File) -> String {
    let mut buf = [0u8; 128];
    // SAFETY: EVIOCGNAME writes at most `buf.len()` bytes.
    let n = unsafe {
        libc::ioctl(
            file.as_raw_fd(),
            ioc_read(0x06, buf.len()),
            buf.as_mut_ptr(),
        )
    };
    if n <= 0 {
        return "unknown".into();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn open_gamepad() -> Option<(File, String)> {
    let mut nodes: Vec<_> = std::fs::read_dir("/dev/input")
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("event"))
        })
        .collect();
    nodes.sort_by_key(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n["event".len()..].parse::<u32>().ok())
            .unwrap_or(u32::MAX)
    });
    for path in nodes {
        let Ok(file) = File::open(&path) else {
            continue;
        };
        let mut keys = [0u8; KEY_BYTES];
        let mut abs = [0u8; ABS_COUNT / 8];
        if ev_bits(&file, EV_KEY as u32, &mut keys)
            && ev_bits(&file, EV_ABS as u32, &mut abs)
            && bit(&keys, BTN_SOUTH as usize)
            && bit(&abs, ABS_X as usize)
        {
            let name = device_name(&file);
            return Some((file, name));
        }
    }
    None
}

/// Maps a raw axis value to -1.0..=1.0 using the device's reported range.
fn norm_centered(info: &AbsInfo, v: i32) -> f32 {
    let mid = (info.minimum as f32 + info.maximum as f32) * 0.5;
    let half = (info.maximum as f32 - info.minimum as f32) * 0.5;
    ((v as f32 - mid) / half).clamp(-1.0, 1.0)
}

fn norm_trigger(info: &AbsInfo, v: i32) -> f32 {
    ((v - info.minimum) as f32 / (info.maximum - info.minimum) as f32).clamp(0.0, 1.0)
}

fn stick_bytes(x: f32, y: f32, deadzone: f32) -> (u8, u8) {
    let mag = (x * x + y * y).sqrt();
    if mag <= deadzone {
        return (128, 128);
    }
    let scale = ((mag - deadzone) / (1.0 - deadzone)).min(1.0) / mag;
    let to_byte = |v: f32| ((v * scale * 127.5) + 128.0).round().clamp(0.0, 255.0) as u8;
    (to_byte(x), to_byte(y))
}

fn key_to_pad(code: u16) -> Option<u16> {
    Some(match code {
        0x130 => pad_button::CROSS,    // BTN_SOUTH / A
        0x131 => pad_button::CIRCLE,   // BTN_EAST / B
        0x133 => pad_button::SQUARE,   // BTN_X: xpad reports the left face button here
        0x134 => pad_button::TRIANGLE, // BTN_Y: top face button
        0x136 => pad_button::L1,
        0x137 => pad_button::R1,
        0x138 => pad_button::L2, // digital triggers on some pads
        0x139 => pad_button::R2,
        0x13a => pad_button::SELECT,
        0x13b => pad_button::START,
        0x13d => pad_button::L3,
        0x13e => pad_button::R3,
        0x220 => pad_button::UP,
        0x221 => pad_button::DOWN,
        0x222 => pad_button::LEFT,
        0x223 => pad_button::RIGHT,
        _ => return None,
    })
}

/// Menu navigation edges for the game library (sent on press only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavEvent {
    Up,
    Down,
    Left,
    Right,
    Accept,
    Back,
    Settings,
    Decrease,
    Increase,
    /// Xbox/Guide button: leave the running game.
    Home,
}

/// Where controller input goes. The emulator target changes every time a game
/// starts or stops; `generation` lets the reader resend its full state to a new
/// emulator instead of only the deltas the old one saw.
struct Hub {
    emu: Mutex<(u64, Option<Sender<EmuCommand>>, f32)>,
    nav_tx: smol::channel::Sender<NavEvent>,
    nav_rx: smol::channel::Receiver<NavEvent>,
}

static HUB: OnceLock<Hub> = OnceLock::new();

fn hub() -> &'static Hub {
    HUB.get_or_init(|| {
        let (nav_tx, nav_rx) = smol::channel::bounded(32);
        let hub = Hub {
            emu: Mutex::new((0, None, 0.15)),
            nav_tx,
            nav_rx,
        };
        spawn_reader();
        hub
    })
}

/// Routes pad input to `tx` (or nowhere with `None`).
pub fn set_emu_target(tx: Option<Sender<EmuCommand>>) {
    set_target_deadzone(tx, crate::settings::PadSettings::default().deadzone);
}

pub fn set_target_deadzone(tx: Option<Sender<EmuCommand>>, deadzone: u8) {
    let mut guard = hub().emu.lock().expect("gamepad hub lock");
    guard.0 += 1;
    guard.1 = tx;
    guard.2 = f32::from(deadzone.min(40)) / 100.;
}

/// Starts the reader (once) and returns the navigation event stream.
pub fn nav_events() -> smol::channel::Receiver<NavEvent> {
    hub().nav_rx.clone()
}

const NAV_STICK_ON: f32 = 0.6;
const NAV_STICK_OFF: f32 = 0.4;

struct PadState {
    buttons: u16,
    axes: [i32; ABS_COUNT],
    info: [Option<AbsInfo>; ABS_COUNT],
    guide: bool,
    target_gen: u64,
    sent_buttons: u16,
    sent_left: (u8, u8),
    sent_right: (u8, u8),
    nav_buttons: u16,
    nav_guide: bool,
    nav_stick: (i8, i8),
}

impl PadState {
    fn new(file: &File) -> Self {
        let mut info = [None; ABS_COUNT];
        let mut axes = [0; ABS_COUNT];
        for code in [
            ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ, ABS_HAT0X, ABS_HAT0Y,
        ] {
            if let Some(i) = abs_info(file, code) {
                axes[code as usize] = i.value;
                info[code as usize] = Some(i);
            }
        }
        Self {
            buttons: 0,
            axes,
            info,
            guide: false,
            target_gen: u64::MAX,
            sent_buttons: 0,
            sent_left: (128, 128),
            sent_right: (128, 128),
            nav_buttons: 0,
            nav_guide: false,
            nav_stick: (0, 0),
        }
    }

    fn centered(&self, code: u16) -> f32 {
        self.info[code as usize].map_or(0.0, |i| norm_centered(&i, self.axes[code as usize]))
    }

    fn trigger(&self, code: u16) -> bool {
        self.info[code as usize]
            .is_some_and(|i| norm_trigger(&i, self.axes[code as usize]) >= TRIGGER_THRESHOLD)
    }

    fn effective_buttons(&self) -> u16 {
        let mut b = self.buttons;
        let hat_x = self.axes[ABS_HAT0X as usize];
        let hat_y = self.axes[ABS_HAT0Y as usize];
        if self.info[ABS_HAT0X as usize].is_some() {
            b |= if hat_x < 0 { pad_button::LEFT } else { 0 };
            b |= if hat_x > 0 { pad_button::RIGHT } else { 0 };
        }
        if self.info[ABS_HAT0Y as usize].is_some() {
            b |= if hat_y < 0 { pad_button::UP } else { 0 };
            b |= if hat_y > 0 { pad_button::DOWN } else { 0 };
        }
        if self.trigger(ABS_Z) {
            b |= pad_button::L2;
        }
        if self.trigger(ABS_RZ) {
            b |= pad_button::R2;
        }
        b
    }

    /// Pushes the current state to the emulator (deltas only) and the menu
    /// navigation stream (press edges only).
    fn flush(&mut self) {
        let buttons = self.effective_buttons();
        self.flush_emu(buttons);
        self.flush_nav(buttons);
    }

    fn flush_emu(&mut self, buttons: u16) {
        let guard = hub().emu.lock().expect("gamepad hub lock");
        let (generation, Some(tx), deadzone) = &*guard else {
            return;
        };
        if *generation != self.target_gen {
            // Fresh emulator: its pad starts released and centred.
            self.target_gen = *generation;
            self.sent_buttons = 0;
            self.sent_left = (128, 128);
            self.sent_right = (128, 128);
        }
        let changed = buttons ^ self.sent_buttons;
        for i in 0..16 {
            let mask = 1u16 << i;
            if changed & mask != 0 {
                let pressed = buttons & mask != 0;
                let _ = tx.send(EmuCommand::SetButton { mask, pressed });
            }
        }
        self.sent_buttons = buttons;

        let left = stick_bytes(self.centered(ABS_X), self.centered(ABS_Y), *deadzone);
        if left != self.sent_left {
            self.sent_left = left;
            let _ = tx.send(EmuCommand::SetLeftStick {
                x: left.0,
                y: left.1,
            });
        }
        let right = stick_bytes(self.centered(ABS_RX), self.centered(ABS_RY), *deadzone);
        if right != self.sent_right {
            self.sent_right = right;
            let _ = tx.send(EmuCommand::SetRightStick {
                x: right.0,
                y: right.1,
            });
        }
    }

    fn flush_nav(&mut self, buttons: u16) {
        let nav = &hub().nav_tx;
        let pressed = buttons & !self.nav_buttons;
        self.nav_buttons = buttons;
        for (mask, ev) in [
            (pad_button::UP, NavEvent::Up),
            (pad_button::DOWN, NavEvent::Down),
            (pad_button::LEFT, NavEvent::Left),
            (pad_button::RIGHT, NavEvent::Right),
            (pad_button::CROSS, NavEvent::Accept),
            (pad_button::START, NavEvent::Accept),
            (pad_button::CIRCLE, NavEvent::Back),
            (pad_button::TRIANGLE, NavEvent::Settings),
            (pad_button::L1, NavEvent::Decrease),
            (pad_button::R1, NavEvent::Increase),
        ] {
            if pressed & mask != 0 {
                let _ = nav.try_send(ev);
            }
        }
        if self.guide && !self.nav_guide {
            let _ = nav.try_send(NavEvent::Home);
        }
        self.nav_guide = self.guide;

        // Left stick acts as a d-pad with hysteresis so it fires once per push.
        let axis = |v: f32, prev: i8| -> i8 {
            if v <= -NAV_STICK_ON || (prev < 0 && v <= -NAV_STICK_OFF) {
                -1
            } else if v >= NAV_STICK_ON || (prev > 0 && v >= NAV_STICK_OFF) {
                1
            } else {
                0
            }
        };
        let sx = axis(self.centered(ABS_X), self.nav_stick.0);
        let sy = axis(self.centered(ABS_Y), self.nav_stick.1);
        if sx != self.nav_stick.0 && sx != 0 {
            let _ = nav.try_send(if sx < 0 {
                NavEvent::Left
            } else {
                NavEvent::Right
            });
        }
        if sy != self.nav_stick.1 && sy != 0 {
            let _ = nav.try_send(if sy < 0 { NavEvent::Up } else { NavEvent::Down });
        }
        self.nav_stick = (sx, sy);
    }

    /// Releases everything this device was holding (unplug / lost events).
    fn release_all(&mut self) {
        self.buttons = 0;
        self.guide = false;
        self.axes = [0; ABS_COUNT];
        for code in [ABS_X, ABS_Y, ABS_RX, ABS_RY] {
            if let Some(i) = self.info[code as usize] {
                self.axes[code as usize] = (i.minimum + i.maximum) / 2;
            }
        }
        for code in [ABS_Z, ABS_RZ] {
            if let Some(i) = self.info[code as usize] {
                self.axes[code as usize] = i.minimum;
            }
        }
        self.flush();
    }
}

const BTN_MODE: u16 = 0x13c;

/// Reads events until the device disappears.
fn run_device(mut file: File) {
    let mut state = PadState::new(&file);
    let mut buf = [0u8; 24 * 64];
    let mut dropped = false;
    loop {
        let n = match file.read(&mut buf) {
            Ok(0) | Err(_) => {
                state.release_all();
                return;
            }
            Ok(n) => n,
        };
        for ev in buf[..n].as_chunks::<24>().0 {
            // struct input_event on 64-bit: timeval (16), type u16, code u16, value i32.
            let ty = u16::from_ne_bytes([ev[16], ev[17]]);
            let code = u16::from_ne_bytes([ev[18], ev[19]]);
            let value = i32::from_ne_bytes([ev[20], ev[21], ev[22], ev[23]]);
            match (ty, code) {
                (EV_SYN, SYN_DROPPED) => dropped = true,
                (EV_SYN, SYN_REPORT) => {
                    if dropped {
                        // Lost events: drop held state rather than leave keys stuck.
                        dropped = false;
                        state.release_all();
                    } else {
                        state.flush();
                    }
                }
                _ if dropped => {}
                (EV_KEY, BTN_MODE) => state.guide = value != 0,
                (EV_KEY, _) => {
                    if let Some(mask) = key_to_pad(code) {
                        if value != 0 {
                            state.buttons |= mask;
                        } else {
                            state.buttons &= !mask;
                        }
                    }
                }
                (EV_ABS, c) if (c as usize) < ABS_COUNT => state.axes[c as usize] = value,
                _ => {}
            }
        }
    }
}

fn spawn_reader() {
    if std::env::var_os("PS2_STUDIO_NO_GAMEPAD").is_some() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("gamepad".into())
        .spawn(move || {
            let mut announced_missing = false;
            loop {
                match open_gamepad() {
                    Some((file, name)) => {
                        eprintln!("[gamepad] connected: {name}");
                        announced_missing = false;
                        run_device(file);
                        eprintln!("[gamepad] disconnected: {name}");
                    }
                    None if !announced_missing => {
                        eprintln!("[gamepad] no controller found; keyboard only (rescanning)");
                        announced_missing = true;
                    }
                    None => {}
                }
                std::thread::sleep(Duration::from_secs(1));
            }
        });
}
