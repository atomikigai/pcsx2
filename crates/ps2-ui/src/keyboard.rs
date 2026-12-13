//! Keyboard bindings shared by the windowed and direct players.
use crate::emu_thread::{EmuCommand, EmuHandle, PadInput};
use ps2_core::pad_button::*;

#[derive(Default)]
pub(super) struct KeyboardPads {
    sticks: [u16; 2],
    buttons: [u16; 2],
}

impl KeyboardPads {
    pub fn key(&mut self, emu: &EmuHandle, key: &str, pressed: bool) {
        let (port, direction) = match key {
            "w" => (0, UP),
            "s" => (0, DOWN),
            "a" => (0, LEFT),
            "d" => (0, RIGHT),
            "t" => (1, UP),
            "g" => (1, DOWN),
            "f" => (1, LEFT),
            "h" => (1, RIGHT),
            _ => {
                if let Some((port, mask)) = button(key) {
                    update(&mut self.buttons[port], mask, pressed);
                    emu.send(EmuCommand::Pad(port, PadInput::Button { mask, pressed }));
                }
                return;
            }
        };
        let stick = &mut self.sticks[port];
        update(stick, direction, pressed);
        let axis = |negative, positive| match (*stick & negative != 0, *stick & positive != 0) {
            (true, false) => 0,
            (false, true) => 255,
            _ => 128,
        };
        emu.send(EmuCommand::Pad(
            port,
            PadInput::LeftStick {
                x: axis(LEFT, RIGHT),
                y: axis(UP, DOWN),
            },
        ));
    }

    pub fn release(&mut self, emu: &EmuHandle) {
        for (port, buttons) in self.buttons.iter_mut().enumerate() {
            if self.sticks[port] != 0 {
                self.sticks[port] = 0;
                emu.send(EmuCommand::Pad(
                    port,
                    PadInput::LeftStick { x: 128, y: 128 },
                ));
            }
            while *buttons != 0 {
                let mask = 1 << buttons.trailing_zeros();
                *buttons &= !mask;
                emu.send(EmuCommand::Pad(
                    port,
                    PadInput::Button {
                        mask,
                        pressed: false,
                    },
                ));
            }
        }
    }
}

fn update(bits: &mut u16, mask: u16, pressed: bool) {
    if pressed {
        *bits |= mask;
    } else {
        *bits &= !mask;
    }
}

fn button(key: &str) -> Option<(usize, u16)> {
    Some(match key {
        "up" => (0, UP),
        "down" => (0, DOWN),
        "left" => (0, LEFT),
        "right" => (0, RIGHT),
        "z" | "k" => (0, CROSS),
        "x" | "l" => (0, CIRCLE),
        "c" | "j" => (0, SQUARE),
        "v" | "i" => (0, TRIANGLE),
        "enter" => (0, START),
        "backspace" => (0, SELECT),
        "q" => (0, L1),
        "e" => (0, R1),
        "1" => (0, L2),
        "3" => (0, R2),
        "8" => (1, UP),
        "5" => (1, DOWN),
        "4" => (1, LEFT),
        "6" => (1, RIGHT),
        "b" => (1, CROSS),
        "n" => (1, CIRCLE),
        "m" => (1, SQUARE),
        "u" => (1, TRIANGLE),
        "y" => (1, START),
        "r" => (1, SELECT),
        "o" => (1, L1),
        "p" => (1, R1),
        "7" => (1, L2),
        "9" => (1, R2),
        "2" => (1, L3),
        "0" => (1, R3),
        _ => return None,
    })
}
