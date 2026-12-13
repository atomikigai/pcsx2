//! Fullscreen player for Linux. Winit dispatches input while MTGS owns presentation.
use super::{EmuCommand, EmuHandle, StudioLaunch, exit_after, gamepad, keyboard::KeyboardPads};
use std::sync::Arc;
use std::time::Instant;
use winit::{
    application::ApplicationHandler,
    event::{KeyEvent, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Fullscreen, Window, WindowId},
};

pub fn run(mut launch: StudioLaunch) -> Result<(), String> {
    if launch.emu.primary.is_none() {
        return Err("--direct requires --bios PATH".into());
    }
    launch.emu.console_mode = true;
    launch.emu.show_perf_hud = false;
    let events = EventLoop::new().map_err(|e| e.to_string())?;
    let mut player = Player {
        launch: Some(launch),
        emu: None,
        window: None,
        deadline: exit_after().and_then(|d| Instant::now().checked_add(d)),
        keyboard: KeyboardPads::default(),
        error: None,
    };
    events.run_app(&mut player).map_err(|e| e.to_string())?;
    player.error.map_or(Ok(()), Err)
}

struct Player {
    launch: Option<StudioLaunch>,
    emu: Option<EmuHandle>,
    window: Option<Arc<Window>>,
    deadline: Option<Instant>,
    keyboard: KeyboardPads,
    error: Option<String>,
}

impl Player {
    fn key(&mut self, events: &ActiveEventLoop, event: KeyEvent) {
        let Some(emu) = &self.emu else { return };
        let pressed = event.state.is_pressed();
        let key = match event.logical_key.as_ref() {
            Key::Named(NamedKey::Escape) if pressed => return events.exit(),
            Key::Named(NamedKey::F5) if pressed => return emu.send(EmuCommand::QuickSave),
            Key::Named(NamedKey::F8) if pressed => return emu.send(EmuCommand::QuickLoad),
            Key::Named(NamedKey::ArrowUp) => "up",
            Key::Named(NamedKey::ArrowDown) => "down",
            Key::Named(NamedKey::ArrowRight) => "right",
            Key::Named(NamedKey::ArrowLeft) => "left",
            Key::Named(NamedKey::Enter) => "enter",
            Key::Named(NamedKey::Backspace) => "backspace",
            Key::Character(s) => s,
            _ => return,
        };
        self.keyboard.key(emu, &key.to_ascii_lowercase(), pressed);
    }
}

impl ApplicationHandler for Player {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("PS2 Studio")
            .with_fullscreen(Some(Fullscreen::Borderless(None)));
        match events.create_window(attrs) {
            Ok(window) => {
                window.set_cursor_visible(false);
                window.request_redraw();
                self.window = Some(Arc::new(window));
            }
            Err(e) => {
                self.error = Some(e.to_string());
                events.exit();
            }
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::RedrawRequested => {
                // Wait for the compositor's initial configure before creating the swapchain.
                let Some(mut launch) = self.launch.take() else {
                    return;
                };
                launch.emu.direct_window = self.window.clone();
                let emu = EmuHandle::spawn(launch.emu);
                let state = emu.snapshot();
                if !state.use_vulkan_submit || state.status_note.contains("error (") {
                    self.error = Some(format!("Direct launch failed: {}", state.status_note));
                    events.exit();
                    return;
                }
                gamepad::set_emu_target(Some((emu.command_sender(), state.pad)));
                self.emu = Some(emu);
            }
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Focused(false) => {
                if let Some(emu) = &self.emu {
                    self.keyboard.release(emu);
                }
            }
            WindowEvent::KeyboardInput { event, .. } if !event.repeat => self.key(events, event),
            _ => (),
        }
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let Some(end) = self.deadline {
            if Instant::now() >= end {
                events.exit();
            } else {
                events.set_control_flow(ControlFlow::WaitUntil(end));
            }
        }
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        gamepad::set_emu_target(None);
        // Join the renderer before Winit closes the Wayland connection.
        self.emu.take();
        self.window.take();
    }
}
