//! Root view: game library (PCSX2-style catalogue), global settings and the
//! running game. The Studio view is created when a game starts and dropped when
//! the player goes back, so no emulator runs while browsing.

use std::path::PathBuf;

mod preferences;
mod view;
use gpui_kit::*;
use preferences::{Category, Picker, Row};
use ps2_gs::UpscaleConfig;

use crate::emu_thread::{EmuLaunchConfig, PacingMode};
use crate::library::{self, GameEntry};
use crate::settings::{GameProfile, GameSettings, Settings};
use crate::{ExitToLibrary, Ps2Studio, StudioLaunch};

#[cfg(target_os = "linux")]
use crate::gamepad::{self, NavEvent};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Games,
    Settings,
}

pub struct Shell {
    focus_handle: FocusHandle,
    settings: Settings,
    profile: Option<GameProfile>,
    games: Vec<GameEntry>,
    selected: usize,
    columns: usize,
    scan_id: u64,
    category: Category,
    picker: Option<Picker>,
    row_scroll: ScrollHandle,
    scanning: bool,
    page: Page,
    settings_row: usize,
    status: Option<String>,
    grid_scroll: ScrollHandle,
    game: Option<Entity<Ps2Studio>>,
    game_sub: Option<Subscription>,
    entered_fullscreen: bool,
}

impl Shell {
    pub fn new(launch: Option<StudioLaunch>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        let mut shell = Self {
            focus_handle,
            settings: Settings::load(),
            profile: None,
            games: Vec::new(),
            selected: 0,
            columns: 1,
            scan_id: 0,
            category: Category::General,
            picker: None,
            row_scroll: ScrollHandle::new(),
            scanning: false,
            page: Page::Games,
            settings_row: 0,
            status: None,
            grid_scroll: ScrollHandle::new(),
            game: None,
            game_sub: None,
            entered_fullscreen: false,
        };

        #[cfg(target_os = "linux")]
        {
            let rx = gamepad::nav_events();
            cx.spawn_in(window, async move |this, cx| {
                while let Ok(ev) = rx.recv().await {
                    if this
                        .update_in(cx, |shell, window, cx| shell.on_nav(ev, window, cx))
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .detach();
        }

        match launch {
            Some(launch) => shell.start_game(launch, window, cx),
            None => {
                window.focus(&shell.focus_handle, cx);
                shell.rescan(cx);
            }
        }
        shell
    }

    // ---- library data -------------------------------------------------------

    fn rescan(&mut self, cx: &mut Context<Self>) {
        self.scan_id += 1;
        let id = self.scan_id;
        if self.settings.game_dirs.is_empty() {
            self.selected = 0;
            self.scanning = false;
            self.games.clear();
            return;
        }
        self.scanning = true;
        cx.notify();
        let dirs = self.settings.game_dirs.clone();
        cx.spawn(async move |this, cx| {
            let games = cx
                .background_executor()
                .spawn(async move { library::scan(&dirs) })
                .await;
            let missing: Vec<String> = games
                .iter()
                .filter(|g| g.cover.is_none())
                .filter_map(|g| g.serial.clone())
                .collect();
            let current = this.update(cx, |shell, cx| {
                if id != shell.scan_id {
                    return false;
                }
                let selected = shell
                    .games
                    .get(shell.selected)
                    .and_then(|g| games.iter().position(|other| other.path == g.path));
                shell.selected = selected.unwrap_or(0);
                shell.games = games;
                shell.scanning = false;
                cx.notify();
                true
            });
            if !matches!(current, Ok(true)) {
                return;
            }
            for serial in missing {
                let key = serial.clone();
                let cover = cx
                    .background_executor()
                    .spawn(async move { library::fetch_cover(&key) })
                    .await;
                let Some(cover) = cover else { continue };
                let alive = this.update(cx, |shell, cx| {
                    if shell.scan_id != id {
                        return false;
                    }
                    for g in &mut shell.games {
                        if g.serial.as_deref() == Some(serial.as_str()) {
                            g.cover = Some(cover.clone());
                        }
                    }
                    cx.notify();
                    true
                });
                if !matches!(alive, Ok(true)) {
                    return;
                }
            }
        })
        .detach();
    }

    fn save_settings(&mut self) {
        self.status = match &self.profile {
            Some(profile) => profile.save(),
            None => self.settings.save(),
        }
        .err()
        .map(|e| format!("No se pudieron guardar los ajustes: {e}"));
    }

    fn values(&self) -> &GameSettings {
        self.profile
            .as_ref()
            .map_or(&self.settings.defaults, |p| &p.values)
    }

    fn open_profile(&mut self, cx: &mut Context<Self>) {
        let Some(game) = self.games.get(self.selected) else {
            return;
        };
        match GameProfile::load(game, self.settings.defaults) {
            Ok(profile) => {
                self.show_category(Category::Graphics);
                self.profile = Some(profile);
            }
            Err(e) => self.status = Some(format!("No se pudo leer el perfil: {e}")),
        }
        cx.notify();
    }

    // ---- running a game -----------------------------------------------------

    fn launch_selected(&mut self, studio_mode: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some(game) = self.games.get(self.selected) else {
            return;
        };
        let Some(bios) = self.settings.bios.clone().filter(|p| p.is_file()) else {
            self.show_category(Category::General);
            self.status = Some("Elige el archivo BIOS para iniciar el juego.".into());
            cx.notify();
            return;
        };
        if !game.path.is_file() {
            self.status = Some(
                "No se encuentra el juego. Comprueba la carpeta y actualiza la biblioteca.".into(),
            );
            cx.notify();
            return;
        }
        let profile = match GameProfile::load(game, self.settings.defaults) {
            Ok(profile) => profile,
            Err(e) => {
                self.status = Some(format!("No se pudo leer el perfil: {e}"));
                cx.notify();
                return;
            }
        };
        let s = if profile.enabled {
            profile.values
        } else {
            self.settings.defaults
        };
        eprintln!(
            "[library] custom={} scale={} audio={} aspect={}",
            profile.enabled,
            s.scale,
            s.audio,
            s.aspect_ratio.label()
        );
        let card = match self.settings.prepare_card() {
            Ok(path) => path,
            Err(e) => {
                self.show_category(Category::Cards);
                self.status = Some(format!("Tarjeta de memoria · {e}"));
                cx.notify();
                return;
            }
        };
        eprintln!(
            "[library] card={} scale={} volume={} audio={} deadzone={} swap_cross={} invert_y={}",
            card.display(),
            s.scale,
            s.volume,
            s.audio,
            s.pad.deadzone,
            s.pad.swap_cross,
            s.pad.invert_y
        );
        let launch = StudioLaunch {
            emu: EmuLaunchConfig {
                #[cfg(target_os = "linux")]
                direct_window: None,
                primary: Some(bios.display().to_string()),
                iso_mount: Some(game.path.display().to_string()),
                load_state: None,
                save_state: None,
                memcard: Some(card),
                nvram: crate::settings::data_dir().map(|dir| dir.join("nvram.nvm")),
                volume: s.volume,
                pad: s.pad,
                fast_boot: s.fast_boot,
                console_mode: !studio_mode,
                show_perf_hud: false,
                gpu_pref: s.gpu.preference(),
                upscale_cfg: UpscaleConfig {
                    internal_scale: s.scale,
                    aspect_ratio: Some(s.aspect_ratio),
                    fsr: s.fsr,
                    fsr_sharpness: f32::from(s.fsr_sharpness) / 100.0,
                    smooth_3d_textures: s.smooth_3d_textures,
                    ..UpscaleConfig::default()
                },
                pacing_mode: s.pacing,
            },
            fullscreen: window.is_fullscreen() || (s.fullscreen && !studio_mode),
            audio: s.audio,
            from_library: true,
        };
        eprintln!(
            "[library] starting {} ({})",
            game.title,
            game.serial.as_deref().unwrap_or("?")
        );
        self.status = None;
        self.start_game(launch, window, cx);
    }

    fn start_game(&mut self, launch: StudioLaunch, window: &mut Window, cx: &mut Context<Self>) {
        let want_fullscreen = launch.fullscreen && launch.from_library;
        let game = cx.new(|cx| Ps2Studio::new(launch, window, cx));
        self.game_sub = Some(cx.subscribe_in(
            &game,
            window,
            |shell, _, _: &ExitToLibrary, window, cx| shell.exit_game(window, cx),
        ));
        self.game = Some(game);
        if want_fullscreen && !window.is_fullscreen() {
            window.toggle_fullscreen();
            self.entered_fullscreen = true;
        }
        cx.notify();
    }

    fn exit_game(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        #[cfg(target_os = "linux")]
        gamepad::set_emu_target(None);
        // Dropping the view drops the EmuHandle, which stops and joins the emulator.
        let stopped = self.game.take().is_some();
        self.game_sub = None;
        if self.entered_fullscreen && window.is_fullscreen() {
            window.toggle_fullscreen();
        }
        self.entered_fullscreen = false;
        window.focus(&self.focus_handle, cx);
        if stopped {
            eprintln!("[library] back to library");
        }
        if self.games.is_empty() && !self.scanning {
            self.rescan(cx);
        }
        cx.notify();
    }

    #[cfg(target_os = "linux")]
    fn on_nav(&mut self, ev: NavEvent, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(game) = &self.game {
            if ev == NavEvent::Home && game.read(cx).from_library {
                self.exit_game(window, cx);
            }
            return;
        }
        let key = match ev {
            NavEvent::Home => return,
            NavEvent::Up => "up",
            NavEvent::Down => "down",
            NavEvent::Left => "left",
            NavEvent::Right => "right",
            NavEvent::Accept => "enter",
            NavEvent::Settings => "f2",
            NavEvent::Back => "escape",
            NavEvent::Decrease => "-",
            NavEvent::Increase => "+",
        };
        self.on_key(key, window, cx);
    }

    fn show_category(&mut self, category: Category) {
        self.profile = None;
        self.page = Page::Settings;
        self.category = category;
        self.reset_rows();
    }

    fn reset_rows(&mut self) {
        self.settings_row = 0;
        self.row_scroll = ScrollHandle::new();
        self.picker = None;
        self.status = None;
    }

    fn show_library(&mut self) {
        self.profile = None;
        self.page = Page::Games;
        self.reset_rows();
        self.grid_scroll
            .scroll_to_item(self.selected / self.columns);
    }

    fn on_key(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        let delta: isize = if matches!(key, "left" | "up") { -1 } else { 1 };
        match (self.page, key) {
            (_, "escape") if self.picker.is_some() => self.reset_rows(),
            (_, "p") if self.picker.is_none() => return self.open_profile(cx),
            (_, "g") if self.picker.is_none() => self.show_category(Category::General),
            (Page::Games, "f2") => self.show_category(self.category),
            (Page::Games, "enter") => return self.launch_selected(false, window, cx),
            (Page::Games, "up" | "down" | "left" | "right") => {
                let step = if matches!(key, "up" | "down") {
                    self.columns as isize
                } else {
                    1
                };
                self.selected = self
                    .selected
                    .saturating_add_signed(delta * step)
                    .min(self.games.len().saturating_sub(1));
                self.grid_scroll
                    .scroll_to_item(self.selected / self.columns);
            }
            (Page::Settings, "escape" | "f2") => self.show_library(),
            (Page::Settings, "up" | "down") => {
                self.settings_row = self
                    .settings_row
                    .saturating_add_signed(delta)
                    .min(self.row_count().saturating_sub(1));
                self.row_scroll.scroll_to_item(self.settings_row);
            }
            (Page::Settings, "left" | "right")
                if self.picker.is_none() && self.profile.is_none() =>
            {
                let next =
                    (self.category as isize + delta).rem_euclid(Category::ALL.len() as isize);
                self.show_category(Category::ALL[next as usize]);
            }
            (Page::Settings, "enter" | "space") => self.activate(self.settings_row, true, cx),
            (Page::Settings, "+" | "-" | "=")
                if self.picker.is_none()
                    && matches!(
                        self.rows().get(self.settings_row),
                        Some(
                            Row::Volume
                                | Row::Deadzone
                                | Row::Scale
                                | Row::AspectRatio
                                | Row::Pacing
                                | Row::Gpu
                                | Row::Fsr
                                | Row::Sharpness
                        )
                    ) =>
            {
                self.activate(self.settings_row, key != "-", cx)
            }
            (Page::Settings, "backspace") if self.picker.is_some() => self.activate(1, true, cx),
            _ => return,
        }
        cx.notify();
    }
}
