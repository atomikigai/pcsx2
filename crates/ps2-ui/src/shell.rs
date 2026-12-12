//! Root view: game library (PCSX2-style catalogue), global and game settings and the
//! running game. The Studio view is created when a game starts and dropped when
//! the player goes back, so no emulator runs while browsing.

use std::path::PathBuf;

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{
    ActiveTheme, Disableable, Icon, Sizable, StyledExt as _, h_flex, v_flex,
};
use gpui_kit::{prelude::FluentBuilder as _, *};
use gpui_kit_assets::IconName as LucideIcon;
use ps2_gs::UpscaleConfig;

use crate::emu_thread::{EmuLaunchConfig, PacingMode};
use crate::library::{self, GameEntry};
use crate::settings::{GameProfile, Settings};
use crate::{ExitToLibrary, Ps2Studio, StudioLaunch};

#[cfg(target_os = "linux")]
use crate::gamepad::{self, NavEvent};

const CARD_W: f32 = 184.;
const COVER_H: f32 = 264.;
const CARD_GAP: f32 = 20.;
const GRID_PAD: f32 = 32.;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Games,
    Settings,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    Profile,
    Bios,
    AddFolder,
    Gpu,
    Scale,
    Smooth,
    Pacing,
    Audio,
    FastBoot,
    Folder(usize),
}

pub struct Shell {
    focus_handle: FocusHandle,
    settings: Settings,
    profile: Option<GameProfile>,
    games: Vec<GameEntry>,
    selected: usize,
    columns: usize,
    scanning: bool,
    page: Page,
    settings_row: usize,
    status: Option<String>,
    grid_scroll: ScrollHandle,
    game: Option<Entity<Ps2Studio>>,
    game_sub: Option<Subscription>,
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
            scanning: false,
            page: Page::Games,
            settings_row: 0,
            status: None,
            grid_scroll: ScrollHandle::new(),
            game: None,
            game_sub: None,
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
        if self.settings.game_dirs.is_empty() {
            self.games.clear();
            return;
        }
        self.scanning = true;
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
            if this
                .update(cx, |shell, cx| {
                    shell.games = games;
                    shell.selected = shell.selected.min(shell.games.len().saturating_sub(1));
                    shell.scanning = false;
                    cx.notify();
                })
                .is_err()
            {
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
                    for g in &mut shell.games {
                        if g.serial.as_deref() == Some(serial.as_str()) {
                            g.cover = Some(cover.clone());
                        }
                    }
                    cx.notify();
                });
                if alive.is_err() {
                    return;
                }
            }
        })
        .detach();
    }

    fn save_settings(&mut self) {
        self.status = self
            .settings
            .save()
            .err()
            .map(|e| format!("No se pudieron guardar los ajustes: {e}"));
    }

    fn open_settings(&mut self, per_game: bool, cx: &mut Context<Self>) {
        self.profile = if per_game {
            let Some(game) = self.games.get(self.selected) else {
                return;
            };
            match GameProfile::load(game, self.settings.defaults) {
                Ok(profile) => Some(profile),
                Err(e) => {
                    self.status = Some(format!("No se pudo leer el perfil: {e}"));
                    cx.notify();
                    return;
                }
            }
        } else {
            None
        };
        self.page = Page::Settings;
        self.status = None;
        self.settings_row = 0;
        cx.notify();
    }

    // ---- running a game -----------------------------------------------------

    fn launch_selected(&mut self, studio_mode: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some(game) = self.games.get(self.selected) else {
            return;
        };
        let Some(bios) = self.settings.bios.clone() else {
            self.profile = None;
            self.status = Some("Elige primero la BIOS de PS2 en Ajustes.".into());
            self.page = Page::Settings;
            self.settings_row = 0;
            cx.notify();
            return;
        };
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
            "[library] custom={} scale={} audio={}",
            profile.enabled, s.scale, s.audio
        );
        let launch = StudioLaunch {
            emu: EmuLaunchConfig {
                #[cfg(target_os = "linux")]
                direct_window: None,
                primary: Some(bios.display().to_string()),
                iso_mount: Some(game.path.display().to_string()),
                load_state: None,
                save_state: None,
                memcard: crate::settings::data_dir().map(|d| d.join("memcards/Mcd001.ps2")),
                fast_boot: s.fast_boot,
                console_mode: !studio_mode,
                show_perf_hud: false,
                gpu_pref: s.gpu.preference(),
                upscale_cfg: UpscaleConfig {
                    internal_scale: s.scale,
                    smooth_3d_textures: s.smooth_3d_textures,
                    ..UpscaleConfig::default()
                },
                pacing_mode: s.pacing,
            },
            fullscreen: window.is_fullscreen(),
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
        let game = cx.new(|cx| Ps2Studio::new(launch, window, cx));
        self.game_sub = Some(cx.subscribe_in(
            &game,
            window,
            |shell, _, _: &ExitToLibrary, window, cx| shell.exit_game(window, cx),
        ));
        self.game = Some(game);
        cx.notify();
    }

    fn exit_game(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        #[cfg(target_os = "linux")]
        gamepad::set_emu_target(None);
        // Dropping the view drops the EmuHandle, which stops and joins the emulator.
        let stopped = self.game.take().is_some();
        self.game_sub = None;
        window.focus(&self.focus_handle, cx);
        if stopped {
            eprintln!("[library] back to library");
        }
        if self.games.is_empty() && !self.scanning {
            self.rescan(cx);
        }
        cx.notify();
    }

    // ---- input --------------------------------------------------------------

    #[cfg(target_os = "linux")]
    fn on_nav(&mut self, ev: NavEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.game.is_some() {
            if ev == NavEvent::Home && self.game_is_from_library(cx) {
                self.exit_game(window, cx);
            }
            return;
        }
        match (self.page, ev) {
            (_, NavEvent::Home) => {}
            (Page::Games, NavEvent::Up) => self.move_selection(-(self.columns as isize)),
            (Page::Games, NavEvent::Down) => self.move_selection(self.columns as isize),
            (Page::Games, NavEvent::Left) => self.move_selection(-1),
            (Page::Games, NavEvent::Right) => self.move_selection(1),
            (Page::Games, NavEvent::Accept) => return self.launch_selected(false, window, cx),
            (Page::Games, NavEvent::Settings) => self.open_settings(false, cx),
            (Page::Games, NavEvent::Back) => {}
            (Page::Settings, NavEvent::Up) => self.move_row(-1),
            (Page::Settings, NavEvent::Down) => self.move_row(1),
            (Page::Settings, NavEvent::Accept) => self.activate_row(self.settings_row, cx),
            (Page::Settings, NavEvent::Back | NavEvent::Settings) => self.page = Page::Games,
            (Page::Settings, NavEvent::Left) => self.open_settings(false, cx),
            (Page::Settings, NavEvent::Right) => self.open_settings(true, cx),
        }
        cx.notify();
    }

    #[cfg(target_os = "linux")]
    fn game_is_from_library(&self, cx: &App) -> bool {
        self.game
            .as_ref()
            .is_some_and(|g| g.read(cx).is_from_library())
    }

    fn move_selection(&mut self, delta: isize) {
        if self.games.is_empty() {
            return;
        }
        let last = self.games.len() as isize - 1;
        let next = (self.selected as isize + delta).clamp(0, last) as usize;
        self.selected = next;
        self.grid_scroll.scroll_to_item(next);
    }

    fn rows(&self) -> Vec<Row> {
        let mut rows = match &self.profile {
            Some(profile) if !profile.enabled => return vec![Row::Profile],
            Some(_) => vec![Row::Profile],
            None => vec![Row::Bios, Row::AddFolder],
        };
        rows.extend([
            Row::Gpu,
            Row::Scale,
            Row::Smooth,
            Row::Pacing,
            Row::Audio,
            Row::FastBoot,
        ]);
        if self.profile.is_none() {
            rows.extend((0..self.settings.game_dirs.len()).map(Row::Folder));
        }
        rows
    }

    fn move_row(&mut self, delta: isize) {
        let last = self.rows().len() as isize - 1;
        self.settings_row = (self.settings_row as isize + delta).clamp(0, last) as usize;
    }

    fn activate_row(&mut self, idx: usize, cx: &mut Context<Self>) {
        let Some(row) = self.rows().get(idx).copied() else {
            return;
        };
        self.settings_row = idx;
        let mut profile = self.profile.clone();
        let s = profile
            .as_mut()
            .map_or(&mut self.settings.defaults, |p| &mut p.values);
        match row {
            Row::Profile => {
                if let Some(p) = &mut profile {
                    p.enabled = !p.enabled;
                }
            }
            Row::Bios => return self.pick_path(false, cx),
            Row::AddFolder => return self.pick_path(true, cx),
            Row::Gpu => s.gpu = s.gpu.next(),
            Row::Scale => s.scale = s.scale % 4 + 1,
            Row::Smooth => s.smooth_3d_textures = !s.smooth_3d_textures,
            Row::Pacing => s.pacing = s.pacing.next(),
            Row::Audio => s.audio = !s.audio,
            Row::FastBoot => s.fast_boot = !s.fast_boot,
            Row::Folder(i) => {
                if i < self.settings.game_dirs.len() {
                    self.settings.game_dirs.remove(i);
                }
                self.save_settings();
                self.move_row(0);
                self.rescan(cx);
                cx.notify();
                return;
            }
        }
        if let Some(profile) = profile {
            match profile.save() {
                Ok(()) => {
                    self.profile = Some(profile);
                    self.status = None;
                }
                Err(e) => self.status = Some(format!("No se pudo guardar el perfil: {e}")),
            }
        } else {
            self.save_settings();
        }
        cx.notify();
    }

    fn pick_path(&mut self, directory: bool, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: !directory,
            directories: directory,
            multiple: false,
            prompt: Some(if directory {
                "Carpeta con juegos de PS2 (.iso)".into()
            } else {
                "BIOS de PS2".into()
            }),
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = rx.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            let _ = this.update(cx, |shell, cx| {
                if directory {
                    if !shell.settings.game_dirs.contains(&path) {
                        shell.settings.game_dirs.push(path);
                    }
                    shell.save_settings();
                    shell.rescan(cx);
                } else {
                    shell.settings.bios = Some(path);
                    shell.save_settings();
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn on_key(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        match (self.page, key) {
            (Page::Games, "p") | (Page::Settings, "right") => self.open_settings(true, cx),
            (Page::Games, "g") | (Page::Settings, "left") => self.open_settings(false, cx),
            (Page::Games, "up") => self.move_selection(-(self.columns as isize)),
            (Page::Games, "down") => self.move_selection(self.columns as isize),
            (Page::Games, "left") => self.move_selection(-1),
            (Page::Games, "right") => self.move_selection(1),
            (Page::Games, "enter") => return self.launch_selected(false, window, cx),
            (Page::Settings, "up") => self.move_row(-1),
            (Page::Settings, "down") => self.move_row(1),
            (Page::Settings, "enter" | "space") => self.activate_row(self.settings_row, cx),
            (Page::Settings, "escape") => self.page = Page::Games,
            _ => return,
        }
        cx.notify();
    }

    // ---- rendering ----------------------------------------------------------

    fn render_card(&self, idx: usize, game: &GameEntry, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme();
        let selected = idx == self.selected;
        let border = if selected {
            theme.primary
        } else {
            gpui_kit::transparent_black()
        };
        let cover: AnyElement = match &game.cover {
            Some(path) => img(path.clone())
                .w(px(CARD_W))
                .h(px(COVER_H))
                .object_fit(ObjectFit::Cover)
                .into_any_element(),
            None => v_flex()
                .w(px(CARD_W))
                .h(px(COVER_H))
                .items_center()
                .justify_center()
                .gap_2()
                .bg(theme.secondary)
                .child(div().text_2xl().font_bold().child("PS2"))
                .child(
                    div()
                        .px_3()
                        .text_xs()
                        .text_center()
                        .text_color(theme.muted_foreground)
                        .child(game.title.clone()),
                )
                .into_any_element(),
        };
        v_flex()
            .id(("game-card", idx))
            .w(px(CARD_W + 8.))
            .p_1()
            .gap_2()
            .rounded_lg()
            .border_2()
            .border_color(border)
            .when(selected, |c| c.bg(theme.secondary))
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, window, cx| {
                if this.selected == idx {
                    this.launch_selected(false, window, cx);
                } else {
                    this.selected = idx;
                    cx.notify();
                }
            }))
            .child(div().rounded_md().overflow_hidden().child(cover))
            .child(
                div()
                    .px_1()
                    .text_sm()
                    .font_semibold()
                    .h(px(40.))
                    .line_height(px(20.))
                    .line_clamp(2)
                    .child(game.title.clone()),
            )
            .child(
                h_flex()
                    .px_1()
                    .pb_1()
                    .gap_2()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(game.region.clone())
                    .child(game.serial.clone().unwrap_or_default()),
            )
            .into_any_element()
    }

    fn render_games(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let width = f32::from(window.viewport_size().width) - GRID_PAD * 2.;
        self.columns = (((width + CARD_GAP) / (CARD_W + 8. + CARD_GAP)) as usize).max(1);
        let muted = cx.theme().muted_foreground;

        if self.settings.game_dirs.is_empty() {
            return v_flex()
                .flex_1()
                .items_center()
                .justify_center()
                .gap_4()
                .child(div().text_xl().child("Tu biblioteca está vacía"))
                .child(
                    div()
                        .text_color(muted)
                        .child("Añade la carpeta donde guardas tus juegos de PS2 (.iso)."),
                )
                .child(
                    Button::new("empty-add-folder")
                        .primary()
                        .icon(Icon::new(LucideIcon::FolderOpen))
                        .label("Añadir carpeta de juegos")
                        .on_click(cx.listener(|this, _, _, cx| this.pick_path(true, cx))),
                )
                .into_any_element();
        }
        if self.games.is_empty() {
            let msg = if self.scanning {
                "Buscando juegos…".to_string()
            } else {
                "No se encontraron archivos .iso en las carpetas configuradas.".to_string()
            };
            return v_flex()
                .flex_1()
                .items_center()
                .justify_center()
                .text_color(muted)
                .child(msg)
                .into_any_element();
        }

        let cards: Vec<AnyElement> = self
            .games
            .iter()
            .enumerate()
            .map(|(i, g)| self.render_card(i, g, cx))
            .collect();
        div()
            .id("game-grid")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.grid_scroll)
            .p(px(GRID_PAD))
            .child(div().flex().flex_wrap().gap(px(CARD_GAP)).children(cards))
            .into_any_element()
    }

    fn setting_value(&self, row: Row) -> String {
        let s = self
            .profile
            .as_ref()
            .map_or(&self.settings.defaults, |p| &p.values);
        let on_off = |b: bool| if b { "Sí" } else { "No" }.to_string();
        match row {
            Row::Profile => if self.profile.as_ref().is_some_and(|p| p.enabled) {
                "Personalizada"
            } else {
                "Global"
            }
            .into(),
            Row::Bios => self
                .settings
                .bios
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Sin elegir".into()),
            Row::AddFolder => "Elegir…".into(),
            Row::Gpu => s.gpu.label().into(),
            Row::Scale => format!("{}× nativa", s.scale),
            Row::Smooth => on_off(s.smooth_3d_textures),
            Row::Pacing => match s.pacing {
                PacingMode::HardwareNative => "Nativa (velocidad real)".into(),
                PacingMode::Display60Hz => "Pantalla 60 Hz".into(),
                PacingMode::Uncapped => "Sin límite (turbo)".into(),
            },
            Row::Audio => on_off(s.audio),
            Row::FastBoot => on_off(s.fast_boot),
            Row::Folder(_) => "Quitar".into(),
        }
    }

    fn setting_label(&self, row: Row) -> String {
        match row {
            Row::Profile => "Configuración".into(),
            Row::Bios => "BIOS".into(),
            Row::AddFolder => "Añadir carpeta de juegos".into(),
            Row::Gpu => "GPU".into(),
            Row::Scale => "Resolución interna".into(),
            Row::Smooth => "Suavizar texturas 3D".into(),
            Row::Pacing => "Velocidad / sincronía".into(),
            Row::Audio => "Audio".into(),
            Row::FastBoot => "Arranque rápido (sin logo de PS2)".into(),
            Row::Folder(i) => self
                .settings
                .game_dirs
                .get(i)
                .map(|p| format!("Carpeta: {}", p.display()))
                .unwrap_or_default(),
        }
    }

    fn render_settings(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme();
        let (primary, secondary, muted) = (theme.primary, theme.secondary, theme.muted_foreground);
        let (heading, description) = match &self.profile {
            Some(p) if p.enabled => (
                p.title.as_str(),
                "Los cambios solo se aplican a este juego.",
            ),
            Some(p) => (
                p.title.as_str(),
                "Selecciona Personalizada para ajustar este juego por separado.",
            ),
            None => (
                "Ajustes globales",
                "Se aplican a los juegos que usan la configuración global.",
            ),
        };
        let rows: Vec<AnyElement> = self
            .rows()
            .into_iter()
            .enumerate()
            .map(|(i, row)| {
                let selected = i == self.settings_row;
                h_flex()
                    .id(("setting-row", i))
                    .w_full()
                    .px_4()
                    .py_3()
                    .rounded_md()
                    .justify_between()
                    .border_2()
                    .border_color(if selected {
                        primary
                    } else {
                        gpui_kit::transparent_black()
                    })
                    .when(selected, |r| r.bg(secondary))
                    .hover(|r| r.bg(secondary))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| this.activate_row(i, cx)))
                    .gap_4()
                    .items_center()
                    .text_size(px(14.))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .child(self.setting_label(row)),
                    )
                    .when(row == Row::Profile, |r| {
                        r.child(h_flex().gap_1().children(
                            ["Global", "Personalizada"].into_iter().enumerate().map(
                                |(idx, label)| {
                                    let active = self.profile.as_ref().is_some_and(|p| p.enabled)
                                        == (idx == 1);
                                    Button::new(("profile-mode", idx))
                                        .small()
                                        .ghost()
                                        .when(active, |b| b.primary())
                                        .label(label)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            if !active {
                                                this.activate_row(i, cx);
                                            }
                                        }))
                                },
                            ),
                        ))
                    })
                    .when(row != Row::Profile, |r| {
                        r.child(
                            div()
                                .max_w(relative(0.55))
                                .truncate()
                                .text_color(muted)
                                .child(self.setting_value(row)),
                        )
                    })
                    .into_any_element()
            })
            .collect();
        div()
            .id("settings-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .child(
                v_flex()
                    .max_w(px(820.))
                    .mx_auto()
                    .p(px(GRID_PAD))
                    .gap_1()
                    .child(
                        div()
                            .px(px(18.))
                            .text_xl()
                            .font_semibold()
                            .truncate()
                            .child(heading.to_owned()),
                    )
                    .child(
                        div()
                            .px(px(18.))
                            .text_sm()
                            .text_color(muted)
                            .pb_3()
                            .child(description),
                    )
                    .children(rows),
            )
            .into_any_element()
    }
}

impl Ps2Studio {
    pub fn is_from_library(&self) -> bool {
        self.from_library
    }
}

impl Render for Shell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(game) = &self.game {
            return div().size_full().child(game.clone()).into_any_element();
        }
        let theme = cx.theme();
        let (bg, fg, muted, border) = (
            theme.background,
            theme.foreground,
            theme.muted_foreground,
            theme.border,
        );
        let page = self.page;
        let body = match page {
            Page::Games => self.render_games(window, cx),
            Page::Settings => self.render_settings(cx),
        };
        let selected_path: Option<PathBuf> = self.games.get(self.selected).map(|g| g.path.clone());
        let hint = match page {
            Page::Games => {
                "Enter · Jugar       P · Ajustes del juego       G · Globales       Esc · Volver"
            }
            Page::Settings => "Enter · Cambiar       ← → · Globales / Juego       Esc · Volver",
        };

        v_flex()
            .id("shell-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                if ev.keystroke.key.eq_ignore_ascii_case("f11") {
                    if !ev.is_held {
                        window.toggle_fullscreen();
                    }
                    return;
                }
                this.on_key(ev.keystroke.key.as_str(), window, cx);
            }))
            .size_full()
            .bg(bg)
            .text_color(fg)
            .child(
                crate::studio_title_bar()
                    .child(
                        h_flex()
                            .pl(px(14.))
                            .gap(px(10.))
                            .items_center()
                            .child(Icon::new(LucideIcon::Gamepad2).size(px(18.)))
                            .child(div().text_size(px(15.)).font_semibold().child("PS2 Studio"))
                            .child(div().text_size(px(13.)).text_color(muted).child(
                                match self.games.len() {
                                    1 => "1 juego".to_string(),
                                    n => format!("{n} juegos"),
                                },
                            )),
                    )
                    .child(div().flex_1())
                    .child(
                        h_flex()
                            .gap_1()
                            .pr(px(8.))
                            .items_center()
                            .when(page == Page::Games, |bar| {
                                bar.child(
                                    Button::new("btn-rescan")
                                        .small()
                                        .ghost()
                                        .icon(Icon::new(LucideIcon::RefreshCw))
                                        .tooltip("Actualizar biblioteca")
                                        .on_click(cx.listener(|this, _, _, cx| this.rescan(cx))),
                                )
                                .child(
                                    Button::new("btn-studio-re")
                                        .small()
                                        .ghost()
                                        .icon(Icon::new(LucideIcon::Bug))
                                        .label("Depurar")
                                        .disabled(self.games.is_empty())
                                        .tooltip("Abrir el juego en el depurador")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.launch_selected(true, window, cx)
                                        })),
                                )
                            })
                            .child(
                                Button::new("btn-game-settings")
                                    .small()
                                    .ghost()
                                    .icon(Icon::new(LucideIcon::SlidersHorizontal))
                                    .label("Ajustes del juego")
                                    .disabled(self.games.is_empty())
                                    .when(page == Page::Settings && self.profile.is_some(), |b| {
                                        b.primary()
                                    })
                                    .on_click(
                                        cx.listener(|this, _, _, cx| this.open_settings(true, cx)),
                                    ),
                            )
                            .child(
                                Button::new("btn-global")
                                    .small()
                                    .ghost()
                                    .when(page == Page::Settings && self.profile.is_none(), |b| {
                                        b.primary()
                                    })
                                    .icon(Icon::new(LucideIcon::Settings))
                                    .label("Globales")
                                    .on_click(
                                        cx.listener(|this, _, _, cx| this.open_settings(false, cx)),
                                    ),
                            )
                            .when(page == Page::Settings, |bar| {
                                bar.child(
                                    Button::new("btn-back")
                                        .small()
                                        .ghost()
                                        .icon(Icon::new(LucideIcon::ArrowLeft))
                                        .label("Volver")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.page = Page::Games;
                                            cx.notify();
                                        })),
                                )
                            }),
                    ),
            )
            .child(body)
            .child(
                h_flex()
                    .w_full()
                    .px(px(GRID_PAD))
                    .py_2()
                    .gap_4()
                    .justify_between()
                    .border_t_1()
                    .border_color(border)
                    .text_xs()
                    .text_color(muted)
                    .child(div().flex_none().child(hint))
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .child(self.status.clone().unwrap_or_else(|| {
                                selected_path
                                    .filter(|_| page == Page::Games)
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_default()
                            })),
                    ),
            )
            .into_any_element()
    }
}
