use super::*;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{
    ActiveTheme, Disableable, Icon, Sizable, StyledExt as _, h_flex, v_flex,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit_assets::IconName as LucideIcon;

const CARD_W: f32 = 184.;
const COVER_H: f32 = 264.;
const CARD_GAP: f32 = 20.;
const GRID_PAD: f32 = 32.;

impl Shell {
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
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.show_category(Category::General);
                            this.open_picker(Row::AddFolder);
                            cx.notify();
                        })),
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

        // ScrollHandle indexes direct children. Keep a complete grid row together.
        v_flex()
            .id("game-grid")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.grid_scroll)
            .p(px(GRID_PAD))
            .gap(px(CARD_GAP))
            .children(
                self.games
                    .chunks(self.columns)
                    .enumerate()
                    .map(|(r, games)| {
                        h_flex().flex_shrink_0().gap(px(CARD_GAP)).children(
                            games
                                .iter()
                                .enumerate()
                                .map(|(c, game)| self.render_card(r * self.columns + c, game, cx)),
                        )
                    }),
            )
            .into_any_element()
    }

    fn render_settings(&self, cx: &mut Context<Self>) -> AnyElement {
        let muted = cx.theme().muted_foreground;
        let (mut title, description) = match &self.profile {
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
        let mut rows = v_flex()
            .id("settings")
            .flex_1()
            .min_h_0()
            .gap_1()
            .overflow_y_scroll()
            .track_scroll(&self.row_scroll);
        if let Some(p) = &self.picker {
            title = match p.purpose {
                Row::Bios => "Archivo BIOS",
                Row::CardFolder => "Carpeta de la tarjeta",
                _ => "Carpeta de juegos",
            };
            rows = rows
                .child(self.option(
                    0,
                    p.dir.display().to_string(),
                    String::new(),
                    Control::Link(if p.purpose == Row::Bios {
                        "Cancelar"
                    } else {
                        "Usar esta carpeta"
                    }),
                    cx,
                ))
                .child(self.option(
                    1,
                    "Subir un nivel".into(),
                    String::new(),
                    Control::Link("↑"),
                    cx,
                ));
            for (i, (path, is_dir)) in p.entries.iter().enumerate() {
                let name = path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                rows = rows.child(self.option(
                    i + 2,
                    name,
                    String::new(),
                    Control::Link(if *is_dir { "Abrir" } else { "Elegir" }),
                    cx,
                ));
            }
        } else {
            for (idx, row) in self.rows().into_iter().enumerate() {
                let (label, description, control) = self.describe(row);
                rows = rows.child(self.option(idx, label.into(), description, control, cx));
            }
        }
        v_flex()
            .flex_1()
            .min_h_0()
            .w_full()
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
                    .child(title.to_owned()),
            )
            .when(self.picker.is_none(), |panel| {
                panel.child(
                    div()
                        .px(px(18.))
                        .text_sm()
                        .text_color(muted)
                        .pb_3()
                        .child(description),
                )
            })
            .when(self.picker.is_none() && self.profile.is_none(), |panel| {
                panel.child(
                    h_flex()
                        .flex_wrap()
                        .gap_1()
                        .pb_3()
                        .children(Category::ALL.map(|category| {
                            let (glyph, label) = category.info();
                            Button::new(label)
                                .small()
                                .ghost()
                                .when(category == self.category, |b| b.primary())
                                .icon(Icon::new(glyph))
                                .label(label)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.show_category(category);
                                    cx.notify();
                                }))
                        })),
                )
            })
            .child(rows)
            .into_any_element()
    }

    fn describe(&self, row: Row) -> (&'static str, String, Control) {
        let s = self.values();
        use Control::*;
        match row {
            Row::Profile => (
                "Configuración",
                String::new(),
                Profile(self.profile.as_ref().is_some_and(|p| p.enabled)),
            ),
            Row::Bios => (
                "BIOS de PS2",
                self.settings.bios.as_ref().map_or_else(
                    || "Selecciona el archivo de tu consola.".into(),
                    |p| p.display().to_string(),
                ),
                Link("Elegir archivo"),
            ),
            Row::FastBoot => (
                "Arranque rápido",
                "Inicia el juego sin la animación de la BIOS.".into(),
                Switch(s.fast_boot),
            ),
            Row::AddFolder => (
                "Carpetas de juegos",
                "Busca imágenes ISO en la carpeta y sus subcarpetas.".into(),
                Link("Añadir carpeta"),
            ),
            Row::Remove(i) => (
                "Carpeta incluida",
                self.settings.game_dirs[i].display().to_string(),
                Link("Quitar de la lista"),
            ),
            Row::CardFolder => (
                "Carpeta de guardado",
                self.settings
                    .card_path()
                    .map_or_else(|| "Sin carpeta".into(), |p| p.display().to_string()),
                Link("Cambiar carpeta"),
            ),
            Row::CreateCard => {
                if self.settings.card_path().is_some_and(|p| p.is_file()) {
                    (
                        "Ranura 1 · Mcd001.ps2",
                        "El juego leerá y guardará las partidas en esta tarjeta.".into(),
                        Link("Comprobar"),
                    )
                } else {
                    (
                        "Ranura 1 · 8 MB",
                        "Se creará al iniciar el juego. La consola puede pedirte formatearla."
                            .into(),
                        Link("Crear tarjeta"),
                    )
                }
            }
            Row::ResetCard => (
                "Ruta predeterminada",
                "Vuelve a la carpeta original sin mover ni borrar partidas.".into(),
                Link("Restablecer"),
            ),
            Row::Gpu => (
                "Procesador gráfico",
                "Preferencia de GPU para Vulkan.".into(),
                Choice(s.gpu.label().into()),
            ),
            Row::Scale => (
                "Resolución interna",
                "Aumenta el detalle 3D y el uso de la GPU.".into(),
                Choice(if s.scale == 1 {
                    "Nativa".into()
                } else {
                    format!("{}×", s.scale)
                }),
            ),
            Row::AspectRatio => (
                "Relación de aspecto",
                match s.aspect_ratio {
                    ps2_gs::AspectRatio::Standard => {
                        "Conserva las proporciones de un televisor clásico."
                    }
                    ps2_gs::AspectRatio::Widescreen => {
                        "Amplía la vista en juegos compatibles. Los demás conservan 4:3."
                    }
                    ps2_gs::AspectRatio::NativeWidescreen => {
                        "Activa también la opción panorámica en el menú del juego."
                    }
                }
                .into(),
                Choice(s.aspect_ratio.label().into()),
            ),
            Row::Fsr => (
                "Reescalado AMD FSR",
                match s.fsr {
                    ps2_gs::FsrMode::Off => "Conserva la resolución interna sin aplicar FSR.",
                    ps2_gs::FsrMode::Spatial => {
                        "Filtro espacial con nitidez. Amplía la imagen hasta 1,5×."
                    }
                    _ if ps2_gs::FsrMode::runtime_path().is_none() => {
                        "Falta FidelityFX para Vulkan. Se usará el filtro espacial."
                    }
                    ps2_gs::FsrMode::Fsr4 if !cfg!(windows) => {
                        "En Linux se usará FSR 3.1. FSR 4 requiere Windows y Radeon compatible."
                    }
                    ps2_gs::FsrMode::Fsr4 => {
                        "Usa FSR 4 en Radeon compatibles. Si no está disponible, intenta FSR 3.1."
                    }
                    _ => "Combina fotogramas para ampliar la imagen hasta 1,5×.",
                }
                .into(),
                Choice(s.fsr.label().into()),
            ),
            Row::Sharpness => (
                "Nitidez de FSR",
                "Realza los bordes después del reescalado.".into(),
                Choice(format!("{} %", s.fsr_sharpness)),
            ),
            Row::Smooth => (
                "Filtrado de texturas",
                "Suaviza las texturas de las superficies 3D.".into(),
                Switch(s.smooth_3d_textures),
            ),
            Row::Pacing => (
                "Velocidad de emulación",
                "Sin límite también acelera el juego y el audio.".into(),
                Choice(
                    match s.pacing {
                        PacingMode::HardwareNative => "Nativa",
                        PacingMode::Display60Hz => "60 Hz",
                        PacingMode::Uncapped => "Sin límite",
                    }
                    .into(),
                ),
            ),
            Row::Fullscreen => (
                "Pantalla completa",
                "Amplía la ventana al iniciar un juego.".into(),
                Switch(s.fullscreen),
            ),
            Row::Deadzone => (
                "Zona muerta",
                "Ignora pequeños movimientos de los sticks del mando.".into(),
                Choice(format!("{} %", s.pad.deadzone)),
            ),
            Row::SwapCross => (
                "Intercambiar cruz y círculo",
                "Botones A y B del mando o teclas K y L.".into(),
                Switch(s.pad.swap_cross),
            ),
            Row::SwapSquare => (
                "Intercambiar cuadrado y triángulo",
                "Botones X e Y del mando o teclas J e I.".into(),
                Switch(s.pad.swap_square),
            ),
            Row::InvertY => (
                "Invertir eje vertical",
                "Invierte ambos sticks y las teclas W y S.".into(),
                Switch(s.pad.invert_y),
            ),
            Row::SecondPad => (
                "Segundo mando",
                "Jugador 2 con otro mando o teclado. TFGH para mover, B para aceptar, Y para Start.".into(),
                Switch(s.pad.second),
            ),
            Row::Audio => (
                "Sonido del juego",
                "Salida estéreo a 48 kHz.".into(),
                Switch(s.audio),
            ),
            Row::Volume => (
                "Volumen",
                "Ajusta los dos canales del emulador en pasos del 5 %.".into(),
                Choice(format!("{} %", s.volume)),
            ),
        }
    }

    fn option(
        &self,
        idx: usize,
        label: String,
        description: String,
        control: Control,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let selected = self.settings_row == idx;
        let theme = cx.theme();
        let (primary, secondary, muted) = (theme.primary, theme.secondary, theme.muted_foreground);
        let row = h_flex()
            .id(("setting-row", idx))
            .w_full()
            .flex_shrink_0()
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
            .on_click(cx.listener(move |this, _, _, cx| this.activate(idx, true, cx)))
            .gap_4()
            .items_center()
            .text_size(px(14.))
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .child(div().truncate().text_ellipsis_start().child(label))
                    .when(!description.is_empty(), |s| {
                        s.child(
                            div()
                                .text_color(muted)
                                .text_size(px(13.))
                                .when(description.starts_with('/'), |d| {
                                    d.truncate().text_ellipsis_start()
                                })
                                .child(description),
                        )
                    }),
            );
        let value = h_flex().gap_1().text_color(muted).flex_shrink_0();
        let value = match control {
            Control::Profile(enabled) => {
                value.children(["Global", "Personalizada"].into_iter().enumerate().map(
                    |(i, name)| {
                        let active = enabled == (i == 1);
                        Button::new(("profile-mode", i))
                            .small()
                            .ghost()
                            .when(active, |b| b.primary())
                            .label(name)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                if !active {
                                    this.activate(idx, true, cx);
                                }
                            }))
                    },
                ))
            }
            Control::Switch(on) => value.child(if on { "Sí" } else { "No" }),
            Control::Link(action) => value.child(action),
            Control::Choice(text) => {
                let step = |forward: bool, cx: &mut Context<Self>| {
                    Button::new((if forward { "increment" } else { "decrement" }, idx))
                        .small()
                        .ghost()
                        .icon(Icon::new(if forward {
                            LucideIcon::ChevronRight
                        } else {
                            LucideIcon::ChevronLeft
                        }))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.activate(idx, forward, cx);
                        }))
                };
                value
                    .child(step(false, cx))
                    .child(div().min_w(px(94.)).text_center().child(text))
                    .child(step(true, cx))
            }
        };
        row.child(value).into_any_element()
    }
}

enum Control {
    Profile(bool),
    Link(&'static str),
    Switch(bool),
    Choice(String),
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
            Page::Settings if self.picker.is_some() => {
                "Enter · Aceptar       Retroceso · Subir       Esc · Cancelar"
            }
            Page::Settings if self.profile.is_some() => {
                "Enter · Cambiar       − / + · Ajustar       Esc · Volver"
            }
            Page::Settings => {
                "Enter · Cambiar       ← → · Sección       − / + · Ajustar       Esc · Volver"
            }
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
                                    .on_click(cx.listener(|this, _, _, cx| this.open_profile(cx))),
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
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.show_category(Category::General);
                                        cx.notify();
                                    })),
                            )
                            .when(page == Page::Settings, |bar| {
                                bar.child(
                                    Button::new("btn-back")
                                        .small()
                                        .ghost()
                                        .icon(Icon::new(LucideIcon::ArrowLeft))
                                        .label("Volver")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.show_library();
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
