//! Session controls. Profiles remain unchanged when a player experiments in a race.
use super::*;
use ps2_gs::AspectRatio;

const ROW: f32 = 40.;

#[derive(Default)]
pub(super) struct LiveBar {
    pub open: bool,
    viewport: (u32, u32),
    resize: Option<Task<()>>,
}

impl LiveBar {
    pub fn height(&self) -> f32 {
        if self.open { 2. * ROW } else { ROW }
    }

    pub fn fit(
        &mut self,
        emu: &EmuHandle,
        w: f32,
        h: f32,
        scale: f32,
        cx: &mut Context<Ps2Studio>,
    ) {
        let size = ((w * scale).round() as u32, (h * scale).round() as u32);
        if size == self.viewport || size.0 < 256 || size.1 < 144 {
            return;
        }
        let first = self.viewport == (0, 0);
        self.viewport = size;
        let cmd = EmuCommand::SetViewport(size.0, size.1);
        if first {
            emu.send(cmd);
        } else {
            // Drop the previous timer while dragging a window edge. A resize
            // can require a new Vulkan target and a pipeline drain.
            self.resize = Some(cx.spawn(async move |this, cx| {
                smol::Timer::after(Duration::from_millis(160)).await;
                let _ = this.update(cx, |studio, _| studio.emu.send(cmd));
            }));
        }
    }
}

impl Ps2Studio {
    pub(super) fn live_bar(&self, cx: &mut Context<Self>) -> AnyElement {
        let state = &self.state;
        let cfg = state.upscale_cfg;
        let muted = cx.theme().muted_foreground;
        let button = |id, label: SharedString, hint: &'static str, cmd: fn() -> EmuCommand| {
            Button::new(id)
                .small()
                .ghost()
                .label(label)
                .tooltip(hint)
                .on_click(cx.listener(move |studio, _, window, cx| {
                    studio.emu.send(cmd());
                    window.focus(&studio.focus_handle, cx);
                }))
        };
        let separator = || div().h(px(16.)).w(px(1.)).mx_1().bg(cx.theme().border);
        let fps = if state.running {
            format!("{:.1} FPS", state.measured_fps)
        } else {
            "En pausa".into()
        };
        let row = || {
            h_flex()
                .h(px(ROW))
                .w_full()
                .px_3()
                .gap_1()
                .items_center()
                .border_t_1()
                .border_color(cx.theme().border)
        };
        let controls = row()
            .child(
                Button::new("live-pause")
                    .small()
                    .ghost()
                    .icon(Icon::new(if state.running {
                        LucideIcon::Pause
                    } else {
                        LucideIcon::Play
                    }))
                    .tooltip(if state.running { "Pausar" } else { "Continuar" })
                    .on_click(cx.listener(|studio, _, window, cx| {
                        studio
                            .emu
                            .send(EmuCommand::SetRunning(!studio.state.running));
                        window.focus(&studio.focus_handle, cx);
                    })),
            )
            .child(
                div()
                    .w(px(74.))
                    .text_xs()
                    .font_semibold()
                    .text_color(if state.running {
                        rgb(0x34D399)
                    } else {
                        rgb(0xF59E0B)
                    })
                    .child(fps),
            )
            .child(separator())
            .child(button(
                "live-scale",
                format!("Escala {}×", cfg.internal_scale).into(),
                "Resolución interna de 1× a 4×",
                || EmuCommand::CycleInternalScale,
            ))
            .child(button(
                "live-fsr",
                if cfg.fsr.enabled() {
                    cfg.fsr.label()
                } else {
                    "Sin FSR"
                }
                .into(),
                "Cambiar el reescalado solicitado",
                || EmuCommand::ToggleFsr,
            ))
            .child(button(
                "live-filter",
                if cfg.smooth_3d_textures {
                    "Texturas suaves"
                } else {
                    "Texturas PS2"
                }
                .into(),
                "Alternar el suavizado de texturas 3D ampliadas",
                || EmuCommand::ToggleTextureFilter,
            ))
            .child(div().flex_1())
            .child(button("live-down", "−".into(), "Bajar volumen", || {
                EmuCommand::AdjustVolume(-10)
            }))
            .child(
                button(
                    "live-audio",
                    if state.audio_muted {
                        "Silencio".into()
                    } else {
                        format!("{} %", state.volume).into()
                    },
                    "Silenciar o activar el audio",
                    || EmuCommand::ToggleAudio,
                )
                .icon(Icon::new(LucideIcon::Volume2))
                .w(px(98.)),
            )
            .child(button("live-up", "+".into(), "Subir volumen", || {
                EmuCommand::AdjustVolume(10)
            }))
            .child(separator())
            .child(
                Button::new("live-settings")
                    .small()
                    .ghost()
                    .icon(Icon::new(LucideIcon::SlidersHorizontal))
                    .label(if self.live.open {
                        "Cerrar · F2"
                    } else {
                        "Ajustes · F2"
                    })
                    .w(px(128.))
                    .tooltip("Ajustes de esta sesión")
                    .on_click(cx.listener(|studio, _, window, cx| {
                        studio.live.open = !studio.live.open;
                        window.focus(&studio.focus_handle, cx);
                        cx.notify();
                    })),
            );
        let mut bar = v_flex()
            .w_full()
            .flex_shrink_0()
            .h(px(self.live.height()))
            .bg(cx.theme().title_bar);
        if self.live.open {
            let aspect = cfg.aspect_ratio.unwrap_or_default();
            let deinterlace = state.telemetry.deinterlace_mode;
            let extra = row()
                .children(
                    [
                        AspectRatio::Standard,
                        AspectRatio::Widescreen,
                        AspectRatio::NativeWidescreen,
                    ]
                    .into_iter()
                    .map(|ratio| {
                        let item = Button::new(ratio.label()).small().label(ratio.label());
                        let item = if ratio == aspect {
                            item.primary()
                        } else {
                            item.ghost()
                        };
                        item.tooltip(match ratio {
                            AspectRatio::Standard => "Formato clásico",
                            AspectRatio::Widescreen => "Usar el perfil panorámico si existe",
                            AspectRatio::NativeWidescreen => {
                                "Solo para juegos configurados en panorámico"
                            }
                        })
                        .on_click(cx.listener(
                            move |studio, _, window, cx| {
                                studio.emu.send(EmuCommand::SetAspect(ratio));
                                window.focus(&studio.focus_handle, cx);
                            },
                        ))
                    }),
                )
                .child(separator())
                .child(button(
                    "live-pace",
                    match state.pacing_mode {
                        PacingMode::HardwareNative => "Ritmo PS2",
                        PacingMode::Display60Hz => "Pantalla 60 Hz",
                        PacingMode::Uncapped => "Sin límite",
                    }
                    .into(),
                    "Cambiar la sincronización",
                    || EmuCommand::CyclePacing,
                ))
                .child(
                    Button::new("live-fields")
                        .small()
                        .ghost()
                        .label(format!("Campos · {}", deinterlace.label()))
                        .tooltip("Desentrelazado de vídeo")
                        .on_click(cx.listener(move |studio, _, window, cx| {
                            studio
                                .emu
                                .send(EmuCommand::SetDeinterlace(match deinterlace {
                                    DeinterlaceMode::Auto => DeinterlaceMode::Off,
                                    DeinterlaceMode::Off => DeinterlaceMode::Bob,
                                    DeinterlaceMode::Bob => DeinterlaceMode::Auto,
                                }));
                            window.focus(&studio.focus_handle, cx);
                        })),
                )
                .when(cfg.fsr.enabled(), |row| {
                    row.child(button(
                        "live-sharpness",
                        format!("Nitidez {:.0} %", cfg.fsr_sharpness * 100.).into(),
                        "Nitidez FSR",
                        || EmuCommand::CycleSharpness,
                    ))
                })
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_xs()
                        .text_color(muted)
                        .child(if state.aspect_fallback {
                            "Sin perfil 16:9 · Se mantiene 4:3"
                        } else {
                            "Solo esta sesión"
                        }),
                )
                .child(
                    Button::new("live-hud")
                        .small()
                        .ghost()
                        .label("HUD · F3")
                        .tooltip("Mostrar u ocultar el rendimiento")
                        .on_click(cx.listener(|studio, _, window, cx| {
                            studio.show_perf_hud = !studio.show_perf_hud;
                            studio.sync_inspect_request();
                            window.focus(&studio.focus_handle, cx);
                            cx.notify();
                        })),
                );
            bar = bar.child(extra);
        }
        bar.child(controls).into_any_element()
    }
}
