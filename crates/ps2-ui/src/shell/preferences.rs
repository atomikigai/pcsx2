use super::*;
use gpui_kit_assets::IconName as Glyph;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Category {
    General,
    Cards,
    Graphics,
    Controllers,
    Audio,
}

impl Category {
    pub(super) const ALL: [Self; 5] = [
        Self::General,
        Self::Cards,
        Self::Graphics,
        Self::Controllers,
        Self::Audio,
    ];

    pub(super) fn info(self) -> (Glyph, &'static str) {
        match self {
            Self::General => (Glyph::SlidersHorizontal, "General"),
            Self::Cards => (Glyph::HardDrive, "Tarjetas de memoria"),
            Self::Graphics => (Glyph::Monitor, "Gráficos"),
            Self::Controllers => (Glyph::Gamepad2, "Mandos"),
            Self::Audio => (Glyph::Volume2, "Sonido"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Row {
    Profile,
    Bios,
    AddFolder,
    FastBoot,
    Remove(usize),
    CardFolder,
    CreateCard,
    ResetCard,
    Gpu,
    Scale,
    AspectRatio,
    Fsr,
    Sharpness,
    Smooth,
    Pacing,
    Fullscreen,
    Deadzone,
    SwapCross,
    SwapSquare,
    InvertY,
    SecondPad,
    Audio,
    Volume,
}

pub(super) struct Picker {
    pub(super) purpose: Row,
    pub(super) dir: PathBuf,
    pub(super) entries: Vec<(PathBuf, bool)>,
}

impl Shell {
    pub(super) fn rows(&self) -> Vec<Row> {
        use Row::*;
        if let Some(profile) = &self.profile {
            let mut rows = vec![Profile];
            if profile.enabled {
                rows.extend(self.graphics_rows());
                rows.extend([
                    FastBoot, Audio, Volume, Deadzone, SwapCross, SwapSquare, InvertY, SecondPad,
                ]);
            }
            return rows;
        }
        match self.category {
            Category::General => {
                let mut rows = vec![Bios, FastBoot, AddFolder];
                rows.extend((0..self.settings.game_dirs.len()).map(Remove));
                rows
            }
            Category::Cards => vec![CardFolder, CreateCard, ResetCard],
            Category::Graphics => self.graphics_rows(),
            Category::Controllers => vec![Deadzone, SwapCross, SwapSquare, InvertY, SecondPad],
            Category::Audio => vec![Audio, Volume],
        }
    }

    fn graphics_rows(&self) -> Vec<Row> {
        use Row::*;
        let mut rows = vec![Gpu, Scale, AspectRatio, Fsr];
        if self.values().fsr.enabled() {
            rows.push(Sharpness);
        }
        rows.extend([Smooth, Pacing, Fullscreen]);
        rows
    }

    pub(super) fn row_count(&self) -> usize {
        self.picker
            .as_ref()
            .map_or_else(|| self.rows().len(), |p| p.entries.len() + 2)
    }

    pub(super) fn open_picker(&mut self, purpose: Row) {
        let start = match purpose {
            Row::Bios => self
                .settings
                .bios
                .as_ref()
                .and_then(|p| p.parent().map(PathBuf::from))
                .or_else(|| self.settings.game_dirs.first().cloned()),
            Row::CardFolder => self
                .settings
                .card_path()
                .and_then(|p| p.parent().map(PathBuf::from)),
            _ => self.settings.game_dirs.first().cloned(),
        };
        let mut dir = start
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_default();
        while !dir.is_dir() && dir.pop() {}
        self.list_folder(purpose, dir);
    }

    fn list_folder(&mut self, purpose: Row, dir: PathBuf) {
        let listing = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) => {
                self.status = Some(format!("No se puede leer la carpeta · {e}"));
                return;
            }
        };
        let mut entries = Vec::new();
        for item in listing.flatten() {
            let path = item.path();
            let is_dir = path.is_dir();
            if is_dir || (purpose == Row::Bios && path.is_file()) {
                entries.push((path, is_dir));
            }
        }
        entries.sort_unstable_by(|(a, ad), (b, bd)| bd.cmp(ad).then_with(|| a.cmp(b)));
        self.reset_rows();
        self.picker = Some(Picker {
            purpose,
            dir,
            entries,
        });
    }

    fn choose(&mut self, idx: usize, cx: &mut Context<Self>) {
        let Some(picker) = &self.picker else { return };
        let purpose = picker.purpose;
        let path = match idx {
            0 if purpose == Row::Bios => return self.reset_rows(),
            0 => picker.dir.clone(),
            1 => {
                if let Some(parent) = picker.dir.parent() {
                    self.list_folder(purpose, parent.to_owned());
                }
                return;
            }
            _ => match picker.entries.get(idx - 2) {
                Some((dir, true)) => return self.list_folder(purpose, dir.clone()),
                Some((file, false)) => file.clone(),
                None => return,
            },
        };
        if !path
            .to_str()
            .is_some_and(|s| s == s.trim() && !s.contains(['\n', '\r']))
        {
            self.status =
                Some("La ruta no se puede guardar en el archivo de configuración.".into());
            return;
        }
        match purpose {
            Row::CardFolder => self.settings.card_dir = Some(path),
            Row::AddFolder => {
                if !self.settings.game_dirs.contains(&path) {
                    self.settings.game_dirs.push(path);
                    self.rescan(cx);
                }
            }
            Row::Bios => self.settings.bios = Some(path),
            _ => return,
        }
        self.reset_rows();
        self.save_settings();
    }

    pub(super) fn activate(&mut self, idx: usize, forward: bool, cx: &mut Context<Self>) {
        if self.picker.is_some() {
            self.choose(idx, cx);
            cx.notify();
            return;
        }
        let Some(&row) = self.rows().get(idx) else {
            return;
        };
        self.settings_row = idx;
        let s = self
            .profile
            .as_mut()
            .map_or(&mut self.settings.defaults, |p| &mut p.values);
        match row {
            Row::Profile => {
                if let Some(profile) = &mut self.profile {
                    profile.enabled = !profile.enabled;
                }
            }
            Row::Bios | Row::AddFolder | Row::CardFolder => {
                self.open_picker(row);
                cx.notify();
                return;
            }
            Row::CreateCard => {
                self.status = Some(match self.settings.prepare_card() {
                    Ok(_) => "Mcd001.ps2 está lista para la ranura 1.".into(),
                    Err(e) => format!("Tarjeta de memoria · {e}"),
                });
                cx.notify();
                return;
            }
            Row::ResetCard => self.settings.card_dir = None,
            Row::Gpu => {
                s.gpu = if forward {
                    s.gpu.next()
                } else {
                    s.gpu.next().next()
                }
            }
            Row::Scale => s.scale = (s.scale + if forward { 0 } else { 2 }) % 4 + 1,
            Row::AspectRatio => {
                use ps2_gs::AspectRatio::{NativeWidescreen, Standard, Widescreen};
                s.aspect_ratio = match (s.aspect_ratio, forward) {
                    (Standard, true) | (NativeWidescreen, false) => Widescreen,
                    (Widescreen, true) | (Standard, false) => NativeWidescreen,
                    (NativeWidescreen, true) | (Widescreen, false) => Standard,
                };
            }
            Row::Fsr => s.fsr = s.fsr.cycle(forward),
            Row::Sharpness => s.fsr_sharpness = step(s.fsr_sharpness, 5, 100, forward),
            Row::Smooth => s.smooth_3d_textures = !s.smooth_3d_textures,
            Row::Pacing => {
                s.pacing = if forward {
                    s.pacing.next()
                } else {
                    s.pacing.next().next()
                }
            }
            Row::Audio => s.audio = !s.audio,
            Row::Volume => s.volume = step(s.volume, 5, 100, forward),
            Row::Deadzone => s.pad.deadzone = step(s.pad.deadzone, 5, 40, forward),
            Row::SwapCross => s.pad.swap_cross = !s.pad.swap_cross,
            Row::SwapSquare => s.pad.swap_square = !s.pad.swap_square,
            Row::InvertY => s.pad.invert_y = !s.pad.invert_y,
            Row::SecondPad => s.pad.second = !s.pad.second,
            Row::Fullscreen => s.fullscreen = !s.fullscreen,
            Row::FastBoot => s.fast_boot = !s.fast_boot,
            Row::Remove(i) => {
                self.settings.game_dirs.remove(i);
                self.settings_row = idx.min(self.rows().len() - 1);
                self.rescan(cx);
            }
        }
        self.save_settings();
        cx.notify();
    }
}

fn step(n: u8, delta: u8, max: u8, forward: bool) -> u8 {
    if forward {
        n.saturating_add(delta).min(max)
    } else {
        n.saturating_sub(delta)
    }
}
