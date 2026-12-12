//! Global and per-game frontend settings persisted as a tiny `key=value` file.
//!
//! Location: `$XDG_CONFIG_HOME/ps2-studio/settings.ini` (falls back to
//! `~/.config`). Unknown keys are ignored so older builds can read newer files.

use std::path::PathBuf;

use ps2_gs::GpuPreference;

use crate::emu_thread::PacingMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuChoice {
    Auto,
    Integrated,
    Discrete,
}

impl GpuChoice {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Automática",
            Self::Integrated => "Integrada (iGPU)",
            Self::Discrete => "Dedicada (dGPU)",
        }
    }

    const fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Integrated => "igpu",
            Self::Discrete => "dgpu",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Auto => Self::Integrated,
            Self::Integrated => Self::Discrete,
            Self::Discrete => Self::Auto,
        }
    }

    pub fn preference(self) -> GpuPreference {
        match self {
            Self::Auto => GpuPreference::Auto,
            Self::Integrated => GpuPreference::Integrated,
            Self::Discrete => GpuPreference::Discrete,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Settings {
    pub bios: Option<PathBuf>,
    pub game_dirs: Vec<PathBuf>,
    pub defaults: GameSettings,
}

#[derive(Debug, Clone, Copy)]
pub struct GameSettings {
    pub gpu: GpuChoice,
    /// Internal resolution multiplier, 1..=4.
    pub scale: u32,
    pub smooth_3d_textures: bool,
    pub pacing: PacingMode,
    pub audio: bool,
    pub fast_boot: bool,
}

impl Default for GameSettings {
    fn default() -> Self {
        Self {
            gpu: GpuChoice::Auto,
            scale: 3,
            smooth_3d_textures: true,
            pacing: PacingMode::HardwareNative,
            audio: true,
            fast_boot: true,
        }
    }
}

pub fn config_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .map(|p| p.join("ps2-studio"))
}

pub fn cache_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .map(|p| p.join("ps2-studio"))
}

/// Saves and Memory Cards: `$XDG_DATA_HOME/ps2-studio` (falls back to `~/.local/share`).
pub fn data_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .map(|p| p.join("ps2-studio"))
}

fn settings_path() -> Option<PathBuf> {
    config_dir().map(|d| d.join("settings.ini"))
}

fn parse_bool(v: &str) -> Option<bool> {
    match v {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

const fn pacing_key(p: PacingMode) -> &'static str {
    match p {
        PacingMode::HardwareNative => "native",
        PacingMode::Display60Hz => "display60",
        PacingMode::Uncapped => "max",
    }
}

impl Settings {
    pub fn load() -> Self {
        let mut s = Self::default();
        let Some(text) = settings_path().and_then(|p| std::fs::read_to_string(p).ok()) else {
            return s;
        };
        s.parse(&text, true);
        s
    }

    fn parse(&mut self, text: &str, global: bool) {
        let s = &mut self.defaults;
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let v = v.trim();
            match k.trim() {
                "bios" if global && !v.is_empty() => self.bios = Some(PathBuf::from(v)),
                "game_dir" if global && !v.is_empty() => self.game_dirs.push(PathBuf::from(v)),
                "gpu" => {
                    s.gpu = match v {
                        "igpu" => GpuChoice::Integrated,
                        "dgpu" => GpuChoice::Discrete,
                        _ => GpuChoice::Auto,
                    }
                }
                "scale" => {
                    if let Ok(n) = v.parse::<u32>() {
                        s.scale = n.clamp(1, 4);
                    }
                }
                "pacing" => {
                    s.pacing = match v {
                        "display60" => PacingMode::Display60Hz,
                        "max" => PacingMode::Uncapped,
                        _ => PacingMode::HardwareNative,
                    }
                }
                "smooth_3d_textures" => {
                    s.smooth_3d_textures = parse_bool(v).unwrap_or(s.smooth_3d_textures);
                }
                "audio" => s.audio = parse_bool(v).unwrap_or(s.audio),
                "fast_boot" => s.fast_boot = parse_bool(v).unwrap_or(s.fast_boot),
                _ => {}
            }
        }
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = settings_path()
            .ok_or_else(|| std::io::Error::other("no HOME/XDG_CONFIG_HOME for settings"))?;
        let mut out = String::from("# PS2 Studio settings\n");
        if let Some(b) = &self.bios {
            out += &format!("bios={}\n", b.display());
        }
        for d in &self.game_dirs {
            out += &format!("game_dir={}\n", d.display());
        }
        self.defaults.write(path, out)
    }
}

#[derive(Clone)]
pub struct GameProfile {
    pub title: String,
    pub enabled: bool,
    pub values: GameSettings,
    path: PathBuf,
}

impl GameProfile {
    pub fn load(game: &crate::library::GameEntry, defaults: GameSettings) -> std::io::Result<Self> {
        let dir =
            config_dir().ok_or_else(|| std::io::Error::other("Sin directorio de configuración"))?;
        let key = match &game.serial {
            Some(serial)
                if serial
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-') =>
            {
                serial.clone()
            }
            _ => {
                // Stable FNV-1a for homebrew images without a disc serial.
                let hash = game
                    .path
                    .as_os_str()
                    .as_encoded_bytes()
                    .iter()
                    .fold(0xcbf29ce484222325_u64, |h, b| {
                        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
                    });
                format!("iso-{hash:016x}")
            }
        };
        let path = dir.join("games").join(format!("{key}.ini"));
        let mut settings = Settings {
            defaults,
            ..Settings::default()
        };
        let mut enabled = false;
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                enabled = text.lines().any(|line| line.trim() == "enabled=true");
                settings.parse(&text, false);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        Ok(Self {
            title: game.title.clone(),
            values: settings.defaults,
            enabled,
            path,
        })
    }

    pub fn save(&self) -> std::io::Result<()> {
        self.values
            .write(self.path.clone(), format!("enabled={}\n", self.enabled))
    }
}

impl GameSettings {
    fn write(&self, path: PathBuf, mut out: String) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        out += &format!("gpu={}\n", self.gpu.key());
        out += &format!("scale={}\n", self.scale);
        out += &format!("smooth_3d_textures={}\n", self.smooth_3d_textures);
        out += &format!("pacing={}\n", pacing_key(self.pacing));
        out += &format!("audio={}\n", self.audio);
        out += &format!("fast_boot={}\n", self.fast_boot);
        // Write-then-rename so a crash never leaves a half-written file.
        let tmp = path.with_extension("ini.tmp");
        std::fs::write(&tmp, out)?;
        std::fs::rename(tmp, path)
    }
}
