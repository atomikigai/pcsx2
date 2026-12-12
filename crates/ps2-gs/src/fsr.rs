//! Requested FSR version. Only the renderer knows which provider actually ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FsrMode {
    #[default]
    Off,
    Spatial,
    Fsr2,
    Fsr3,
    Fsr4,
}

impl FsrMode {
    pub const MODES: [Self; 5] = [Self::Off, Self::Spatial, Self::Fsr2, Self::Fsr3, Self::Fsr4];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Desactivado",
            Self::Spatial => "FSR 1",
            Self::Fsr2 => "FSR 2",
            Self::Fsr3 => "FSR 3.1",
            Self::Fsr4 => "FSR 4",
        }
    }

    pub const fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
    pub const fn temporal(self) -> bool {
        matches!(self, Self::Fsr2 | Self::Fsr3 | Self::Fsr4)
    }

    pub fn cycle(self, forward: bool) -> Self {
        let n = Self::MODES.len();
        Self::MODES[(self as usize + if forward { 1 } else { n - 1 }) % n]
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" | "0" => Some(Self::Off),
            "1" => Some(Self::Spatial),
            "2" => Some(Self::Fsr2),
            "3" | "3.1" => Some(Self::Fsr3),
            "4" => Some(Self::Fsr4),
            _ => None,
        }
    }

    pub fn runtime_path() -> Option<std::path::PathBuf> {
        let name = if cfg!(windows) {
            "amd_fidelityfx_loader_vk.dll"
        } else {
            "libamd_fidelityfx_vk.so"
        };
        let dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
        let path = dir.join(name);
        (path.is_file() && (!cfg!(windows) || dir.join("amd_fidelityfx_upscaler_vk.dll").is_file()))
            .then_some(path)
    }
}
