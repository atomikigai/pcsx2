use std::borrow::Cow;

use gpui_kit::{AssetSource, Result, SharedString};
use gpui_kit_assets::{Assets, icon_assets};

// GPUI supplies the default component icons. These are the additional Studio icons.
icon_assets!(
    ExtraIcons,
    [
        StepForward,
        SkipForward,
        RotateCcw,
        Layers,
        FileCode,
        Save,
        Maximize,
        Library,
        Monitor,
        Volume2,
        HardDrive,
        Gamepad2,
        FolderPlus,
        Disc3,
        Bug,
        SlidersHorizontal
    ]
);

pub(crate) struct StudioAssets;

impl AssetSource for StudioAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        match ExtraIcons.load(path)? {
            Some(icon) => Ok(Some(icon)),
            None => Assets.load(path),
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut icons = Assets.list(path)?;
        icons.extend(ExtraIcons.list(path)?);
        icons.sort_unstable();
        icons.dedup();
        Ok(icons)
    }
}
