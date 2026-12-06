//! Game library data: ISO discovery, serial/title lookup and cover cache.
//!
//! - Serial comes from the disc's `SYSTEM.CNF` (`BOOT2 = cdrom0:\SLUS_212.67;1`).
//! - Title and region come from PCSX2's `GameIndex.yaml` (shipped in `bin/resources`).
//! - Covers are cached in `~/.cache/ps2-studio/covers/<SERIAL>.jpg`; a user may drop
//!   their own image there. Missing ones are downloaded by serial from the public
//!   `xlenore/ps2-covers` repository through `curl` (no HTTP stack in the binary).

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

use ps2_core::Iso9660Disc;

use crate::settings::cache_dir;

const COVER_URL: &str = "https://raw.githubusercontent.com/xlenore/ps2-covers/main/covers/default";
/// Do not retry a cover that was not found upstream for this long.
const MISSING_RETRY: Duration = Duration::from_secs(7 * 24 * 3600);
const SCAN_DEPTH: usize = 4;

#[derive(Debug, Clone)]
pub struct GameEntry {
    pub path: PathBuf,
    pub serial: Option<String>,
    pub title: String,
    pub region: String,
    pub cover: Option<PathBuf>,
}

fn collect_isos(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            if depth > 0 {
                collect_isos(&path, depth - 1, out);
            }
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("iso"))
        {
            out.push(path);
        }
    }
}

/// `cdrom0:\SLUS_212.67;1` -> `SLUS-21267`.
fn serial_from_boot2(boot2: &str) -> Option<String> {
    let file = boot2.rsplit(['\\', '/', ':']).next()?;
    let file = file.split(';').next()?.trim();
    let (prefix, rest) = file.split_once('_')?;
    let digits: String = rest.chars().filter(|c| *c != '.').collect();
    if prefix.len() != 4 || digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(format!("{}-{digits}", prefix.to_ascii_uppercase()))
}

fn region_from_serial(serial: &str) -> &'static str {
    match serial.get(..4) {
        Some("SLUS" | "SCUS") => "NTSC-U",
        Some("SLES" | "SCES" | "SCED") => "PAL",
        Some("SLPS" | "SLPM" | "SCPS" | "SCAJ" | "SLAJ") => "NTSC-J",
        Some("SLKA" | "SCKA") => "NTSC-K",
        _ => "",
    }
}

fn game_index_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(p) = std::env::var_os("PS2_STUDIO_GAMEINDEX") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("resources/GameIndex.yaml"));
        candidates.push(dir.join("../resources/GameIndex.yaml"));
    }
    // Development builds run from the repository checkout.
    candidates
        .push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bin/resources/GameIndex.yaml"));
    candidates.into_iter().find(|p| p.is_file())
}

/// Single streaming pass over `GameIndex.yaml` that keeps only the requested serials.
fn lookup_game_index(serials: &[&str]) -> HashMap<String, (String, String)> {
    let mut found = HashMap::new();
    if serials.is_empty() {
        return found;
    }
    let Some(file) = game_index_path().and_then(|p| std::fs::File::open(p).ok()) else {
        return found;
    };
    let unquote = |v: &str| v.trim().trim_matches('"').replace("\\\"", "\"");
    let mut current: Option<String> = None;
    let mut name = String::new();
    let mut region = String::new();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        if !line.starts_with(' ') && !line.starts_with('#') && line.ends_with(':') {
            if let Some(serial) = current.take() {
                found.insert(
                    serial,
                    (std::mem::take(&mut name), std::mem::take(&mut region)),
                );
                if found.len() == serials.len() {
                    return found;
                }
            }
            let key = &line[..line.len() - 1];
            if serials.contains(&key) {
                current = Some(key.to_string());
            }
        } else if current.is_some() {
            if let Some(v) = line.strip_prefix("  name: ") {
                name = unquote(v);
            } else if let Some(v) = line.strip_prefix("  region: ") {
                region = unquote(v);
            }
        }
    }
    if let Some(serial) = current {
        found.insert(serial, (name, region));
    }
    found
}

fn covers_dir() -> Option<PathBuf> {
    cache_dir().map(|d| d.join("covers"))
}

fn cached_cover(serial: &str) -> Option<PathBuf> {
    let dir = covers_dir()?;
    ["jpg", "png"]
        .into_iter()
        .map(|ext| dir.join(format!("{serial}.{ext}")))
        .find(|p| p.is_file())
}

/// Scans `dirs` for `.iso` images and resolves serial, title, region and any
/// already cached cover. Blocking; run it off the UI thread.
pub fn scan(dirs: &[PathBuf]) -> Vec<GameEntry> {
    let mut isos = Vec::new();
    for dir in dirs {
        collect_isos(dir, SCAN_DEPTH, &mut isos);
    }
    isos.sort();
    isos.dedup();

    let serials: Vec<Option<String>> = isos
        .iter()
        .map(|p| {
            Iso9660Disc::parse_file(p)
                .ok()
                .and_then(|d| d.system_cnf)
                .and_then(|cnf| serial_from_boot2(&cnf.boot2_path))
        })
        .collect();
    let wanted: Vec<&str> = serials.iter().flatten().map(String::as_str).collect();
    let index = lookup_game_index(&wanted);

    let mut games: Vec<GameEntry> = isos
        .into_iter()
        .zip(serials)
        .map(|(path, serial)| {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .to_string();
            let (title, region) = serial
                .as_deref()
                .and_then(|s| index.get(s).cloned())
                .unwrap_or_default();
            let region = if region.is_empty() {
                serial
                    .as_deref()
                    .map(region_from_serial)
                    .unwrap_or_default()
                    .to_string()
            } else {
                region
            };
            GameEntry {
                cover: serial.as_deref().and_then(cached_cover),
                title: if title.is_empty() { stem } else { title },
                region,
                serial,
                path,
            }
        })
        .collect();
    games.sort_by_key(|g| g.title.to_lowercase());
    games
}

/// Downloads the cover for `serial` into the cache. Blocking.
pub fn fetch_cover(serial: &str) -> Option<PathBuf> {
    if let Some(p) = cached_cover(serial) {
        return Some(p);
    }
    let dir = covers_dir()?;
    let marker = dir.join(format!("{serial}.missing"));
    let recently_missing = std::fs::metadata(&marker)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .is_some_and(|age| age < MISSING_RETRY);
    if recently_missing
        || !serial
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-')
    {
        return None;
    }
    std::fs::create_dir_all(&dir).ok()?;
    let dest = dir.join(format!("{serial}.jpg"));
    let tmp = dir.join(format!("{serial}.jpg.part"));
    let status = Command::new("curl")
        .args(["-fsSL", "--max-time", "20", "-o"])
        .arg(&tmp)
        .arg(format!("{COVER_URL}/{serial}.jpg"))
        .status();
    match status {
        Ok(s) if s.success() => {
            std::fs::rename(&tmp, &dest).ok()?;
            Some(dest)
        }
        Ok(s) => {
            let _ = std::fs::remove_file(&tmp);
            // curl exit 22 = HTTP error (404): the cover does not exist upstream.
            if s.code() == Some(22) {
                let _ = std::fs::write(&marker, b"");
            }
            None
        }
        Err(_) => None,
    }
}
