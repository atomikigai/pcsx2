//! Read per-present MangoHud CSVs recorded with log_interval=0.
//! Averages use elapsed time, so one long frame costs its full duration.

use std::{env, error::Error, fs, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let mut files = env::args_os().skip(1).peekable();
    if files.peek().is_none() {
        return Err("pass one or more per-frame MangoHud CSV files".into());
    }
    for path in files {
        let path = Path::new(&path);
        if path.to_string_lossy().ends_with("_summary.csv") {
            continue;
        }
        let data = fs::read_to_string(path)?;
        let mut lines = data.lines();
        let header = lines
            .find(|line| line.starts_with("fps,"))
            .ok_or("missing MangoHud header")?;
        let index = |key| {
            header
                .split(',')
                .position(|s| s == key)
                .ok_or("missing column")
        };
        let time = index("elapsed")?;
        let frame = index("frametime")?;
        let rss = index("process_rss").ok();
        let cpu = index("cpu_load").ok();
        let mut cpu_time = 0.0;
        let mut peak_mib = 0.0f64;
        let mut start = None;
        let mut end = 0u64;
        let mut intervals = Vec::new();
        for line in lines.filter(|line| !line.is_empty()) {
            let value = |i| line.split(',').nth(i).ok_or("short MangoHud row");
            let ns = value(time)?.parse::<u64>()?;
            let ms = value(frame)?.parse::<f64>()?;
            if let Some(column) = rss {
                peak_mib = peak_mib.max(value(column)?.parse::<f64>()? * 1024.0);
            }
            if start.is_some() {
                if ns <= end || !ms.is_finite() || ms <= 0.0 {
                    return Err(format!("invalid frame in {}", path.display()).into());
                }
                if let Some(column) = cpu {
                    // A busy interval has fewer presents. Give it its full
                    // weight when comparing runs on a shared machine.
                    let load = value(column)?.parse::<f64>()?;
                    if !load.is_finite() {
                        return Err(format!("invalid CPU sample in {}", path.display()).into());
                    }
                    cpu_time += load * (ns - end) as f64;
                }
                intervals.push(ms);
            } else {
                // The first interval began before the first elapsed timestamp.
                start = Some(ns);
            }
            end = ns;
        }
        if intervals.is_empty() {
            return Err(format!("insufficient frames in {}", path.display()).into());
        }
        intervals.sort_unstable_by(f64::total_cmp);
        let n = intervals.len();
        let nanos = (end - start.ok_or("empty CSV")?) as f64;
        let seconds = nanos / 1e9;
        let load = cpu
            .map(|_| format!("  system_cpu_pct={:.2}", cpu_time / nanos))
            .unwrap_or_default();
        let percentile = |p: usize| intervals[(n * p).div_ceil(100) - 1];
        let memory = if peak_mib > 0.0 {
            format!("  sampled_peak_rss_mib={peak_mib:.1}")
        } else {
            String::new()
        };
        println!(
            "{}  n={n}  duration={seconds:.3}s  present_fps={:.2}  p50_ms={:.2}  p95_ms={:.2}  p99_ms={:.2}{memory}{load}",
            path.display(),
            n as f64 / seconds,
            percentile(50),
            percentile(95),
            percentile(99),
        );
    }
    Ok(())
}
