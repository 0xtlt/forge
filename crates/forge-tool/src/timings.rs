//! `forge timings`: per-crate build timing log writer, analyzer, and terminal/JSON/HTML reporter.
//! Uses `FORGE_TIMINGS_LOG` (append-only TSV) and `__FORGE_TIMINGS_ID` (excluded from store keys).

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::util::truncate;

pub const ENV: &str = "FORGE_TIMINGS_LOG";
pub const ID_ENV: &str = "__FORGE_TIMINGS_ID";

fn log_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| std::env::var_os(ENV).filter(|v| !v.is_empty()).map(PathBuf::from)).as_deref()
}

pub fn enabled() -> bool {
    log_path().is_some()
}

pub fn invocation_id() -> String {
    std::process::id().to_string()
}

pub fn now_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64)
}

fn append_to(path: &Path, fields: &[&str]) {
    let line = fields.iter().map(|f| f.replace(['\t', '\n', '\r'], " ")).collect::<Vec<_>>().join("\t") + "\n";
    if let Ok(mut f) = std::fs::File::options().append(true).create(true).open(path) {
        let _ = f.write_all(line.as_bytes());
    }
}

#[derive(Default)]
struct UnitState {
    status: Option<&'static str>,
    backend: Option<&'static str>,
    detail: String,
}

static STATE: Mutex<UnitState> = Mutex::new(UnitState { status: None, backend: None, detail: String::new() });

pub fn note(kind: &str, detail: &str) {
    if enabled() {
        note_state(kind, detail);
    }
}

fn note_state(kind: &str, detail: &str) {
    let Ok(mut s) = STATE.lock() else { return };
    match kind {
        "hit" | "miss" => {
            s.status = Some(if kind == "hit" { "hit" } else { "miss" });
            if !detail.is_empty() {
                s.detail = detail.to_string();
            }
        }
        "llvm" | "fallback" | crate::wrapper::LLVM_RETRY => {
            s.backend = Some("llvm");
            s.detail = detail.to_string();
        }
        _ => {}
    }
}

pub fn note_backend(forge: bool) {
    if enabled() {
        note_backend_state(forge);
    }
}

fn note_backend_state(forge: bool) {
    if let Ok(mut s) = STATE.lock() {
        s.backend.get_or_insert(if forge { "forge" } else { "llvm" });
    }
}

pub fn record_unit(krate: &str, target: &str, types: &str, start: u64) {
    if let Some(path) = log_path() {
        record_unit_to(path, krate, target, types, start, &invocation_id());
    }
}

fn record_unit_to(path: &Path, krate: &str, target: &str, types: &str, start: u64, inv: &str) {
    let end = now_us();
    let (status, backend, detail) = STATE
        .lock()
        .map(|s| (s.status.unwrap_or("local"), s.backend.unwrap_or("llvm"), s.detail.clone()))
        .unwrap_or(("local", "llvm", String::new()));
    let backend = if status == "hit" { "store" } else { backend };
    append_to(path, &["unit", krate, target, types, &start.to_string(), &end.to_string(), status, backend, &detail, inv]);
}

#[cfg(unix)]
pub fn record_native(file: &str, start: u64, hit: bool) {
    if let Some(path) = log_path() {
        record_native_to(path, file, start, hit);
    }
}

#[cfg(any(unix, test))]
fn record_native_to(path: &Path, file: &str, start: u64, hit: bool) {
    append_to(path, &["native", file, &start.to_string(), &now_us().to_string(), if hit { "hit" } else { "miss" }]);
}

#[derive(Debug, Clone, PartialEq)]
pub struct Unit {
    pub name: String,
    pub target: String,
    pub types: String,
    pub start: u64,
    pub end: u64,
    pub status: String,
    pub backend: String,
    pub detail: String,
    pub inv: String,
    pub phases: Vec<(String, u64)>,
}

impl Unit {
    pub fn duration(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }
    pub fn phase(&self, name: &str) -> Option<u64> {
        self.phases.iter().find(|p| p.0 == name).map(|p| p.1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Native {
    pub name: String,
    pub start: u64,
    pub end: u64,
    pub hit: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Timeline {
    pub origin: u64,
    pub wall: u64,
    pub exit: Option<i32>,
    pub units: Vec<Unit>,
    pub natives: Vec<Native>,
}

pub fn parse_log(text: &str) -> Timeline {
    let num = |f: &[&str], i: usize| f.get(i).and_then(|s| s.parse::<u64>().ok());
    let inv = |f: &[&str], i: usize| f.get(i).map_or(String::new(), |s| (*s).to_string());
    let (mut units, mut natives, mut phases, mut work) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut build: Option<(u64, u64, Option<i32>)> = None;
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f.first().copied() {
            Some("unit") if f.len() >= 9 => {
                let (Some(start), Some(end)) = (num(&f, 4), num(&f, 5)) else { continue };
                units.push(Unit {
                    name: f[1].into(),
                    target: f[2].into(),
                    types: f[3].into(),
                    start,
                    end: end.max(start),
                    status: f[6].into(),
                    backend: f[7].into(),
                    detail: f[8].into(),
                    inv: inv(&f, 9),
                    phases: Vec::new(),
                });
            }
            Some("phase") if f.len() >= 5 => {
                if let (Some(s), Some(e)) = (num(&f, 3), num(&f, 4)) {
                    phases.push((f[1], f[2], s, e.max(s), inv(&f, 5)));
                }
            }
            Some("work") if f.len() >= 5 => {
                if let (Some(us), Some(at)) = (num(&f, 3), num(&f, 4)) {
                    work.push((f[1], f[2], us, at, inv(&f, 5)));
                }
            }
            Some("native") if f.len() >= 5 => {
                if let (Some(s), Some(e)) = (num(&f, 2), num(&f, 3)) {
                    natives.push(Native { name: f[1].into(), start: s, end: e.max(s), hit: f[4] == "hit" });
                }
            }
            Some("build") if f.len() >= 3 => {
                if let (Some(s), Some(e)) = (num(&f, 1), num(&f, 2)) {
                    build = Some((s, e.max(s), f.get(3).and_then(|c| c.parse().ok())));
                }
            }
            _ => {}
        }
    }
    // Match plugin events by invocation id (or shortest active crate unit for older logs without id).
    let owner = |units: &[Unit], krate: &str, at: u64, inv: &str| {
        units
            .iter()
            .enumerate()
            .filter(|(_, u)| u.name == krate && u.start <= at && at <= u.end && (inv.is_empty() || u.inv == inv))
            .min_by_key(|(_, u)| u.duration())
            .map(|(i, _)| i)
    };
    for (krate, name, s, e, inv) in phases {
        if let Some(i) = owner(&units, krate, s, &inv) {
            let u = &mut units[i];
            if name == "backend" && u.phase("frontend").is_none() {
                u.phases.push(("frontend".into(), s.saturating_sub(u.start)));
            }
            add_phase(&mut u.phases, name, e.saturating_sub(s));
        }
    }
    for (krate, name, us, at, inv) in work {
        if let Some(i) = owner(&units, krate, at, &inv) {
            add_phase(&mut units[i].phases, name, us);
        }
    }
    let (origin, last, exit) = match build {
        Some((s, e, code)) => (s, e, code),
        None => (
            units.iter().map(|u| u.start).chain(natives.iter().map(|n| n.start)).min().unwrap_or(0),
            units.iter().map(|u| u.end).chain(natives.iter().map(|n| n.end)).max().unwrap_or(0),
            None,
        ),
    };
    for u in &mut units {
        (u.start, u.end) = (u.start.saturating_sub(origin), u.end.saturating_sub(origin));
    }
    for n in &mut natives {
        (n.start, n.end) = (n.start.saturating_sub(origin), n.end.saturating_sub(origin));
    }
    units.sort_by_key(|u| (u.start, u.end));
    natives.sort_by_key(|n| n.start);
    let wall = last.saturating_sub(origin).max(units.iter().map(|u| u.end).max().unwrap_or(0));
    Timeline { origin, wall, exit, units, natives }
}

fn add_phase(phases: &mut Vec<(String, u64)>, name: &str, us: u64) {
    match phases.iter_mut().find(|p| p.0 == name) {
        Some(p) => p.1 = p.1.saturating_add(us),
        None => phases.push((name.to_string(), us)),
    }
}

pub const PHASES: [&str; 5] = ["frontend", "backend", "opt", "codegen", "link"];

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub wall: u64,
    pub busy: u64,
    pub cpus: usize,
    pub hits: usize,
    pub misses: usize,
    pub local: usize,
    pub native_hits: usize,
    pub native_misses: usize,
    pub critical_path: Vec<usize>,
    pub phases: Vec<(&'static str, u64)>,
}

impl Summary {
    pub fn hit_rate(&self) -> Option<f64> {
        let n = self.hits + self.misses;
        (n > 0).then_some(self.hits as f64 * 100.0 / n.max(1) as f64)
    }
    pub fn parallelism(&self) -> f64 {
        if self.wall == 0 { 0.0 } else { self.busy as f64 / self.wall as f64 }
    }
    pub fn cpu_utilization(&self) -> f64 {
        self.parallelism() * 100.0 / self.cpus.max(1) as f64
    }
    pub fn critical_time(&self, t: &Timeline) -> u64 {
        match (self.critical_path.first(), self.critical_path.last()) {
            (Some(&a), Some(&b)) => t.units[b].end.saturating_sub(t.units[a].start),
            _ => 0,
        }
    }
}

fn critical_path(units: &[Unit]) -> Vec<usize> {
    let Some(mut cur) = (0..units.len()).max_by_key(|&i| (units[i].end, std::cmp::Reverse(units[i].start))) else {
        return Vec::new();
    };
    let mut path = vec![cur];
    const SLACK: u64 = 2_000;
    while path.len() < 10_000 {
        let start = units[cur].start;
        let Some(p) = (0..units.len())
            .filter(|&i| i != cur && units[i].end <= start.saturating_add(SLACK) && units[i].start < start && !path.contains(&i))
            .max_by_key(|&i| units[i].end)
        else {
            break;
        };
        path.push(p);
        cur = p;
    }
    path.reverse();
    path
}

fn sum_saturating(times: impl Iterator<Item = u64>) -> u64 {
    times.fold(0, u64::saturating_add)
}

pub fn summarize(t: &Timeline, cpus: usize) -> Summary {
    let count = |s: &str| t.units.iter().filter(|u| u.status == s).count();
    let phases = PHASES.map(|p| (p, sum_saturating(t.units.iter().filter_map(|u| u.phase(p))))).to_vec();
    Summary {
        wall: t.wall,
        busy: sum_saturating(t.units.iter().map(Unit::duration)),
        cpus,
        hits: count("hit"),
        misses: count("miss"),
        local: count("local"),
        native_hits: t.natives.iter().filter(|n| n.hit).count(),
        native_misses: t.natives.iter().filter(|n| !n.hit).count(),
        critical_path: critical_path(&t.units),
        phases,
    }
}

pub fn secs(us: u64) -> String {
    if us >= 60_000_000 {
        let (m, s) = (us / 60_000_000, (us % 60_000_000) as f64 / 1e6);
        if s >= 59.5 { format!("{}m00s", m + 1) } else { format!("{m}m{s:02.0}s") }
    } else if us >= 10_000_000 {
        let text = format!("{:.1}s", us as f64 / 1e6);
        if text == "60.0s" { "1m00s".into() } else { text }
    } else if us >= 1_000_000 {
        format!("{:.2}s", us as f64 / 1e6)
    } else {
        format!("{}ms", us / 1000)
    }
}

pub fn bar(v: u64, max: u64, width: usize) -> String {
    const PARTS: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
    if max == 0 {
        return String::new();
    }
    let eighths = ((v as u128 * width as u128 * 8) / max as u128) as usize;
    let mut s = "█".repeat(eighths / 8);
    s.push_str(PARTS[eighths % 8]);
    if s.is_empty() && v > 0 {
        s.push('▏');
    }
    s
}

fn label(u: &Unit) -> String {
    match u.status.as_str() {
        "hit" => "store hit".into(),
        "miss" => format!("compiled ({})", u.backend),
        _ => format!("compiled ({}, no store)", u.backend),
    }
}

fn unit_name(u: &Unit) -> String {
    let mut n = if u.name.starts_with("build_script_") { format!("{} (build script)", u.name) } else { u.name.clone() };
    if u.types.contains("proc-macro") {
        n.push_str(" (proc-macro)");
    }
    n
}

pub fn render(t: &Timeline, s: &Summary, top: usize) -> String {
    let mut out = String::new();
    let failed = match t.exit {
        Some(0) | None => String::new(),
        Some(c) => format!(", build failed with {c}"),
    };
    let _ = writeln!(
        out,
        "forge timings: {} wall, {} ({} store {}, {} compiled{failed})",
        secs(s.wall),
        plural(t.units.len(), "rustc invocation"),
        s.hits,
        if s.hits == 1 { "hit" } else { "hits" },
        s.misses + s.local,
    );
    let _ = writeln!(out, "  CPU: {:.0}% of {} cores busy (average parallelism {:.1})", s.cpu_utilization(), s.cpus, s.parallelism());
    match s.hit_rate() {
        Some(r) => { let _ = write!(out, "  store hit rate: {r:.1}% ({}/{})", s.hits, s.hits + s.misses); }
        None => { let _ = write!(out, "  store: not used"); }
    }
    if s.native_hits + s.native_misses > 0 {
        let _ = write!(out, "   native objects: {} cached, {} compiled", s.native_hits, s.native_misses);
    }
    out.push('\n');
    if t.units.is_empty() {
        let _ = writeln!(out, "\n(no compilation: everything was up to date)");
        return out;
    }
    let width = t.units.iter().map(|u| unit_name(u).chars().count()).max().unwrap_or(10).clamp(10, 36);
    let mut slow: Vec<&Unit> = t.units.iter().collect();
    slow.sort_by(|a, b| b.duration().cmp(&a.duration()).then_with(|| a.name.cmp(&b.name)));
    let max = slow.first().map_or(0, |u| u.duration());
    let _ = writeln!(out, "\nSlowest crates");
    for u in slow.iter().take(if top == 0 { usize::MAX } else { top }) {
        let name: String = unit_name(u).chars().take(width).collect();
        let _ = writeln!(out, "  {name:<width$} {:>8}  {:<32} {}", secs(u.duration()), bar(u.duration(), max, 32), label(u));
    }
    if !s.critical_path.is_empty() {
        let names: Vec<String> = s.critical_path.iter().map(|&i| t.units[i].name.clone()).collect();
        let shown = if names.len() > 12 {
            format!("{} → … → {}", names[..4].join(" → "), names[names.len() - 6..].join(" → "))
        } else {
            names.join(" → ")
        };
        let _ = writeln!(out, "\nCritical path (estimated): {}, {}\n  {shown}", secs(s.critical_time(t)), plural(names.len(), "crate"));
    }
    let pmax = s.phases.iter().map(|p| p.1).max().unwrap_or(0);
    if pmax > 0 {
        let _ = writeln!(out, "\nPhases (summed over crates; opt and codegen over the backend's threads)");
        let hit_time = sum_saturating(t.units.iter().filter(|u| u.status == "hit").map(Unit::duration));
        for (name, us) in s.phases.iter().copied().chain([("store hits", hit_time)]) {
            let _ = writeln!(out, "  {name:<10} {:>8}  {}", secs(us), bar(us, pmax.max(hit_time), 32));
        }
    }
    out
}

pub fn to_json(t: &Timeline, s: &Summary) -> Value {
    json!({
        "wall_us": s.wall,
        "busy_us": s.busy,
        "cpus": s.cpus,
        "cpu_utilization": (s.cpu_utilization() * 10.0).round() / 10.0,
        "parallelism": (s.parallelism() * 100.0).round() / 100.0,
        "exit": t.exit,
        "store": {"hits": s.hits, "misses": s.misses, "uncached": s.local, "hit_rate": s.hit_rate()},
        "native": {"hits": s.native_hits, "misses": s.native_misses},
        "critical_path": {
            "us": s.critical_time(t),
            "crates": s.critical_path.iter().map(|&i| t.units[i].name.clone()).collect::<Vec<_>>(),
        },
        "phases_us": s.phases.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
        "units": t.units.iter().map(|u| json!({
            "crate": u.name, "target": u.target, "crate_types": u.types,
            "start_us": u.start, "end_us": u.end, "duration_us": u.duration(),
            "status": u.status, "backend": u.backend, "detail": u.detail,
            "phases_us": u.phases.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
        })).collect::<Vec<_>>(),
        "native_objects": t.natives.iter().map(|n| json!({
            "file": n.name, "start_us": n.start, "end_us": n.end, "hit": n.hit,
        })).collect::<Vec<_>>(),
    })
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;")
}

fn lanes(units: &[Unit]) -> (Vec<usize>, usize) {
    let mut ends: Vec<u64> = Vec::new();
    let lane = units
        .iter()
        .map(|u| match ends.iter().position(|&e| e <= u.start) {
            Some(l) => {
                ends[l] = u.end;
                l
            }
            None => {
                ends.push(u.end);
                ends.len() - 1
            }
        })
        .collect();
    (lane, ends.len())
}

pub fn render_html(t: &Timeline, s: &Summary) -> String {
    let (lane, nlanes) = lanes(&t.units);
    const W: f64 = 1200.0;
    const LANE: f64 = 20.0;
    const TOP: f64 = 24.0;
    let wall = t.wall.max(1) as f64;
    let x = |us: u64| us as f64 / wall * W;
    let height = TOP + nlanes as f64 * LANE + 8.0;
    let critical: std::collections::HashSet<usize> = s.critical_path.iter().copied().collect();
    let mut svg = format!(r#"<svg viewBox="0 0 {W} {height}" width="100%" role="img" aria-label="build timeline">"#);
    // Checked add avoids wrapping an extreme u64 timestamp into an infinite loop.
    let (step, mut tick) = (nice_step(t.wall / 10), 0);
    while tick <= t.wall && step > 0 {
        let _ = write!(svg, r#"<line class="grid" x1="{0:.1}" x2="{0:.1}" y1="{1}" y2="{height}"/><text class="axis" x="{0:.1}" y="14">{2}</text>"#, x(tick), TOP - 4.0, secs(tick));
        let Some(next) = tick.checked_add(step) else { break };
        tick = next;
    }
    for (i, u) in t.units.iter().enumerate() {
        let (x0, w, y) = (x(u.start), (x(u.end) - x(u.start)).max(1.0), TOP + lane[i] as f64 * LANE);
        let class = match (u.status.as_str(), u.backend.as_str()) {
            ("hit", _) => "hit",
            (_, "llvm") => "llvm",
            _ => "miss",
        };
        let crit = if critical.contains(&i) { " crit" } else { "" };
        let phases: Vec<String> = u.phases.iter().map(|(k, v)| format!("{k} {}", secs(*v))).collect();
        let title = format!(
            "{} — {} ({}){}{}\nstart {}, end {}{}",
            unit_name(u),
            secs(u.duration()),
            label(u),
            if u.detail.is_empty() { String::new() } else { format!(": {}", u.detail) },
            if critical.contains(&i) { "\non the critical path" } else { "" },
            secs(u.start),
            secs(u.end),
            if phases.is_empty() { String::new() } else { format!("\n{}", phases.join(", ")) }
        );
        let _ = write!(svg, r#"<g class="u {class}{crit}"><title>{}</title><rect x="{x0:.1}" y="{y:.1}" width="{w:.1}" height="{}" rx="3"/>"#, esc(&title), LANE - 4.0);
        if w > 40.0 {
            let _ = write!(svg, r#"<text x="{:.1}" y="{:.1}">{}</text>"#, x0 + 4.0, y + LANE - 8.5, esc(&truncate(&u.name, (w / 7.0) as usize)));
        }
        svg.push_str("</g>");
    }
    svg.push_str("</svg>");

    let mut rows = String::new();
    let mut sorted: Vec<&Unit> = t.units.iter().collect();
    sorted.sort_by_key(|u| std::cmp::Reverse(u.duration()));
    for u in sorted {
        let ph = |p: &str| u.phase(p).map_or(String::new(), |v| format!("{:.3}", v as f64 / 1e6));
        let _ = write!(
            rows,
            "<tr><td>{}</td><td>{}</td><td data-v=\"{}\">{:.3}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.3}</td></tr>",
            esc(&unit_name(u)), esc(&label(u)), u.duration(), u.duration() as f64 / 1e6,
            ph("frontend"), ph("backend"), ph("opt"), ph("codegen"), ph("link"), esc(&u.target), u.start as f64 / 1e6,
        );
    }
    let hit_rate = s.hit_rate().map_or("not used".to_string(), |r| format!("{r:.1}% ({}/{})", s.hits, s.hits + s.misses));
    let path: Vec<String> = s.critical_path.iter().map(|&i| esc(&t.units[i].name)).collect();
    format!(
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forge build timings</title>
<style>
:root {{ --bg:#fff; --fg:#1d1f23; --muted:#667085; --grid:#e6e8ec; --hit:#2f9e62; --miss:#3b6fd8; --llvm:#d9822b; --crit:#c2255c; --card:#f6f7f9; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#15171a; --fg:#e6e8eb; --muted:#98a2b3; --grid:#2a2e34; --hit:#40c07c; --miss:#6b93ef; --llvm:#f0a24a; --crit:#f06595; --card:#1d2024; }} }}
body {{ margin:0; padding:24px 16px; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1240px; margin:0 auto; }}
h1 {{ font-size:20px; margin:0 0 12px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin-bottom:18px; }}
.card {{ background:var(--card); border-radius:8px; padding:10px 12px; }}
.card b {{ display:block; font-size:18px; font-variant-numeric:tabular-nums; }}
.card span {{ color:var(--muted); font-size:12px; }}
.chart {{ overflow-x:auto; background:var(--card); border-radius:8px; padding:8px; }}
svg {{ min-width:720px; display:block; }}
svg text {{ font-size:11px; fill:#fff; pointer-events:none; }}
svg .axis {{ fill:var(--muted); }}
svg .grid {{ stroke:var(--grid); }}
.u rect {{ fill:var(--miss); }} .u.hit rect {{ fill:var(--hit); }} .u.llvm rect {{ fill:var(--llvm); }}
.u.crit rect {{ stroke:var(--crit); stroke-width:2; }}
.u:hover rect {{ opacity:.8; }}
.legend {{ color:var(--muted); font-size:12px; margin:8px 0 18px; display:flex; gap:16px; flex-wrap:wrap; }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }}
.path {{ color:var(--muted); font-size:12px; margin-bottom:18px; word-break:break-word; }}
.table {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }}
th,td {{ text-align:left; padding:4px 8px; border-bottom:1px solid var(--grid); white-space:nowrap; }}
th {{ cursor:pointer; user-select:none; color:var(--muted); font-weight:600; }}
</style></head>
<body><main>
<h1>Forge build timings</h1>
<div class="cards">
<div class="card"><b>{wall}</b><span>wall time</span></div>
<div class="card"><b>{units}</b><span>rustc invocations</span></div>
<div class="card"><b>{hit_rate}</b><span>store hit rate</span></div>
<div class="card"><b>{cpu:.0}%</b><span>CPU busy ({cpus} cores, parallelism {par:.1})</span></div>
<div class="card"><b>{crit}</b><span>critical path (estimated)</span></div>
</div>
<div class="chart">{svg}</div>
<div class="legend"><span><i style="background:var(--hit)"></i>store hit</span><span><i style="background:var(--miss)"></i>compiled by Forge</span><span><i style="background:var(--llvm)"></i>compiled by LLVM</span><span><i style="border:2px solid var(--crit)"></i>critical path</span></div>
<div class="path">Critical path: {path}</div>
<div class="table"><table id="t"><thead><tr><th>Crate</th><th>Result</th><th>Time (s)</th><th>Frontend</th><th>Backend</th><th>Opt</th><th>Codegen</th><th>Link</th><th>Target</th><th>Start (s)</th></tr></thead>
<tbody>{rows}</tbody></table></div>
</main>
<script>
document.querySelectorAll('#t th').forEach((th, i) => {{
  let asc = false;
  th.addEventListener('click', () => {{
    const body = document.querySelector('#t tbody');
    const key = r => {{ const c = r.children[i]; const v = c.dataset.v ?? c.textContent; const n = parseFloat(v); return isNaN(n) ? v : n; }};
    asc = !asc;
    [...body.rows].sort((a, b) => {{ const x = key(a), y = key(b); return (x > y ? 1 : x < y ? -1 : 0) * (asc ? 1 : -1); }}).forEach(r => body.appendChild(r));
  }});
}});
</script>
</body></html>
"#,
        wall = secs(s.wall),
        units = t.units.len(),
        cpu = s.cpu_utilization(),
        cpus = s.cpus,
        par = s.parallelism(),
        crit = secs(s.critical_time(t)),
        path = if path.is_empty() { "—".to_string() } else { path.join(" → ") },
    )
}

fn plural(n: usize, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

fn nice_step(raw: u64) -> u64 {
    let mut p = 1000;
    loop {
        for m in [1, 2, 5] {
            if p * m >= raw {
                return p * m;
            }
        }
        p *= 10;
    }
}

#[derive(Debug, Default, PartialEq)]
struct Opts {
    toolchain: Option<String>,
    release: bool,
    html: Option<String>,
    json: bool,
    top: usize,
    from_log: Option<String>,
    save_log: Option<String>,
    cargo: Vec<String>,
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { top: 15, ..Opts::default() };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| -> Result<String, String> {
            match a.split_once('=') {
                Some((_, v)) => Ok(v.to_string()),
                None => it.next().cloned().ok_or_else(|| format!("{name} needs a value")),
            }
        };
        if let Some((flag, _)) = a.split_once('=') && matches!(flag, "--release" | "-r" | "--json") {
            return Err(format!("{flag} does not take a value"));
        }
        let key = if a.starts_with("--") { a.split_once('=').map_or(a.as_str(), |(k, _)| k) } else { a.as_str() };
        match key {
            "--" => o.cargo.extend(it.by_ref().cloned()),
            "--release" | "-r" => o.release = true,
            "--html" => o.html = Some(value("--html")?),
            "--json" => o.json = true,
            "--top" | "-n" => o.top = value(key)?.parse().map_err(|_| format!("{key} needs a number"))?,
            "--from-log" => o.from_log = Some(value("--from-log")?),
            "--save-log" => o.save_log = Some(value("--save-log")?),
            _ if o.toolchain.is_none() && o.cargo.is_empty() && a.len() > 1 && a.starts_with('+') => o.toolchain = Some(a.clone()),
            _ => o.cargo.push(a.clone()),
        }
    }
    Ok(o)
}

fn cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn build_argv(o: &Opts) -> Vec<String> {
    let mut argv: Vec<String> = o.toolchain.iter().cloned().collect();
    argv.push("build".into());
    if o.release {
        argv.push("--release".into());
    }
    argv.extend(o.cargo.iter().cloned());
    argv
}

fn timed_build(o: &Opts) -> Result<(String, i32), String> {
    let dir = crate::private_tmp::PrivateDir::new("timings").map_err(|e| format!("cannot create a temporary directory: {e}"))?;
    let path = dir.path().join("log");
    dir.create_file("log").map_err(|e| format!("{}: {e}", path.display()))?;
    let start = now_us();
    // Pass log path via cargo's child env instead of mutating process env.
    let code = crate::front::cargo_with(&build_argv(o), Some(&path));
    append_to(&path, &["build", &start.to_string(), &now_us().to_string(), &code.to_string()]);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((text, code))
}

pub fn cmd(args: &[String]) -> i32 {
    if args.iter().take_while(|a| *a != "--").any(|a| a == "-h" || a == "--help") {
        println!(
            "usage: forge timings [--release] [--html PATH] [--json] [--top N] [-- <cargo build args...>]\n\n\
             Builds with `forge build`, timing every rustc invocation: store hits and misses,\n\
             the Forge backend's phases, the C/C++ object cache, and the critical path.\n\
             \x20 --html PATH      also write a self-contained timeline (Gantt) report\n\
             \x20 --json           machine-readable output instead of the summary\n\
             \x20 --top N          rows of the slowest crates (default 15; 0: all)\n\
             \x20 --save-log FILE  keep the raw event log\n\
             \x20 --from-log FILE  report on a saved log instead of building"
        );
        return 0;
    }
    let o = match parse_opts(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("forge timings: {e} (see forge timings --help)");
            return 2;
        }
    };
    let (text, mut code) = match &o.from_log {
        Some(p) => match std::fs::read_to_string(p) {
            Ok(t) => (t, 0),
            Err(e) => {
                eprintln!("forge timings: {p}: {e}");
                return 1;
            }
        },
        None => match timed_build(&o) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("forge timings: {e}");
                return 1;
            }
        },
    };
    if let Some(p) = &o.save_log && let Err(e) = std::fs::write(p, &text) {
        eprintln!("forge timings: {p}: {e}");
        if code == 0 {
            code = 1;
        }
    }
    let t = parse_log(&text);
    let s = summarize(&t, cpus());
    if let Some(p) = &o.html {
        match std::fs::write(p, render_html(&t, &s)) {
            Ok(()) if !o.json => eprintln!("forge timings: wrote {p}"),
            Ok(()) => {}
            Err(e) => {
                eprintln!("forge timings: {p}: {e}");
                return 1;
            }
        }
    }
    if o.json {
        println!("{}", serde_json::to_string_pretty(&to_json(&t, &s)).unwrap_or_default());
    } else {
        eprint!("\n{}", render(&t, &s, o.top));
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log() -> String {
        let t0 = 1_700_000_000_000_000u64;
        [
            format!("build\t{t0}\t{}\t0", t0 + 5_000_000),
            format!("unit\ta\tx86_64-unknown-linux-gnu\tlib\t{}\t{}\thit\tstore\tclone", t0 + 100_000, t0 + 150_000),
            format!("unit\tb\tx86_64-unknown-linux-gnu\tlib\t{}\t{}\thit\tstore\tcopy", t0 + 100_000, t0 + 200_000),
            format!("native\tfoo.c\t{}\t{}\thit\nnative\tbar.c\t{}\t{}\tmiss", t0 + 120_000, t0 + 130_000, t0 + 130_000, t0 + 330_000),
            format!("unit\tc\tx86_64-unknown-linux-gnu\tlib\t{}\t{}\tmiss\tforge\tstored", t0 + 201_000, t0 + 1_800_000),
            format!("phase\tc\tbackend\t{}\t{}\nwork\tc\topt\t500000\t{}\nwork\tc\tcodegen\t900000\t{}", t0 + 900_000, t0 + 1_700_000, t0 + 1_700_000, t0 + 1_700_000),
            format!("unit\tapp\tx86_64-unknown-linux-gnu\tbin\t{}\t{}\tmiss\tforge\tstored", t0 + 1_800_500, t0 + 4_900_000),
            format!("phase\tapp\tbackend\t{}\t{}\nphase\tapp\tlink\t{}\t{}", t0 + 2_800_500, t0 + 3_900_000, t0 + 3_900_000, t0 + 4_800_000),
            format!("unit\tbuild_script_build\tx86_64-unknown-linux-gnu\tbin\t{}\t{}\tlocal\tllvm\t\ngarbage line\nunit\ttruncated\n", t0 + 10_000, t0 + 90_000),
        ].join("\n")
    }

    #[test]
    fn parses_summarizes_and_renders_all_formats() {
        let t = parse_log(&log());
        assert_eq!((t.wall, t.exit, t.units.len(), t.natives.len()), (5_000_000, Some(0), 5, 2));
        let (c, app) = (t.units.iter().find(|u| u.name == "c").unwrap(), t.units.iter().find(|u| u.name == "app").unwrap());
        assert_eq!((c.start, c.end, c.status.as_str(), c.backend.as_str()), (201_000, 1_800_000, "miss", "forge"));
        assert_eq!([c.phase("frontend"), c.phase("backend"), c.phase("opt"), c.phase("codegen")], [Some(699_000), Some(800_000), Some(500_000), Some(900_000)]);
        assert_eq!((app.phase("link"), app.phase("frontend"), app.duration()), (Some(900_000), Some(1_000_000), 3_099_500));

        let s = summarize(&t, 4);
        assert_eq!((s.hits, s.misses, s.local, s.native_hits, s.native_misses, s.hit_rate()), (2, 2, 1, 1, 1, Some(50.0)));
        assert_eq!(s.busy, 50_000 + 100_000 + 1_599_000 + 3_099_500 + 80_000);
        assert!((s.cpu_utilization() - s.busy as f64 / 5_000_000.0 * 25.0).abs() < 1e-9);
        assert_eq!(s.critical_path.iter().map(|&i| t.units[i].name.as_str()).collect::<Vec<_>>(), ["build_script_build", "b", "c", "app"]);
        let ph = |n: &str| s.phases.iter().find(|p| p.0 == n).unwrap().1;
        assert_eq!((s.critical_time(&t), ph("frontend"), ph("link"), ph("codegen")), (4_890_000, 1_699_000, 900_000, 900_000));

        let text = render(&t, &s, 3);
        for needle in ["5.00s wall, 5 rustc invocations (2 store hits, 3 compiled)", "store hit rate: 50.0% (2/4)", "native objects: 1 cached, 1 compiled", "Critical path (estimated): 4.89s, 4 crates", "build_script_build → b → c → app", "████", "frontend", "store hits"] {
            assert!(text.contains(needle), "missing {needle:?} in {text}");
        }
        let slow = text.split("Slowest crates\n").nth(1).unwrap().split("\n\n").next().unwrap();
        assert!(slow.lines().count() == 3 && slow.lines().next().unwrap().trim_start().starts_with("app"));
        assert!(render(&Timeline::default(), &summarize(&Timeline::default(), 4), 3).contains("up to date"));

        let html = render_html(&t, &s);
        assert!(html.starts_with("<!doctype html>") && !html.contains("http://") && !html.contains("https://") && !html.contains("src="));
        assert!(html.contains("prefers-color-scheme: dark") && html.contains("class=\"u llvm") && html.contains("u miss crit") && html.contains("on the critical path"));
        assert_eq!((html.matches("<g class=\"u ").count(), html.matches("<g class=\"u hit").count()), (5, 2));

        let j = to_json(&t, &s);
        assert_eq!((&j["store"]["hit_rate"], j["units"].as_array().unwrap().len(), &j["critical_path"]["crates"][3], &j["phases_us"]["link"], &j["native"]["misses"]), (&json!(50.0), 5, &json!("app"), &json!(900_000), &json!(1)));
    }

    #[test]
    fn helpers_lanes_and_cli_parsing() {
        let u = |s, e| Unit { name: "x".into(), target: String::new(), types: String::new(), start: s, end: e, status: "miss".into(), backend: "forge".into(), detail: String::new(), inv: String::new(), phases: vec![] };
        assert_eq!(lanes(&[u(0, 10), u(1, 5), u(5, 8), u(9, 12), u(11, 20)]), (vec![0, 1, 1, 1, 0], 2));
        for (v, max, exp) in [(8, 8, "████"), (1, 8, "▌"), (0, 8, ""), (1, 100_000, "▏")] { assert_eq!(bar(v, max, 4), exp); }
        for (us, exp) in [(1_500, "1ms"), (2_345_000, "2.35s"), (42_300_000, "42.3s"), (59_949_999, "59.9s"), (59_950_000, "1m00s"), (59_999_999, "1m00s"), (119_499_999, "1m59s"), (119_500_000, "2m00s"), (125_000_000, "2m05s")] {
            assert_eq!(secs(us), exp, "{us}");
        }
        for (raw, exp) in [(0, 1000), (4_200, 5000), (1_300_000, 2_000_000)] { assert_eq!(nice_step(raw), exp); }
        let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        let o = parse_opts(&a("--release --html t.html --json --top 5 -p foo -- --features x")).unwrap();
        assert!(o.release && o.json && o.html.as_deref() == Some("t.html") && o.top == 5 && o.cargo == a("-p foo --features x"));
        let eq = parse_opts(&a("--top=5 --html=t.html")).unwrap();
        assert_eq!((eq.top, eq.html.as_deref(), parse_opts(&a("-n 3")).unwrap().top), (5, Some("t.html"), 3));
        for (bad, err) in [("--top x", "--top needs a number"), ("--top=x", "--top needs a number"), ("-n x", "-n needs a number"), ("--top", "--top needs a value"), ("-n", "-n needs a value")] {
            assert_eq!(parse_opts(&a(bad)), Err(err.into()), "{bad}");
        }
        for bad in ["--release=false", "-r=false", "--json=false", "--json=1"] { assert!(parse_opts(&a(bad)).is_err(), "{bad}"); }
        assert_eq!((cmd(&a("--json=false")), cmd(&a("+nightly-2026-11-13 --help"))), (2, 0));
        assert_eq!(build_argv(&parse_opts(&a("+nightly-2026-11-13 --release -p foo")).unwrap()), a("+nightly-2026-11-13 build --release -p foo"));
        assert_eq!(build_argv(&parse_opts(&a("--manifest-path +project/Cargo.toml")).unwrap()), a("build --manifest-path +project/Cargo.toml"));
    }

    #[test]
    fn wrapper_recording_overlapping_units_and_html_escaping() {
        let dir = crate::store::test_dir("timings-log");
        let path = dir.join("log");
        note_backend_state(true);
        note_state("miss", "stored");
        record_unit_to(&path, "mycrate", "wasm32-unknown-unknown", "lib", now_us() - 10_000, "4242");
        record_native_to(&path, "x\tc", now_us(), true);
        let t = parse_log(&std::fs::read_to_string(&path).unwrap());
        let u = &t.units[0];
        assert_eq!((u.name.as_str(), u.target.as_str(), u.status.as_str(), u.backend.as_str(), u.detail.as_str(), u.inv.as_str()), ("mycrate", "wasm32-unknown-unknown", "miss", "forge", "stored", "4242"));
        assert!(u.duration() >= 10_000 && t.natives[0].name == "x c");
        let _ = std::fs::remove_dir_all(&dir);

        let lines = [
            "unit\tfoo\thost\tlib\t1000\t9000\tmiss\tforge\t\t11",
            "unit\tfoo\twasm32-unknown-unknown\tlib\t2000\t5000\tmiss\tforge\t\t22",
            "phase\tfoo\tbackend\t3000\t8000\t11", "work\tfoo\topt\t700\t8000\t11",
            "phase\tfoo\tbackend\t4000\t4500\t22", "work\tfoo\tcodegen\t300\t4500\t22",
        ];
        let t = parse_log(&lines.join("\n"));
        let (host, wasm) = (t.units.iter().find(|u| u.target == "host").unwrap(), t.units.iter().find(|u| u.target != "host").unwrap());
        assert_eq!((host.phase("backend"), host.phase("frontend"), host.phase("opt"), host.phase("codegen")), (Some(5000), Some(2000), Some(700), None));
        assert_eq!((wasm.phase("backend"), wasm.phase("frontend"), wasm.phase("codegen"), wasm.phase("opt")), (Some(500), Some(2000), Some(300), None));
        let t = parse_log(&[lines[0], lines[1], "phase\tfoo\tlink\t4000\t4100\t99", "phase\tfoo\tlink\t4000\t4200"].join("\n"));
        assert_eq!((t.units.iter().find(|u| u.target == "host").unwrap().phase("link"), t.units.iter().find(|u| u.target != "host").unwrap().phase("link")), (None, Some(200)));

        let t = parse_log("unit\t<script>alert('x')</script>\t\"t\"&\tlib\t0\t100\tmiss\tforge\t<b>detail</b>\t1");
        let html = render_html(&t, &summarize(&t, 1));
        assert!(!html.contains("<script>alert") && !html.contains("<b>detail") && html.contains("&lt;script&gt;alert(&#39;x&#39;)&lt;/script&gt;") && html.contains("&quot;t&quot;&amp;"));
        assert_eq!(esc("a<'\">&"), "a&lt;&#39;&quot;&gt;&amp;");
    }

    #[test]
    fn saved_log_and_extreme_timestamps() {
        let dir = crate::store::test_dir("timings-cmd");
        let s = |p: &Path| p.display().to_string();
        let (log_path, html, copy) = (dir.join("log"), dir.join("t.html"), dir.join("copy"));
        std::fs::write(&log_path, log()).unwrap();
        assert_eq!(cmd(&["--from-log".into(), s(&log_path), "--html".into(), s(&html), "--save-log".into(), s(&copy)]), 0);
        assert!(std::fs::read_to_string(&html).unwrap().contains("Forge build timings") && std::fs::read_to_string(&copy).unwrap() == log());
        assert_eq!((cmd(&["--from-log".into(), s(&log_path), "--save-log".into(), s(&dir)]), cmd(&["--from-log".into(), s(&dir.join("missing"))])), (1, 1));

        let max = u64::MAX;
        let t = parse_log(&format!("build\t0\t{max}\t0\nunit\ta\tt\tlib\t0\t{max}\thit\tstore\t\t1\nunit\tb\tt\tlib\t0\t{max}\thit\tstore\t\t2\nphase\ta\tbackend\t0\t{max}\t1\nphase\tb\tbackend\t0\t{max}\t2\n"));
        let sum = summarize(&t, 4);
        assert_eq!((sum.busy, sum.phases.iter().find(|p| p.0 == "backend").unwrap().1, sum.critical_time(&t)), (max, max, max));
        let j = to_json(&t, &sum);
        assert!((&j["busy_us"], &j["phases_us"]["backend"]) == (&json!(max), &json!(max)) && render(&t, &sum, 3).contains("store hits"));

        let (ext_log, ext_html) = (dir.join("ext.log"), dir.join("ext.html"));
        std::fs::write(&ext_log, format!("build\t0\t{max}\t0\nunit\ta\tt\tlib\t0\t0\tmiss\tforge\t\t1\nunit\tb\tt\tlib\t{max}\t{max}\tmiss\tforge\t\t2\n")).unwrap();
        assert_eq!(cmd(&["--from-log".into(), s(&ext_log), "--html".into(), s(&ext_html)]), 0);
        let text = std::fs::read_to_string(&ext_html).unwrap();
        assert!(text.contains("</svg>") && text.matches("class=\"axis\"").count() <= 11);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
