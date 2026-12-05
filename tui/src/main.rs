//! xksm-tui: complete, self-sufficient 8-tab terminal control center for XKS-Memory
//! (Rust std only: term.rs + termshim.c is the whole terminal layer, zero external crates).
//! Views:
//!   1 Sessions   - per-harness sessions and turns viewer, forget, export
//!   2 Recall     - hybrid BM25 + F16 VEX vector search, time/cross-harness filters, E explain
//!   3 Memories   - chronological namespace browser, SHA-256 + SHA3-512 detail, import, delete
//!   4 Engine     - Artichoke F16 VEX engine stats, L3 residency, build/update/lex/port/bench
//!   5 Store      - health, SHA-256 + SHA3-512 verify, mirror rebuild, doctor, SQLite->Artichoke wizard
//!   6 Backup     - ML-KEM-1024 + ChaCha20-Poly1305 backups, GitHub sync, export, keygen, restore/merge
//!   7 Harnesses  - Claude Code, AGY, omp, Cursor detection, hook/MCP wiring, pause, doctor
//!   8 Config     - interactive 17-field ~/.config/xks-memory/config.ini editor with auto-threads
//!
//! Store resolution: argv[1], else $XKSM_STORE, else ROOT/.index/agents.art
//! (with ROOT = $XKSM_HOME or ~/XKS-memories).
mod config_ui;
mod ffi;
mod store;
mod term;

use config_ui::{
    apply_field_text, field_changed, format_field, is_text_field, is_toggle_or_enum,
    raw_value_for_edit, step_field, BACKUP_SCHEDULE_VALS, CONFIG_FIELDS, CONFIG_FIELD_COUNT,
    CROSS_HARNESS_VALS,
};
use ffi::xksm_verify_report;
use std::path::Path;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;
use store::{
    config_dir, default_store_path, have_bin_on_path, home_dir, memory_root_dir, pq_default_prefix,
    probe_harnesses, probe_pq_status, uri_parts, BackupReport, BuildReport, Config, EngineInfo,
    HarnessProbe, Hit, Memory, NsCount, PqStatus, Session, Store,
};
use term::{
    list, paragraph, paragraph_height, str_width, InputReader, Item, Key, Rect, Screen, Sel, Style,
    CYAN, DARK, GRAY, GREEN, MAGENTA, RED, YELLOW,
};

const PAGE: usize = 200;
const POLL_MS: i32 = 200; /* key wait per loop = the longest a store change waits to show */
const TUI_VERSION: &str = env!("CARGO_PKG_VERSION");
const L3_RESIDENCY_BYTES: u64 = 32 * 1024 * 1024;

/// test mode (--script / --dump-tab): measured durations print as # so snapshots are exact
static DETERMINISTIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn is_deterministic() -> bool {
    DETERMINISTIC.load(std::sync::atomic::Ordering::Relaxed)
}

fn fmt_ms(ms: f64) -> String {
    if is_deterministic() {
        "# ms".into()
    } else {
        format!("{ms:.1} ms")
    }
}

fn fmt_s(s: f64) -> String {
    if is_deterministic() {
        "# s".into()
    } else {
        format!("{s:.3} s")
    }
}

fn fmt_mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn fmt_time(us: i64) -> String {
    if us == i64::MIN {
        return "-".into();
    }
    let s = us.div_euclid(1_000_000);
    let ms = us.rem_euclid(1_000_000) / 1000;
    let Some(tm) = term::localtime(s) else {
        return format!("{us} us");
    };
    let off = tm.gmtoff_min;
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03} {}{:02}:{:02}",
        tm.year,
        tm.mon,
        tm.mday,
        tm.hour,
        tm.min,
        tm.sec,
        ms,
        if off < 0 { '-' } else { '+' },
        off.abs() / 60,
        off.abs() % 60
    )
}

/// safe HH:MM:SS formatter that never slices bytes blindly on fallback / XKSM_TIME_NONE values
fn fmt_hms(us: i64) -> String {
    if us == i64::MIN {
        return "--:--:--".into();
    }
    let s = us.div_euclid(1_000_000);
    let Some(tm) = term::localtime(s) else {
        return "--:--:--".into();
    };
    format!("{:02}:{:02}:{:02}", tm.hour, tm.min, tm.sec)
}

fn fmt_stamp_file(us: i64) -> String {
    if us == i64::MIN {
        return "00000000-000000".into();
    }
    let s = us.div_euclid(1_000_000);
    let Some(tm) = term::localtime(s) else {
        return format!("{s}");
    };
    format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        tm.year, tm.mon, tm.mday, tm.hour, tm.min, tm.sec
    )
}

/// safe prefix of at most `max_chars` Unicode characters (never panics on UTF-8 boundaries)
fn take_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// sanitize a filename component: strictly ASCII alnum, '-', '_'; no dots or path separators
fn sanitize_component(s: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(s.len().min(max_len));
    for c in s.chars() {
        if out.len() >= max_len {
            break;
        }
        let mapped = if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
            c
        } else {
            '_'
        };
        out.push(mapped);
    }
    if out.is_empty() || out.chars().all(|c| c == '_') {
        "unknown".into()
    } else {
        out
    }
}

/// the memory text without our header line "TIME | role | session SID"
fn body(text: &str) -> &str {
    match text.split_once('\n') {
        Some((first, rest)) if first.contains(" | session ") => rest,
        _ => text,
    }
}

fn one_line(s: &str, max: usize) -> String {
    let flat: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let mut out: String = flat.chars().take(max).collect();
    if flat.chars().count() > max {
        out.push_str(" ...");
    }
    out
}

fn memory_root() -> String {
    memory_root_dir()
}

fn backups_dir() -> String {
    format!("{}/.backups", memory_root())
}

fn exports_dir() -> String {
    format!("{}/.exports", memory_root())
}

fn ensure_private_dir(dir: &str) -> std::io::Result<()> {
    let p = Path::new(dir);
    if !p.exists() {
        std::fs::create_dir_all(p)?;
    }
    let _ = term::chmod_file(dir, 0o700);
    Ok(())
}

/// ~ at the start of a typed path means the home directory
fn expand(p: &str) -> String {
    match p.strip_prefix("~/") {
        Some(rest) => format!("{}/{rest}", home_dir()),
        None => p.to_string(),
    }
}

/// UTF-8 safe Ctrl-W deletion before `cursor` (byte offset on a char boundary).
/// Deletes trailing whitespace before cursor, then deletes the preceding non-whitespace word.
fn delete_prev_word(buf: &mut String, cursor: &mut usize) {
    let c = (*cursor).min(buf.len());
    let prefix = &buf[..c];
    let mut end = c;
    for (idx, ch) in prefix.char_indices().rev() {
        if ch.is_whitespace() {
            end = idx;
        } else {
            break;
        }
    }
    let mut cut = 0usize;
    for (idx, ch) in buf[..end].char_indices().rev() {
        if ch.is_whitespace() {
            cut = idx + ch.len_utf8();
            break;
        }
    }
    buf.drain(cut..c);
    *cursor = cut;
}

fn prev_char_boundary(s: &str, cur: usize) -> usize {
    let c = cur.min(s.len());
    s[..c].char_indices().next_back().map_or(0, |(idx, _)| idx)
}

fn next_char_boundary(s: &str, cur: usize) -> usize {
    let c = cur.min(s.len());
    s[c..].chars().next().map_or(s.len(), |ch| c + ch.len_utf8())
}

fn detect_legacy_sqlite() -> Option<String> {
    let cand = format!("{}/.index/agents.xksm", memory_root());
    if Path::new(&cand).is_file() {
        return Some(cand);
    }
    None
}

fn copy_text_to_clipboard(text: &str) -> String {
    use std::io::Write;
    use std::process::{Command, Stdio};
    for (bin, args) in [
        ("wl-copy", &[][..]),
        ("xclip", &["-selection", "clipboard"][..]),
        ("xsel", &["--clipboard", "--input"][..]),
    ] {
        if have_bin_on_path(bin) {
            if let Ok(mut child) = Command::new(bin)
                .args(args)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(text.as_bytes());
                }
                if child.wait().is_ok_and(|s| s.success()) {
                    return format!("copied {} bytes to clipboard via {bin}", text.len());
                }
            }
        }
    }
    let fallback_dir = format!("{}/.cache/xks-memory", home_dir());
    let _ = ensure_private_dir(&fallback_dir);
    let fallback = format!("{fallback_dir}/copied.txt");
    use std::os::unix::fs::OpenOptionsExt;
    match std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&fallback)
        .and_then(|mut f| f.write_all(text.as_bytes()))
    {
        Ok(()) => format!("saved {} bytes to {fallback} (no wl-copy/xclip/xsel)", text.len()),
        Err(e) => format!("copy failed: {e}"),
    }
}

// ---- application state -----------------------------------------------------------------------
#[derive(PartialEq, Clone, Copy, Debug)]
enum Tab {
    Sessions,
    Recall,
    Memories,
    Engine,
    Store,
    Backup,
    Harnesses,
    Config,
}

const TABS: [Tab; 8] = [
    Tab::Sessions,
    Tab::Recall,
    Tab::Memories,
    Tab::Engine,
    Tab::Store,
    Tab::Backup,
    Tab::Harnesses,
    Tab::Config,
];

const TAB_NAMES: [&str; 8] = [
    "1 Sessions",
    "2 Recall",
    "3 Memories",
    "4 Engine",
    "5 Store",
    "6 Backup",
    "7 Harnesses",
    "8 Config",
];

fn parse_tab_name(s: &str) -> Option<Tab> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "sessions" | "session" => Some(Tab::Sessions),
        "2" | "recall" | "search" => Some(Tab::Recall),
        "3" | "memories" | "memory" => Some(Tab::Memories),
        "4" | "engine" | "embedding" | "semantic" => Some(Tab::Engine),
        "5" | "store" | "health" => Some(Tab::Store),
        "6" | "backup" | "sync" | "cnsa" => Some(Tab::Backup),
        "7" | "harnesses" | "harness" | "setup" => Some(Tab::Harnesses),
        "8" | "config" | "settings" => Some(Tab::Config),
        _ => None,
    }
}

#[derive(PartialEq, Clone, Copy)]
enum SearchMode {
    Recall,
    Words,
}

#[derive(PartialEq, Clone, Copy)]
enum Scope {
    Dialogue,
    WithTrace,
    Everything,
}

#[derive(PartialEq, Clone, Copy)]
enum TimeRange {
    All,
    Last24h,
    Last7d,
    Last30d,
    Last90d,
}

impl TimeRange {
    fn next(self) -> TimeRange {
        match self {
            TimeRange::All => TimeRange::Last24h,
            TimeRange::Last24h => TimeRange::Last7d,
            TimeRange::Last7d => TimeRange::Last30d,
            TimeRange::Last30d => TimeRange::Last90d,
            TimeRange::Last90d => TimeRange::All,
        }
    }

    fn label(self) -> &'static str {
        match self {
            TimeRange::All => "all time",
            TimeRange::Last24h => "24h",
            TimeRange::Last7d => "7d",
            TimeRange::Last30d => "30d",
            TimeRange::Last90d => "90d",
        }
    }

    fn since_arg(self) -> Option<&'static str> {
        match self {
            TimeRange::All => None,
            TimeRange::Last24h => Some("24h"),
            TimeRange::Last7d => Some("7d"),
            TimeRange::Last30d => Some("30d"),
            TimeRange::Last90d => Some("90d"),
        }
    }

    fn after_us(self, now: i64) -> i64 {
        const DAY_US: i64 = 86_400 * 1_000_000;
        match self {
            TimeRange::All => 0,
            TimeRange::Last24h => now.saturating_sub(DAY_US),
            TimeRange::Last7d => now.saturating_sub(7 * DAY_US),
            TimeRange::Last30d => now.saturating_sub(30 * DAY_US),
            TimeRange::Last90d => now.saturating_sub(90 * DAY_US),
        }
    }
}

#[derive(PartialEq)]
enum Input {
    None,
    Query,
    Port,
    Note,
    Import,
    Merge,
    Restore,
    ExportSpec,
    GithubBackup,
    GithubSync,
    MigrateSrc,
    MigrateDst,
    ConfigVal(usize),
}

enum Confirm {
    None,
    ForgetSession { harness: String, id: String, turns: i64, memories: usize },
    DeleteMemory { id: i64, ns: String },
}

struct OutputOverlay {
    title: String,
    text: String,
    scroll: u16,
    is_err: bool,
}

/// background job for slow store / CLI operations so the UI stays responsive with live elapsed time
enum BgResult {
    Build(Result<BuildReport, String>),
    LexRebuild(Result<(), String>),
    MirrorRebuild(Result<usize, String>),
    VerifyStore(Result<(i64, xksm_verify_report), String>),
    VerifyBackup(String, Result<(i64, xksm_verify_report), String>),
    Backup(String, Result<BackupReport, String>),
    CliOverlay { title: String, refresh: bool, res: Result<String, String> },
}

struct BgJob {
    label: String,
    started: Instant,
    rx: Receiver<BgResult>,
}

struct BackupFile {
    name: String,
    path: String,
    size: u64,
    mode: u32,
    is_dir: bool,
    encrypted: bool,
}

/// one line of a memory list (session turns, namespace browser)
struct Row_ {
    id: i64,
    when: String,
    role: String,
    line: String,
    new: bool, // arrived with the latest live update
}

struct Result_ {
    when_us: i64,
    hit: Hit,
    when: String,
    harness: String,
    role: String,
    line: String,
    new: bool,
}

/// figures shown in the header and Engine / Store / Backup views, read once per store change
#[derive(Default)]
struct Snap {
    total: i64,
    built: usize,
    dim: usize,
    port: String,
    size: u64,
    mode: u32,
    engine: EngineInfo,
    threads: (i32, i32),
    auto_threads: (i32, i32),
    pq: PqStatus,
    legacy_sqlite: Option<String>,
}

struct App {
    st: Store,
    tab: Tab,
    status: String,
    help: bool,
    // live updates: the store's change counter, polled every loop
    live: bool,
    change: i64,
    next_sync: Instant,
    last_change_us: i64,
    last_delta: i64,
    snap: Snap,
    // sessions
    harnesses: Vec<String>,
    harness_ix: usize, // 0 = all
    sessions: Vec<Session>,
    sess_state: Sel,
    turns: Vec<Row_>,
    turns_of: Option<(String, String)>, // the session whose turns are shown
    turn_state: Sel,
    turns_focus: bool,
    // recall / search
    query: String,
    mode: SearchMode,
    scope: Scope,
    time_range: TimeRange,
    cross_harness: String,
    results: Vec<Result_>,
    res_state: Sel,
    // memories (namespace browser)
    nss: Vec<NsCount>,
    ns_state: Sel,
    mems: Vec<Row_>,
    mems_of: Option<String>, // the namespace whose memories are shown
    mem_state: Sel,
    mems_focus: bool,
    mems_done: bool, // every memory of the namespace is loaded
    // store / migration wizard
    migrate_src: String,
    // backup tab
    backups: Vec<BackupFile>,
    backup_state: Sel,
    last_backup: Option<(String, BackupReport)>,
    backup_verified: Option<(String, i64, xksm_verify_report)>,
    // harnesses tab (all 4 harnesses)
    harness_probes: Vec<HarnessProbe>,
    harness_probe_state: Sel,
    // config tab (all 17 fields)
    config: Config,
    saved_config: Config,
    config_path: String,
    config_state: Sel,
    // detail, overlay, input, confirm, background job
    detail: Option<Memory>,
    detail_gone: bool, // deleted by another process while open
    detail_hash: Option<HashInfo>,
    overlay: Option<OutputOverlay>,
    verified: Option<(i64, xksm_verify_report)>, // last integrity check: when, result
    sort_new: bool,                              // search results newest first instead of by relevance
    detail_scroll: u16,
    input: Input,
    buf: String,
    cursor: usize,
    confirm: Confirm,
    bg_job: Option<BgJob>,
}

fn row_of(m: &Memory) -> Row_ {
    let (_, _, role) = uri_parts(&m.uri);
    Row_ {
        id: m.id,
        when: fmt_time(m.when_us),
        role: if role.is_empty() { "-".into() } else { role },
        line: one_line(body(&m.text), 200),
        new: false,
    }
}

/// the hashes of an open memory, recomputed when it is opened (and at every live update)
struct HashInfo {
    sha256: String,
    sha256_ok: bool,
    sha3_512: String,
    sha3_ok: bool,
    source: Option<(String, i64)>,           // the source's SHA-256 (hex) and size
    file: Option<(String, Result<bool, ()>)>, // session file (relative to the root): matches the source?
}

fn hex(b: &[u8]) -> String {
    const D: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        s.push(D[(x >> 4) as usize] as char);
        s.push(D[(x & 15) as usize] as char);
    }
    s
}

fn hash_info(st: &Store, m: &Memory) -> HashInfo {
    let src = if m.source_id != 0 { st.source_sha256(m.source_id) } else { None };
    let file = match (&src, st.turn_file(m.source_id)) {
        (Some((sha, _)), Some(rel)) if m.source_id != 0 => {
            let state = Store::file_matches(&format!("{}/{rel}", memory_root()), sha);
            Some((rel, state))
        }
        _ => None,
    };
    let recomputed_sha3 = Store::sha3_512(m.text.as_bytes());
    let stored_sha3_zero = m.sha3_512.iter().all(|&b| b == 0);
    let sha3_bytes = if stored_sha3_zero { recomputed_sha3 } else { m.sha3_512 };
    HashInfo {
        sha256: hex(&m.checksum),
        sha256_ok: Store::sha256(m.text.as_bytes()) == m.checksum,
        sha3_512: hex(&sha3_bytes),
        sha3_ok: stored_sha3_zero || recomputed_sha3 == m.sha3_512,
        source: src.map(|(sha, n)| (hex(&sha), n)),
        file,
    }
}

/// the time a note or deterministic backup is stored with: now, or a fixed instant in script mode
fn clock_us() -> i64 {
    if is_deterministic() {
        1_793_887_380_000_000
    } else {
        now_us()
    }
}

fn now_us() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
}

/// a list reloaded by a live update: rows absent before are marked new (unless the list was
/// empty), the selection stays on the same memory id; a selection on the newest end stays on
/// that end as rows arrive
fn merge_rows(old: &[Row_], mut new: Vec<Row_>, sel: &mut Sel, follow_tail: bool) -> Vec<Row_> {
    let was: std::collections::HashSet<i64> = old.iter().map(|r| r.id).collect();
    let sel_id = sel.selected().and_then(|i| old.get(i)).map(|r| r.id);
    let at_end = match sel.selected() {
        Some(i) => {
            if follow_tail {
                i + 1 == old.len()
            } else {
                i == 0
            }
        }
        None => false,
    };
    if !old.is_empty() {
        for r in new.iter_mut() {
            r.new = !was.contains(&r.id);
        }
    }
    let pos = if at_end && !new.is_empty() {
        Some(if follow_tail { new.len() - 1 } else { 0 })
    } else {
        sel_id
            .and_then(|id| new.iter().position(|r| r.id == id))
            .or(if new.is_empty() {
                None
            } else {
                Some(sel.selected().unwrap_or(0).min(new.len() - 1))
            })
    };
    sel.select(pos);
    new
}

fn dir_size_bytes(p: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(rd) = std::fs::read_dir(p) {
        for ent in rd.flatten() {
            if let Ok(meta) = ent.metadata() {
                if meta.is_file() {
                    total = total.saturating_add(meta.len());
                } else if meta.is_dir() {
                    total = total.saturating_add(dir_size_bytes(&ent.path()));
                }
            }
        }
    }
    total
}

impl App {
    fn new(st: Store) -> App {
        let cfg = Store::load_config().unwrap_or_else(|_| Store::default_config());
        let cross_init = if CROSS_HARNESS_VALS.contains(&cfg.cross_harness.as_str()) {
            cfg.cross_harness.clone()
        } else {
            "off".into()
        };
        let mut cfg_sel = Sel::default();
        cfg_sel.select(Some(0));
        let mut hp_sel = Sel::default();
        hp_sel.select(Some(0));

        let mut a = App {
            st,
            tab: Tab::Sessions,
            status: "? help  q quit  Tab or 1-8 views  Enter open  a live updates on/off".into(),
            help: false,
            live: true,
            change: 0,
            next_sync: Instant::now(),
            last_change_us: 0,
            last_delta: 0,
            snap: Snap::default(),
            harnesses: vec![],
            harness_ix: 0,
            sessions: vec![],
            sess_state: Sel::default(),
            turns: vec![],
            turns_of: None,
            turn_state: Sel::default(),
            turns_focus: false,
            query: String::new(),
            mode: SearchMode::Recall,
            scope: Scope::Dialogue,
            time_range: TimeRange::All,
            cross_harness: cross_init,
            results: vec![],
            res_state: Sel::default(),
            nss: vec![],
            ns_state: Sel::default(),
            mems: vec![],
            mems_of: None,
            mem_state: Sel::default(),
            mems_focus: false,
            mems_done: false,
            migrate_src: String::new(),
            backups: vec![],
            backup_state: Sel::default(),
            last_backup: None,
            backup_verified: None,
            harness_probes: vec![],
            harness_probe_state: hp_sel,
            saved_config: cfg.clone(),
            config: cfg,
            config_path: Store::config_path(),
            config_state: cfg_sel,
            detail: None,
            detail_gone: false,
            detail_hash: None,
            overlay: None,
            verified: None,
            sort_new: false,
            detail_scroll: 0,
            input: Input::None,
            buf: String::new(),
            cursor: 0,
            confirm: Confirm::None,
            bg_job: None,
        };
        a.change = a.st.change_counter();
        a.reload_sessions();
        a.reload_ns();
        a.reload_snap();
        a.reload_backups();
        a.reload_harness_probes();
        a.load_turns(true);
        a.load_mems(true);
        a
    }

    fn start_input(&mut self, kind: Input, initial: String) {
        self.cursor = initial.len();
        self.buf = initial;
        self.input = kind;
    }

    fn current_harness(&self) -> Option<&str> {
        if self.harness_ix == 0 {
            None
        } else {
            self.harnesses.get(self.harness_ix - 1).map(|s| s.as_str())
        }
    }

    fn config_dirty(&self) -> bool {
        (0..CONFIG_FIELD_COUNT).any(|i| field_changed(&self.config, &self.saved_config, i))
    }

    fn reload_harness_probes(&mut self) {
        self.harness_probes = probe_harnesses(&self.st);
        self.harness_probe_state.clamp(self.harness_probes.len());
    }

    /// reload the session list, keeping the selected session (by harness + id)
    fn reload_sessions(&mut self) {
        let keep = self
            .sess_state
            .selected()
            .and_then(|i| self.sessions.get(i))
            .map(|s| (s.harness.clone(), s.id.clone()));
        let follow = self.sess_state.selected() == Some(0) && !self.turns_focus;
        match self.st.sessions(None) {
            Ok(all) => {
                let mut hs: Vec<String> = all.iter().map(|s| s.harness.clone()).collect();
                hs.sort();
                hs.dedup();
                self.harnesses = hs;
                if self.harness_ix > self.harnesses.len() {
                    self.harness_ix = 0;
                }
                let h = self.current_harness().map(|s| s.to_string());
                self.sessions = all
                    .into_iter()
                    .filter(|s| match h.as_deref() {
                        Some(x) => x == s.harness,
                        None => true,
                    })
                    .collect();
                let pos = if follow {
                    Some(0)
                } else {
                    keep.and_then(|(kh, ki)| {
                        self.sessions.iter().position(|s| s.harness == kh && s.id == ki)
                    })
                };
                self.sess_state.select(if self.sessions.is_empty() {
                    None
                } else {
                    Some(pos.unwrap_or(0))
                });
            }
            Err(e) => self.status = format!("sessions: {e}"),
        }
    }

    /// reload the namespace list, keeping the selected namespace
    fn reload_ns(&mut self) {
        let keep = self.ns_state.selected().and_then(|i| self.nss.get(i)).map(|n| n.ns.clone());
        match self.st.ns_counts() {
            Ok(v) => {
                self.nss = v;
                let pos = keep.and_then(|k| self.nss.iter().position(|n| n.ns == k));
                self.ns_state.select(if self.nss.is_empty() { None } else { Some(pos.unwrap_or(0)) });
            }
            Err(e) => self.status = format!("namespaces: {e}"),
        }
    }

    /// the figures of the header, Engine, Store, and Backup views
    fn reload_snap(&mut self) {
        let (built, dim) = self.st.table();
        let meta = std::fs::metadata(&self.st.path).ok();
        let engine = self.st.engine_stats().unwrap_or_default();
        let disk_size = if engine.total_disk_bytes > 0 {
            engine.total_disk_bytes
        } else {
            meta.as_ref().map(|m| m.len()).unwrap_or(0)
        };
        self.snap = Snap {
            total: self.st.count(None),
            built,
            dim,
            port: self.st.port(),
            size: disk_size,
            mode: meta
                .as_ref()
                .map(|m| {
                    use std::os::unix::fs::PermissionsExt;
                    m.permissions().mode() & 0o777
                })
                .unwrap_or(0),
            engine,
            threads: self.st.threads(),
            auto_threads: Store::auto_threads(),
            pq: probe_pq_status(),
            legacy_sqlite: detect_legacy_sqlite(),
        };
        self.change = self.st.change_counter();
    }

    /// scan $XKSM_HOME/.backups/ for local .xksm / .enc snapshots and backup directories
    fn reload_backups(&mut self) {
        let keep = self
            .backup_state
            .selected()
            .and_then(|i| self.backups.get(i))
            .map(|b| b.name.clone());
        let dir = backups_dir();
        let mut list_b = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Ok(meta) = ent.metadata() else {
                    continue;
                };
                use std::os::unix::fs::PermissionsExt;
                let mode = meta.permissions().mode() & 0o777;
                if meta.is_file() && (name.ends_with(".xksm") || name.ends_with(".enc")) {
                    list_b.push(BackupFile {
                        name: name.to_string(),
                        path: p.to_string_lossy().into_owned(),
                        size: meta.len(),
                        mode,
                        is_dir: false,
                        encrypted: name.ends_with(".enc"),
                    });
                } else if meta.is_dir() {
                    let has_manifest = p.join("manifest.txt").is_file()
                        || p.join("agents.xksm").is_file()
                        || p.join("agents.xksm.enc").is_file();
                    if has_manifest {
                        let enc = p.join("agents.xksm.enc").is_file();
                        list_b.push(BackupFile {
                            name: format!("{name}/"),
                            path: p.to_string_lossy().into_owned(),
                            size: dir_size_bytes(&p),
                            mode,
                            is_dir: true,
                            encrypted: enc,
                        });
                    }
                }
            }
        }
        list_b.sort_by(|a, b| b.name.cmp(&a.name));
        self.backups = list_b;
        let pos = keep.and_then(|k| self.backups.iter().position(|b| b.name == k));
        self.backup_state
            .select(if self.backups.is_empty() { None } else { Some(pos.unwrap_or(0)) });
    }

    fn apply_bg_result(&mut self, res: BgResult) {
        match res {
            BgResult::Build(r) => {
                self.status = match r {
                    Ok(rep) => format!(
                        "built from {} memories ({} embedded), vocabulary {}, {} non-zeros; SVD {}, total {}",
                        rep.memories,
                        rep.embedded,
                        rep.vocab,
                        rep.nnz,
                        fmt_s(rep.t_svd),
                        fmt_s(rep.t_total)
                    ),
                    Err(e) => format!("build: {e}"),
                };
                self.reload_ns();
                self.reload_snap();
            }
            BgResult::LexRebuild(r) => {
                self.status = match r {
                    Ok(()) => "rebuilt BM25 lex.inv inverted index cleanly".into(),
                    Err(e) => format!("lex rebuild: {e}"),
                };
                self.reload_snap();
            }
            BgResult::MirrorRebuild(r) => {
                self.status = match r {
                    Ok(n) => format!("mirror rebuilt: wrote {n} session files under {}", memory_root()),
                    Err(e) => format!("mirror rebuild: {e}"),
                };
                self.reload_snap();
            }
            BgResult::VerifyStore(r) => match r {
                Ok((at, rep)) => {
                    let bad = rep.memory_bad + rep.source_bad + rep.file_bad + rep.file_missing;
                    self.status = if bad == 0 {
                        format!(
                            "verified: every SHA-256 + SHA3-512 matches ({} memories, {} sources, {} files)",
                            rep.memories, rep.sources, rep.files
                        )
                    } else {
                        format!(
                            "verify: {bad} MISMATCHES (first memory {}, source {}, file of source {})",
                            rep.first_bad_memory, rep.first_bad_source, rep.first_bad_file_source
                        )
                    };
                    self.verified = Some((at, rep));
                }
                Err(e) => self.status = format!("verify: {e}"),
            },
            BgResult::VerifyBackup(path, r) => match r {
                Ok((at, rep)) => {
                    let bad = rep.memory_bad + rep.source_bad;
                    self.status = if bad == 0 {
                        format!(
                            "backup verified ({path}): {} memories, {} sources OK in {}",
                            rep.memories,
                            rep.sources,
                            fmt_s(rep.seconds)
                        )
                    } else {
                        format!(
                            "backup MISMATCH ({path}): {} memories, {} sources bad",
                            rep.memory_bad, rep.source_bad
                        )
                    };
                    self.backup_verified = Some((path, at, rep));
                }
                Err(e) => self.status = format!("verify backup {path}: {e}"),
            },
            BgResult::Backup(path, r) => match r {
                Ok(rep) => {
                    self.status = format!(
                        "backup written to {path} ({} bytes, sha256 {}, sha3 {}, {})",
                        rep.bytes,
                        take_chars(&hex(&rep.sha256), 12),
                        take_chars(&hex(&rep.sha3_512), 12),
                        fmt_s(rep.seconds)
                    );
                    self.last_backup = Some((path, rep));
                    self.reload_backups();
                    self.reload_snap();
                }
                Err(e) => self.status = format!("backup: {e}"),
            },
            BgResult::CliOverlay { title, refresh, res } => {
                match res {
                    Ok(out) => {
                        let first = out
                            .lines()
                            .find(|l| !l.trim().is_empty())
                            .unwrap_or("completed")
                            .trim();
                        self.status = format!("{title}: {}", one_line(first, 100));
                        self.overlay = Some(OutputOverlay {
                            title,
                            text: if out.trim().is_empty() {
                                "(command completed with no output)".into()
                            } else {
                                out
                            },
                            scroll: 0,
                            is_err: false,
                        });
                    }
                    Err(e) => {
                        let first = e
                            .lines()
                            .find(|l| !l.trim().is_empty())
                            .unwrap_or("failed")
                            .trim();
                        self.status = format!("{title} FAILED: {}", one_line(first, 100));
                        self.overlay = Some(OutputOverlay {
                            title: format!("{title} (FAILED)"),
                            text: e,
                            scroll: 0,
                            is_err: true,
                        });
                    }
                }
                if refresh {
                    self.reload_sessions();
                    self.reload_ns();
                    self.reload_snap();
                    self.reload_backups();
                    self.reload_harness_probes();
                    self.load_turns(true);
                    self.load_mems(true);
                }
            }
        }
    }

    /// poll background job; returns true when screen should redraw
    fn poll_bg(&mut self) -> bool {
        let Some(job) = &self.bg_job else {
            return false;
        };
        match job.rx.try_recv() {
            Ok(res) => {
                self.bg_job = None;
                self.apply_bg_result(res);
                true
            }
            Err(mpsc::TryRecvError::Empty) => true,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.bg_job = None;
                self.status = "background task terminated unexpectedly".into();
                true
            }
        }
    }

    fn spawn_bg<F>(&mut self, label: &str, f: F)
    where
        F: FnOnce() -> BgResult + Send + 'static,
    {
        if self.bg_job.is_some() {
            self.status = "a background task is already running; wait for it to finish".into();
            return;
        }
        if is_deterministic() {
            let res = f();
            self.apply_bg_result(res);
            return;
        }
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        self.bg_job = Some(BgJob { label: label.to_string(), started: Instant::now(), rx });
        self.status = format!("{label} ... 0.0 s");
    }

    fn trigger_build(&mut self) {
        let path = self.st.path.clone();
        self.spawn_bg("building word-vector table", move || {
            let r = Store::open(&path).and_then(|s| s.build());
            BgResult::Build(r)
        });
    }

    fn trigger_lex_rebuild(&mut self) {
        let path = self.st.path.clone();
        self.spawn_bg("rebuilding BM25 lex.inv", move || {
            let r = Store::open(&path).and_then(|s| s.lex_rebuild());
            BgResult::LexRebuild(r)
        });
    }

    fn trigger_mirror_rebuild(&mut self) {
        let path = self.st.path.clone();
        let root = memory_root();
        self.spawn_bg("rebuilding session mirrors", move || {
            let r = Store::open(&path).and_then(|s| s.mirror_rebuild(&root));
            BgResult::MirrorRebuild(r)
        });
    }

    fn trigger_verify_store(&mut self) {
        let path = self.st.path.clone();
        let root = memory_root();
        self.spawn_bg("verifying every SHA-256 + SHA3-512", move || {
            let r = Store::open(&path).and_then(|s| s.verify(Some(&root)).map(|rep| (clock_us(), rep)));
            BgResult::VerifyStore(r)
        });
    }

    fn trigger_doctor(&mut self) {
        let path = self.st.path.clone();
        self.spawn_bg("running xksm doctor", move || BgResult::CliOverlay {
            title: "xksm doctor".into(),
            refresh: true,
            res: Store::cli_doctor(&path),
        });
    }

    fn trigger_artichoke_bench(&mut self) {
        let path = self.st.path.clone();
        let threads = self.snap.threads.0.max(1);
        self.spawn_bg("running artichoke bench", move || BgResult::CliOverlay {
            title: format!("artichoke bench (threads={threads})"),
            refresh: false,
            res: Store::cli_artichoke_bench(&path, 100, threads),
        });
    }

    fn trigger_explain(&mut self) {
        let q = self.query.trim().to_string();
        if q.is_empty() {
            self.status = "explain: press / to enter a query first".into();
            return;
        }
        let path = self.st.path.clone();
        let harness = self.current_harness().map(|s| s.to_string());
        let cross = self.cross_harness.clone();
        let since = self.time_range.since_arg().map(|s| s.to_string());
        self.spawn_bg("running xksm explain", move || BgResult::CliOverlay {
            title: format!("xksm explain: {q}"),
            refresh: false,
            res: Store::cli_explain(&path, harness.as_deref(), &cross, since.as_deref(), &q),
        });
    }

    fn trigger_migrate(&mut self, src: String, dst: String) {
        self.spawn_bg("migrating SQLite -> Artichoke + parity check", move || {
            let port_res = Store::cli_artichoke_port(&src, &dst);
            let combined = match port_res {
                Ok(out_port) => match Store::cli_artichoke_verify_parity(&src, &dst, 50) {
                    Ok(out_ver) => Ok(format!(
                        "=== artichoke port ===\n{out_port}\n=== artichoke verify-parity (50 queries) ===\n{out_ver}"
                    )),
                    Err(err_ver) => Err(format!(
                        "=== artichoke port (OK) ===\n{out_port}\n=== artichoke verify-parity (FAILED) ===\n{err_ver}"
                    )),
                },
                Err(e) => Err(format!("=== artichoke port (FAILED) ===\n{e}")),
            };
            BgResult::CliOverlay {
                title: format!("SQLite -> Artichoke migration ({dst})"),
                refresh: true,
                res: combined,
            }
        });
    }

    fn next_backup_path(&self) -> Result<String, String> {
        let dir = backups_dir();
        ensure_private_dir(&dir).map_err(|e| format!("{dir}: {e}"))?;
        let stamp = fmt_stamp_file(clock_us());
        let base = format!("{dir}/agents-{stamp}");
        let cand = format!("{base}.xksm");
        if !Path::new(&cand).exists() {
            return Ok(cand);
        }
        for n in 2..=999 {
            let alt = format!("{base}-{n}.xksm");
            if !Path::new(&alt).exists() {
                return Ok(alt);
            }
        }
        Err("could not pick a unique backup filename".into())
    }

    fn next_encrypted_backup_dir(&self) -> Result<String, String> {
        let dir = backups_dir();
        ensure_private_dir(&dir).map_err(|e| format!("{dir}: {e}"))?;
        let stamp = fmt_stamp_file(clock_us());
        let base = format!("{dir}/cnsa2-{stamp}");
        if !Path::new(&base).exists() {
            return Ok(base);
        }
        for n in 2..=999 {
            let alt = format!("{base}-{n}");
            if !Path::new(&alt).exists() {
                return Ok(alt);
            }
        }
        Err("could not pick a unique encrypted backup dir".into())
    }

    fn trigger_backup(&mut self) {
        let dest = match self.next_backup_path() {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("backup: {e}");
                return;
            }
        };
        let path = self.st.path.clone();
        self.spawn_bg("writing live-safe backup", move || {
            let r = Store::open(&path).and_then(|s| s.backup(&dest));
            BgResult::Backup(dest, r)
        });
    }

    fn trigger_encrypted_local_backup(&mut self) {
        let dest = match self.next_encrypted_backup_dir() {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("encrypted backup: {e}");
                return;
            }
        };
        let path = self.st.path.clone();
        let pq_prefix = pq_default_prefix();
        let pub_path = format!("{pq_prefix}.pub");
        let cfg_d = config_dir();
        self.spawn_bg("writing CNSA 2.0 encrypted backup", move || {
            let mut log = String::new();
            if !Path::new(&pub_path).is_file() {
                if let Err(e) = ensure_private_dir(&cfg_d) {
                    return BgResult::CliOverlay {
                        title: "CNSA 2.0 encrypted backup".into(),
                        refresh: true,
                        res: Err(format!("{cfg_d}: {e}")),
                    };
                }
                match Store::cli_backup(&path, &["--gen-pq-key", &pq_prefix]) {
                    Ok(gen_out) => {
                        log.push_str("=== auto-generated ML-KEM-1024 keypair ===\n");
                        log.push_str(&gen_out);
                        log.push('\n');
                    }
                    Err(e) => {
                        return BgResult::CliOverlay {
                            title: "CNSA 2.0 encrypted backup".into(),
                            refresh: true,
                            res: Err(e),
                        };
                    }
                }
            }
            let res = Store::cli_backup(&path, &["--to", &dest, "--encrypt", "--pq-pub", &pub_path])
                .map(|o| format!("{log}{o}"));
            BgResult::CliOverlay {
                title: format!("CNSA 2.0 encrypted backup ({dest})"),
                refresh: true,
                res,
            }
        });
    }

    fn trigger_pq_keygen(&mut self) {
        let cfg_d = config_dir();
        if let Err(e) = ensure_private_dir(&cfg_d) {
            self.status = format!("keygen: {cfg_d}: {e}");
            return;
        }
        let prefix = pq_default_prefix();
        if Path::new(&format!("{prefix}.pub")).exists() || Path::new(&format!("{prefix}.key")).exists() {
            self.status = format!("ML-KEM-1024 keypair already exists at {prefix}.{{pub,key}}");
            return;
        }
        let path = self.st.path.clone();
        self.spawn_bg("generating ML-KEM-1024 keypair", move || BgResult::CliOverlay {
            title: "ML-KEM-1024 keygen (FIPS 203)".into(),
            refresh: true,
            res: Store::cli_backup(&path, &["--gen-pq-key", &prefix]),
        });
    }

    fn trigger_github_backup(&mut self, repo: String) {
        let path = self.st.path.clone();
        self.spawn_bg("running GitHub encrypted backup", move || {
            let res = if repo.is_empty() {
                Store::cli_backup(&path, &["--github", "--encrypt"])
            } else {
                Store::cli_backup(&path, &["--github", &repo, "--encrypt"])
            };
            BgResult::CliOverlay {
                title: format!(
                    "xksm backup --github {} --encrypt",
                    if repo.is_empty() { "(default)" } else { &repo }
                ),
                refresh: true,
                res,
            }
        });
    }

    fn trigger_github_sync(&mut self, repo: String) {
        let path = self.st.path.clone();
        self.spawn_bg("running bi-directional xksm sync", move || {
            let res = if repo.is_empty() {
                Store::cli_sync(&path, &["--encrypt"])
            } else {
                Store::cli_sync(&path, &["--github", &repo, "--encrypt"])
            };
            BgResult::CliOverlay {
                title: format!(
                    "xksm sync {}",
                    if repo.is_empty() { "--encrypt" } else { &repo }
                ),
                refresh: true,
                res,
            }
        });
    }

    fn trigger_verify_backup(&mut self) {
        let selected = self.backup_state.selected().and_then(|i| self.backups.get(i));
        if let Some(b) = selected {
            let bpath = b.path.clone();
            if b.is_dir {
                let store_path = self.st.path.clone();
                self.spawn_bg("verifying backup directory", move || BgResult::CliOverlay {
                    title: format!("xksm backup --verify {bpath}"),
                    refresh: false,
                    res: Store::cli_backup(&store_path, &["--verify", &bpath]),
                });
                return;
            }
            self.spawn_bg("verifying backup SHA-256 + SHA3-512", move || {
                let r = Store::verify_backup_path(&bpath).map(|rep| (clock_us(), rep));
                BgResult::VerifyBackup(bpath, r)
            });
            return;
        }
        let Some((bpath, _)) = self.last_backup.as_ref() else {
            self.status = "no backup file to verify (press B or b to create one first)".into();
            return;
        };
        let bpath = bpath.clone();
        self.spawn_bg("verifying backup SHA-256 + SHA3-512", move || {
            let r = Store::verify_backup_path(&bpath).map(|rep| (clock_us(), rep));
            BgResult::VerifyBackup(bpath, r)
        });
    }

    fn trigger_setup_harness(&mut self, target: &str) {
        let path = self.st.path.clone();
        let tgt = target.to_string();
        self.spawn_bg(&format!("wiring harness {tgt}"), move || BgResult::CliOverlay {
            title: format!("xksm setup {tgt}"),
            refresh: true,
            res: Store::cli_setup(&path, &tgt),
        });
    }

    fn trigger_test_harness(&mut self, target: &str) {
        let path = self.st.path.clone();
        let tgt = target.to_string();
        self.spawn_bg(&format!("testing hook {tgt}"), move || BgResult::CliOverlay {
            title: format!("xksm setup --test {tgt}"),
            refresh: false,
            res: Store::cli_setup_test(&path, &tgt),
        });
    }

    fn trigger_unwire_harness(&mut self, target: &str) {
        let path = self.st.path.clone();
        let tgt = target.to_string();
        self.spawn_bg(&format!("unwiring harness {tgt}"), move || BgResult::CliOverlay {
            title: format!("xksm setup --unwire {tgt}"),
            refresh: true,
            res: Store::cli_setup_unwire(&path, &tgt),
        });
    }

    fn cycle_backup_schedule(&mut self) {
        let cur = self.config.backup_schedule.as_str();
        let ix = BACKUP_SCHEDULE_VALS.iter().position(|&v| v == cur).unwrap_or(0);
        let next = BACKUP_SCHEDULE_VALS[(ix + 1) % BACKUP_SCHEDULE_VALS.len()];
        self.config.backup_schedule = next.to_string();
        if let Err(e) = Store::save_config(&self.config) {
            self.status = format!("schedule save failed: {e}");
            return;
        }
        self.saved_config.backup_schedule = next.to_string();
        let path = self.st.path.clone();
        let sched = next.to_string();
        self.spawn_bg(&format!("applying backup schedule ({sched})"), move || BgResult::CliOverlay {
            title: format!("xksm backup --schedule {sched}"),
            refresh: true,
            res: Store::cli_backup(&path, &["--schedule", &sched]),
        });
    }

    fn save_config_live(&mut self) {
        if let Err(e) = Store::save_config(&self.config) {
            self.status = format!("config save failed: {e}");
            return;
        }
        let (rt, et) = self.st.set_threads(self.config.threads, self.config.embed_threads);
        let pct = self.st.set_cache_percent(self.config.cache_percent);
        self.config.threads = rt;
        self.config.embed_threads = et;
        self.config.cache_percent = pct;
        self.saved_config = self.config.clone();
        if CROSS_HARNESS_VALS.contains(&self.config.cross_harness.as_str()) {
            self.cross_harness = self.config.cross_harness.clone();
        }
        self.reload_snap();
        self.status = format!(
            "saved {} (live threads={rt}/{et}, cache={pct}%)",
            self.config_path
        );
    }

    /// poll the store's change counter; when anything was committed reload everything on screen
    fn sync(&mut self, force: bool) -> bool {
        if !force && (!self.live || Instant::now() < self.next_sync) {
            return false;
        }
        let c = self.st.change_counter();
        if !force && c == self.change {
            return false;
        }
        let t0 = Instant::now();
        let before = self.snap.total;
        self.change = c;
        self.reload_sessions();
        self.reload_ns();
        self.reload_snap();
        self.reload_backups();
        self.reload_harness_probes();
        let selected = self
            .sess_state
            .selected()
            .and_then(|i| self.sessions.get(i))
            .map(|s| (s.harness.clone(), s.id.clone()));
        if self.turns_focus || (selected.is_some() && selected == self.turns_of) {
            self.load_turns(false);
        } else {
            self.load_turns(true);
        }
        if !self.mems_focus && self.selected_ns() != self.mems_of {
            self.load_mems(true);
        } else if self.mems_of.is_some() {
            self.load_mems_live();
        }
        if !self.results.is_empty() && self.input != Input::Query {
            self.search(true);
        }
        if let Some(m) = &self.detail {
            match self.st.memory(m.id) {
                Some(now) => self.detail_hash = Some(hash_info(&self.st, &now)),
                None => self.detail_gone = true,
            }
        }
        if !force {
            self.last_change_us = now_us();
            self.last_delta = self.snap.total - before;
        }
        self.next_sync = Instant::now() + t0.elapsed() * 4;
        true
    }

    fn load_turns(&mut self, fresh: bool) {
        let target = if fresh {
            let Some(i) = self.sess_state.selected() else {
                return;
            };
            let Some(s) = self.sessions.get(i) else {
                return;
            };
            (s.harness.clone(), s.id.clone())
        } else {
            match &self.turns_of {
                Some(t) => t.clone(),
                None => return,
            }
        };
        match self.st.session_memories(&target.0, &target.1) {
            Ok(ids) => {
                let rows: Vec<Row_> =
                    ids.iter().rev().filter_map(|&id| self.st.memory(id)).map(|m| row_of(&m)).collect();
                if fresh {
                    self.turns = rows;
                    self.turn_state.select(if self.turns.is_empty() { None } else { Some(0) });
                } else {
                    let old = std::mem::take(&mut self.turns);
                    self.turns = merge_rows(&old, rows, &mut self.turn_state, false);
                }
                self.turns_of = Some(target);
            }
            Err(e) => self.status = format!("turns: {e}"),
        }
    }

    fn clear_turns(&mut self) {
        self.turns.clear();
        self.turns_of = None;
        self.turns_focus = false;
        self.turn_state.select(None);
    }

    fn selected_ns(&self) -> Option<String> {
        self.ns_state.selected().and_then(|i| self.nss.get(i)).map(|n| n.ns.clone())
    }

    fn load_mems(&mut self, fresh: bool) {
        let Some(ns) = self.selected_ns() else {
            return;
        };
        if fresh {
            self.mems.clear();
            self.mems_done = false;
        }
        if self.mems_done {
            return;
        }
        match self.st.memory_ids(Some(&ns), self.mems.len(), PAGE) {
            Ok(ids) => {
                self.mems_done = ids.len() < PAGE;
                let mut rows: Vec<Row_> =
                    ids.iter().filter_map(|&id| self.st.memory(id)).map(|m| row_of(&m)).collect();
                self.mems.append(&mut rows);
                if fresh {
                    self.mem_state.select(if self.mems.is_empty() { None } else { Some(0) });
                }
                self.mems_of = Some(ns.clone());
                if !fresh {
                    self.status = format!(
                        "{ns}: {} memories shown{}",
                        self.mems.len(),
                        if self.mems_done { "" } else { " (more below)" }
                    );
                }
            }
            Err(e) => self.status = format!("memories: {e}"),
        }
    }

    fn load_mems_live(&mut self) {
        let Some(ns) = self.mems_of.clone() else {
            return;
        };
        let want = self.mems.len().max(PAGE);
        if let Ok(ids) = self.st.memory_ids(Some(&ns), 0, want) {
            self.mems_done = ids.len() < want;
            let rows: Vec<Row_> =
                ids.iter().filter_map(|&id| self.st.memory(id)).map(|m| row_of(&m)).collect();
            let old = std::mem::take(&mut self.mems);
            self.mems = merge_rows(&old, rows, &mut self.mem_state, false);
        }
    }

    fn clear_mems(&mut self) {
        self.mems.clear();
        self.mems_of = None;
        self.mems_focus = false;
        self.mem_state.select(None);
    }

    fn scope_ns(&self) -> Vec<Option<String>> {
        if self.scope == Scope::Everything {
            return vec![None];
        }
        let hs: Vec<String> = if self.cross_harness == "all" {
            self.harnesses.clone()
        } else {
            match self.current_harness() {
                Some(h) => vec![h.to_string()],
                None => self.harnesses.clone(),
            }
        };
        let mut v = vec![];
        for h in hs {
            if self.scope == Scope::WithTrace {
                v.push(Some(format!("{h}-trace")));
            }
            v.push(Some(h));
        }
        if v.is_empty() {
            v.push(None);
        }
        v
    }

    fn run_search(&mut self) {
        self.search(false);
    }

    fn search(&mut self, live: bool) {
        if self.query.trim().is_empty() {
            return;
        }
        let t0 = Instant::now();
        let after_us = self.time_range.after_us(clock_us());
        let recency = self.config.recency_days;
        let mut hits: Vec<Hit> = vec![];
        for ns in self.scope_ns() {
            let r = match self.mode {
                SearchMode::Recall => {
                    self.st.recall_opts(&self.query, ns.as_deref(), 30, after_us, 0, recency)
                }
                SearchMode::Words => self.st.words(&self.query, ns.as_deref(), 30),
            };
            match r {
                Ok(mut v) => hits.append(&mut v),
                Err(e) => {
                    self.status = format!("search: {e}");
                    return;
                }
            }
        }
        hits.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(30);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let was: std::collections::HashSet<i64> = self.results.iter().map(|r| r.hit.id).collect();
        let sel_id = self.res_state.selected().and_then(|i| self.results.get(i)).map(|r| r.hit.id);
        self.results = hits
            .into_iter()
            .filter_map(|h| {
                let m = self.st.memory(h.id)?;
                if after_us > 0 && m.when_us != i64::MIN && m.when_us < after_us {
                    return None;
                }
                let (har, _, role) = uri_parts(&m.uri);
                Some(Result_ {
                    when_us: m.when_us,
                    when: fmt_time(m.when_us),
                    harness: if har.is_empty() { m.ns.clone() } else { har },
                    role: if role.is_empty() { "-".into() } else { role },
                    line: one_line(body(&m.text), 200),
                    new: live && !was.contains(&h.id),
                    hit: h,
                })
            })
            .collect();
        if self.sort_new {
            self.results
                .sort_by(|x, y| y.when_us.cmp(&x.when_us).then(y.hit.id.cmp(&x.hit.id)));
        }
        let pos = if live {
            sel_id.and_then(|id| self.results.iter().position(|r| r.hit.id == id))
        } else {
            None
        };
        self.res_state
            .select(if self.results.is_empty() { None } else { Some(pos.unwrap_or(0)) });
        if !live {
            self.status = format!(
                "{} results in {} ({}, {}, {}, cross={})",
                self.results.len(),
                fmt_ms(ms),
                if self.mode == SearchMode::Recall {
                    "recall: BM25 + F16 VEX"
                } else {
                    "words: BM25"
                },
                scope_name(self.scope),
                self.time_range.label(),
                self.cross_harness
            );
        }
    }

    fn open_detail(&mut self, id: i64) {
        self.detail = self.st.memory(id);
        self.detail_hash = self.detail.as_ref().map(|m| hash_info(&self.st, m));
        self.detail_scroll = 0;
        self.detail_gone = false;
    }

    fn embed_new(&mut self, what: String) {
        self.status = match self.st.update() {
            Ok(n) => format!("{what}; {n} new memories embedded"),
            Err(e) => format!("{what}; not embedded yet ({e})"),
        };
    }

    fn export_session(&mut self) {
        let Some(i) = self.sess_state.selected() else {
            self.status = "export: no session selected".into();
            return;
        };
        let Some(s) = self.sessions.get(i).cloned() else {
            self.status = "export: no session selected".into();
            return;
        };
        let ids = match self.st.session_memories(&s.harness, &s.id) {
            Ok(v) => v,
            Err(e) => {
                self.status = format!("export: {e}");
                return;
            }
        };
        let dir = exports_dir();
        if let Err(e) = ensure_private_dir(&dir) {
            self.status = format!("export {dir}: {e}");
            return;
        }
        let safe_h = sanitize_component(&s.harness, 32);
        let safe_s = sanitize_component(&take_chars(&s.id, 12), 12);
        let path = format!("{dir}/xksm-export-{safe_h}-{safe_s}.md");
        let mut out = format!(
            "# {} session {}\n\n{} turns, {} .. {}{}\n",
            s.harness,
            s.id,
            s.turns,
            fmt_time(s.first_us),
            fmt_time(s.last_us),
            if s.cwd.is_empty() { String::new() } else { format!(", {}", s.cwd) }
        );
        for id in &ids {
            if let Some(m) = self.st.memory(*id) {
                let (_, _, role) = uri_parts(&m.uri);
                out.push_str(&format!("\n## {} | {}\n\n{}\n", fmt_time(m.when_us), role, body(&m.text)));
            }
        }
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let r = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&path)
            .and_then(|mut f| f.write_all(out.as_bytes()));
        match r {
            Ok(()) => {
                let _ = term::chmod_file(&path, 0o600);
                self.status = format!(
                    "exported {} memories to {path} ({} bytes, mode 600)",
                    ids.len(),
                    out.len()
                );
            }
            Err(e) => self.status = format!("export {path}: {e}"),
        }
    }
}

fn scope_name(s: Scope) -> &'static str {
    match s {
        Scope::Dialogue => "dialogue",
        Scope::WithTrace => "dialogue + trace",
        Scope::Everything => "everything",
    }
}

fn move_sel(state: &mut Sel, len: usize, delta: i64) {
    if len == 0 {
        state.select(None);
        return;
    }
    let cur = state.selected().unwrap_or(0) as i64;
    let next = (cur + delta).clamp(0, len as i64 - 1);
    state.select(Some(next as usize));
}

// ---- drawing ------------------------------------------------------------------------------------
const BORDER: Style = Style::fg(DARK);

fn role_color(role: &str) -> u8 {
    match role {
        "user" => GREEN,
        "assistant" => CYAN,
        "thinking" => MAGENTA,
        "note" => YELLOW,
        _ => GRAY,
    }
}

fn seg(s: impl Into<String>, st: Style) -> (String, Style) {
    (s.into(), st)
}

fn draw(scr: &mut Screen, a: &mut App) {
    scr.clear();
    if scr.w < 80 || scr.h < 20 {
        let msg = format!("terminal too small: {}x{}, needs 80x20", scr.w, scr.h);
        let x = scr.w.saturating_sub(msg.len() as u16) / 2;
        scr.text(x, scr.h / 2, &msg, scr.w, Style::fg(YELLOW).bold());
        return;
    }
    let (top, rest) = scr.area().split_v(3);
    let (mid, bottom) = rest.split_v(rest.h.saturating_sub(2));
    let harness = a.current_harness().unwrap_or("all harnesses").to_string();
    let live = if !a.live {
        "live off".to_string()
    } else if a.last_change_us == 0 {
        "live".to_string()
    } else {
        let d = a.last_delta;
        let delta = if d == 0 { String::new() } else { format!(" {d:+}") };
        let clock = if is_deterministic() {
            "##:##:##".to_string()
        } else {
            fmt_hms(a.last_change_us)
        };
        format!("live, last change {clock}{delta}")
    };
    scr.boxed(
        top,
        &format!("XKS-Memory  [{harness}]  {} memories  {live}  {}", a.snap.total, a.st.path),
        BORDER,
    );
    let inner = top.inner();
    let right = inner.x + inner.w;
    let compact = top.w < 96;
    let mut x = if compact { inner.x } else { inner.x + 1 };
    let sep = if compact { "|" } else { " | " };
    for (i, name) in TAB_NAMES.iter().enumerate() {
        let rem = right.saturating_sub(x);
        if rem == 0 {
            break;
        }
        let st = if TABS[i] == a.tab { Style::fg(CYAN).bold() } else { Style::default() };
        x += scr.text(x, inner.y, name, rem, st);
        if i + 1 < TAB_NAMES.len() {
            let rem_sep = right.saturating_sub(x);
            if rem_sep == 0 {
                break;
            }
            x += scr.text(x, inner.y, sep, rem_sep, Style::fg(DARK));
        }
    }
    match a.tab {
        Tab::Sessions => draw_sessions(scr, a, mid),
        Tab::Recall => draw_recall(scr, a, mid),
        Tab::Memories => draw_memories(scr, a, mid),
        Tab::Engine => draw_engine(scr, a, mid),
        Tab::Store => draw_store(scr, a, mid),
        Tab::Backup => draw_backup(scr, a, mid),
        Tab::Harnesses => draw_harnesses(scr, a, mid),
        Tab::Config => draw_config(scr, a, mid),
    }
    let keys = if a.input != Input::None {
        "type, Left/Right/Home/End move, Backspace/Del/Ctrl-W/Ctrl-U edit, Enter accept, Esc cancel"
    } else if !matches!(a.confirm, Confirm::None) {
        "y confirm, any other key cancels"
    } else if a.overlay.is_some() {
        "j k / PgUp PgDn / Home End scroll  Esc or q close"
    } else if a.detail.is_some() {
        "j k / PgUp PgDn scroll  y copy text  d delete this memory  Esc close"
    } else {
        match a.tab {
            Tab::Sessions => "Enter turns/open  Left back  h harness  x forget  e export  n note  ? help",
            Tab::Recall => "/ query  E explain  m recall|words  s scope  t time  c cross  o order  h harness  Enter open  d del",
            Tab::Memories => "Enter memories/open  Left back  d delete  i import file  n note  ? help",
            Tab::Engine => "B build model  U update fold-in  L rebuild lex.inv  P set port  T artichoke bench  ? help",
            Tab::Store => "V verify SHA-256+SHA3-512  W mirror rebuild  D xksm doctor  M SQLite->Artichoke migrate  ? help",
            Tab::Backup => "b enc backup  B snapshot  g GitHub  s sync  e export  k PQ keygen  c schedule  r restore  m merge  V verify",
            Tab::Harnesses => "Enter/w wire  a wire all  t test hook  u unwire  p pause  d doctor  ? help",
            Tab::Config => "Up/Down field  Left/Right or -/+ adjust  Enter edit  a auto-threads  r defaults  s save+apply  ? help",
        }
    };
    let status_line = match &a.bg_job {
        Some(job) => format!("{} ... {:.1} s", job.label, job.started.elapsed().as_secs_f64()),
        None => a.status.clone(),
    };
    scr.text(bottom.x, bottom.y, &status_line, bottom.w, Style::fg(YELLOW));
    scr.text(bottom.x, bottom.y + 1, keys, bottom.w, Style::fg(DARK));
    if let Some(m) = &a.detail {
        draw_detail(scr, m, &mut a.detail_scroll, a.detail_gone, a.detail_hash.as_ref());
    }
    if let Some(ov) = &mut a.overlay {
        draw_overlay(scr, ov);
    }
    match a.input {
        Input::Query => draw_input(scr, "recall query (Enter searches, E explains gates)", &a.buf, a.cursor),
        Input::Port => draw_input(scr, "semantic port file path (tools/port_build output)", &a.buf, a.cursor),
        Input::Note => draw_input(
            scr,
            "note (stored in namespace notes with the current time)",
            &a.buf,
            a.cursor,
        ),
        Input::Import => {
            let ns = import_ns(a);
            draw_input(
                scr,
                &format!("file to import into namespace {ns} (text, Markdown, JSON, JSONL, CSV)"),
                &a.buf,
                a.cursor,
            );
        }
        Input::Merge => draw_input(
            scr,
            "backup path or --github OWNER/REPO to merge (dedup by namespace + SHA-256)",
            &a.buf,
            a.cursor,
        ),
        Input::Restore => draw_input(
            scr,
            "restore source (DIR, FILE, or --github OWNER/REPO; merges safely into store)",
            &a.buf,
            a.cursor,
        ),
        Input::ExportSpec => draw_input(
            scr,
            "export spec: <jsonl|md|tree|db> [enc|plain] [dest_path]",
            &a.buf,
            a.cursor,
        ),
        Input::GithubBackup => draw_input(
            scr,
            "GitHub private backup repo (OWNER/REPO; saved to config.ini)",
            &a.buf,
            a.cursor,
        ),
        Input::GithubSync => draw_input(
            scr,
            "GitHub private sync repo (OWNER/REPO; saved to config.ini)",
            &a.buf,
            a.cursor,
        ),
        Input::MigrateSrc => draw_input(
            scr,
            "SQLite -> Artichoke wizard (1/2): source legacy .xksm SQLite path",
            &a.buf,
            a.cursor,
        ),
        Input::MigrateDst => draw_input(
            scr,
            "SQLite -> Artichoke wizard (2/2): destination Artichoke directory",
            &a.buf,
            a.cursor,
        ),
        Input::ConfigVal(idx) => {
            let meta = &CONFIG_FIELDS[idx.min(CONFIG_FIELD_COUNT - 1)];
            draw_input(
                scr,
                &format!("config {} ({}): {}", meta.key, meta.range, meta.desc),
                &a.buf,
                a.cursor,
            );
        }
        Input::None => {}
    }
    match &a.confirm {
        Confirm::ForgetSession { harness, id, turns, memories } => draw_confirm(
            scr,
            &format!(
                "Forget {harness} session {id} ({turns} turns, {memories} memories)? Every memory of it is deleted (secure delete). y / n"
            ),
        ),
        Confirm::DeleteMemory { id, ns } => draw_confirm(
            scr,
            &format!("Delete memory {id} (1 memory in namespace {ns})? Secure delete. y / n"),
        ),
        Confirm::None => {}
    }
    if a.help {
        draw_help(scr);
    }
}

fn import_ns(a: &App) -> String {
    let harness_ns =
        |ns: &str| a.harnesses.iter().any(|h| ns == h || ns.strip_suffix("-trace") == Some(h.as_str()));
    match (a.tab, a.selected_ns()) {
        (Tab::Memories, Some(ns)) if !harness_ns(&ns) => ns,
        _ => "documents".into(),
    }
}

fn draw_onboarding(scr: &mut Screen, area: Rect) {
    scr.boxed(area, "Welcome to XKS-Memory (0 memories stored)", Style::fg(CYAN));
    let i = area.inner();
    let lines = [
        "Your local Artichoke memory store is empty and ready on this machine (private mode).",
        "",
        "Quick start inside this 8-tab control center (no LLM required):",
        "  n           Add your first timestamped note right here",
        "  3 then i    Import a text, Markdown, JSON, JSONL, or CSV file",
        "  5 then M    Migrate a legacy SQLite .xksm store to Artichoke + parity check",
        "  6           Backup & CNSA 2.0: ML-KEM-1024 keygen, encrypted backup, GitHub sync",
        "  7           Harnesses: detect & wire Claude Code, AGY, omp, Cursor with 1 key",
        "  8           Config: edit all 17 config.ini settings & auto-scale CPU threads",
        "",
        "Equivalent CLI commands:",
        "  xksm doctor                 Verify binary, hooks, SIMD tier, and permissions",
        "  xksm setup all              Wire all installed agent harnesses automatically",
        "  xksm backup --github        Create an enforced-private GitHub backup repo",
    ];
    for (k, line) in lines.iter().enumerate() {
        let y = i.y + k as u16;
        if y >= i.y + i.h {
            break;
        }
        let st = if k == 2 || k == 10 { Style::fg(CYAN).bold() } else { Style::default() };
        scr.text(i.x + 1, y, line, i.w.saturating_sub(2), st);
    }
}

fn rows_items(rows: &[Row_]) -> Vec<Item> {
    rows.iter()
        .map(|r| {
            vec![vec![
                if r.new { seg("+", Style::fg(YELLOW).bold()) } else { seg(" ", Style::default()) },
                seg(format!("{} ", take_chars(&r.when, 23)), Style::fg(DARK)),
                seg(format!("{:<11} ", r.role), Style::fg(role_color(&r.role))),
                seg(r.line.clone(), Style::default()),
            ]]
        })
        .collect()
}

fn draw_sessions(scr: &mut Screen, a: &mut App, area: Rect) {
    if a.snap.total == 0 && a.sessions.is_empty() {
        draw_onboarding(scr, area);
        return;
    }
    let (left, right) = area.split_h(42);
    let items: Vec<Item> = a
        .sessions
        .iter()
        .map(|s| {
            vec![
                vec![
                    seg(format!("{:<12}", s.harness), Style::fg(CYAN)),
                    seg(format!(" {}", one_line(&s.id, 40)), Style::default()),
                ],
                vec![seg(
                    format!(
                        "{} turns  {} .. {}  {}",
                        s.turns,
                        fmt_time(s.first_us),
                        fmt_hms(s.last_us),
                        one_line(&s.cwd, 40)
                    ),
                    Style::fg(GRAY),
                )],
            ]
        })
        .collect();
    scr.boxed(left, &format!("Sessions ({})", a.sessions.len()), BORDER);
    list(scr, left.inner(), &items, &mut a.sess_state, !a.turns_focus);
    let rt = if a.turns.is_empty() {
        "Turns (Enter on a session)".to_string()
    } else {
        format!("Turns ({})", a.turns.len())
    };
    scr.boxed(right, &rt, BORDER);
    list(scr, right.inner(), &rows_items(&a.turns), &mut a.turn_state, a.turns_focus);
}

fn rank(r: usize) -> String {
    if r == 0 {
        "-".into()
    } else {
        r.to_string()
    }
}

fn draw_recall(scr: &mut Screen, a: &mut App, area: Rect) {
    let (q, res) = area.split_v(3);
    let mode = if a.mode == SearchMode::Recall {
        "recall: BM25 + F16 VEX"
    } else {
        "words: BM25"
    };
    scr.boxed(
        q,
        &format!(
            "Query  [{mode}]  [scope: {}]  [time: {}]  [cross: {}]  (E: explain gates)",
            scope_name(a.scope),
            a.time_range.label(),
            a.cross_harness
        ),
        BORDER,
    );
    let qi = q.inner();
    let used = scr.text(qi.x, qi.y, "> ", 2, Style::fg(CYAN));
    scr.text(qi.x + used, qi.y, &a.query, qi.w.saturating_sub(used), Style::default());
    let items: Vec<Item> = a
        .results
        .iter()
        .map(|r| {
            let score = if a.mode == SearchMode::Recall {
                format!(
                    "rrf {:.4}  lex #{}  vec #{} cos {:.3}",
                    r.hit.score,
                    rank(r.hit.lexical_rank),
                    rank(r.hit.vector_rank),
                    r.hit.vector_score
                )
            } else {
                format!("bm25 {:.2}", r.hit.score)
            };
            vec![
                vec![
                    if r.new { seg("+", Style::fg(YELLOW).bold()) } else { seg(" ", Style::default()) },
                    seg(format!("{} ", r.when), Style::fg(DARK)),
                    seg(format!("{} ", r.harness), Style::fg(CYAN)),
                    seg(format!("{} ", r.role), Style::fg(role_color(&r.role))),
                    seg(score, Style::fg(GRAY)),
                ],
                vec![seg(r.line.clone(), Style::default())],
            ]
        })
        .collect();
    let order = if a.sort_new { "newest first" } else { "best first" };
    scr.boxed(res, &format!("Results ({}, {order})", a.results.len()), BORDER);
    list(scr, res.inner(), &items, &mut a.res_state, true);
}

fn draw_memories(scr: &mut Screen, a: &mut App, area: Rect) {
    if a.snap.total == 0 && a.nss.is_empty() {
        draw_onboarding(scr, area);
        return;
    }
    let (left, right) = area.split_h(34);
    let items: Vec<Item> = a
        .nss
        .iter()
        .map(|n| {
            let pct = if n.memories > 0 { n.embedded as f64 * 100.0 / n.memories as f64 } else { 0.0 };
            vec![vec![
                seg(format!("{:<22}", n.ns), Style::fg(CYAN)),
                seg(format!("{:>9}", n.memories), Style::default()),
                seg(format!("  {pct:>6.2} % embedded"), Style::fg(GRAY)),
            ]]
        })
        .collect();
    scr.boxed(left, &format!("Namespaces ({})", a.nss.len()), BORDER);
    list(scr, left.inner(), &items, &mut a.ns_state, !a.mems_focus);
    let t = match a.selected_ns() {
        Some(ns) if !a.mems.is_empty() => format!(
            "{ns}: newest first ({}{})",
            a.mems.len(),
            if a.mems_done { "" } else { "+" }
        ),
        Some(_) => "Memories (Enter on a namespace)".to_string(),
        None => "Memories".to_string(),
    };
    scr.boxed(right, &t, BORDER);
    list(scr, right.inner(), &rows_items(&a.mems), &mut a.mem_state, a.mems_focus);
}

fn draw_engine(scr: &mut Screen, a: &mut App, area: Rect) {
    let top_h = 12u16.min(area.h.saturating_sub(4));
    let (info, cov) = area.split_v(top_h);
    let e = &a.snap.engine;
    let engine_name = if e.engine.is_empty() { "artichoke-v1" } else { &e.engine };
    let simd_name = if e.simd.is_empty() { Store::simd_name() } else { e.simd.clone() };
    let l3_ok = e.vec_slab_bytes < L3_RESIDENCY_BYTES;
    let (built, dim) = (a.snap.built, a.snap.dim);
    let growth = if built > 0 { (a.snap.total as f64 / built as f64 - 1.0) * 100.0 } else { 0.0 };
    let (rt, et) = a.snap.threads;
    let (ar, ae) = a.snap.auto_threads;
    let port = if a.snap.port.is_empty() {
        "none recorded (P sets one)".to_string()
    } else {
        a.snap.port.clone()
    };

    scr.boxed(info, "Semantic & Artichoke Engine", BORDER);
    let i = info.inner();
    let rows: [(&str, String, Style); 10] = [
        (
            "Engine / SIMD   ",
            format!(
                "{engine_name}   F16 VEX SIMD: {simd_name}   gen {}   schema {}",
                e.generation,
                a.st.schema()
            ),
            Style::fg(CYAN),
        ),
        (
            "vectors.f16     ",
            format!(
                "{} vecs x dim={} (stride {} u16)   {}   L3-resident (< 32 MiB): {}",
                e.vec_count,
                e.vec_dim,
                e.vec_stride_u16,
                fmt_mib(e.vec_slab_bytes),
                if l3_ok { "YES" } else { "NO (exceeds 32 MiB)" }
            ),
            Style::fg(if l3_ok { GREEN } else { YELLOW }),
        ),
        (
            "meta_hot.idx    ",
            format!(
                "{}   ({} active / {} slots, {} sources)",
                fmt_mib(e.meta_hot_bytes),
                e.memories_active,
                e.memories_slots,
                e.sources_count
            ),
            Style::default(),
        ),
        (
            "text.slab       ",
            format!("{}   total disk: {}", fmt_mib(e.text_slab_bytes), fmt_mib(e.total_disk_bytes)),
            Style::default(),
        ),
        (
            "vocab.f16       ",
            format!(
                "{} words ({})   built from {} memories (dim {}, growth {:+.1} %)",
                e.vocab_words,
                fmt_mib(e.vocab_bytes),
                built,
                dim,
                growth
            ),
            Style::default(),
        ),
        (
            "lex.inv BM25    ",
            format!(
                "{}   ({} indexed slots, {} live tail slots)",
                fmt_mib(e.lex_bytes),
                e.lex_indexed_slots,
                e.lex_tail_slots
            ),
            Style::default(),
        ),
        (
            "Worker threads  ",
            format!(
                "active: recall {rt} / embed {et}   auto-detect: recall {ar} / embed {ae} (scales up to 64C/128T)"
            ),
            Style::fg(GREEN),
        ),
        ("Semantic port   ", port, Style::fg(GRAY)),
        (
            "Actions         ",
            "B build semantic model   U update fold-in   L rebuild lex.inv   P set port   T live artichoke bench".into(),
            Style::fg(YELLOW),
        ),
        (
            "Architecture    ",
            "count-based PPMI + randomized SVD + F16 VEX SIMD scan + native BM25 inverted index (zero SQLite)".into(),
            Style::fg(DARK),
        ),
    ];
    for (k, (head, text, st)) in rows.iter().enumerate() {
        let y = i.y + k as u16;
        if y >= i.y + i.h {
            break;
        }
        let used = scr.text(i.x, y, head, i.w, Style::default().bold());
        scr.text(i.x + used, y, text, i.w.saturating_sub(used), *st);
    }

    scr.boxed(
        cov,
        "Namespace vector coverage (memories without a vector have no word known to vocab.f16)",
        BORDER,
    );
    let c = cov.inner();
    if c.h == 0 {
        return;
    }
    let cols = [0u16, c.w * 40 / 100, c.w * 60 / 100, c.w * 80 / 100];
    let head = ["namespace", "memories", "embedded", "coverage"];
    for (j, h) in head.iter().enumerate() {
        scr.text(c.x + cols[j], c.y, h, c.w / 4, Style::default().bold());
    }
    for (k, n) in a.nss.iter().enumerate().take(c.h.saturating_sub(1) as usize) {
        let pct = if n.memories > 0 { n.embedded as f64 * 100.0 / n.memories as f64 } else { 0.0 };
        let vals = [n.ns.clone(), n.memories.to_string(), n.embedded.to_string(), format!("{pct:.2} %")];
        for (j, v) in vals.iter().enumerate() {
            scr.text(c.x + cols[j], c.y + 1 + k as u16, v, c.w / 4, Style::default());
        }
    }
}

fn draw_store(scr: &mut Screen, a: &mut App, area: Rect) {
    let (info, ops) = area.split_v(9);
    let ci = a.st.cache();
    let (size, mode) = (a.snap.size, a.snap.mode);
    let private = mode & 0o077 == 0;
    let eng = if a.snap.engine.engine.is_empty() {
        "artichoke-v1"
    } else {
        &a.snap.engine.engine
    };
    scr.boxed(info, "Store Health & Integrity", BORDER);
    let i = info.inner();
    let lines = [
        format!("store {}   session mirrors {}", a.st.path, memory_root()),
        format!(
            "engine {eng}, library {}, schema {}, SIMD {}, total disk {}",
            Store::version(),
            a.st.schema(),
            Store::simd_name(),
            fmt_mib(size)
        ),
        format!(
            "{} active memories, {} sessions, generation {}, threads {}/{}",
            a.snap.total,
            a.sessions.len(),
            a.snap.engine.generation,
            a.snap.threads.0,
            a.snap.threads.1
        ),
        format!(
            "RAM cache: {} % of records, capacity {}, resident {}, {:.2} MiB, hits {}, misses {}",
            ci.percent,
            ci.capacity,
            ci.resident,
            ci.bytes as f64 / (1024.0 * 1024.0),
            ci.hits,
            ci.misses
        ),
    ];
    for (k, l) in lines.iter().enumerate() {
        if i.y + k as u16 >= i.y + i.h {
            break;
        }
        scr.text(i.x, i.y + k as u16, l, i.w, Style::default());
    }
    if i.h > 4 {
        scr.text(
            i.x,
            i.y + 4,
            &format!(
                "everything stays local; store permissions mode {mode:o}: {}",
                if private {
                    "private to this user"
                } else {
                    "READABLE BY OTHER USERS (chmod 700/600 it)"
                }
            ),
            i.w,
            Style::fg(if private { GREEN } else { RED }),
        );
    }
    let integrity = match &a.verified {
        None => (
            "integrity: V recomputes SHA-256 + SHA3-512 of every memory, source, and session mirror file".to_string(),
            Style::fg(GRAY),
        ),
        Some((at, r)) => {
            let clock = if is_deterministic() {
                "##:##:##".to_string()
            } else {
                fmt_hms(*at)
            };
            let bad = r.memory_bad + r.source_bad + r.file_bad + r.file_missing;
            let text = format!(
                "integrity {clock}: {} memories, {} sources, {} session files: {} in {}",
                r.memories,
                r.sources,
                r.files,
                if bad == 0 {
                    "every SHA-256 + SHA3-512 matches".to_string()
                } else {
                    format!(
                        "MISMATCH: {} memories, {} sources, {} files differ, {} files missing",
                        r.memory_bad, r.source_bad, r.file_bad, r.file_missing
                    )
                },
                fmt_s(r.seconds)
            );
            (text, if bad == 0 { Style::fg(GREEN) } else { Style::fg(RED).bold() })
        }
    };
    if i.h > 5 {
        scr.text(i.x, i.y + 5, &integrity.0, i.w, integrity.1);
    }

    scr.boxed(ops, "Maintenance & SQLite -> Artichoke Migration Wizard", BORDER);
    let o = ops.inner();
    let legacy_line = match &a.snap.legacy_sqlite {
        Some(p) => (
            format!("Legacy SQLite store detected: {p} (press M to port + verify-parity into Artichoke)"),
            Style::fg(YELLOW).bold(),
        ),
        None => (
            "Legacy SQLite store: none detected in ROOT/.index/agents.xksm (press M to migrate any .xksm path)".into(),
            Style::fg(GREEN),
        ),
    };
    let op_lines: [(String, Style); 7] = [
        legacy_line,
        (String::new(), Style::default()),
        (
            "  V   Verify Integrity        Recompute SHA-256 & SHA3-512 over all memories, sources, and mirror files".into(),
            Style::fg(CYAN),
        ),
        (
            "  W   Mirror Rebuild          Rewrite readable ~/XKS-memories/<harness>/<session>/*.md turn files".into(),
            Style::fg(CYAN),
        ),
        (
            "  D   Run xksm doctor         Full diagnostic audit (binary, permissions, integrity, semantic, harnesses)".into(),
            Style::fg(CYAN),
        ),
        (
            "  M   Migration Wizard        Interactive SQLite (.xksm) -> Artichoke (`artichoke port` + `verify-parity`)".into(),
            Style::fg(CYAN),
        ),
        (
            "  7   Harnesses Tab           Manage Claude Code, AGY, omp, and Cursor setup & logging pause state".into(),
            Style::fg(GRAY),
        ),
    ];
    for (k, (txt, st)) in op_lines.iter().enumerate() {
        let y = o.y + k as u16;
        if y >= o.y + o.h {
            break;
        }
        scr.text(o.x, y, txt, o.w, *st);
    }
}

fn draw_backup(scr: &mut Screen, a: &mut App, area: Rect) {
    let top_h = 11u16.min(area.h.saturating_sub(4));
    let (info, list_area) = area.split_v(top_h);
    scr.boxed(info, "Backup and Export -- CNSA 2.0 & GitHub Sync", BORDER);
    let i = info.inner();
    let bdir = backups_dir();
    let edir = exports_dir();

    let pq = &a.snap.pq;
    let pq_line = if pq.has_pub && pq.has_key {
        let priv_ok = pq.key_mode & 0o077 == 0;
        (
            format!(
                "PQ keypair: READY (ML-KEM-1024 + ChaCha20-Poly1305)  pub={}  key={} (mode {:o}{})",
                pq.pub_path,
                pq.key_path,
                pq.key_mode,
                if priv_ok { "" } else { " CHMOD 600" }
            ),
            Style::fg(if priv_ok { GREEN } else { RED }),
        )
    } else if !pq.cached_keys.is_empty() {
        (
            format!(
                "PQ keypair: cached escrow key ({})  (press k to also create {} / {})",
                pq.cached_keys[0], pq.pub_path, pq.key_path
            ),
            Style::fg(GREEN),
        )
    } else {
        (
            format!(
                "PQ keypair: NOT GENERATED ({} / {})  press k to generate ML-KEM-1024 keypair",
                pq.pub_path, pq.key_path
            ),
            Style::fg(YELLOW),
        )
    };

    let gh_repo = a.config.github_repo.trim();
    let gh_line = if gh_repo.is_empty() {
        (
            "GitHub repo: (not configured; press g/s to set OWNER/REPO, or edit in Tab 8 Config; xksm backup --github)".into(),
            Style::fg(GRAY),
        )
    } else {
        let safe = gh_repo.replace('/', "_");
        let cached = pq.cached_keys.iter().any(|k| k.starts_with(&safe));
        (
            format!(
                "GitHub repo: {gh_repo}   private key escrow: {gh_repo}-keys ({})   xksm backup --github",
                if cached { "local cache OK" } else { "auto-provisioned on g/s" }
            ),
            Style::fg(CYAN),
        )
    };

    let sched = if a.config.backup_schedule.is_empty() {
        "off"
    } else {
        &a.config.backup_schedule
    };
    let sched_line = (
        format!("Schedule: {sched} (c cycles off|hourly|daily|weekly)   backups: {bdir}   exports: {edir}"),
        Style::default(),
    );

    let last_line = match &a.last_backup {
        Some((p, rep)) => (
            format!(
                "last backup: {p} ({:.2} MB, sha256 {}, sha3 {}, {})",
                rep.bytes as f64 / 1e6,
                take_chars(&hex(&rep.sha256), 12),
                take_chars(&hex(&rep.sha3_512), 12),
                fmt_s(rep.seconds)
            ),
            Style::fg(GREEN),
        ),
        None => (
            "last backup: none this session (b CNSA 2.0 encrypted backup, B fast live-safe snapshot)".into(),
            Style::fg(GRAY),
        ),
    };

    let ver_line = match &a.backup_verified {
        Some((p, at, rep)) => {
            let clock = if is_deterministic() { "##:##:##".into() } else { fmt_hms(*at) };
            let bad = rep.memory_bad + rep.source_bad;
            (
                format!(
                    "backup verify {clock} ({p}): {} memories, {} sources: {} in {}",
                    rep.memories,
                    rep.sources,
                    if bad == 0 { "OK" } else { "MISMATCH" },
                    fmt_s(rep.seconds)
                ),
                if bad == 0 { Style::fg(GREEN) } else { Style::fg(RED).bold() },
            )
        }
        None => (
            "backup verify: V verifies selected backup snapshot or encrypted backup directory".into(),
            Style::fg(GRAY),
        ),
    };

    let lines: [(String, Style); 9] = [
        pq_line,
        gh_line,
        sched_line,
        last_line,
        ver_line,
        (
            "Backup/Sync: b enc local   B snapshot   g GitHub enc   s bi-dir sync   k ML-KEM-1024 keygen".into(),
            Style::fg(CYAN),
        ),
        (
            "Export/Data: e disk export (jsonl|md|tree|db, enc|plain)   r restore   m merge   V verify   X session md".into(),
            Style::fg(CYAN),
        ),
        (
            "GitHub private backup: enforced-private repo + separate private <repo>-keys escrow (zero password prompts)".into(),
            Style::fg(YELLOW),
        ),
        (
            "Crypto suite: FIPS 203 ML-KEM-1024 + ChaCha20-Poly1305 (AVX2) + FIPS 202 SHA3-512 (zero external deps)".into(),
            Style::fg(DARK),
        ),
    ];
    for (k, (txt, st)) in lines.iter().enumerate() {
        if i.y + k as u16 >= i.y + i.h {
            break;
        }
        scr.text(i.x, i.y + k as u16, txt, i.w, *st);
    }

    scr.boxed(
        list_area,
        &format!("Local backups in {bdir} ({})", a.backups.len()),
        BORDER,
    );
    let items: Vec<Item> = a
        .backups
        .iter()
        .map(|b| {
            let priv_ok = b.mode & 0o077 == 0;
            let kind = if b.encrypted {
                "CNSA2-ENC"
            } else if b.is_dir {
                "DIR-PLAIN"
            } else {
                "SNAPSHOT "
            };
            vec![vec![
                seg(format!("{:<32}", b.name), Style::fg(CYAN)),
                seg(format!("{kind}  "), Style::fg(if b.encrypted { GREEN } else { YELLOW })),
                seg(format!("{:>9.2} MB  ", b.size as f64 / 1e6), Style::default()),
                seg(
                    format!("mode {:o}{}", b.mode, if priv_ok { " (private)" } else { " (CHECK PERMS)" }),
                    Style::fg(if priv_ok { GREEN } else { RED }),
                ),
            ]]
        })
        .collect();
    list(scr, list_area.inner(), &items, &mut a.backup_state, true);
}

fn draw_harnesses(scr: &mut Screen, a: &mut App, area: Rect) {
    let (info, list_area) = area.split_v(7);
    let wired_n = a.harness_probes.iter().filter(|h| h.wired).count();
    let active_n = a.harness_probes.iter().filter(|h| !h.paused).count();
    let bin_ok = have_bin_on_path("xksm");

    scr.boxed(info, "Agent Harnesses & One-Key Setup", BORDER);
    let i = info.inner();
    let rows: [(String, Style); 5] = [
        (
            format!(
                "Harnesses wired: {wired_n}/{}   logging active: {active_n}/{}   xksm on PATH: {}",
                a.harness_probes.len(),
                a.harness_probes.len(),
                if bin_ok { "YES" } else { "NO (add ~/.local/bin to PATH)" }
            ),
            Style::fg(if bin_ok { GREEN } else { YELLOW }),
        ),
        (
            format!("Config file: {}   Store: {}", a.config_path, a.st.path),
            Style::default(),
        ),
        (
            "Actions: Enter/w wire selected   a wire ALL   t test hook   u unwire   p pause   d doctor".into(),
            Style::fg(CYAN),
        ),
        (
            "Each harness runs PreInvocation/UserPromptSubmit/PostToolUse hooks + stdio MCP with isolated namespaces.".into(),
            Style::fg(GRAY),
        ),
        (
            "Pausing a harness stops hook turn capture immediately while keeping existing memories searchable.".into(),
            Style::fg(DARK),
        ),
    ];
    for (k, (txt, st)) in rows.iter().enumerate() {
        if i.y + k as u16 >= i.y + i.h {
            break;
        }
        scr.text(i.x, i.y + k as u16, txt, i.w, *st);
    }

    scr.boxed(list_area, "Supported Harnesses (Claude Code, AGY, omp, Codex, Cursor)", BORDER);
    let items: Vec<Item> = a
        .harness_probes
        .iter()
        .map(|h| {
            let det_s = if h.detected { "detected " } else { "absent   " };
            let wire_s = if h.wired { "WIRED    " } else { "NOT WIRED" };
            let mcp_s = if h.mcp_wired { "MCP:OK  " } else { "MCP:--  " };
            let pause_s = if h.paused { "PAUSED" } else { "ACTIVE" };
            vec![
                vec![
                    seg(format!("{:<13}", h.name), Style::fg(CYAN).bold()),
                    seg(det_s, Style::fg(if h.detected { GREEN } else { DARK })),
                    seg(" ", Style::default()),
                    seg(wire_s, Style::fg(if h.wired { GREEN } else { YELLOW }).bold()),
                    seg("  ", Style::default()),
                    seg(mcp_s, Style::fg(if h.mcp_wired { GREEN } else { GRAY })),
                    seg(
                        format!("{:>7} dialogue  {:>7} trace  ", h.dialogue, h.trace),
                        Style::default(),
                    ),
                    seg(pause_s, Style::fg(if h.paused { RED } else { GREEN }).bold()),
                ],
                vec![seg(format!("  config: {}", h.detail), Style::fg(DARK))],
            ]
        })
        .collect();
    list(scr, list_area.inner(), &items, &mut a.harness_probe_state, true);
}

fn draw_config(scr: &mut Screen, a: &mut App, area: Rect) {
    let (info, list_area) = area.split_v(6);
    let dirty = a.config_dirty();
    let (ar, ae) = a.snap.auto_threads;
    let (rt, et) = a.snap.threads;
    scr.boxed(
        info,
        &format!(
            "Persistent Configuration ({})  {}",
            a.config_path,
            if dirty { "[UNSAVED CHANGES - press s to save]" } else { "[SAVED]" }
        ),
        if dirty { Style::fg(YELLOW) } else { BORDER },
    );
    let i = info.inner();
    let rows: [(String, Style); 4] = [
        (
            format!(
                "Live handle: threads {rt}/{et}   cache {} %   Host auto-threads: recall {ar} / embed {ae} (64C/128T scaling)",
                a.st.cache().percent
            ),
            Style::fg(CYAN),
        ),
        (
            "Navigation: Up/Down select field   Left/Right or -/+ adjust value   Enter edit string/number or toggle".into(),
            Style::default(),
        ),
        (
            "Actions: a apply auto-threads (xksm_auto_threads)   r reset to defaults   s save atomically & apply live".into(),
            Style::fg(GREEN),
        ),
        (
            "Environment variables (XKSM_*) override config.ini when explicitly set in a shell or hook.".into(),
            Style::fg(DARK),
        ),
    ];
    for (k, (txt, st)) in rows.iter().enumerate() {
        if i.y + k as u16 >= i.y + i.h {
            break;
        }
        scr.text(i.x, i.y + k as u16, txt, i.w, *st);
    }

    scr.boxed(list_area, &format!("config.ini Fields ({CONFIG_FIELD_COUNT} parameters)"), BORDER);
    let items: Vec<Item> = CONFIG_FIELDS
        .iter()
        .enumerate()
        .map(|(idx, meta)| {
            let changed = field_changed(&a.config, &a.saved_config, idx);
            let val = format_field(&a.config, idx);
            vec![vec![
                seg(if changed { "*" } else { " " }, Style::fg(YELLOW).bold()),
                seg(format!("{:<24}", meta.key), Style::fg(CYAN)),
                seg(
                    format!("{:<22}", one_line(&val, 21)),
                    if changed { Style::fg(YELLOW).bold() } else { Style::fg(GREEN) },
                ),
                seg(format!("[{:<17}] ", meta.range), Style::fg(DARK)),
                seg(meta.desc, Style::fg(GRAY)),
            ]]
        })
        .collect();
    list(scr, list_area.inner(), &items, &mut a.config_state, true);
}

fn popup(scr: &mut Screen, w: u16, h: u16, title: &str, st: Style) -> Rect {
    let r = scr.area().centered(w, h);
    scr.fill(r, Style::default());
    scr.boxed(r, title, st);
    r.inner()
}

fn draw_overlay(scr: &mut Screen, ov: &mut OutputOverlay) {
    let (w, hh) = (scr.w * 92 / 100, scr.h * 88 / 100);
    let st = if ov.is_err { Style::fg(RED) } else { Style::fg(CYAN) };
    let i = popup(scr, w, hh, &ov.title, st);
    if i.w == 0 || i.h == 0 {
        return;
    }
    let total = paragraph_height(i.w, &ov.text);
    let max_scroll = total.saturating_sub(i.h as usize).min(u16::MAX as usize) as u16;
    if ov.scroll > max_scroll {
        ov.scroll = max_scroll;
    }
    paragraph(scr, i, &ov.text, ov.scroll as usize, Style::default());
}

fn draw_detail(scr: &mut Screen, m: &Memory, scroll: &mut u16, gone: bool, hash: Option<&HashInfo>) {
    let (h, s, r) = uri_parts(&m.uri);
    let head = format!(
        "memory {}  |  {}  |  {}  |  {}  |  session {}{}",
        m.id,
        fmt_time(m.when_us),
        if h.is_empty() { m.ns.as_str() } else { h.as_str() },
        if r.is_empty() { "-" } else { r.as_str() },
        if s.is_empty() { "-" } else { s.as_str() },
        if gone { "  |  DELETED meanwhile (by another process)" } else { "" }
    );
    let (w, hh) = (scr.w * 9 / 10, scr.h * 9 / 10);
    let i = popup(scr, w, hh, &head, if gone { Style::fg(RED) } else { BORDER });
    let ok = Style::fg(GREEN);
    let bad = Style::fg(RED).bold();
    let mut rows: Vec<Vec<(String, Style)>> = vec![];
    if let Some(hi) = hash {
        rows.push(vec![
            seg("memory SHA-256  ", Style::fg(DARK)),
            seg(hi.sha256.clone(), Style::default()),
            if hi.sha256_ok {
                seg("  verified: text hashes to it", ok)
            } else {
                seg("  MISMATCH: text does not hash to it", bad)
            },
        ]);
        // Show full 128-hex SHA3-512 across 1 line on wide terminals, or split 64+64 on narrow ones
        if i.w >= 165 {
            rows.push(vec![
                seg("memory SHA3-512 ", Style::fg(DARK)),
                seg(hi.sha3_512.clone(), Style::default()),
                if hi.sha3_ok {
                    seg("  verified", ok)
                } else {
                    seg("  MISMATCH", bad)
                },
            ]);
        } else {
            let (first, second) = hi.sha3_512.split_at(hi.sha3_512.len().min(64));
            rows.push(vec![
                seg("memory SHA3-512 ", Style::fg(DARK)),
                seg(first.to_string(), Style::default()),
                if hi.sha3_ok {
                    seg("  verified (FIPS 202)", ok)
                } else {
                    seg("  MISMATCH", bad)
                },
            ]);
            rows.push(vec![
                seg("                ", Style::fg(DARK)),
                seg(second.to_string(), Style::default()),
            ]);
        }
        rows.push(match &hi.source {
            Some((sha, n)) => vec![
                seg("source SHA-256  ", Style::fg(DARK)),
                seg(sha.clone(), Style::default()),
                seg(format!("  {n} bytes"), Style::fg(GRAY)),
            ],
            None => vec![
                seg("source          ", Style::fg(DARK)),
                seg("none (a note or direct memory: checksums above are its digests)", Style::fg(GRAY)),
            ],
        });
        rows.push(match &hi.file {
            Some((rel, st)) => vec![
                seg("session file    ", Style::fg(DARK)),
                seg(rel.clone(), Style::default()),
                match st {
                    Ok(true) => seg("  verified: file hashes to source", ok),
                    Ok(false) => seg("  DIFFERS from source (W in Tab 5 or xksm mirror rewrites it)", bad),
                    Err(()) => seg("  MISSING (W in Tab 5 or xksm mirror rewrites it)", bad),
                },
            ],
            None => vec![seg("session file    ", Style::fg(DARK)), seg("none", Style::fg(GRAY))],
        });
    }
    let mut y = i.y;
    for row in &rows {
        if y >= i.y + i.h {
            break;
        }
        let mut x = i.x;
        for (t, st) in row {
            x += scr.text(x, y, t, (i.x + i.w).saturating_sub(x), *st);
        }
        y += 1;
    }
    if !rows.is_empty() && y < i.y + i.h {
        for x in i.x..i.x + i.w {
            scr.text(x, y, "─", 1, Style::fg(DARK));
        }
        y += 1;
    }
    let text = Rect { x: i.x, y, w: i.w, h: (i.y + i.h).saturating_sub(y) };
    let content = body(&m.text);
    let total = paragraph_height(text.w, content);
    let max_scroll = total.saturating_sub(text.h as usize).min(u16::MAX as usize) as u16;
    if *scroll > max_scroll {
        *scroll = max_scroll;
    }
    paragraph(scr, text, content, *scroll as usize, Style::default());
}

fn draw_input(scr: &mut Screen, label: &str, buf: &str, cursor: usize) {
    let i = popup(scr, 100, 3, label, Style::fg(CYAN));
    if i.w == 0 || i.h == 0 {
        return;
    }
    let cur = cursor.min(buf.len());
    let before = &buf[..cur];
    let after = &buf[cur..];
    let max_w = i.w as usize;

    let before_w = str_width(before);
    let view_start_w = (before_w + 1).saturating_sub(max_w);

    let mut vis = String::new();
    let mut col = 0usize;
    let mut cursor_x = 0u16;
    let mut cursor_set = false;
    for (idx, ch) in buf.char_indices() {
        let cw = term::char_width(ch).max(1);
        if idx == cur {
            cursor_x = col.saturating_sub(view_start_w) as u16;
            cursor_set = true;
        }
        if col + cw > view_start_w {
            if col - view_start_w + cw > max_w {
                break;
            }
            vis.push(ch);
        }
        col += cw;
    }
    if !cursor_set {
        cursor_x = col.saturating_sub(view_start_w) as u16;
    }

    let used = scr.text(i.x, i.y, &vis, i.w, Style::default());
    if after.is_empty() {
        if used < i.w {
            scr.text(i.x + used, i.y, "_", 1, Style::fg(CYAN));
        }
    } else if cursor_x < i.w {
        if let Some(ch) = after.chars().next() {
            let mut s = [0u8; 4];
            let cs = ch.encode_utf8(&mut s);
            scr.text(i.x + cursor_x, i.y, cs, i.w - cursor_x, Style::fg(CYAN).on(term::SELBG).bold());
        }
    }
}

fn draw_confirm(scr: &mut Screen, msg: &str) {
    let i = popup(scr, 90, 5, "Confirm", Style::fg(RED));
    paragraph(scr, i, msg, 0, Style::fg(RED));
}

const HELP: &[(&str, &str)] = &[
    ("Views", "Tab / Shift-Tab or 1-8: Sessions, Recall, Memories, Engine, Store, Backup, Harnesses, Config"),
    ("Move", "Up/Down or j/k, PgUp/PgDn, Home/End; Enter opens; Left or Esc goes back"),
    ("Global", "n add note   R reload   A live updates (200 ms poll)   h harness filter   q quit   ? help"),
    ("1 Sessions", "Enter turns/open   Left back   x forget session   e export markdown   h harness"),
    ("2 Recall", "/ query   E explain gates   m recall|words   s scope   t time   c cross-harness   o order"),
    ("3 Memories", "Enter open namespace/memory (SHA-256 + SHA3-512)   y copy in detail   i import   d delete"),
    ("4 Engine", "B build model   U update fold-in   L rebuild lex.inv   P set port   T artichoke bench"),
    ("5 Store", "V verify SHA-256+SHA3-512   W mirror rebuild   D xksm doctor   M SQLite->Artichoke wizard"),
    ("6 Backup", "b enc backup   B snapshot   g GitHub   s sync   e export   k PQ keygen   c sched   r restore   m merge"),
    ("7 Harnesses", "Enter/w wire selected harness   a wire all   p toggle pause   d xksm doctor"),
    ("8 Config", "Left/Right or -/+ adjust   Enter edit   a auto-threads   r reset defaults   s save+apply"),
    ("Security", "100% local Artichoke store; ML-KEM-1024 + ChaCha20-Poly1305 + SHA3-512; mode 0600/0700 private"),
];

fn draw_help(scr: &mut Screen) {
    let want_h = (HELP.len() as u16 * 2 + 3).min(scr.h.saturating_sub(2));
    let i = popup(scr, 130, want_h, "XKS-Memory: keys (any key closes)", Style::fg(CYAN));
    let step: u16 = if i.h >= HELP.len() as u16 * 2 { 2 } else { 1 };
    for (k, (name, text)) in HELP.iter().enumerate() {
        let y = i.y + step * k as u16;
        if y >= i.y + i.h {
            break;
        }
        let used = scr.text(i.x, y, &format!("{name:<12}"), 12.min(i.w), Style::fg(CYAN).bold());
        scr.text(i.x + used, y, text, i.w.saturating_sub(used), Style::default());
    }
}

// ---- input handling -------------------------------------------------------------------------------
/// returns false to quit
fn key(a: &mut App, k: Key) -> bool {
    if k == Key::CtrlC {
        return false;
    }
    if a.help {
        a.help = false;
        return true;
    }
    if a.input != Input::None {
        match k {
            Key::Esc => {
                a.input = Input::None;
                a.cursor = 0;
            }
            Key::Enter => {
                let v = std::mem::take(&mut a.buf);
                a.cursor = 0;
                let which = std::mem::replace(&mut a.input, Input::None);
                accept_input(a, which, v);
            }
            Key::Left => {
                a.cursor = prev_char_boundary(&a.buf, a.cursor);
            }
            Key::Right => {
                a.cursor = next_char_boundary(&a.buf, a.cursor);
            }
            Key::Home => {
                a.cursor = 0;
            }
            Key::End => {
                a.cursor = a.buf.len();
            }
            Key::Backspace => {
                if a.cursor > 0 {
                    let prev = prev_char_boundary(&a.buf, a.cursor);
                    a.buf.drain(prev..a.cursor);
                    a.cursor = prev;
                }
            }
            Key::Delete => {
                if a.cursor < a.buf.len() {
                    let next = next_char_boundary(&a.buf, a.cursor);
                    a.buf.drain(a.cursor..next);
                }
            }
            Key::CtrlU => {
                a.buf.clear();
                a.cursor = 0;
            }
            Key::CtrlW => {
                delete_prev_word(&mut a.buf, &mut a.cursor);
            }
            Key::Char(ch) => {
                a.buf.insert(a.cursor, ch);
                a.cursor += ch.len_utf8();
            }
            Key::Tab => {
                a.buf.insert(a.cursor, ' ');
                a.cursor += 1;
            }
            _ => {}
        }
        return true;
    }
    if !matches!(a.confirm, Confirm::None) {
        let c = std::mem::replace(&mut a.confirm, Confirm::None);
        if k == Key::Char('y') {
            match c {
                Confirm::ForgetSession { harness: h, id: s, .. } => match a.st.forget(&h, &s) {
                    Ok(n) => {
                        a.status = format!("forgot {h} session {s}: {n} memories deleted");
                        a.clear_turns();
                        a.sync(true);
                    }
                    Err(e) => a.status = format!("forget: {e}"),
                },
                Confirm::DeleteMemory { id, .. } => match a.st.delete(id) {
                    Ok(()) => {
                        a.status = format!("memory {id} deleted");
                        a.detail = None;
                        a.results.retain(|r| r.hit.id != id);
                        a.res_state.clamp(a.results.len());
                        a.turns.retain(|t| t.id != id);
                        a.turn_state.clamp(a.turns.len());
                        a.mems.retain(|t| t.id != id);
                        a.mem_state.clamp(a.mems.len());
                        a.reload_ns();
                        a.reload_snap();
                    }
                    Err(e) => a.status = format!("delete: {e}"),
                },
                Confirm::None => {}
            }
        } else {
            a.status = "cancelled".into();
        }
        return true;
    }
    if let Some(ov) = &mut a.overlay {
        match k {
            Key::Esc | Key::Char('q') | Key::Enter => a.overlay = None,
            Key::Down | Key::Char('j') => ov.scroll = ov.scroll.saturating_add(1),
            Key::Up | Key::Char('k') => ov.scroll = ov.scroll.saturating_sub(1),
            Key::PgDn => ov.scroll = ov.scroll.saturating_add(20),
            Key::PgUp => ov.scroll = ov.scroll.saturating_sub(20),
            Key::Home => ov.scroll = 0,
            Key::End => ov.scroll = u16::MAX,
            _ => {}
        }
        return true;
    }
    if a.detail.is_some() {
        match k {
            Key::Esc | Key::Char('q') => a.detail = None,
            Key::Down | Key::Char('j') => a.detail_scroll = a.detail_scroll.saturating_add(1),
            Key::Up | Key::Char('k') => a.detail_scroll = a.detail_scroll.saturating_sub(1),
            Key::PgDn => a.detail_scroll = a.detail_scroll.saturating_add(20),
            Key::PgUp => a.detail_scroll = a.detail_scroll.saturating_sub(20),
            Key::Home => a.detail_scroll = 0,
            Key::Char('y') | Key::Char('c') => {
                if let Some(m) = &a.detail {
                    a.status = copy_text_to_clipboard(&m.text);
                }
            }
            Key::Char('d') => {
                if let Some(m) = &a.detail {
                    a.confirm = Confirm::DeleteMemory { id: m.id, ns: m.ns.clone() };
                }
            }
            _ => {}
        }
        return true;
    }
    match k {
        Key::Char('q') => return false,
        Key::Char('?') => a.help = true,
        Key::Tab => {
            let i = TABS.iter().position(|t| *t == a.tab).unwrap_or(0);
            a.tab = TABS[(i + 1) % TABS.len()];
        }
        Key::BackTab => {
            let i = TABS.iter().position(|t| *t == a.tab).unwrap_or(0);
            a.tab = TABS[(i + TABS.len() - 1) % TABS.len()];
        }
        Key::Char(ch @ '1'..='8') => a.tab = TABS[(ch as u8 - b'1') as usize],
        Key::Char('R') => {
            a.sync(true);
            a.status = "reloaded".into();
        }
        Key::Char('r') if !matches!(a.tab, Tab::Backup | Tab::Config) => {
            a.sync(true);
            a.status = "reloaded".into();
        }
        Key::Char('A') if !matches!(a.tab, Tab::Harnesses | Tab::Config) => {
            a.live = !a.live;
            a.status = format!(
                "live updates {}",
                if a.live { "on (the store is polled every 200 ms)" } else { "off (r reloads)" }
            );
        }
        Key::Char('a') if !matches!(a.tab, Tab::Harnesses | Tab::Config) => {
            a.live = !a.live;
            a.status = format!(
                "live updates {}",
                if a.live { "on (the store is polled every 200 ms)" } else { "off (r reloads)" }
            );
        }
        Key::Char('n') => {
            a.start_input(Input::Note, String::new());
        }
        Key::Char('h') if matches!(a.tab, Tab::Sessions | Tab::Recall | Tab::Memories) => {
            a.harness_ix = (a.harness_ix + 1) % (a.harnesses.len() + 1);
            a.reload_sessions();
            a.clear_turns();
            a.load_turns(true);
            a.status = format!("harness: {}", a.current_harness().unwrap_or("all"));
        }
        _ => match a.tab {
            Tab::Sessions => sessions_key(a, k),
            Tab::Recall => recall_key(a, k),
            Tab::Memories => memories_key(a, k),
            Tab::Engine => engine_key(a, k),
            Tab::Store => store_key(a, k),
            Tab::Backup => backup_key(a, k),
            Tab::Harnesses => harnesses_key(a, k),
            Tab::Config => config_key(a, k),
        },
    }
    true
}

fn accept_input(a: &mut App, which: Input, v: String) {
    match which {
        Input::Query => {
            a.query = v;
            a.run_search();
        }
        Input::Port => match a.st.set_port(&expand(v.trim())) {
            Ok(()) => {
                a.status = format!("port recorded: {}", v.trim());
                a.reload_snap();
            }
            Err(e) => a.status = format!("port: {e}"),
        },
        Input::Note => {
            let t = v.trim();
            if t.is_empty() {
                a.status = "empty note: nothing stored".into();
                return;
            }
            match a.st.add_note("notes", t, clock_us()) {
                Ok((id, dup)) => {
                    let what = if dup {
                        format!("identical note already stored (memory {id})")
                    } else {
                        format!("note stored as memory {id} in notes")
                    };
                    a.embed_new(what);
                    a.reload_ns();
                    a.reload_snap();
                }
                Err(e) => a.status = format!("note: {e}"),
            }
        }
        Input::Import => {
            let ns = import_ns(a);
            let path = expand(v.trim());
            match a.st.import_file(&path, &ns) {
                Ok((chunks, added, dups)) => {
                    a.embed_new(format!(
                        "imported {path} into {ns}: {chunks} chunks, {added} new, {dups} duplicates"
                    ));
                    a.reload_ns();
                    a.reload_snap();
                    if a.tab == Tab::Memories && a.mems_focus {
                        a.load_mems(true);
                    }
                }
                Err(e) => a.status = format!("import: {e}"),
            }
        }
        Input::Merge => {
            let raw = v.trim().to_string();
            if raw.is_empty() {
                a.status = "merge: empty path".into();
                return;
            }
            let expanded = expand(&raw);
            let p = Path::new(&expanded);
            if p.is_file() && expanded.ends_with(".xksm") {
                match a.st.merge_from(&expanded) {
                    Ok((added, skipped)) => {
                        a.status = format!("merged {expanded}: {added} added, {skipped} duplicates skipped");
                        a.reload_sessions();
                        a.reload_ns();
                        a.reload_snap();
                        a.load_turns(true);
                        a.load_mems(true);
                    }
                    Err(e) => a.status = format!("merge {expanded}: {e}"),
                }
            } else {
                let store_path = a.st.path.clone();
                let key_path = format!("{}.key", pq_default_prefix());
                a.spawn_bg("running xksm merge", move || {
                    let mut owned: Vec<String> = Vec::new();
                    if let Some(repo) = raw.strip_prefix("--github ") {
                        owned.push("--github".into());
                        owned.push(repo.trim().into());
                    } else {
                        owned.push(expanded);
                    }
                    if Path::new(&key_path).is_file() {
                        owned.push("--pq-key".into());
                        owned.push(key_path);
                    }
                    let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
                    BgResult::CliOverlay {
                        title: "xksm merge".into(),
                        refresh: true,
                        res: Store::cli_merge(&store_path, &refs),
                    }
                });
            }
        }
        Input::Restore => {
            let raw = v.trim().to_string();
            if raw.is_empty() {
                a.status = "restore: empty source".into();
                return;
            }
            let store_path = a.st.path.clone();
            let key_path = format!("{}.key", pq_default_prefix());
            a.spawn_bg("running xksm restore --merge", move || {
                let mut owned: Vec<String> = Vec::new();
                if let Some(repo) = raw.strip_prefix("--github ") {
                    owned.push("--github".into());
                    owned.push(repo.trim().into());
                } else {
                    owned.push(expand(&raw));
                }
                owned.push("--merge".into());
                if Path::new(&key_path).is_file() {
                    owned.push("--pq-key".into());
                    owned.push(key_path);
                }
                let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
                BgResult::CliOverlay {
                    title: "xksm restore --merge".into(),
                    refresh: true,
                    res: Store::cli_restore(&store_path, &refs),
                }
            });
        }
        Input::ExportSpec => {
            let parts: Vec<&str> = v.split_whitespace().collect();
            let fmt = parts.first().copied().unwrap_or("jsonl");
            if !matches!(fmt, "jsonl" | "md" | "tree" | "db") {
                a.status = format!("export: unknown format `{fmt}` (use jsonl|md|tree|db)");
                return;
            }
            let enc = parts.get(1).copied().unwrap_or("plain") == "enc"
                || parts.get(1).copied() == Some("encrypted");
            let dest = if let Some(p) = parts.get(2) {
                expand(p)
            } else {
                let dir = exports_dir();
                let _ = ensure_private_dir(&dir);
                let stamp = fmt_stamp_file(clock_us());
                let ext = match fmt {
                    "jsonl" => "jsonl",
                    "md" => "md",
                    "db" => "xksm",
                    _ => "tree",
                };
                if enc && fmt != "tree" {
                    format!("{dir}/export-{stamp}.{ext}.enc")
                } else {
                    format!("{dir}/export-{stamp}.{ext}")
                }
            };
            let store_path = a.st.path.clone();
            let fmt_s = fmt.to_string();
            let pub_path = format!("{}.pub", pq_default_prefix());
            a.spawn_bg(&format!("exporting ({fmt_s})"), move || {
                let mut owned: Vec<String> = vec!["--format".into(), fmt_s.clone(), "--to".into(), dest.clone()];
                if enc {
                    owned.push("--encrypt".into());
                    if Path::new(&pub_path).is_file() {
                        owned.push("--pq-pub".into());
                        owned.push(pub_path);
                    }
                }
                let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
                BgResult::CliOverlay {
                    title: format!("xksm export --format {fmt_s} --to {dest}"),
                    refresh: false,
                    res: Store::cli_export(&store_path, &refs),
                }
            });
        }
        Input::GithubBackup => {
            let repo = v.trim().to_string();
            if !repo.is_empty() {
                a.config.github_repo = repo.clone();
                if Store::save_config(&a.config).is_ok() {
                    a.saved_config.github_repo = repo.clone();
                }
            }
            a.trigger_github_backup(repo);
        }
        Input::GithubSync => {
            let repo = v.trim().to_string();
            if !repo.is_empty() {
                a.config.github_repo = repo.clone();
                if Store::save_config(&a.config).is_ok() {
                    a.saved_config.github_repo = repo.clone();
                }
            }
            a.trigger_github_sync(repo);
        }
        Input::MigrateSrc => {
            let src = expand(v.trim());
            if src.is_empty() {
                a.status = "migration cancelled: empty source path".into();
                return;
            }
            if !Path::new(&src).is_file() {
                a.status = format!("migration: source file not found: {src}");
                return;
            }
            a.migrate_src = src.clone();
            let default_dst = format!("{}/.index/agents.art", memory_root());
            a.start_input(Input::MigrateDst, default_dst);
        }
        Input::MigrateDst => {
            let dst = expand(v.trim());
            if dst.is_empty() {
                a.status = "migration cancelled: empty destination path".into();
                return;
            }
            let src = std::mem::take(&mut a.migrate_src);
            a.trigger_migrate(src, dst);
        }
        Input::ConfigVal(idx) => {
            match apply_field_text(&mut a.config, idx, &v) {
                Ok(()) => {
                    let meta = &CONFIG_FIELDS[idx.min(CONFIG_FIELD_COUNT - 1)];
                    a.status = format!(
                        "{} = {} (press s to save & apply)",
                        meta.key,
                        format_field(&a.config, idx)
                    );
                }
                Err(e) => a.status = format!("config: {e}"),
            }
        }
        Input::None => {}
    }
}

/// list movement shared by every list: returns the step, or None for other keys
fn step_of(k: Key) -> Option<i64> {
    match k {
        Key::Down | Key::Char('j') => Some(1),
        Key::Up | Key::Char('k') => Some(-1),
        Key::PgDn => Some(20),
        Key::PgUp => Some(-20),
        Key::Home => Some(i64::MIN / 2),
        Key::End => Some(i64::MAX / 2),
        _ => None,
    }
}

fn sessions_key(a: &mut App, k: Key) {
    let (len_s, len_t) = (a.sessions.len(), a.turns.len());
    if let Some(d) = step_of(k) {
        if a.turns_focus {
            move_sel(&mut a.turn_state, len_t, d);
        } else {
            move_sel(&mut a.sess_state, len_s, d);
            a.load_turns(true);
        }
        return;
    }
    match k {
        Key::Enter | Key::Right => {
            if a.turns_focus {
                if let Some(id) = a.turn_state.selected().and_then(|i| a.turns.get(i)).map(|t| t.id) {
                    a.open_detail(id);
                }
            } else {
                a.load_turns(true);
                a.turns_focus = !a.turns.is_empty();
                if let Some((h, s)) = &a.turns_of {
                    a.status = format!("{h} session {s}: {} memories, newest first", a.turns.len());
                }
            }
        }
        Key::Left | Key::Esc => a.turns_focus = false,
        Key::Char('x') => {
            if let Some(s) = a.sess_state.selected().and_then(|i| a.sessions.get(i)).cloned() {
                let mem_count = a.st.session_memories(&s.harness, &s.id).map(|v| v.len()).unwrap_or(0);
                a.confirm = Confirm::ForgetSession {
                    harness: s.harness,
                    id: s.id,
                    turns: s.turns,
                    memories: mem_count,
                };
            }
        }
        Key::Char('e') => a.export_session(),
        _ => {}
    }
}

fn recall_key(a: &mut App, k: Key) {
    let len = a.results.len();
    if let Some(d) = step_of(k) {
        move_sel(&mut a.res_state, len, d);
        return;
    }
    match k {
        Key::Char('/') => {
            let q = a.query.clone();
            a.start_input(Input::Query, q);
        }
        Key::Char('E') => a.trigger_explain(),
        Key::Char('o') => {
            a.sort_new = !a.sort_new;
            a.run_search();
        }
        Key::Char('m') => {
            a.mode = if a.mode == SearchMode::Recall {
                SearchMode::Words
            } else {
                SearchMode::Recall
            };
            a.run_search();
        }
        Key::Char('s') => {
            a.scope = match a.scope {
                Scope::Dialogue => Scope::WithTrace,
                Scope::WithTrace => Scope::Everything,
                Scope::Everything => Scope::Dialogue,
            };
            a.run_search();
        }
        Key::Char('t') => {
            a.time_range = a.time_range.next();
            a.status = format!("time filter: {}", a.time_range.label());
            if !a.query.trim().is_empty() {
                a.run_search();
            }
        }
        Key::Char('c') => {
            let idx = CROSS_HARNESS_VALS
                .iter()
                .position(|&v| v == a.cross_harness)
                .unwrap_or(0);
            a.cross_harness = CROSS_HARNESS_VALS[(idx + 1) % CROSS_HARNESS_VALS.len()].to_string();
            a.status = format!("cross-harness recall: {}", a.cross_harness);
            if !a.query.trim().is_empty() {
                a.run_search();
            }
        }
        Key::Enter => {
            if let Some(id) = a.res_state.selected().and_then(|i| a.results.get(i)).map(|r| r.hit.id) {
                a.open_detail(id);
            }
        }
        Key::Char('d') => {
            if let Some(r) = a.res_state.selected().and_then(|i| a.results.get(i)) {
                a.confirm = Confirm::DeleteMemory { id: r.hit.id, ns: r.harness.clone() };
            }
        }
        _ => {}
    }
}

fn memories_key(a: &mut App, k: Key) {
    let (len_n, len_m) = (a.nss.len(), a.mems.len());
    if let Some(d) = step_of(k) {
        if a.mems_focus {
            move_sel(&mut a.mem_state, len_m, d);
            if a.mem_state.selected().is_some_and(|i| i + 1 >= a.mems.len()) && !a.mems_done {
                a.load_mems(false);
            }
        } else {
            move_sel(&mut a.ns_state, len_n, d);
            a.clear_mems();
            a.load_mems(true);
        }
        return;
    }
    match k {
        Key::Enter | Key::Right => {
            if a.mems_focus {
                if let Some(id) = a.mem_state.selected().and_then(|i| a.mems.get(i)).map(|m| m.id) {
                    a.open_detail(id);
                }
            } else {
                a.load_mems(true);
                a.mems_focus = !a.mems.is_empty();
                if let Some(ns) = &a.mems_of {
                    a.status = format!(
                        "{ns}: {} memories shown, newest first{}",
                        a.mems.len(),
                        if a.mems_done { "" } else { " (more below)" }
                    );
                }
            }
        }
        Key::Left | Key::Esc => a.mems_focus = false,
        Key::Char('d') => {
            if a.mems_focus {
                if let Some(m) = a.mem_state.selected().and_then(|i| a.mems.get(i)) {
                    let ns = a.mems_of.clone().unwrap_or_else(|| "default".into());
                    a.confirm = Confirm::DeleteMemory { id: m.id, ns };
                }
            }
        }
        Key::Char('i') => {
            a.start_input(Input::Import, String::new());
        }
        _ => {}
    }
}

fn engine_key(a: &mut App, k: Key) {
    match k {
        Key::Char('B') | Key::Char('b') => a.trigger_build(),
        Key::Char('U') | Key::Char('u') => {
            a.embed_new("embedding fold-in pass".into());
            a.reload_ns();
            a.reload_snap();
        }
        Key::Char('L') | Key::Char('l') => a.trigger_lex_rebuild(),
        Key::Char('P') | Key::Char('p') => {
            let p = a.st.port();
            a.start_input(Input::Port, p);
        }
        Key::Char('T') | Key::Char('t') => a.trigger_artichoke_bench(),
        _ => {}
    }
}

fn store_key(a: &mut App, k: Key) {
    match k {
        Key::Char('V') | Key::Char('v') => a.trigger_verify_store(),
        Key::Char('W') | Key::Char('w') => a.trigger_mirror_rebuild(),
        Key::Char('D') | Key::Char('d') => a.trigger_doctor(),
        Key::Char('M') | Key::Char('m') => {
            let pre = a.snap.legacy_sqlite.clone().unwrap_or_default();
            a.start_input(Input::MigrateSrc, pre);
        }
        _ => {}
    }
}

fn backup_key(a: &mut App, k: Key) {
    let len = a.backups.len();
    let nav = match k {
        Key::Down => Some(1),
        Key::Up => Some(-1),
        Key::PgDn => Some(20),
        Key::PgUp => Some(-20),
        Key::Home => Some(i64::MIN / 2),
        Key::End => Some(i64::MAX / 2),
        _ => None,
    };
    if let Some(d) = nav {
        move_sel(&mut a.backup_state, len, d);
        return;
    }
    match k {
        Key::Char('B') => a.trigger_backup(),
        Key::Char('b') => a.trigger_encrypted_local_backup(),
        Key::Char('V') | Key::Char('v') => a.trigger_verify_backup(),
        Key::Char('g') | Key::Char('G') => {
            let repo = a.config.github_repo.trim().to_string();
            if repo.is_empty() {
                a.start_input(Input::GithubBackup, String::new());
            } else {
                a.trigger_github_backup(repo);
            }
        }
        Key::Char('s') | Key::Char('S') => {
            let repo = a.config.github_repo.trim().to_string();
            if repo.is_empty() {
                a.start_input(Input::GithubSync, String::new());
            } else {
                a.trigger_github_sync(repo);
            }
        }
        Key::Char('e') | Key::Char('E') => {
            a.start_input(Input::ExportSpec, "jsonl enc".into());
        }
        Key::Char('k') | Key::Char('K') => a.trigger_pq_keygen(),
        Key::Char('c') | Key::Char('C') => a.cycle_backup_schedule(),
        Key::Char('r') => {
            let pre = a
                .backup_state
                .selected()
                .and_then(|i| a.backups.get(i))
                .map(|b| b.path.clone())
                .unwrap_or_default();
            a.start_input(Input::Restore, pre);
        }
        Key::Char('M') | Key::Char('m') => {
            let pre = a
                .backup_state
                .selected()
                .and_then(|i| a.backups.get(i))
                .map(|b| b.path.clone())
                .unwrap_or_default();
            a.start_input(Input::Merge, pre);
        }
        Key::Char('X') | Key::Char('x') => a.export_session(),
        _ => {}
    }
}

fn harnesses_key(a: &mut App, k: Key) {
    let len = a.harness_probes.len();
    if let Some(d) = step_of(k) {
        move_sel(&mut a.harness_probe_state, len, d);
        return;
    }
    match k {
        Key::Enter | Key::Char('w') | Key::Char('W') => {
            if let Some(h) = a.harness_probe_state.selected().and_then(|i| a.harness_probes.get(i)) {
                let arg = h.setup_arg;
                a.trigger_setup_harness(arg);
            }
        }
        Key::Char('a') | Key::Char('A') => a.trigger_setup_harness("all"),
        Key::Char('t') | Key::Char('T') => {
            if let Some(h) = a.harness_probe_state.selected().and_then(|i| a.harness_probes.get(i)) {
                let arg = h.setup_arg;
                a.trigger_test_harness(arg);
            }
        }
        Key::Char('u') | Key::Char('U') => {
            if let Some(h) = a.harness_probe_state.selected().and_then(|i| a.harness_probes.get(i)) {
                let arg = h.setup_arg;
                a.trigger_unwire_harness(arg);
            }
        }
        Key::Char('p') | Key::Char('P') => {
            if let Some(h) = a
                .harness_probe_state
                .selected()
                .and_then(|i| a.harness_probes.get(i))
                .cloned()
            {
                let on = !h.paused;
                let res = Store::cli_pause(&a.st.path, h.name, on)
                    .map(|_| ())
                    .or_else(|_| a.st.set_paused(h.name, on));
                a.status = match res {
                    Ok(()) => format!("{}: logging {}", h.name, if on { "PAUSED" } else { "ACTIVE" }),
                    Err(e) => format!("pause {}: {e}", h.name),
                };
                a.reload_harness_probes();
                a.reload_snap();
            }
        }
        Key::Char('d') | Key::Char('D') => a.trigger_doctor(),
        _ => {}
    }
}

fn config_key(a: &mut App, k: Key) {
    if let Some(d) = step_of(k) {
        move_sel(&mut a.config_state, CONFIG_FIELD_COUNT, d);
        return;
    }
    let idx = a.config_state.selected().unwrap_or(0).min(CONFIG_FIELD_COUNT - 1);
    match k {
        Key::Left | Key::Char('-') => {
            if is_text_field(idx) {
                let cur = raw_value_for_edit(&a.config, idx);
                a.start_input(Input::ConfigVal(idx), cur);
            } else {
                step_field(&mut a.config, idx, -1);
                a.status = format!(
                    "{} = {} (press s to save & apply)",
                    CONFIG_FIELDS[idx].key,
                    format_field(&a.config, idx)
                );
            }
        }
        Key::Right | Key::Char('+') | Key::Char('=') => {
            if is_text_field(idx) {
                let cur = raw_value_for_edit(&a.config, idx);
                a.start_input(Input::ConfigVal(idx), cur);
            } else {
                step_field(&mut a.config, idx, 1);
                a.status = format!(
                    "{} = {} (press s to save & apply)",
                    CONFIG_FIELDS[idx].key,
                    format_field(&a.config, idx)
                );
            }
        }
        Key::Enter => {
            if is_toggle_or_enum(idx) {
                step_field(&mut a.config, idx, 1);
                a.status = format!(
                    "{} = {} (press s to save & apply)",
                    CONFIG_FIELDS[idx].key,
                    format_field(&a.config, idx)
                );
            } else {
                let cur = raw_value_for_edit(&a.config, idx);
                a.start_input(Input::ConfigVal(idx), cur);
            }
        }
        Key::Char('a') | Key::Char('A') => {
            let (r, e) = Store::auto_threads();
            a.config.threads = r;
            a.config.embed_threads = e;
            a.status = format!(
                "applied auto-threads: recall={r}, embed={e} (press s to save & apply)"
            );
        }
        Key::Char('r') => {
            a.config = Store::default_config();
            a.status = "reset all 17 fields to defaults (press s to save & apply)".into();
        }
        Key::Char('s') | Key::Char('S') => a.save_config_live(),
        _ => {}
    }
}

/// a key name of a script line
fn key_name(s: &str) -> Option<Key> {
    let mut it = s.chars();
    if let (Some(c), None) = (it.next(), it.next()) {
        return Some(Key::Char(c));
    }
    Some(match s {
        "Enter" => Key::Enter,
        "Esc" => Key::Esc,
        "Tab" => Key::Tab,
        "BackTab" => Key::BackTab,
        "Backspace" => Key::Backspace,
        "Delete" => Key::Delete,
        "Up" => Key::Up,
        "Down" => Key::Down,
        "Left" => Key::Left,
        "Right" => Key::Right,
        "PgUp" => Key::PgUp,
        "PgDn" => Key::PgDn,
        "Home" => Key::Home,
        "End" => Key::End,
        "CtrlC" => Key::CtrlC,
        "CtrlU" => Key::CtrlU,
        "CtrlW" => Key::CtrlW,
        _ => return None,
    })
}

fn hex_bytes(s: &str) -> Option<Vec<u8>> {
    if (s.len() & 1) != 0 {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect()
}

/// headless run of a key script (tests, reproducible bug reports)
fn run_script(mut app: App, script: &str, dir: &str, w: u16, h: u16) -> Result<usize, String> {
    DETERMINISTIC.store(true, std::sync::atomic::Ordering::Relaxed);
    let text = std::fs::read_to_string(script).map_err(|e| format!("{script}: {e}"))?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
    let mut scr = Screen::headless(w, h);
    let mut snaps = 0usize;
    draw(&mut scr, &mut app);
    scr.flush();
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let keys: Vec<Key> = if let Some(t) = line.strip_prefix("Text:") {
            t.chars().map(Key::Char).collect()
        } else if let Some(hx) = line.strip_prefix("Bytes:") {
            term::decode(&hex_bytes(hx).ok_or(format!("{script}:{}: bad hex", n + 1))?)
        } else if line == "Sync" {
            app.next_sync = Instant::now();
            app.sync(false);
            vec![]
        } else if let Some(cmd) = line.strip_prefix("Exec:") {
            let st = std::process::Command::new("sh")
                .arg("-c")
                .arg(cmd)
                .status()
                .map_err(|e| format!("{cmd}: {e}"))?;
            if !st.success() {
                return Err(format!("{script}:{}: {cmd}: {st}", n + 1));
            }
            vec![]
        } else if let Some(name) = line.strip_prefix("Snap:") {
            draw(&mut scr, &mut app);
            scr.flush();
            let p = format!("{dir}/{name}.txt");
            std::fs::write(&p, scr.dump()).map_err(|e| format!("{p}: {e}"))?;
            snaps += 1;
            continue;
        } else {
            vec![key_name(line).ok_or(format!("{script}:{}: unknown key {line}", n + 1))?]
        };
        for k in keys {
            if !key(&mut app, k) {
                return Ok(snaps);
            }
        }
        draw(&mut scr, &mut app);
        scr.flush();
    }
    Ok(snaps)
}

fn usage() {
    println!(
        "usage: xksm-tui [STORE]   (default: $XKSM_STORE, else ~/XKS-memories/.index/agents.art); press ? inside for keys\n       \
         xksm-tui --version | -V\n       \
         xksm-tui --dump-tab <name|1..8> [--size WxH] [STORE]   render one tab headlessly to stdout\n       \
         xksm-tui --script FILE --snapshot DIR [--size WxH] [STORE]   headless run of a key script (tests)"
    );
}

fn ensure_store_parent(path: &str) {
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            if let Some(ps) = parent.to_str() {
                let _ = ensure_private_dir(ps);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut path, mut script, mut snapdir, mut dump_tab, mut size) =
        (None, None, None, None, (200u16, 50u16));
    let mut i = 0;
    let mut end_opts = false;
    while i < args.len() {
        let a = args[i].as_str();
        if end_opts {
            path = Some(a.to_string());
            i += 1;
            continue;
        }
        let val = args.get(i + 1).cloned();
        match a {
            "-h" | "--help" => return usage(),
            "-V" | "--version" => {
                println!(
                    "xksm-tui {TUI_VERSION} (libxksm {}, simd {})",
                    Store::version(),
                    Store::simd_name()
                );
                return;
            }
            "--" => {
                end_opts = true;
            }
            "--script" | "--snapshot" | "--size" | "--dump-tab" => {
                let Some(v) = val else {
                    eprintln!("xksm-tui: {a} needs a value");
                    std::process::exit(2);
                };
                match a {
                    "--script" => script = Some(v),
                    "--snapshot" => snapdir = Some(v),
                    "--dump-tab" => dump_tab = Some(v),
                    _ => {
                        let wh: Vec<u16> = v.split('x').filter_map(|t| t.parse().ok()).collect();
                        if wh.len() != 2 || wh[0] < 20 || wh[1] < 6 {
                            eprintln!("xksm-tui: --size WxH, at least 20x6");
                            std::process::exit(2);
                        }
                        size = (wh[0], wh[1]);
                    }
                }
                i += 2;
                continue;
            }
            _ if a.starts_with('-') => {
                eprintln!("xksm-tui: unknown option {a}");
                usage();
                std::process::exit(2);
            }
            _ => path = Some(a.to_string()),
        }
        i += 1;
    }
    let path = path.unwrap_or_else(default_store_path);
    ensure_store_parent(&path);
    let st = match Store::open(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("xksm-tui: {e}");
            std::process::exit(1);
        }
    };
    let mut app = App::new(st);
    if let Some(tab_arg) = dump_tab {
        let Some(tab) = parse_tab_name(&tab_arg) else {
            eprintln!(
                "xksm-tui: unknown tab `{tab_arg}` (use 1..8 or sessions|recall|search|memories|engine|embedding|store|backup|harnesses|config)"
            );
            std::process::exit(2);
        };
        DETERMINISTIC.store(true, std::sync::atomic::Ordering::Relaxed);
        app.tab = tab;
        let mut scr = Screen::headless(size.0, size.1);
        draw(&mut scr, &mut app);
        scr.flush();
        print!("{}", scr.dump());
        return;
    }
    if let Some(sc) = script {
        let dir = snapdir.unwrap_or_else(|| ".".into());
        match run_script(app, &sc, &dir, size.0, size.1) {
            Ok(n) => println!("xksm-tui: {sc}: {n} snapshots in {dir}"),
            Err(e) => {
                eprintln!("xksm-tui: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    if std::env::var("TERM").is_ok_and(|t| t == "dumb") || !term::isatty_stdio() {
        eprintln!("xksm-tui: needs an interactive terminal (stdin and stdout a tty, TERM not dumb)");
        std::process::exit(1);
    }
    term::install_panic_restore();
    let mut scr = match Screen::open() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("xksm-tui: the terminal cannot enter raw mode: {e}");
            std::process::exit(1);
        }
    };
    let mut reader = InputReader::default();
    let mut dirty = true;
    loop {
        if app.poll_bg() {
            dirty = true;
        }
        if app.sync(false) {
            dirty = true;
        }
        if scr.resize() {
            dirty = true;
        }
        if dirty {
            draw(&mut scr, &mut app);
            scr.flush();
            dirty = false;
        }
        let Some(keys) = reader.read_keys(POLL_MS) else {
            break;
        };
        for k in keys {
            dirty = true;
            if !key(&mut app, k) {
                let (bytes, frames) = (scr.bytes_written, scr.frames);
                drop(scr);
                if std::env::var("XKSM_TUI_STATS").is_ok() {
                    eprintln!("xksm-tui: {bytes} bytes written to the terminal in {frames} frames");
                }
                return;
            }
        }
    }
    let (bytes, frames) = (scr.bytes_written, scr.frames);
    drop(scr);
    if std::env::var("XKSM_TUI_STATS").is_ok() {
        eprintln!("xksm-tui: {bytes} bytes written to the terminal in {frames} frames");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctrl_w_multibyte_utf8_whitespace() {
        let mut s = "alpha\u{00a0}beta\u{3000}gamma\u{3000}".to_string();
        let mut cur = s.len();
        delete_prev_word(&mut s, &mut cur);
        assert_eq!(s, "alpha\u{00a0}beta\u{3000}");
        assert_eq!(cur, s.len());
        delete_prev_word(&mut s, &mut cur);
        assert_eq!(s, "alpha\u{00a0}");
        assert_eq!(cur, s.len());
        delete_prev_word(&mut s, &mut cur);
        assert_eq!(s, "");
        assert_eq!(cur, 0);

        let mut m = "one\u{3000}two three".to_string();
        let mut mc = "one\u{3000}two".len();
        delete_prev_word(&mut m, &mut mc);
        assert_eq!(m, "one\u{3000} three");
        assert_eq!(mc, "one\u{3000}".len());
    }

    #[test]
    fn fmt_time_edge_values_never_panic() {
        assert_eq!(fmt_time(i64::MIN), "-");
        assert_eq!(fmt_hms(i64::MIN), "--:--:--");
        assert_eq!(fmt_hms(i64::MAX), "--:--:--");
        let fallback = fmt_time(i64::MAX);
        assert!(fallback.ends_with(" us"));
        let epoch = fmt_time(0);
        assert!(epoch.len() >= 23);
        let hms = fmt_hms(0);
        assert_eq!(hms.len(), 8);
    }

    #[test]
    fn sanitize_export_components() {
        assert_eq!(sanitize_component("../../etc/passwd", 32), "______etc_passwd");
        assert_eq!(sanitize_component("claude-code", 32), "claude-code");
        assert_eq!(sanitize_component("...", 32), "unknown");
    }

    #[test]
    fn help_overlay_fits_80x20_without_border_overflow() {
        let mut scr = Screen::headless(80, 20);
        draw_help(&mut scr);
        let d = scr.dump();
        let lines: Vec<&str> = d.lines().take(20).collect();
        assert!(lines[1].contains('┌') && lines[1].contains('┐'), "top border damaged: {:?}", lines[1]);
        assert!(lines[18].contains('└') && lines[18].contains('┘'), "bottom border damaged: {:?}", lines[18]);
    }

    #[test]
    fn parse_tab_names_supports_old_and_new() {
        assert_eq!(parse_tab_name("sessions"), Some(Tab::Sessions));
        assert_eq!(parse_tab_name("search"), Some(Tab::Recall));
        assert_eq!(parse_tab_name("recall"), Some(Tab::Recall));
        assert_eq!(parse_tab_name("memories"), Some(Tab::Memories));
        assert_eq!(parse_tab_name("embedding"), Some(Tab::Engine));
        assert_eq!(parse_tab_name("engine"), Some(Tab::Engine));
        assert_eq!(parse_tab_name("store"), Some(Tab::Store));
        assert_eq!(parse_tab_name("backup"), Some(Tab::Backup));
        assert_eq!(parse_tab_name("harnesses"), Some(Tab::Harnesses));
        assert_eq!(parse_tab_name("config"), Some(Tab::Config));
        assert_eq!(parse_tab_name("8"), Some(Tab::Config));
        assert_eq!(parse_tab_name("bogus"), None);
    }

    #[test]
    fn eight_tab_header_fits_80_columns() {
        let compact_len: usize = TAB_NAMES.iter().map(|s| s.len()).sum::<usize>() + (TAB_NAMES.len() - 1);
        assert!(compact_len <= 78, "8-tab compact header {compact_len} exceeds 80-col inner width 78");
    }
}
